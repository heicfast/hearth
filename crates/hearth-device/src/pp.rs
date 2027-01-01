//! Directive decoding, the first pass of the preprocessor (decision record
//! `docs/adr/0005-preprocessor-structure.md`).
//!
//! Three kernels: one thread per token marks every `#` that starts a line and compacts
//! the marks per block; one block turns the block counts into a list in source order;
//! one thread per directive then classifies the line and decodes a `#define` with the
//! shared decoder. A malformed `#define` is recorded, not raised: whether the line
//! matters is decided by the walk that follows, which reaches it only in an active
//! region.

use crate::lex::scan;
use crate::simt::{DeviceSource, block_idx, thread_idx};
use hearth_abi::pp::directive::{DefineError, DirectiveKind, DirectiveRecord, VARIADIC_NONE, decode_define, directive_kind};
use hearth_abi::pp::{MAX_PARAMS, PpParams};
use hearth_abi::pp::expand::NameHasher;
use hearth_abi::tokenizer::Source as _;
use hearth_abi::{FLAG_STARTS_LINE, Token, TokenKind};

/// Marks the directives among the unit's tokens: one thread per token.
///
/// # Safety
///
/// See [`PpParams`]. `block_dir_tokens` must hold `token_count` entries, `block_dirs`
/// one per block of tokens. Launch with one block of [`PpParams::BLOCK`] threads per
/// 256 tokens.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_pp_mark_directives(p: PpParams) {
    unsafe {
        let t = block_idx() * PpParams::BLOCK + thread_idx();
        let active = t < p.token_count;
        let token = if active { *p.tokens.add(t as usize) } else { Token::EMPTY };
        let is_directive = active && token.kind == TokenKind::Hash && token.flags & FLAG_STARTS_LINE != 0;
        // Every thread takes part in the scan, also those past the last token.
        let marks = scan::block_scan(u32::from(is_directive));
        if is_directive {
            *p.block_dir_tokens.add((block_idx() * PpParams::BLOCK + marks.exclusive) as usize) = t;
        }
        if thread_idx() == 0 {
            *p.block_dirs.add(block_idx() as usize) = marks.total;
        }
    }
}

/// Turns the blocks' directive counts into a prefix, and the per-block marks into the
/// list of directives in source order.
///
/// # Safety
///
/// See [`PpParams`]. `hearth_pp_mark_directives` must have run. Launch with one block
/// of [`PpParams::BLOCK`] threads.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_pp_scan_dir_blocks(p: PpParams) {
    unsafe {
        let blocks = p.token_count.div_ceil(PpParams::BLOCK);
        let mut running = 0u32;
        let mut base = 0;
        while base < blocks {
            let b = base + thread_idx();
            let count = if b < blocks { *p.block_dirs.add(b as usize) } else { 0 };
            let marks = scan::block_scan(count);
            if b < blocks {
                let first = running + marks.exclusive;
                *p.block_dir_prefix.add(b as usize) = first;
                for k in 0..count {
                    *p.dir_hash.add((first + k) as usize) = *p.block_dir_tokens.add((b * PpParams::BLOCK + k) as usize);
                }
            }
            running += marks.total;
            base += PpParams::BLOCK;
        }
        if thread_idx() == 0 {
            *p.dir_count = running;
        }
    }
}

/// The token at `index`: one of the unit's tokens, or a parameter name slot after
/// them.
///
/// # Safety
///
/// `index` must be below `token_count` plus the capacity of `dir_params`.
unsafe fn token_at(p: PpParams, index: u32) -> Token {
    unsafe {
        if index < p.token_count { *p.tokens.add(index as usize) } else { *p.dir_params.add((index - p.token_count) as usize) }
    }
}

/// The [`hearth_abi::pp::expand::name_hash`] of the spelling of the token at `index`,
/// read from the source without spliced line endings.
unsafe fn token_name(p: PpParams, token: Token) -> u64 {
    unsafe {
        let mut src = DeviceSource::new(p.src);
        let mut hasher = NameHasher::new();
        let end = token.off + token.len;
        let mut i = token.off;
        while i < end {
            let byte = src.byte(i);
            if byte == b'\\' && i + 1 < end && src.byte(i + 1) == b'\n' {
                i += 2;
                continue;
            }
            if byte == b'\\' && i + 2 < end && src.byte(i + 1) == b'\r' && src.byte(i + 2) == b'\n' {
                i += 3;
                continue;
            }
            hasher.push(byte);
            i += 1;
        }
        hasher.finish()
    }
}

/// Whether nothing but a line splice lies between the end of token `a` and the start
/// of token `b`.
///
/// # Safety
///
/// `a` and `b` must be indices into the unit's tokens.
unsafe fn adjacent(p: PpParams, a: u32, b: u32) -> bool {
    unsafe {
        let (a, b) = (*p.tokens.add(a as usize), *p.tokens.add(b as usize));
        let gap = b.off - (a.off + a.len);
        let mut src = DeviceSource::new(p.src);
        match gap {
            0 => true,
            2 => src.byte(a.off + a.len) == b'\\' && src.byte(a.off + a.len + 1) == b'\n',
            3 => {
                src.byte(a.off + a.len) == b'\\' && src.byte(a.off + a.len + 1) == b'\r' && src.byte(a.off + a.len + 2) == b'\n'
            }
            _ => false,
        }
    }
}

/// Decodes every directive: one thread per directive.
///
/// # Safety
///
/// See [`PpParams`]. `hearth_pp_scan_dir_blocks` must have run; `dir_params` must hold
/// `MAX_PARAMS` tokens per directive. Launch with one block of [`PpParams::BLOCK`]
/// threads per 256 directives.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_pp_decode_directives(p: PpParams) {
    unsafe {
        let d = block_idx() * PpParams::BLOCK + thread_idx();
        let count = *p.dir_count;
        if d >= count {
            return;
        }
        let hash = *p.dir_hash.add(d as usize);
        // The directive line ends at the next token that starts a line.
        let mut end = hash + 1;
        while end < p.token_count && (*p.tokens.add(end as usize)).flags & FLAG_STARTS_LINE == 0 {
            end += 1;
        }
        let mut record = DirectiveRecord {
            hash,
            end,
            operands: end.min(hash + 2),
            body: end,
            kind: DirectiveKind::Null.code(),
            error: 0,
            function_like: 0,
            variadic: VARIADIC_NONE,
            parameters: 0,
        };
        let word = if hash + 1 < end {
            let token = *p.tokens.add((hash + 1) as usize);
            Some((token_name(p, token), token.kind == TokenKind::Number))
        } else {
            None
        };
        let kind = directive_kind(word.map(|(hash, _)| hash), word.is_some_and(|(_, number)| number));
        record.kind = kind.code();
        if kind == DirectiveKind::Define {
            // The parameter names go to this directive's slot; the decoder reads them
            // back through `token_at` by their unit index.
            let slot = d * MAX_PARAMS as u32;
            let base = p.token_count + slot;
            let mut stored = 0u32;
            let define = decode_define(
                |at| token_at(p, at),
                |a, b| adjacent(p, a, b),
                |token| {
                    *p.dir_params.add((slot + stored) as usize) = token;
                    stored += 1;
                    base + stored - 1
                },
                |at| token_name(p, token_at(p, at)),
                hash,
                end,
            );
            match define {
                Ok(define) => {
                    record.function_like = u8::from(define.function_like);
                    record.variadic = define.variadic.map_or(VARIADIC_NONE, |index| index as u8);
                    record.parameters = stored as u8;
                    record.body = define.body.start();
                }
                Err(_) => record.error = DefineError::Malformed as u8,
            }
        }
        *p.dir_records.add(d as usize) = record;
    }
}
