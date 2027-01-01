//! Lexer kernels. See `docs/ARCHITECTURE.md`, "Stage 1: scan and tokenize".
//!
//! Every kernel takes the same [`LexParams`] and leaves [`LEX_STATUS_OK`] in
//! `status` unless documented otherwise. Scratch arrays are written by one kernel and
//! read by the next; the host allocates them once per source slab.

pub(crate) mod scan;
mod state;

use crate::lex::scan::ScanItem as _;
use crate::simt::{DeviceSource, block_idx, thread_idx};
use hearth_abi::lex_state::LineStart;
use hearth_abi::tokenizer::Source as _;
use hearth_abi::{
    LEX_BLOCK, LEX_CHUNK, LEX_NO_SAFE_POINT, LEX_STATUS_BAD_LENGTH, LEX_STATUS_TOKEN_OVERFLOW, LexParams, Token,
    TokenKind,
};
use hearth_abi::{lex_state, tokenizer};

/// The index of the file whose bytes include `offset`.
///
/// # Safety
///
/// `file_starts` must address `file_count` entries in ascending order, the first of
/// them zero, and `offset` must be inside the source.
unsafe fn file_at(p: LexParams, offset: u32) -> u32 {
    unsafe {
        let mut low = 0u32;
        let mut high = p.file_count;
        while low < high {
            let middle = (low + high) / 2;
            if *p.file_starts.add(middle as usize) <= offset {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        // The first file starts at zero, so some start is at most `offset`.
        low - 1
    }
}

/// Whether chunk `c` holds the first byte of a file.
///
/// # Safety
///
/// As `file_at`.
unsafe fn starts_file(p: LexParams, c: u32) -> bool {
    unsafe {
        let file = file_at(p, c * LEX_CHUNK);
        *p.file_starts.add(file as usize) == c * LEX_CHUNK
    }
}

/// # Safety
///
/// See [`LexParams`]. The source must not overlap any scratch or output array.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_lex_scan_chunks(p: LexParams) {
    unsafe {
        let c = block_idx() * LEX_BLOCK + thread_idx();
        let active = c < p.chunk_count;
        let (mut function, newlines) = if active { state::chunk_reduce(p.src, p.len, c) } else { (state::IDENTITY, 0) };
        // A file starts in the normal state, whatever the file before ended in.
        if active && starts_file(p, c) {
            function = state::then(lex_state::FILE_START, function);
        }
        let functions = scan::block_scan(function);
        let lines = scan::block_scan(newlines);
        if active {
            *p.chunk_func.add(c as usize) = function;
            *p.chunk_func_prefix.add(c as usize) = functions.exclusive;
            *p.chunk_newlines.add(c as usize) = newlines;
        }
        if thread_idx() == 0 {
            *p.block_func.add(block_idx() as usize) = functions.total;
            *p.block_newlines.add(block_idx() as usize) = lines.total;
        }
    }
}

/// # Safety
///
/// See [`LexParams`]. Launch with one block of [`LEX_BLOCK`] threads.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_lex_scan_blocks(p: LexParams) {
    unsafe {
        let blocks = LexParams::block_count(p.chunk_count);
        let mut running_function = state::IDENTITY;
        let mut running_newlines = 0;
        let mut base = 0;
        while base < blocks {
            let b = base + thread_idx();
            let (block_function, block_newlines) = if b < blocks {
                (*p.block_func.add(b as usize), *p.block_newlines.add(b as usize))
            } else {
                (state::IDENTITY, 0)
            };
            let functions = scan::block_scan(block_function);
            let lines = scan::block_scan(block_newlines);
            if b < blocks {
                *p.block_func_prefix.add(b as usize) = state::then(running_function, functions.exclusive);
                *p.block_newline_prefix.add(b as usize) = running_newlines + lines.exclusive;
            }
            running_function = state::then(running_function, functions.total);
            running_newlines += lines.total;
            base += LEX_BLOCK;
        }
    }
}

/// Records, per chunk, the last whitespace byte in the normal state, the prefix
/// maximum of these positions over the block and the number of newlines before the
/// chunk. The last chunk reports `len` as its safe point so that the bytes after the
/// final whitespace belong to a region. It also records how the bytes up to the
/// chunk's safe point, and those of every chunk before it in the block, affect
/// whether the next token starts a line; `hearth_lex_safe_blocks` and the kernels
/// that read a region's start turn these into the state at every safe point.
///
/// # Safety
///
/// See [`LexParams`]. `hearth_lex_scan_blocks` must have run.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_lex_safe_points(p: LexParams) {
    unsafe {
        let c = block_idx() * LEX_BLOCK + thread_idx();
        let active = c < p.chunk_count;
        let (function, newlines) = if active {
            (*p.chunk_func.add(c as usize), *p.chunk_newlines.add(c as usize))
        } else {
            (state::IDENTITY, 0)
        };
        let functions = scan::block_scan(function);
        let lines = scan::block_scan(newlines);
        let block = block_idx() as usize;
        let mut safe = LEX_NO_SAFE_POINT;
        // The first token of a file is the first of its line, whatever came before.
        let mut effect = if active && starts_file(p, c) { LineStart::Yes } else { LineStart::Keep };
        let mut at_safe = LineStart::Keep;
        if active {
            let entry = state::apply(state::then(*p.block_func_prefix.add(block), functions.exclusive), state::NORMAL);
            let start = c * LEX_CHUNK;
            let end = (start + LEX_CHUNK).min(p.len);
            let mut lex_state = entry;
            let mut i = start;
            let words = crate::simt::load_nc_u32x4(p.src.add(start as usize));
            while i < end {
                let byte = crate::simt::word_byte(&words, i - start);
                let stepped = lex_state::STEP_EFFECT[lex_state as usize][byte as usize];
                // The safe byte has been met when its effect is known: a newline that
                // ends the line starts the next one.
                effect = effect.then(LineStart::from_code(u32::from(stepped & 3)));
                if lex_state == state::NORMAL && lex_state::is_space(byte) {
                    safe = i;
                    at_safe = effect;
                }
                lex_state = u32::from(stepped >> 4);
                i += 1;
            }
            if c + 1 == p.chunk_count {
                safe = p.len;
                at_safe = effect;
            }
        }
        // Chunks are in ascending order, so the last safe point before a chunk is the
        // largest safe position among the earlier chunks. The position is stored plus
        // one, in which form "none" is zero (a chunk without work wraps to zero too)
        // and the value is already the region start. Every thread takes part in the
        // scans, including those without a chunk.
        let prefix = scan::block_scan(scan::Max(safe.wrapping_add(1)));
        let effects = scan::block_scan(effect);
        if !active {
            return;
        }
        *p.chunk_safe.add(c as usize) = safe;
        *p.chunk_safe_prefix.add(c as usize) = prefix.inclusive.0;
        *p.chunk_line_prefix.add(c as usize) = *p.block_newline_prefix.add(block) + lines.exclusive;
        *p.chunk_first.add(c as usize) = effects.exclusive.code() | (at_safe.code() << 2);
        if thread_idx() == 0 {
            *p.block_safe_max.add(block) = prefix.total.0;
            *p.block_first.add(block) = effects.total.code();
        }
    }
}

/// Turns the blocks' largest safe positions and their line-start effects into prefixes
/// over the blocks.
///
/// # Safety
///
/// See [`LexParams`]. Launch with one block of [`LEX_BLOCK`] threads after
/// `hearth_lex_safe_points`.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_lex_safe_blocks(p: LexParams) {
    unsafe {
        let blocks = LexParams::block_count(p.chunk_count);
        let mut running = scan::Max(0);
        let mut effect_running = LineStart::Keep;
        let mut base = 0;
        while base < blocks {
            let b = base + thread_idx();
            let block_max = if b < blocks { scan::Max(*p.block_safe_max.add(b as usize)) } else { scan::Max(0) };
            let prefix = scan::block_scan(block_max);
            let block_effect =
                if b < blocks { LineStart::from_code(*p.block_first.add(b as usize)) } else { LineStart::Keep };
            let effect_prefix = scan::block_scan(block_effect);
            if b < blocks {
                *p.block_safe_prefix.add(b as usize) = scan::Max::combine(running, prefix.exclusive).0;
                *p.block_first.add(b as usize) = effect_running.then(effect_prefix.exclusive).code();
            }
            running = scan::Max::combine(running, prefix.total);
            effect_running = effect_running.then(effect_prefix.total);
            base += LEX_BLOCK;
        }
    }
}

/// Region owned by chunk `c`: `[start, end)`, or `None` when the chunk has no safe
/// point and therefore owns nothing. A region never starts before the chunk's file:
/// the latest safe point before the chunk may lie in an earlier file, whose last
/// bytes, such as a comment it did not close, must not be walked again.
///
/// # Safety
///
/// `chunk_safe` must hold `chunk_count` entries written by `hearth_lex_safe_points`.
unsafe fn region_bounds(p: LexParams, c: u32) -> Option<(u32, u32)> {
    unsafe {
        let end = *p.chunk_safe.add(c as usize);
        if end == LEX_NO_SAFE_POINT {
            return None;
        }
        // The last safe point before chunk `c` lies either in an earlier block, whose
        // prefix `hearth_lex_safe_blocks` holds, or in chunk `c - 1`'s own prefix.
        let file_start = *p.file_starts.add(file_at(p, c * LEX_CHUNK) as usize);
        let start = if c == 0 || file_start == c * LEX_CHUNK {
            c * LEX_CHUNK
        } else {
            let previous = c - 1;
            let earlier_blocks = *p.block_safe_prefix.add((previous / LEX_BLOCK) as usize);
            let in_block = *p.chunk_safe_prefix.add(previous as usize);
            earlier_blocks.max(in_block).max(file_start)
        };
        Some((start, (end + 1).min(p.len)))
    }
}

/// Line (one-based, from the start of the region's file) of the first byte of the
/// region, and whether the first token of the region starts a line.
///
/// A region starts right after the safe point of some earlier chunk. The chunk holding
/// the byte before the region is that chunk: its own safe point is at least that byte,
/// and no safe point before the region lies beyond it. Its entry in `chunk_first` and
/// its block's entry in `block_first` give the state at the safe point.
///
/// # Safety
///
/// `chunk_line_prefix` and `chunk_first` must hold `chunk_count` entries written by
/// `hearth_lex_safe_blocks`; `start` must be inside the source.
unsafe fn region_start(p: LexParams, start: u32) -> (u32, bool) {
    unsafe {
        let chunk = start / LEX_CHUNK;
        let mut newlines = *p.chunk_line_prefix.add(chunk as usize);
        let mut src = DeviceSource::new(p.src);
        let mut i = chunk * LEX_CHUNK;
        while i < start {
            newlines += u32::from(src.byte(i) == b'\n');
            i += 1;
        }
        // Lines count from the file the region lies in.
        let file_start = *p.file_starts.add(file_at(p, start) as usize);
        newlines -= *p.chunk_line_prefix.add((file_start / LEX_CHUNK) as usize);
        let starts_line = if start == file_start {
            true
        } else {
            let chunk = (start - 1) / LEX_CHUNK;
            let block_prefix = *p.block_first.add((chunk / LEX_BLOCK) as usize);
            let packed = *p.chunk_first.add(chunk as usize);
            LineStart::at_safe_point(block_prefix, packed)
        };
        (newlines + 1, starts_line)
    }
}

/// Counts the tokens of each region and reduces the counts per block.
///
/// # Safety
///
/// See [`LexParams`]. `hearth_lex_safe_blocks` must have run.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_lex_count_tokens(p: LexParams) {
    unsafe {
        let c = block_idx() * LEX_BLOCK + thread_idx();
        let active = c < p.chunk_count;
        let mut count = 0;
        let region = if active { region_bounds(p, c) } else { None };
        if let Some((start, end)) = region {
            // Counting needs no line numbers, so the backward scan for the region's
            // first line is skipped here.
            let mut sink = |_: Token| {};
            let src = DeviceSource::new(p.src);
            count = tokenizer::walk_region(src, p.len, start, end, 0, false, &mut sink);
        }
        let counts = scan::block_scan(count);
        if active {
            *p.chunk_tokens.add(c as usize) = count;
            *p.chunk_region_start.add(c as usize) = region.map_or(LEX_NO_SAFE_POINT, |(start, _)| start);
        }
        if thread_idx() == 0 {
            *p.block_tokens.add(block_idx() as usize) = counts.total;
        }
    }
}

/// Turns per-block token totals into exclusive prefixes, records the total token count
/// and the overflow status, and the lexical state every file ends in.
///
/// # Safety
///
/// See [`LexParams`]. Launch with one block of [`LEX_BLOCK`] threads after
/// `hearth_lex_count_tokens`.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_lex_scan_counts(p: LexParams) {
    unsafe {
        let blocks = LexParams::block_count(p.chunk_count);
        let mut running = 0u64;
        let mut base = 0;
        while base < blocks {
            let b = base + thread_idx();
            let block_count = if b < blocks { *p.block_tokens.add(b as usize) } else { 0 };
            let counts = scan::block_scan(block_count);
            if b < blocks {
                *p.block_token_prefix.add(b as usize) = (running + u64::from(counts.exclusive)) as u32;
            }
            running += u64::from(counts.total);
            base += LEX_BLOCK;
        }
        // The state after a file's last chunk: the blocks before its own, then the
        // chunks of its own block before it.
        let mut base = 0;
        while base < p.file_count {
            let f = base + thread_idx();
            if f < p.file_count {
                let end = if f + 1 < p.file_count { *p.file_starts.add(f as usize + 1) } else { p.len };
                let last = (end - 1) / LEX_CHUNK;
                let function = state::then(
                    *p.block_func_prefix.add((last / LEX_BLOCK) as usize),
                    *p.chunk_func_prefix.add(last as usize),
                );
                *p.file_exit.add(f as usize) = state::apply(function, state::NORMAL);
            }
            base += LEX_BLOCK;
        }
        if thread_idx() == 0 {
            *p.token_count = running.min(u64::from(u32::MAX)) as u32;
            let mut status = *p.status;
            if running > u64::from(p.token_capacity) {
                status |= LEX_STATUS_TOKEN_OVERFLOW;
            }
            if p.len > u32::MAX - LEX_CHUNK {
                status |= LEX_STATUS_BAD_LENGTH;
            }
            *p.status = status;
        }
    }
}

/// Writes the tokens of every region in source order. Regions whose tokens would
/// exceed the capacity are skipped; the overflow status is already set by
/// `hearth_lex_scan_counts`.
///
/// # Safety
///
/// See [`LexParams`]. `hearth_lex_scan_counts` must have run.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_lex_emit_tokens(p: LexParams) {
    unsafe {
        let c = block_idx() * LEX_BLOCK + thread_idx();
        let active = c < p.chunk_count;
        let count = if active { *p.chunk_tokens.add(c as usize) } else { 0 };
        let counts = scan::block_scan(count);
        if !active {
            return;
        }
        let Some((start, end)) = region_bounds(p, c) else {
            return;
        };
        let base = u64::from(*p.block_token_prefix.add(block_idx() as usize)) + u64::from(counts.exclusive);
        if base + u64::from(count) > u64::from(p.token_capacity) {
            crate::simt::atomic_or(p.status, LEX_STATUS_TOKEN_OVERFLOW);
            return;
        }
        let (line, starts_line) = region_start(p, start);
        let out = p.tokens.add(base as usize);
        let mut written = 0u32;
        let mut emit = |token: Token| {
            crate::simt::store_token(out.add(written as usize), token);
            written += 1;
        };
        let src = DeviceSource::new(p.src);
        let produced = tokenizer::walk_region(src, p.len, start, end, line, starts_line, &mut emit);
        debug_assert_eq!(produced, count);
    }
}

/// Probe: region lookup only. Measures the fixed cost of finding a chunk's region.
///
/// # Safety
///
/// As `hearth_lex_count_tokens`; `hearth_lex_safe_points` must have run.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_probe_bounds(p: LexParams) {
    unsafe {
        let c = block_idx() * LEX_BLOCK + thread_idx();
        if c < p.chunk_count
            && let Some((start, end)) = region_bounds(p, c)
        {
            core::hint::black_box((start, end));
        }
    }
}

/// Probe: walk the regions of the counting pass without the block scan.
///
/// # Safety
///
/// As `hearth_lex_count_tokens`; `hearth_lex_safe_points` must have run.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_probe_walk_count(p: LexParams) {
    unsafe {
        let c = block_idx() * LEX_BLOCK + thread_idx();
        if c < p.chunk_count
            && let Some((start, end)) = region_bounds(p, c)
        {
            let mut sink = |_: Token| {};
            let src = DeviceSource::new(p.src);
            core::hint::black_box(tokenizer::walk_region(src, p.len, start, end, 0, false, &mut sink));
        }
    }
}

/// Probe: the walking part of the emitting pass, with the first-line lookup but
/// without the block scan and the capacity check. Tokens go to the slot of chunk `c`
/// times sixteen, a buffer the host provides.
///
/// # Safety
///
/// As `hearth_lex_count_tokens`, with `tokens` addressing sixteen slots per chunk.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_probe_walk_emit(p: LexParams) {
    unsafe {
        let c = block_idx() * LEX_BLOCK + thread_idx();
        if c < p.chunk_count
            && let Some((start, end)) = region_bounds(p, c)
        {
            let (line, starts_line) = region_start(p, start);
            let out = p.tokens.add((c * 16) as usize);
            let mut written = 0u32;
            let mut emit = |token: Token| {
                crate::simt::store_token(out.add(written as usize), token);
                written += 1;
            };
            let src = DeviceSource::new(p.src);
            tokenizer::walk_region(src, p.len, start, end, line, starts_line, &mut emit);
        }
    }
}

/// Probe: store the region's token count in dummy tokens without walking.
///
/// # Safety
///
/// As `hearth_probe_walk_emit`.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_probe_store(p: LexParams) {
    unsafe {
        let c = block_idx() * LEX_BLOCK + thread_idx();
        if c < p.chunk_count
            && let Some((start, end)) = region_bounds(p, c)
        {
            let out = p.tokens.add((c * 16) as usize);
            let count = *p.chunk_tokens.add(c as usize);
            for k in 0..count.min(16) {
                crate::simt::store_token(
                    out.add(k as usize),
                    Token { off: start, len: end - start, line: 0, kind: TokenKind::Identifier, flags: 0 },
                );
            }
        }
    }
}
