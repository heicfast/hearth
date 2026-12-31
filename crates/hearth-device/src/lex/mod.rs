//! Lexer kernels. See `docs/ARCHITECTURE.md`, "Stage 1: scan and tokenize".
//!
//! Every kernel takes the same [`LexParams`] and leaves [`LEX_STATUS_OK`] in
//! `status` unless documented otherwise. Scratch arrays are written by one kernel and
//! read by the next; the host allocates them once per source slab.

mod scan;
mod state;
mod tokenizer;

use crate::simt::{block_idx, load_nc_u8, thread_idx};
use hearth_abi::{
    LEX_BLOCK, LEX_CHUNK, LEX_NO_SAFE_POINT, LEX_STATUS_BAD_LENGTH, LEX_STATUS_TOKEN_OVERFLOW,
    LexParams, Token,
};

/// # Safety
///
/// See [`LexParams`]. The source must not overlap any scratch or output array.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_lex_scan_chunks(p: LexParams) {
    unsafe {
        let c = block_idx() * LEX_BLOCK + thread_idx();
        let active = c < p.chunk_count;
        let (function, newlines) = if active {
            state::chunk_reduce(p.src, p.len, c)
        } else {
            (state::IDENTITY, 0)
        };
        let functions = scan::block_scan_compose(function);
        let lines = scan::block_scan_sum(newlines);
        if active {
            *p.chunk_func.add(c as usize) = function;
            *p.chunk_newlines.add(c as usize) = newlines;
        }
        if c + 1 == p.chunk_count {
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
                (
                    *p.block_func.add(b as usize),
                    *p.block_newlines.add(b as usize),
                )
            } else {
                (state::IDENTITY, 0)
            };
            let functions = scan::block_scan_compose(block_function);
            let lines = scan::block_scan_sum(block_newlines);
            if b < blocks {
                *p.block_func_prefix.add(b as usize) =
                    state::then(running_function, functions.exclusive);
                *p.block_newline_prefix.add(b as usize) = running_newlines + lines.exclusive;
            }
            running_function = state::then(running_function, functions.total);
            running_newlines += lines.total;
            base += LEX_BLOCK;
        }
    }
}

/// Records, per chunk, the last whitespace byte in the normal state and the number of
/// newlines before the chunk. The last chunk reports `len` as its safe point so that
/// the bytes after the final whitespace belong to a region.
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
            (
                *p.chunk_func.add(c as usize),
                *p.chunk_newlines.add(c as usize),
            )
        } else {
            (state::IDENTITY, 0)
        };
        let functions = scan::block_scan_compose(function);
        let lines = scan::block_scan_sum(newlines);
        if !active {
            return;
        }
        let block = block_idx() as usize;
        let entry = state::apply(
            state::then(*p.block_func_prefix.add(block), functions.exclusive),
            state::NORMAL,
        );
        let start = c * LEX_CHUNK;
        let end = (start + LEX_CHUNK).min(p.len);
        let mut lex_state = entry;
        let mut safe = LEX_NO_SAFE_POINT;
        let mut i = start;
        while i < end {
            let byte = load_nc_u8(p.src.add(i as usize));
            if lex_state == state::NORMAL && tokenizer::is_space(byte) {
                safe = i;
            }
            lex_state = state::step(lex_state, byte);
            i += 1;
        }
        if c + 1 == p.chunk_count {
            safe = p.len;
        }
        *p.chunk_safe.add(c as usize) = safe;
        *p.chunk_line_prefix.add(c as usize) = *p.block_newline_prefix.add(block) + lines.exclusive;
    }
}

/// Region owned by chunk `c`: `[start, end)`, or `None` when the chunk has no safe
/// point and therefore owns nothing.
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
        let mut start = 0;
        let mut j = c;
        while j > 0 {
            j -= 1;
            let previous = *p.chunk_safe.add(j as usize);
            if previous != LEX_NO_SAFE_POINT {
                start = previous + 1;
                break;
            }
        }
        Some((start, (end + 1).min(p.len)))
    }
}

/// Line (one-based) of the first byte of the region and whether that byte starts a
/// logical line, that is whether the whitespace run before it contains a newline that
/// is not part of a line splice.
///
/// # Safety
///
/// `chunk_line_prefix` must hold `chunk_count` entries; `start` must be inside the source.
unsafe fn region_start_line(p: LexParams, start: u32) -> (u32, bool) {
    unsafe {
        let chunk = start / LEX_CHUNK;
        let mut newlines = *p.chunk_line_prefix.add(chunk as usize);
        let mut i = chunk * LEX_CHUNK;
        while i < start {
            newlines += u32::from(load_nc_u8(p.src.add(i as usize)) == b'\n');
            i += 1;
        }
        let mut starts_line = start == 0;
        let mut k = start;
        while k > 0 {
            k -= 1;
            let byte = load_nc_u8(p.src.add(k as usize));
            if byte == b'\n' {
                let mut j = k;
                while j > 0 && load_nc_u8(p.src.add(j as usize - 1)) == b'\r' {
                    j -= 1;
                }
                starts_line = j == 0 || load_nc_u8(p.src.add(j as usize - 1)) != b'\\';
                break;
            }
            if !tokenizer::is_space(byte) {
                break;
            }
        }
        (newlines + 1, starts_line)
    }
}

/// Counts the tokens of each region and reduces the counts per block.
///
/// # Safety
///
/// See [`LexParams`]. `hearth_lex_safe_points` must have run.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_lex_count_tokens(p: LexParams) {
    unsafe {
        let c = block_idx() * LEX_BLOCK + thread_idx();
        let active = c < p.chunk_count;
        let mut count = 0;
        if active {
            if let Some((start, end)) = region_bounds(p, c) {
                let (line, starts_line) = region_start_line(p, start);
                let mut sink = |_: Token| {};
                count =
                    tokenizer::walk_region(p.src, p.len, start, end, line, starts_line, &mut sink);
            }
        }
        let counts = scan::block_scan_sum(count);
        if active {
            *p.chunk_tokens.add(c as usize) = count;
        }
        if c + 1 == p.chunk_count {
            *p.block_tokens.add(block_idx() as usize) = counts.total;
        }
    }
}

/// Turns per-block token totals into exclusive prefixes and records the total token
/// count and the overflow status.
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
            let block_count = if b < blocks {
                *p.block_tokens.add(b as usize)
            } else {
                0
            };
            let counts = scan::block_scan_sum(block_count);
            if b < blocks {
                *p.block_token_prefix.add(b as usize) =
                    (running + u64::from(counts.exclusive)) as u32;
            }
            running += u64::from(counts.total);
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
        let count = if active {
            *p.chunk_tokens.add(c as usize)
        } else {
            0
        };
        let counts = scan::block_scan_sum(count);
        if !active {
            return;
        }
        let Some((start, end)) = region_bounds(p, c) else {
            return;
        };
        let base = u64::from(*p.block_token_prefix.add(block_idx() as usize))
            + u64::from(counts.exclusive);
        if base + u64::from(count) > u64::from(p.token_capacity) {
            crate::simt::atomic_or(p.status, LEX_STATUS_TOKEN_OVERFLOW);
            return;
        }
        let (line, starts_line) = region_start_line(p, start);
        let out = p.tokens.add(base as usize);
        let mut written = 0u32;
        let mut emit = |token: Token| {
            *out.add(written as usize) = token;
            written += 1;
        };
        let produced =
            tokenizer::walk_region(p.src, p.len, start, end, line, starts_line, &mut emit);
        debug_assert_eq!(produced, count);
    }
}
