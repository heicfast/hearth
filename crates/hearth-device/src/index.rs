//! The structural index of a translation unit's tokens: the kernels that find the
//! brace nesting of every token, the token that may close an external declaration,
//! the declarations themselves and the partner of every brace
//! (`hearth_abi::index`). The nesting is a prefix sum of the braces, taken in three
//! passes: within each block, then over the blocks by one block, then placed on every
//! token. The candidates are compacted the same way, each token finding its place
//! among them from the same sums.

use hearth_abi::TokenKind;
use hearth_abi::index::{
    Declaration, INDEX_BAD_DECLARATION, INDEX_TOO_DEEP, INDEX_UNMATCHED_CLOSE, INDEX_UNMATCHED_OPEN, IndexParams,
    MAX_NESTING, NO_TOKEN, brace_delta, candidate_end, function_body,
};
use hearth_abi::pp::expand::PpToken;

use crate::lex::scan;
use crate::simt::{atomic_or, block_idx, thread_idx};

/// The threads of a block of the index's kernels.
pub const BLOCK: u32 = 256;

fn kind_at(tokens: *const PpToken, at: u32) -> TokenKind {
    unsafe { TokenKind::from_raw((*tokens.add(at as usize)).kind).unwrap_or(TokenKind::Identifier) }
}

/// The nesting of every token: within its block here, over the blocks by
/// [`hearth_index_blocks`], on every token by [`hearth_index_place`].
///
/// # Safety
///
/// See [`IndexParams`]. Every array must hold what its field's documentation says.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_scan(p: IndexParams) {
    unsafe {
        let at = block_idx() * BLOCK + thread_idx();
        let delta = if at < p.token_count { brace_delta(kind_at(p.tokens, at)) } else { 0 };
        // Negative sums wrap; the blocks' pass adds the running total, and the
        // place pass reads the sum as signed.
        let scan = scan::block_scan(delta as u32);
        if at < p.token_count {
            *p.depth.add(at as usize) = scan.exclusive;
        }
        if thread_idx() == 0 {
            *p.block_depth.add(block_idx() as usize) = scan.total;
        }
    }
}

/// The nesting before each block, from the block totals: one block.
///
/// # Safety
///
/// As for [`hearth_index_scan`], after it has run.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_blocks(p: IndexParams) {
    unsafe {
        let blocks = p.token_count.div_ceil(BLOCK).max(1);
        let mut running = 0u32;
        let mut base = 0;
        while base < blocks {
            let b = base + thread_idx();
            let total = if b < blocks { *p.block_depth.add(b as usize) } else { 0 };
            let scan = scan::block_scan(total);
            if b < blocks {
                *p.block_depth.add(b as usize) = running.wrapping_add(scan.exclusive);
            }
            running = running.wrapping_add(scan.total);
            base += BLOCK;
        }
    }
}

/// The nesting before every token; and the tokens that may close a declaration,
/// counted within their block.
///
/// # Safety
///
/// As for [`hearth_index_blocks`], after it has run. `partner` is written with each
/// token's place among its block's candidates, for [`hearth_index_candidates`] to read.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_place(p: IndexParams) {
    unsafe {
        let at = block_idx() * BLOCK + thread_idx();
        let before = *p.block_depth.add(block_idx() as usize);
        let (depth, candidate) = if at < p.token_count {
            let depth = before.wrapping_add(*p.depth.add(at as usize));
            (depth, u32::from(candidate_end(kind_at(p.tokens, at), depth)))
        } else {
            (0, 0)
        };
        let scan = scan::block_scan(candidate);
        if at < p.token_count {
            *p.depth.add(at as usize) = depth;
            *p.partner.add(at as usize) = scan.exclusive;
        }
        if thread_idx() == 0 {
            *p.block_candidates.add(block_idx() as usize) = scan.total;
        }
    }
}

/// The nesting before each block's first candidate and the number of candidates, from
/// the block counts: one block.
///
/// # Safety
///
/// As for [`hearth_index_place`], after it has run.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_candidate_blocks(p: IndexParams) {
    unsafe {
        let blocks = p.token_count.div_ceil(BLOCK).max(1);
        let mut running = 0u32;
        let mut base = 0;
        while base < blocks {
            let b = base + thread_idx();
            let total = if b < blocks { *p.block_candidates.add(b as usize) } else { 0 };
            let scan = scan::block_scan(total);
            if b < blocks {
                *p.block_candidates.add(b as usize) = running + scan.exclusive;
            }
            running += scan.total;
            base += BLOCK;
        }
        if thread_idx() == 0 {
            *p.candidate_count = running;
        }
    }
}

/// The tokens that may close a declaration, in order.
///
/// # Safety
///
/// As for [`hearth_index_candidate_blocks`], after it has run. `candidates` holds
/// `token_count` entries.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_candidates(p: IndexParams) {
    unsafe {
        let at = block_idx() * BLOCK + thread_idx();
        if at < p.token_count {
            let place = *p.block_candidates.add(block_idx() as usize) + *p.partner.add(at as usize);
            *p.partner.add(at as usize) = NO_TOKEN;
            if candidate_end(kind_at(p.tokens, at), *p.depth.add(at as usize)) {
                *p.candidates.add(place as usize) = at;
            }
        }
    }
}

/// Whether the token after `at` can begin an external declaration, which the `}` of
/// a function's body is followed by, or by nothing: then the `}` ends the declaration.
/// A `;` after the brace ends the declaration itself, be it a function's stray one or
/// the one a struct definition needs. An attribute list or an assembler name stands
/// before what follows.
fn followed_by_declaration(p: &IndexParams, at: u32) -> bool {
    let mut after = at + 1;
    // `__attribute__((...))` or `__asm__(...)`: an identifier and its parenthesized
    // arguments, balanced.
    while after + 1 < p.token_count
        && kind_at(p.tokens, after) == TokenKind::Identifier
        && kind_at(p.tokens, after + 1) == TokenKind::LParen
    {
        let mut level = 0u32;
        while after < p.token_count {
            match kind_at(p.tokens, after) {
                TokenKind::LParen => level += 1,
                TokenKind::RParen => {
                    level -= 1;
                    if level == 0 {
                        break;
                    }
                }
                _ => {}
            }
            after += 1;
        }
        after += 1;
    }
    if after >= p.token_count {
        return true;
    }
    match kind_at(p.tokens, after) {
        // A declarator of the type the brace closed: a name, perhaps with an
        // initializer, an array or another declarator after it.
        TokenKind::Identifier => {
            after + 1 < p.token_count
                && !matches!(
                    kind_at(p.tokens, after + 1),
                    TokenKind::Semicolon
                        | TokenKind::Comma
                        | TokenKind::Assign
                        | TokenKind::LBracket
                        | TokenKind::Colon
                )
        }
        // No declaration begins with any of these.
        TokenKind::Semicolon
        | TokenKind::Comma
        | TokenKind::Assign
        | TokenKind::Star
        | TokenKind::LBracket
        | TokenKind::LParen
        | TokenKind::RParen
        | TokenKind::LBrace
        | TokenKind::RBrace => false,
        _ => true,
    }
}

/// Whether the candidate number `which` ends a declaration.
unsafe fn candidate_closes(p: &IndexParams, which: u32) -> bool {
    unsafe {
        let at = *p.candidates.add(which as usize);
        match kind_at(p.tokens, at) {
            TokenKind::Semicolon => true,
            TokenKind::RBrace => followed_by_declaration(p, at),
            _ => false,
        }
    }
}

/// For every candidate that ends a declaration, the token the declaration begins at:
/// after the end before it, past the candidates that closed no declaration.
///
/// # Safety
///
/// As for [`hearth_index_candidates`], after it has run. `starts` holds one entry a
/// candidate.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_starts(p: IndexParams) {
    unsafe {
        let which = block_idx() * BLOCK + thread_idx();
        if which >= *p.candidate_count || !candidate_closes(&p, which) {
            return;
        }
        let mut start = 0u32;
        let mut before = which;
        while before > 0 {
            before -= 1;
            if candidate_closes(&p, before) {
                start = *p.candidates.add(before as usize) + 1;
                break;
            }
        }
        *p.starts.add(which as usize) = start;
    }
}

/// The declarations, in order: the candidates that end one, each with its start.
/// One block, in steps of [`BLOCK`] candidates, each step's places by a scan.
///
/// # Safety
///
/// As for [`hearth_index_starts`], after it has run. `declarations` holds
/// `token_count` entries.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_declarations(p: IndexParams) {
    unsafe {
        let candidates = *p.candidate_count;
        let mut placed = 0u32;
        let mut base = 0;
        while base < candidates {
            let which = base + thread_idx();
            let ends = if which < candidates && candidate_closes(&p, which) { 1 } else { 0 };
            let scan = scan::block_scan(ends);
            if ends == 1 {
                let at = *p.candidates.add(which as usize);
                let start = *p.starts.add(which as usize);
                // A `;` right after a declaration's end, or the first token of all,
                // closes an empty declaration: no tokens, nothing declared.
                let empty = kind_at(p.tokens, at) == TokenKind::Semicolon && at == start;
                if !empty {
                    let body = function_body(start, at + 1, |i| kind_at(p.tokens, i));
                    *p.declarations.add((placed + scan.exclusive) as usize) = Declaration { start, end: at + 1, body };
                }
            }
            placed += scan.total;
            base += BLOCK;
        }
        if thread_idx() == 0 {
            *p.declaration_count = placed;
            // The tokens the closing candidates cover, the empty declarations among
            // them: one past the last to close one.
            let mut last = candidates;
            while last > 0 && !candidate_closes(&p, last - 1) {
                last -= 1;
            }
            *p.covered = if last > 0 { *p.candidates.add(last as usize - 1) + 1 } else { 0 };
        }
    }
}

/// The partner of every brace: one thread a stretch of the unit that begins outside
/// every brace — a declaration, and the tokens no declaration accounts for, before the
/// first and after the last — with a stack of the braces open within it. A brace
/// without a partner sets a flag; so does a stretch outside every declaration.
///
/// # Safety
///
/// As for [`hearth_index_declarations`], after it has run.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_braces(p: IndexParams) {
    unsafe {
        let count = *p.declaration_count;
        let (start, end, declared) = match block_idx() * BLOCK + thread_idx() {
            which if which < count => {
                let declaration = *p.declarations.add(which as usize);
                (declaration.start, declaration.end, true)
            }
            // The thread after the last declaration's: the tokens after the last
            // candidate that closed one, which no declaration accounts for when there
            // are any. What lies before the first declaration is empty declarations.
            which if which == count => {
                let covered = *p.covered;
                if covered < p.token_count {
                    atomic_or(p.status, INDEX_BAD_DECLARATION);
                }
                (covered, p.token_count, false)
            }
            _ => return,
        };
        let mut open = [NO_TOKEN; MAX_NESTING as usize];
        let mut nesting = 0u32;
        for at in start..end {
            match kind_at(p.tokens, at) {
                TokenKind::LBrace => {
                    if nesting == MAX_NESTING {
                        atomic_or(p.status, INDEX_TOO_DEEP);
                    } else {
                        open[nesting as usize] = at;
                    }
                    nesting += 1;
                }
                TokenKind::RBrace => {
                    if nesting == 0 {
                        atomic_or(p.status, INDEX_UNMATCHED_CLOSE);
                    } else {
                        nesting -= 1;
                        let opener = open[nesting as usize];
                        *p.partner.add(at as usize) = opener;
                        *p.partner.add(opener as usize) = at;
                    }
                }
                _ => {}
            }
        }
        if nesting != 0 {
            atomic_or(p.status, INDEX_UNMATCHED_OPEN);
        }
        if declared && (end > p.token_count || start >= end) {
            atomic_or(p.status, INDEX_BAD_DECLARATION);
        }
    }
}
