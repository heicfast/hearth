//! The structural index of a translation unit's tokens: the kernels that find the
//! brace nesting of every token, the partner of every brace, the tokens that may
//! close an external declaration, the declarations themselves and the body of each
//! function definition (`hearth_abi::index`).
//!
//! The nesting is the depth of a stack of the braces open before each token: a `}`
//! without a `{` leaves it at zero. As a quantity over a stretch of tokens that is a
//! clamped walk, whose transition is two numbers — [`Clamped`] — so it is scanned
//! over the tokens in three passes: within each block, over the blocks by one block,
//! and onto every token. The tokens that may close a declaration are compacted the
//! same way, each finding its place among them from the same sums.
//!
//! The partner of a `}` at nesting `n` is the last token before it at nesting `n - 1`,
//! which is its `{`: every token between the two lies deeper. One table a block holds,
//! for each nesting, the last token of the block at it ([`hearth_index_open_table`]);
//! a `}` looks through its own block and then block by block before it
//! ([`hearth_index_braces`]). The body of a function is found among its declaration's
//! top-level tokens, which the partners skip to ([`hearth_index_bodies`]).

use hearth_abi::TokenKind;
use hearth_abi::index::{
    Declaration, INDEX_BAD_DECLARATION, INDEX_TOO_DEEP, INDEX_UNMATCHED_CLOSE, INDEX_UNMATCHED_OPEN, IndexParams,
    MAX_NESTING, NO_TOKEN, brace_delta, candidate_end,
};
use hearth_abi::pp::expand::PpToken;

use crate::lex::scan::{self, ScanItem};
use crate::simt::{
    FULL_MASK, atomic_max, atomic_or, barrier, block_idx, shfl_u64, shfl_up_u64, smem_u32, smem_u64, thread_idx,
};

/// The threads of a block of the index's kernels.
pub const BLOCK: u32 = 256;

fn kind_at(tokens: *const PpToken, at: u32) -> TokenKind {
    unsafe { TokenKind::from_raw((*tokens.add(at as usize)).kind).unwrap_or(TokenKind::Identifier) }
}

/// A stretch of the unit's braces as a transition of the nesting, packed in a word:
/// `total` in the low half, the plain change of the nesting over the stretch, and
/// `floor` in the high half, the nesting the stretch ends at when it began at zero.
/// From a nesting `x` the stretch ends at `max(x + total, floor)`: the walk follows
/// the plain sum unless that would take it below zero, where it stays and goes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Clamped(u64);

impl Clamped {
    const IDENTITY: Self = Clamped::new(0, 0);

    const fn new(total: i32, floor: i32) -> Self {
        Clamped((total as u32 as u64) | ((floor as u32 as u64) << 32))
    }

    const fn total(self) -> i32 {
        self.0 as u32 as i32
    }

    const fn floor(self) -> i32 {
        (self.0 >> 32) as u32 as i32
    }

    /// The nesting after the stretch, from the nesting `from` before it.
    fn apply(self, from: i32) -> i32 {
        (from + self.total()).max(self.floor())
    }
}

impl ScanItem for Clamped {
    const IDENTITY: Self = Clamped::IDENTITY;

    /// The stretch `earlier` followed by `later`: the changes add, and the walk from
    /// zero either never reaches the second stretch, and ends where the second would
    /// take zero, or does, and ends where it takes the first's end.
    #[inline(always)]
    fn combine(earlier: Self, later: Self) -> Self {
        Clamped::new(earlier.total() + later.total(), (earlier.floor() + later.total()).max(later.floor()))
    }

    #[inline(always)]
    unsafe fn shuffle_up(value: Self, delta: u32) -> Self {
        Clamped(unsafe { shfl_up_u64(FULL_MASK, value.0, delta) })
    }

    #[inline(always)]
    unsafe fn shuffle_previous(value: Self) -> Self {
        Clamped(unsafe { shfl_u64(FULL_MASK, value.0, ((thread_idx() & 31) + 31) & 31) })
    }

    #[inline(always)]
    unsafe fn store_total(slot: u32, value: Self) {
        unsafe { *smem_u64().add(slot as usize) = value.0 }
    }

    #[inline(always)]
    unsafe fn total(slot: u32) -> Self {
        Clamped(unsafe { *smem_u64().add(slot as usize) })
    }
}

/// The nesting of every token within its block, and the block's transition: one block
/// per [`BLOCK`] tokens. The token's plain local prefix goes to `depth` and its
/// clamped one to `partner`, which [`hearth_index_place`] reads and the candidates
/// pass then writes over.
///
/// # Safety
///
/// See [`IndexParams`]. Every array must hold what its field's documentation says.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_scan(p: IndexParams) {
    unsafe {
        let at = block_idx() * BLOCK + thread_idx();
        let delta = if at < p.token_count { brace_delta(kind_at(p.tokens, at)) } else { 0 };
        let scan = scan::block_scan(Clamped::new(delta, delta.max(0)));
        if at < p.token_count {
            *p.depth.add(at as usize) = scan.exclusive.total() as u32;
            *p.partner.add(at as usize) = scan.exclusive.floor() as u32;
        }
        if thread_idx() == 0 {
            *p.block_depth.add(block_idx() as usize) = scan.total.0 as u32;
            *p.block_candidates.add(block_idx() as usize) = (scan.total.0 >> 32) as u32;
        }
    }
}

/// The nesting before each block, from the blocks' transitions: one block. The
/// transition of everything before a block takes zero to the nesting before it.
///
/// # Safety
///
/// As for [`hearth_index_scan`], after it has run.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_blocks(p: IndexParams) {
    unsafe {
        let blocks = p.token_count.div_ceil(BLOCK).max(1);
        let mut running = Clamped::IDENTITY;
        let mut base = 0;
        while base < blocks {
            let b = base + thread_idx();
            let total = if b < blocks {
                Clamped(
                    u64::from(*p.block_depth.add(b as usize)) | (u64::from(*p.block_candidates.add(b as usize)) << 32),
                )
            } else {
                Clamped::IDENTITY
            };
            let scan = scan::block_scan(total);
            if b < blocks {
                *p.block_depth.add(b as usize) = running.apply(scan.exclusive.floor()) as u32;
            }
            running = Clamped::combine(running, scan.total);
            base += BLOCK;
        }
    }
}

/// The nesting before every token, and the tokens that may close a declaration,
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
        let before = *p.block_depth.add(block_idx() as usize) as i32;
        let (depth, candidate) = if at < p.token_count {
            let local = Clamped::new(*p.depth.add(at as usize) as i32, *p.partner.add(at as usize) as i32);
            let depth = local.apply(before);
            (depth, u32::from(candidate_end(kind_at(p.tokens, at), depth.max(0) as u32)))
        } else {
            (0, 0)
        };
        let scan = scan::block_scan(candidate);
        if at < p.token_count {
            *p.depth.add(at as usize) = depth as u32;
            *p.partner.add(at as usize) = scan.exclusive;
        }
        if thread_idx() == 0 {
            *p.block_candidates.add(block_idx() as usize) = scan.total;
        }
    }
}

/// The place before each block's first candidate and the number of candidates, from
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

/// The tokens that may close a declaration, in order: one thread a token.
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

/// The declarations, in order: the candidates that end one, each with its start. One
/// block, in steps of [`BLOCK`] candidates, each step's places by a scan. The bodies
/// are found by [`hearth_index_bodies`] once every brace has its partner.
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
                    *p.declarations.add((placed + scan.exclusive) as usize) =
                        Declaration { start, end: at + 1, body: NO_TOKEN };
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

/// For every block and every nesting below [`MAX_NESTING`], the last token of the
/// block at that nesting: one block a token block, its entries in shared memory by
/// an atomic maximum each, then written out.
///
/// # Safety
///
/// As for [`hearth_index_declarations`], after [`hearth_index_place`] has run.
/// `open_table` holds [`MAX_NESTING`] entries for every block of tokens.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_open_table(p: IndexParams) {
    unsafe {
        let table = smem_u32();
        *table.add(thread_idx() as usize) = NO_TOKEN;
        barrier();
        let at = block_idx() * BLOCK + thread_idx();
        if at < p.token_count {
            let depth = *p.depth.add(at as usize);
            if depth < MAX_NESTING {
                atomic_max(table.add(depth as usize), at);
            }
        }
        barrier();
        *p.open_table.add(block_idx() as usize * MAX_NESTING as usize + thread_idx() as usize) =
            *table.add(thread_idx() as usize);
    }
}

/// The partner of every `}`: the last token before it at one nesting less, which is
/// its `{`. One thread a token; a `}` at nesting zero has none.
///
/// # Safety
///
/// As for [`hearth_index_open_table`], after it has run.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_braces(p: IndexParams) {
    unsafe {
        let at = block_idx() * BLOCK + thread_idx();
        if at >= p.token_count || kind_at(p.tokens, at) != TokenKind::RBrace {
            return;
        }
        let depth = *p.depth.add(at as usize);
        if depth == 0 {
            atomic_or(p.status, INDEX_UNMATCHED_CLOSE);
            return;
        }
        let level = depth - 1;
        if level >= MAX_NESTING {
            return;
        }
        let block = block_idx();
        let first = block * BLOCK;
        let mut opener = NO_TOKEN;
        let mut back = at;
        while back > first {
            back -= 1;
            if *p.depth.add(back as usize) == level {
                opener = back;
                break;
            }
        }
        let mut before = block;
        while opener == NO_TOKEN && before > 0 {
            before -= 1;
            let found = *p.open_table.add(before as usize * MAX_NESTING as usize + level as usize);
            if found != NO_TOKEN {
                opener = found;
            }
        }
        if opener != NO_TOKEN {
            *p.partner.add(at as usize) = opener;
            *p.partner.add(opener as usize) = at;
        }
    }
}

/// Every `{` without a `}`: one thread a token, after every `}` has found its `{`.
/// A `{` at the deepest nesting the index resolves is flagged as well.
///
/// # Safety
///
/// As for [`hearth_index_braces`], after it has run.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_unmatched(p: IndexParams) {
    unsafe {
        let at = block_idx() * BLOCK + thread_idx();
        if at >= p.token_count || kind_at(p.tokens, at) != TokenKind::LBrace {
            return;
        }
        if *p.depth.add(at as usize) >= MAX_NESTING {
            atomic_or(p.status, INDEX_TOO_DEEP);
        }
        if *p.partner.add(at as usize) == NO_TOKEN {
            atomic_or(p.status, INDEX_UNMATCHED_OPEN);
        }
    }
}

/// The body of each function definition, found among its declaration's top-level
/// tokens by the partners of the braces; and the tokens outside every declaration,
/// which are those after the last candidate that closed one. One thread a
/// declaration and one for what follows them.
///
/// # Safety
///
/// As for [`hearth_index_unmatched`], after it has run.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_index_bodies(p: IndexParams) {
    unsafe {
        let which = block_idx() * BLOCK + thread_idx();
        let count = *p.declaration_count;
        if which > count {
            return;
        }
        if which == count {
            // The tokens after the last closing candidate lie outside every declaration.
            if *p.covered < p.token_count {
                atomic_or(p.status, INDEX_BAD_DECLARATION);
            }
            return;
        }
        let declaration = *p.declarations.add(which as usize);
        let (start, end) = (declaration.start, declaration.end);
        if end > p.token_count || start >= end {
            atomic_or(p.status, INDEX_BAD_DECLARATION);
            return;
        }
        // The rule of `hearth_abi::index::function_body`, read over the top-level
        // tokens alone: each brace group is jumped over by its partner, as what it
        // holds lies deeper than the declaration's top level.
        let mut body = NO_TOKEN;
        let (mut initialized, mut parens) = (false, 0u32);
        let mut at = start;
        while at < end {
            match kind_at(p.tokens, at) {
                TokenKind::LBrace => {
                    if !initialized && parens == 0 && at > start && kind_at(p.tokens, at - 1) == TokenKind::RParen {
                        body = at;
                    }
                    let partner = *p.partner.add(at as usize);
                    at = if partner != NO_TOKEN && partner < end { partner + 1 } else { end };
                    continue;
                }
                TokenKind::LParen => parens += 1,
                TokenKind::RParen => parens = parens.saturating_sub(1),
                TokenKind::Assign => initialized = true,
                _ => {}
            }
            at += 1;
        }
        if body != NO_TOKEN {
            (*p.declarations.add(which as usize)).body = body;
        }
    }
}
