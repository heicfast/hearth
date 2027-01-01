//! The preprocessor's shared parts: token types, the expansion engine and the
//! decoding of directives. See `docs/adr/0005-preprocessor-structure.md`.

pub mod directive;
pub mod expand;
pub mod expr;
pub mod hide;
pub mod worker;

use crate::Token;

/// Arguments of the directive-decoding kernels. The unit's tokens come from the lexer
/// in slab order; every other array is written by one kernel and read by the next.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PpParams {
    pub src: *const u8,
    /// The unit's tokens, `token_count` of them.
    pub tokens: *const Token,
    pub token_count: u32,
    /// Scratch, one entry per thread of every block of 256 tokens: per block, the
    /// token indices of its directives in source order, packed at the block's first
    /// slot.
    pub block_dir_tokens: *mut u32,
    /// Scratch, one entry per block of tokens: how many directives the block holds.
    pub block_dirs: *mut u32,
    /// Scratch, one entry per block of tokens: exclusive prefix of `block_dirs`.
    pub block_dir_prefix: *mut u32,
    /// Output, [`PpParams::max_directives`] entries: the token index of each
    /// directive's `#`, in source order.
    pub dir_hash: *mut u32,
    /// Output, as `dir_hash`: the decoded directive.
    pub dir_records: *mut DirectiveRecord,
    /// Output, `dir_count` runs of [`MAX_PARAMS`] tokens: the parameter names of
    /// each `#define`, at `directive * MAX_PARAMS`.
    pub dir_params: *mut Token,
    /// Output: the number of directives.
    pub dir_count: *mut u32,
}

impl PpParams {
    /// Threads per block of the decoding kernels.
    pub const BLOCK: u32 = 256;
    /// The largest number of directives `token_count` tokens can hold: a directive
    /// is a `#` that starts a line, and a line holds one.
    pub const fn max_directives(token_count: u32) -> u32 {
        token_count
    }
}

pub use directive::DirectiveRecord;
pub use expand::MAX_PARAMS;
