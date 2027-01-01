//! The preprocessor's shared parts: token types, the expansion engine and the
//! decoding of directives. See `docs/adr/0005-preprocessor-structure.md`.

pub mod directive;
pub mod expand;
pub mod expr;

use crate::Token;

/// Arguments of the directive-decoding kernels. The unit's tokens come from the lexer
/// in slab order; every other array is written by one kernel and read by the next.
#[repr(C)]
pub struct PpParams {
    pub src: *const u8,
    /// The unit's tokens, `token_count` of them.
    pub tokens: *const Token,
    pub token_count: u32,
    /// Scratch, one entry per token: per block of 256 tokens, the token indices of
    /// its directives in source order, packed at the block's first slot.
    pub block_dir_tokens: *mut u32,
    /// Scratch, one entry per block of tokens: how many directives the block holds.
    pub block_dirs: *mut u32,
    /// Scratch, one entry per block of tokens: exclusive prefix of `block_dirs`.
    pub block_dir_prefix: *mut u32,
    /// Output, at most `token_count / 2` entries: the token index of each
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
    /// The largest number of directives `token_count` tokens can hold.
    pub const fn max_directives(token_count: u32) -> u32 {
        token_count.div_ceil(2)
    }
}

pub use directive::DirectiveRecord;
pub use expand::MAX_PARAMS;
