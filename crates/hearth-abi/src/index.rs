//! The structural index of a translation unit's preprocessed tokens: the brace
//! nesting of every token, the partner of every brace, and the external declarations
//! the tokens form. The declarations are the units the later passes work on: each is
//! parsed on its own, in order of position for the names it binds.
//!
//! The rules are those of the grammar's outermost level. A `;` outside every brace
//! ends an external declaration, unless it stands alone: an empty declaration, which
//! declares nothing. A `}` closing a brace outside every other ends one when what
//! follows it can begin a declaration, or is nothing: the `}` of a function's body.
//! After the `}` of a struct, union, enum or compound literal follows a declarator,
//! an initializer or an attribute, or the `;` that ends the declaration itself.
//! The index does not know the old style of function definition, whose parameter
//! declarations end at a `;` before the body: it reports the body as tokens outside
//! every declaration.

use crate::TokenKind;
use crate::pp::expand::PpToken;

/// The index of a brace partner or a function body that does not exist.
pub const NO_TOKEN: u32 = u32::MAX;

/// The deepest brace nesting the index resolves; deeper is reported as an error.
pub const MAX_NESTING: u32 = 256;

/// An external declaration: the tokens from `start` to `end`, one past the last,
/// which is the `;` or the `}` closing it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Declaration {
    pub start: u32,
    pub end: u32,
    /// The `{` opening the body, when the declaration defines a function; otherwise
    /// [`NO_TOKEN`].
    pub body: u32,
}

/// A `}` with no `{` open before it.
pub const INDEX_UNMATCHED_CLOSE: u32 = 1 << 0;
/// A `{` with no `}` after it.
pub const INDEX_UNMATCHED_OPEN: u32 = 1 << 1;
/// Braces nested deeper than [`MAX_NESTING`], whose partners the index does not find.
pub const INDEX_TOO_DEEP: u32 = 1 << 2;
/// Tokens outside every declaration: a unit that does not end with a declaration, or
/// one that begins with tokens before the first.
pub const INDEX_BAD_DECLARATION: u32 = 1 << 3;

/// What a token does to the brace nesting: 1 when it opens one, minus 1 when it
/// closes one, 0 otherwise.
#[inline]
pub fn brace_delta(kind: TokenKind) -> i32 {
    match kind {
        TokenKind::LBrace => 1,
        TokenKind::RBrace => -1,
        _ => 0,
    }
}

/// Whether the token may end an external declaration: a `;` outside every brace, or
/// a `}` closing a brace outside every other. Whether a `}` does end one is for
/// [`closes_declaration`] to say.
#[inline]
pub fn candidate_end(kind: TokenKind, depth: u32) -> bool {
    match kind {
        TokenKind::Semicolon => depth == 0,
        TokenKind::RBrace => depth == 1,
        _ => false,
    }
}

/// Whether what follows the candidate `at` can begin an external declaration, or is
/// nothing, past any attribute list or assembler name: then a `}` ends the declaration
/// it closes. A `;` after the brace ends the declaration itself, and so does a name
/// that the brace closed the type of, when a declarator's continuation follows it
/// past any attribute list: a `;`, a `,`, an `=`, a `[` or a `:`. `kind_at` gives the
/// kind of the token at a position and `count` the unit's tokens.
pub fn followed_by_declaration<Kind>(at: u32, count: u32, kind_at: Kind) -> bool
where
    Kind: Fn(u32) -> TokenKind,
{
    let mut after = at + 1;
    // An attribute list or an assembler name: an identifier and its parenthesized
    // arguments, balanced.
    let skip_group = |after: &mut u32| {
        let mut level = 0u32;
        while *after < count {
            match kind_at(*after) {
                TokenKind::LParen => level += 1,
                TokenKind::RParen => {
                    level -= 1;
                    if level == 0 {
                        break;
                    }
                }
                _ => {}
            }
            *after += 1;
        }
        *after += 1;
    };
    while after + 1 < count && kind_at(after) == TokenKind::Identifier && kind_at(after + 1) == TokenKind::LParen {
        skip_group(&mut after);
    }
    if after >= count {
        return true;
    }
    match kind_at(after) {
        TokenKind::Identifier => {
            // The declarator of the type the brace closed: a name, perhaps with an
            // attribute list, then a declarator's continuation. A name that begins a
            // declaration has another declarator's name after it.
            let mut next = after + 1;
            while next + 1 < count && kind_at(next) == TokenKind::Identifier && kind_at(next + 1) == TokenKind::LParen {
                skip_group(&mut next);
            }
            next < count
                && !matches!(
                    kind_at(next),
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

/// The `{` of the function body that the declaration from `start` to `end` defines,
/// else [`NO_TOKEN`]: the last brace group at the declaration's top level, when a `)`
/// stands before the brace — the parameter list a declarator ends with — and no `=` at
/// the top level stands before it: that brace group is an initializer's. A member list's
/// brace follows its tag, a `struct`, `union` or `enum`, so it is never taken.
pub fn function_body(start: u32, end: u32, kind_at: impl Fn(u32) -> TokenKind) -> u32 {
    let (mut body, mut initialized, mut parens, mut nesting) = (NO_TOKEN, false, 0u32, 0u32);
    for at in start..end {
        match kind_at(at) {
            TokenKind::LBrace => {
                if nesting == 0 && !initialized && parens == 0 && at > start && kind_at(at - 1) == TokenKind::RParen {
                    body = at;
                }
                nesting += 1;
            }
            TokenKind::RBrace => nesting = nesting.saturating_sub(1),
            TokenKind::LParen if nesting == 0 => parens += 1,
            TokenKind::RParen if nesting == 0 => parens = parens.saturating_sub(1),
            TokenKind::Assign if nesting == 0 => initialized = true,
            _ => {}
        }
    }
    body
}

/// The tokens of a unit and the arrays its index is written to. Every array is
/// allocated by the host before the first kernel and read after the last.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct IndexParams {
    /// The unit's preprocessed tokens, `token_count` of them.
    pub tokens: *const PpToken,
    pub token_count: u32,
    /// Per token: the nesting before it, the depth of a stack of the braces open
    /// before it; a `}` without a `{` leaves the stack empty.
    pub depth: *mut u32,
    /// Per token: the partner of a brace, else [`NO_TOKEN`].
    pub partner: *mut u32,
    /// The tokens that may close a declaration, in order; `token_count` entries, of
    /// which `candidate_count` are written.
    pub candidates: *mut u32,
    pub candidate_count: *mut u32,
    /// Per candidate: the token the declaration it ends begins at.
    pub starts: *mut u32,
    /// The declarations in order; `token_count` entries, of which `declaration_count`
    /// are written.
    pub declarations: *mut Declaration,
    pub declaration_count: *mut u32,
    /// One past the last token of the last candidate that closed a declaration, the
    /// empty ones included; zero before the kernels. The tokens from here to the end
    /// of the unit lie outside every declaration.
    pub covered: *mut u32,
    /// Per block of tokens: the nesting before the block, then the candidates before it.
    pub block_depth: *mut u32,
    pub block_candidates: *mut u32,
    /// Per block of [`crate::index::BLOCK`] tokens and per nesting below
    /// [`MAX_NESTING`]: the last token of the block at that nesting, its index and
    /// one; zero when the block has no token at the nesting.
    pub open_table: *mut u32,
    /// The errors found, as the `INDEX_` flags; zero before the first kernel.
    pub status: *mut u32,
}
