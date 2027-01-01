//! Decoding of preprocessing directives from the tokens of their lines.
//!
//! A directive is a line whose first token is `#`. Its tokens run from that `#` up to
//! the next token that starts a line. The functions here read tokens through a
//! closure, so the host and the device share them; indices are into the input stream
//! the caller serves, which continues past the file's own tokens with the compact
//! list of parameter names that [`decode_define`] hands to its sink.

use super::expand::{PpError, TokenList};
use crate::{Token, TokenKind};

/// What a directive line asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectiveKind {
    /// `#` alone.
    Null,
    /// `# 1 "file"`: a line marker.
    Marker,
    Define,
    Undef,
    Include,
    IncludeNext,
    If,
    Ifdef,
    Ifndef,
    Elif,
    Elifdef,
    Elifndef,
    Else,
    Endif,
    Line,
    Pragma,
    Error,
    Warning,
    /// A word the language does not define after `#`.
    Unknown,
}

const fn hash_of(name: &str) -> u64 {
    super::expand::name_hash(name.as_bytes())
}

const VA_OPT: u64 = hash_of("__VA_OPT__");
const VA_ARGS: u64 = hash_of("__VA_ARGS__");

/// The kind of the directive whose word hashes to `word`, or [`DirectiveKind::Null`]
/// when there is no word and [`DirectiveKind::Marker`] for a line number.
pub fn directive_kind(word: Option<u64>, is_number: bool) -> DirectiveKind {
    match word {
        None => DirectiveKind::Null,
        Some(word) => match word {
            w if w == hash_of("define") => DirectiveKind::Define,
            w if w == hash_of("undef") => DirectiveKind::Undef,
            w if w == hash_of("include") => DirectiveKind::Include,
            w if w == hash_of("include_next") => DirectiveKind::IncludeNext,
            w if w == hash_of("if") => DirectiveKind::If,
            w if w == hash_of("ifdef") => DirectiveKind::Ifdef,
            w if w == hash_of("ifndef") => DirectiveKind::Ifndef,
            w if w == hash_of("elif") => DirectiveKind::Elif,
            w if w == hash_of("elifdef") => DirectiveKind::Elifdef,
            w if w == hash_of("elifndef") => DirectiveKind::Elifndef,
            w if w == hash_of("else") => DirectiveKind::Else,
            w if w == hash_of("endif") => DirectiveKind::Endif,
            w if w == hash_of("line") => DirectiveKind::Line,
            w if w == hash_of("pragma") => DirectiveKind::Pragma,
            w if w == hash_of("error") => DirectiveKind::Error,
            w if w == hash_of("warning") => DirectiveKind::Warning,
            _ if is_number => DirectiveKind::Marker,
            _ => DirectiveKind::Unknown,
        },
    }
}

/// A `#define` line as decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Define {
    /// The name token.
    pub name: u32,
    /// Whether the macro takes an argument list, even an empty one.
    pub function_like: bool,
    /// The parameter name tokens, compacted by the sink.
    pub parameters: TokenList,
    /// The parameter that holds the variable arguments.
    pub variadic: Option<u32>,
    /// The replacement list.
    pub body: TokenList,
}

/// Decodes the `#define` line whose `#` is token `hash` and whose tokens end before
/// `end`. Each parameter name is handed to `sink`, which stores it and returns the
/// index where it did; the names end up as one run of tokens.
///
/// `adjacent` tells whether nothing but a line splice separates the end of one token
/// from the start of another, which is how a function-like macro's `(` and a GNU
/// named variadic parameter's `...` are recognised. `name_of` hashes the spelling
/// of the token at an index, for the check that `__VA_OPT__` and `__VA_ARGS__`
/// appear in variadic macros only.
pub fn decode_define(
    get: impl Fn(u32) -> Token,
    adjacent: impl Fn(u32, u32) -> bool,
    mut sink: impl FnMut(Token) -> u32,
    name_of: impl Fn(u32) -> u64,
    hash: u32,
    end: u32,
) -> Result<Define, PpError> {
    let line = get(hash).line;
    let malformed = || PpError::MalformedDirective { line };
    if hash + 2 >= end || !is_name(get(hash + 2)) {
        return Err(malformed());
    }
    let name = hash + 2;
    let mut next = name + 1;
    let mut first_parameter = None;
    let mut stored = 0u32;
    let mut variadic = None;
    let function_like = next < end && get(next).kind == TokenKind::LParen && adjacent(name, next);
    if function_like {
        next += 1;
        loop {
            let Some(token) = (next < end).then(|| get(next)) else { return Err(malformed()) };
            if token.kind == TokenKind::RParen {
                next += 1;
                break;
            }
            if token.kind == TokenKind::Ellipsis {
                // `...`: the parameter is called `__VA_ARGS__` and has no token.
                variadic = Some(stored);
                next += 1;
            } else if is_name(token) {
                if next + 1 < end && get(next + 1).kind == TokenKind::Ellipsis {
                    if !adjacent(next, next + 1) {
                        return Err(malformed());
                    }
                    // GNU: `args...` names the variable arguments.
                    variadic = Some(stored);
                    next += 1;
                }
                let index = sink(token);
                match first_parameter {
                    None => first_parameter = Some(index),
                    Some(first) => {
                        debug_assert_eq!(index, first + stored, "the sink must store the parameters in a row")
                    }
                }
                stored += 1;
                next += 1;
            } else {
                return Err(malformed());
            }
            let Some(separator) = (next < end).then(|| get(next)) else { return Err(malformed()) };
            next += 1;
            if separator.kind == TokenKind::RParen {
                break;
            }
            if separator.kind != TokenKind::Comma {
                return Err(malformed());
            }
        }
    }
    let parameters = match first_parameter {
        Some(first) => TokenList::Input { start: first, end: first + stored },
        None => TokenList::EMPTY,
    };
    let body = TokenList::Input { start: next, end };
    // `##` may not begin or end a replacement list.
    if next < end && (get(next).kind == TokenKind::HashHash || get(end - 1).kind == TokenKind::HashHash) {
        return Err(malformed());
    }
    // `__VA_OPT__` and `__VA_ARGS__` belong to variadic macros.
    if variadic.is_none() {
        for index in next..end {
            if is_name(get(index)) && matches!(name_of(index), VA_OPT | VA_ARGS) {
                return Err(malformed());
            }
        }
    }
    Ok(Define { name, function_like, parameters, variadic, body })
}

fn is_name(token: Token) -> bool {
    (token.kind as u16) <= TokenKind::Imaginary as u16
}
