//! Sequential tokenizer that runs inside one region (decision record
//! `docs/adr/0004-lexer-structure.md`).
//!
//! A region starts right after a whitespace byte in the normal state and ends at the
//! next such byte, so every C token lies entirely inside one region. The walker sees the
//! same bytes as the parallel scan and applies the same state machine to skip comments
//! and literals, which keeps the two views of the input consistent by construction.
//!
//! Line splices are consumed where they occur, including inside identifiers, numbers
//! and multi-character operators.

use crate::lex::state::{self, BLOCK_COMMENT, CHAR, NORMAL, STRING};
use crate::simt::load_nc_u8;
use hearth_abi::{FLAG_STARTS_LINE, Token, TokenKind};

/// Internal marker for a comment, which produces no token.
const KIND_COMMENT: u16 = 0xfffe;

#[inline(always)]
pub fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[inline(always)]
fn is_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

#[inline(always)]
fn is_ident_continue(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

#[inline(always)]
unsafe fn load(src: *const u8, i: u32) -> u8 {
    unsafe { load_nc_u8(src.add(i as usize)) }
}

/// Length of the line splice starting at `i`, or `0` when `i` does not start one. A
/// splice is a backslash, any number of carriage returns and a newline.
///
/// # Safety
///
/// `src` must address `len` readable bytes.
pub unsafe fn splice_len(src: *const u8, len: u32, i: u32) -> u32 {
    unsafe {
        if i >= len || load(src, i) != b'\\' {
            return 0;
        }
        let mut j = i + 1;
        while j < len && load(src, j) == b'\r' {
            j += 1;
        }
        if j < len && load(src, j) == b'\n' {
            j + 1 - i
        } else {
            0
        }
    }
}

/// Byte at the next logical position at or after `i`, skipping splices. Returns
/// `(0, i)` when the input ends first.
///
/// # Safety
///
/// `src` must address `len` readable bytes.
unsafe fn logical(src: *const u8, len: u32, mut i: u32) -> (u8, u32) {
    unsafe {
        loop {
            if i >= len {
                return (0, i);
            }
            let splice = splice_len(src, len, i);
            if splice == 0 {
                return (load(src, i), i);
            }
            i += splice;
        }
    }
}

/// First byte and end index of an identifier, number or literal-terminated word.
///
/// # Safety
///
/// `src` must address `len` readable bytes and `i` must be inside the input.
unsafe fn skip_line_comment(src: *const u8, len: u32, mut i: u32, line: &mut u32) -> u32 {
    unsafe {
        while i < len {
            let splice = splice_len(src, len, i);
            if splice != 0 {
                *line += 1;
                i += splice;
            } else if load(src, i) == b'\n' {
                return i;
            } else {
                i += 1;
            }
        }
        i
    }
}

/// # Safety
///
/// `src` must address `len` readable bytes and `i` must be inside the input.
unsafe fn skip_block_comment(src: *const u8, len: u32, mut i: u32, line: &mut u32) -> u32 {
    unsafe {
        let mut state = BLOCK_COMMENT;
        while i < len {
            let byte = load(src, i);
            if byte == b'\n' {
                *line += 1;
            }
            state = state::step(state, byte);
            i += 1;
            if state == NORMAL {
                return i;
            }
        }
        i
    }
}

/// # Safety
///
/// `src` must address `len` readable bytes and `i` must be inside the input.
unsafe fn skip_literal(src: *const u8, len: u32, quote: u8, mut i: u32, line: &mut u32) -> u32 {
    unsafe {
        let mut state = if quote == b'"' { STRING } else { CHAR };
        while i < len {
            let byte = load(src, i);
            if byte == b'\n' && matches!(state, STRING | CHAR) {
                break;
            }
            if byte == b'\n' {
                *line += 1;
            }
            state = state::step(state, byte);
            i += 1;
            if state == NORMAL {
                return i;
            }
        }
        i
    }
}

/// Key of `text` for [`KEYWORD_KEYS`]: bytes in little-endian order, length in the top
/// byte.
const fn keyword_key(text: &[u8]) -> u128 {
    let mut key = (text.len() as u128) << 120;
    let mut i = 0;
    while i < text.len() {
        key |= (text[i] as u128) << (8 * i);
        i += 1;
    }
    key
}

static KEYWORD_KEYS: [u128; TokenKind::KEYWORDS.len()] = {
    let mut keys = [0; TokenKind::KEYWORDS.len()];
    let mut i = 0;
    while i < keys.len() {
        keys[i] = keyword_key(TokenKind::KEYWORD_NAMES[i].as_bytes());
        i += 1;
    }
    keys
};

/// # Safety
///
/// `src` must address `len` readable bytes and `i` must be inside the input.
unsafe fn lex_identifier(src: *const u8, len: u32, mut i: u32, line: &mut u32) -> (TokenKind, u32) {
    unsafe {
        let start = i;
        let mut key: u128 = 0;
        while i < len {
            let splice = splice_len(src, len, i);
            if splice != 0 {
                *line += 1;
                i += splice;
                continue;
            }
            let byte = load(src, i);
            if !is_ident_continue(byte) {
                break;
            }
            let offset = i - start;
            if offset < 15 {
                key |= (byte as u128) << (8 * offset);
            }
            i += 1;
        }
        let count = i - start;
        let key = if count < 15 {
            key | (count as u128) << 120
        } else {
            0
        };
        let mut kind = TokenKind::Identifier;
        let mut k = 0;
        while k < KEYWORD_KEYS.len() {
            if KEYWORD_KEYS[k] == key {
                kind = TokenKind::KEYWORDS[k];
            }
            k += 1;
        }
        (kind, i)
    }
}

/// Preprocessing number: a digit, or a period followed by a digit, then identifier
/// characters, periods, and a sign directly after an exponent or binary-exponent mark.
///
/// # Safety
///
/// `src` must address `len` readable bytes and `i` must be inside the input.
unsafe fn lex_number(src: *const u8, len: u32, mut i: u32, line: &mut u32) -> (TokenKind, u32) {
    unsafe {
        let mut previous = load(src, i);
        i += 1;
        while i < len {
            let splice = splice_len(src, len, i);
            if splice != 0 {
                *line += 1;
                i += splice;
                continue;
            }
            let byte = load(src, i);
            let continues = is_ident_continue(byte)
                || byte == b'.'
                || (matches!(byte, b'+' | b'-') && matches!(previous, b'e' | b'E' | b'p' | b'P'));
            if !continues {
                break;
            }
            previous = byte;
            i += 1;
        }
        (TokenKind::Number, i)
    }
}

/// Longest punctuator starting at `i`. `next` is the byte at logical position `i + 1`
/// and `next_index` its index.
///
/// # Safety
///
/// `src` must address `len` readable bytes and `i` must be inside the input.
unsafe fn lex_punctuator(
    src: *const u8,
    len: u32,
    i: u32,
    next: u8,
    next_index: u32,
) -> (TokenKind, u32) {
    unsafe {
        use TokenKind::*;
        match load(src, i) {
            b'[' => (LBracket, i + 1),
            b']' => (RBracket, i + 1),
            b'(' => (LParen, i + 1),
            b')' => (RParen, i + 1),
            b'{' => (LBrace, i + 1),
            b'}' => (RBrace, i + 1),
            b'~' => (Tilde, i + 1),
            b'?' => (Question, i + 1),
            b';' => (Semicolon, i + 1),
            b',' => (Comma, i + 1),
            b'-' => match next {
                b'>' => (Arrow, next_index + 1),
                b'-' => (Increment, next_index + 1),
                b'=' => (MinusAssign, next_index + 1),
                _ => (Minus, i + 1),
            },
            b'+' => match next {
                b'+' => (Increment, next_index + 1),
                b'=' => (PlusAssign, next_index + 1),
                _ => (Plus, i + 1),
            },
            b'&' => match next {
                b'&' => (LogAnd, next_index + 1),
                b'=' => (AmpersandAssign, next_index + 1),
                _ => (Ampersand, i + 1),
            },
            b'|' => match next {
                b'|' => (LogOr, next_index + 1),
                b'=' => (PipeAssign, next_index + 1),
                _ => (Pipe, i + 1),
            },
            b'=' => match next {
                b'=' => (Equal, next_index + 1),
                _ => (Assign, i + 1),
            },
            b'!' => match next {
                b'=' => (NotEqual, next_index + 1),
                _ => (Bang, i + 1),
            },
            b'*' => match next {
                b'=' => (StarAssign, next_index + 1),
                _ => (Star, i + 1),
            },
            b'/' => match next {
                b'=' => (SlashAssign, next_index + 1),
                _ => (Slash, i + 1),
            },
            b'^' => match next {
                b'=' => (CaretAssign, next_index + 1),
                _ => (Caret, i + 1),
            },
            b'%' => match next {
                b'>' => (RBrace, next_index + 1),
                b'=' => (PercentAssign, next_index + 1),
                b':' => {
                    let (third, third_index) = logical(src, len, next_index + 1);
                    if third == b'%' {
                        let (fourth, fourth_index) = logical(src, len, third_index + 1);
                        if fourth == b':' {
                            (HashHash, fourth_index + 1)
                        } else {
                            (Hash, third_index)
                        }
                    } else {
                        (Hash, next_index + 1)
                    }
                }
                _ => (Percent, i + 1),
            },
            b':' => match next {
                b'>' => (RBracket, next_index + 1),
                _ => (Colon, i + 1),
            },
            b'#' => match next {
                b'#' => (HashHash, next_index + 1),
                _ => (Hash, i + 1),
            },
            b'<' => match next {
                b'<' => {
                    let (third, third_index) = logical(src, len, next_index + 1);
                    if third == b'=' {
                        (ShiftLeftAssign, third_index + 1)
                    } else {
                        (ShiftLeft, next_index + 1)
                    }
                }
                b'=' => (LessEqual, next_index + 1),
                b':' => (LBracket, next_index + 1),
                b'%' => (LBrace, next_index + 1),
                _ => (Less, i + 1),
            },
            b'>' => match next {
                b'>' => {
                    let (third, third_index) = logical(src, len, next_index + 1);
                    if third == b'=' {
                        (ShiftRightAssign, third_index + 1)
                    } else {
                        (ShiftRight, next_index + 1)
                    }
                }
                b'=' => (GreaterEqual, next_index + 1),
                _ => (Greater, i + 1),
            },
            _ => (Unknown, i + 1),
        }
    }
}

/// Lexes the token at `i`, which must be neither whitespace nor a splice start.
/// Returns the kind (or [`KIND_COMMENT`]) and the index one past the token.
///
/// # Safety
///
/// `src` must address `len` readable bytes and `i` must be inside the input.
unsafe fn lex_at(src: *const u8, len: u32, i: u32, line: &mut u32) -> (u16, u32) {
    unsafe {
        let byte = load(src, i);
        let (next, next_index) = logical(src, len, i + 1);
        if byte == b'/' {
            if next == b'/' {
                return (
                    KIND_COMMENT,
                    skip_line_comment(src, len, next_index + 1, line),
                );
            }
            if next == b'*' {
                return (
                    KIND_COMMENT,
                    skip_block_comment(src, len, next_index + 1, line),
                );
            }
        }
        match byte {
            b'"' | b'\'' => {
                let kind = if byte == b'"' {
                    TokenKind::StringLiteral
                } else {
                    TokenKind::CharLiteral
                };
                (kind as u16, skip_literal(src, len, byte, i + 1, line))
            }
            b if is_ident_start(b) => {
                let (kind, end) = lex_identifier(src, len, i, line);
                (kind as u16, end)
            }
            b'.' if next.is_ascii_digit() => {
                let (kind, end) = lex_number(src, len, i, line);
                (kind as u16, end)
            }
            b'.' => {
                if next == b'.' {
                    let (third, third_index) = logical(src, len, next_index + 1);
                    if third == b'.' {
                        return (TokenKind::Ellipsis as u16, third_index + 1);
                    }
                }
                (TokenKind::Period as u16, i + 1)
            }
            b if b.is_ascii_digit() => {
                let (kind, end) = lex_number(src, len, i, line);
                (kind as u16, end)
            }
            _b => {
                let (kind, end) = lex_punctuator(src, len, i, next, next_index);
                (kind as u16, end)
            }
        }
    }
}

/// Tokenizes `[start, end)` and reports each token to `emit`. Returns the number of
/// tokens. `line` is the line of `start` and `starts_line` says whether a newline
/// precedes it.
///
/// # Safety
///
/// `src` must address `len` readable bytes with `start <= end <= len`.
pub unsafe fn walk_region<E>(
    src: *const u8,
    len: u32,
    start: u32,
    end: u32,
    line: u32,
    starts_line: bool,
    emit: &mut E,
) -> u32
where
    E: FnMut(Token),
{
    unsafe {
        let mut i = start;
        let mut line = line;
        let mut first = starts_line;
        let mut count = 0;
        while i < end {
            let byte = load(src, i);
            if is_space(byte) {
                if byte == b'\n' {
                    line += 1;
                    first = true;
                }
                i += 1;
                continue;
            }
            let splice = splice_len(src, len, i);
            if splice != 0 {
                line += 1;
                i += splice;
                continue;
            }
            let (token_line, token_first) = (line, first);
            let (kind, next) = lex_at(src, len, i, &mut line);
            if kind != KIND_COMMENT {
                emit(Token {
                    off: i,
                    len: next - i,
                    line: token_line,
                    kind: TokenKind::from_raw(kind).unwrap_or(TokenKind::Unknown),
                    flags: if token_first { FLAG_STARTS_LINE } else { 0 },
                });
                count += 1;
            }
            first = false;
            i = next;
        }
        count
    }
}
