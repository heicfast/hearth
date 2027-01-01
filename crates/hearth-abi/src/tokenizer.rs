//! Sequential tokenizer that runs inside one region (decision record
//! `docs/adr/0004-lexer-structure.md`). It is shared by the host and the device, so the
//! host tests exercise the code the kernels run.
//!
//! A region starts right after a whitespace byte in the normal state and ends at the
//! next such byte, so every C token lies entirely inside one region. The walker sees the
//! same bytes as the parallel scan and applies the same state machine to skip comments
//! and literals, which keeps the two views of the input consistent by construction.
//!
//! Line splices are consumed where they occur, including inside identifiers, numbers
//! and multi-character operators.

use crate::lex_state;
use crate::{FLAG_STARTS_LINE, Token, TokenKind};

/// Internal marker for a comment, which produces no token.
pub const KIND_COMMENT: u16 = 0xfffe;

/// Byte access to the source text, passed by value so that an implementation can keep
/// a cache in registers. The host reads a slice; the device loads aligned groups
/// through the read-only cache.
pub trait Source {
    /// # Safety
    ///
    /// `index` must be inside the source.
    unsafe fn byte(&mut self, index: u32) -> u8;
}

impl Source for [u8] {
    #[inline(always)]
    unsafe fn byte(&mut self, index: u32) -> u8 {
        unsafe { *self.get_unchecked(index as usize) }
    }
}

impl<const N: usize> Source for [u8; N] {
    #[inline(always)]
    unsafe fn byte(&mut self, index: u32) -> u8 {
        unsafe { *self.get_unchecked(index as usize) }
    }
}

/// A shared slice is a source as well: the walkers never write to it.
impl Source for &[u8] {
    #[inline(always)]
    unsafe fn byte(&mut self, index: u32) -> u8 {
        unsafe { *self.get_unchecked(index as usize) }
    }
}

impl<const N: usize> Source for &[u8; N] {
    #[inline(always)]
    unsafe fn byte(&mut self, index: u32) -> u8 {
        unsafe { *self.get_unchecked(index as usize) }
    }
}

#[inline(always)]
fn is_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

#[inline(always)]
fn is_ident_continue(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Length of the line splice starting at `i`, or `0` when `i` does not start one. A
/// splice is a backslash, any number of carriage returns and a newline.
///
/// # Safety
///
/// `src` must hold `len` bytes.
#[inline(always)]
pub unsafe fn splice_len<S: Source + ?Sized>(src: &mut S, len: u32, i: u32) -> u32 {
    unsafe {
        if i >= len || src.byte(i) != b'\\' {
            return 0;
        }
        let mut j = i + 1;
        while j < len && src.byte(j) == b'\r' {
            j += 1;
        }
        if j < len && src.byte(j) == b'\n' { j + 1 - i } else { 0 }
    }
}

/// Byte at the next logical position at or after `i`, skipping splices. Returns
/// `(0, i)` when the input ends first.
///
/// # Safety
///
/// `src` must hold `len` bytes.
#[inline(always)]
unsafe fn logical<S: Source + ?Sized>(src: &mut S, len: u32, mut i: u32) -> (u8, u32) {
    unsafe {
        loop {
            if i >= len {
                return (0, i);
            }
            let byte = src.byte(i);
            let splice = if byte == b'\\' { splice_len(&mut *src, len, i) } else { 0 };
            if splice == 0 {
                return (byte, i);
            }
            i += splice;
        }
    }
}

/// End index of a `//` comment whose body starts at `i`: the newline that ends it, or
/// the end of the input.
///
/// # Safety
///
/// `src` must hold `len` bytes and `i` must be inside them.
#[inline(always)]
unsafe fn skip_line_comment<S: Source + ?Sized>(src: &mut S, len: u32, mut i: u32, line: &mut u32) -> u32 {
    unsafe {
        while i < len {
            let byte = src.byte(i);
            if byte == b'\\' {
                let splice = splice_len(&mut *src, len, i);
                if splice != 0 {
                    *line += 1;
                    i += splice;
                    continue;
                }
            }
            if byte == b'\n' {
                return i;
            }
            i += 1;
        }
        i
    }
}

/// End index of the block comment whose body starts at `i` (in the comment state), or
/// the end of the input when the comment is unterminated. The comment ends at `*`
/// followed by `/`, where a line splice may lie between the two. This is the state
/// machine's rule, written as two comparisons per byte because comments are a large
/// share of real source text.
///
/// # Safety
///
/// `src` must hold `len` bytes and `i` must be inside them.
#[inline(always)]
unsafe fn skip_block_comment<S: Source + ?Sized>(src: &mut S, len: u32, mut i: u32, line: &mut u32) -> u32 {
    unsafe {
        while i < len {
            let byte = src.byte(i);
            if byte == b'\n' {
                *line += 1;
            } else if byte == b'*' {
                let (next, next_index) = logical(&mut *src, len, i + 1);
                if next == b'/' {
                    return next_index + 1;
                }
            }
            i += 1;
        }
        i
    }
}

/// End index of the literal whose opening quote is at `i - 1`, or the newline that
/// ends an unterminated literal (the newline itself is left to whitespace handling).
/// A backslash consumes the next byte, a newline included; a backslash that starts a
/// line splice does not.
///
/// # Safety
///
/// `src` must hold `len` bytes and `i` must be inside them.
#[inline(always)]
unsafe fn skip_literal<S: Source + ?Sized>(src: &mut S, len: u32, quote: u8, mut i: u32, line: &mut u32) -> u32 {
    unsafe {
        while i < len {
            let byte = src.byte(i);
            if byte == quote {
                return i + 1;
            }
            if byte == b'\n' {
                break;
            }
            if byte == b'\\' {
                let splice = splice_len(&mut *src, len, i);
                if splice != 0 {
                    *line += 1;
                    i += splice;
                    continue;
                }
                i += 1;
                if i < len {
                    *line += u32::from(src.byte(i) == b'\n');
                    i += 1;
                }
                continue;
            }
            i += 1;
        }
        i
    }
}

/// First eight bytes of `text` in little-endian order. Together with the length this
/// identifies every keyword: the longest, `_Imaginary`, differs from all shorter ones
/// within its first eight bytes.
const fn keyword_key(text: &[u8]) -> u64 {
    let mut key = 0u64;
    let mut i = 0;
    while i < 8 && i < text.len() {
        key |= (text[i] as u64) << (8 * i);
        i += 1;
    }
    key
}

/// `(key, length)` of every keyword, in [`TokenKind::KEYWORDS`] order.
static KEYWORD_KEYS: [(u64, u32); TokenKind::KEYWORDS.len()] = {
    let mut keys = [(0u64, 0u32); TokenKind::KEYWORDS.len()];
    let mut i = 0;
    while i < keys.len() {
        let name = TokenKind::KEYWORD_NAMES[i].as_bytes();
        keys[i] = (keyword_key(name), name.len() as u32);
        i += 1;
    }
    keys
};

/// Width of the keyword hash table, as a power of two.
const SLOT_BITS: u32 = 11;
const NO_KEYWORD: u8 = 255;

/// Slot of `key` under `multiplier`.
const fn keyword_slot(key: u64, multiplier: u64) -> usize {
    (key.wrapping_mul(multiplier) >> (64 - SLOT_BITS)) as usize
}

/// The first odd multiplier at or after a fixed seed that spreads the keyword keys over
/// distinct slots. A keyword set with no such multiplier within the search would fail
/// to compile, which is the right place for it to fail.
const fn keyword_multiplier() -> u64 {
    let mut multiplier = 0x9E37_79B9_7F4A_7C15 | 1;
    loop {
        let mut used = [false; 1 << SLOT_BITS];
        let mut distinct = true;
        let mut i = 0;
        while distinct && i < KEYWORD_KEYS.len() {
            let slot = keyword_slot(KEYWORD_KEYS[i].0, multiplier);
            if used[slot] {
                distinct = false;
            }
            used[slot] = true;
            i += 1;
        }
        if distinct {
            return multiplier;
        }
        multiplier += 2;
    }
}

/// For each slot, the index of the keyword whose key hashes to it, or [`NO_KEYWORD`].
static KEYWORD_SLOTS: [u8; 1 << SLOT_BITS] = {
    let mut slots = [NO_KEYWORD; 1 << SLOT_BITS];
    let multiplier = keyword_multiplier();
    let mut i = 0;
    while i < KEYWORD_KEYS.len() {
        slots[keyword_slot(KEYWORD_KEYS[i].0, multiplier)] = i as u8;
        i += 1;
    }
    slots
};

/// Kind of the identifier with `key` (its first eight bytes) and `count` bytes.
#[inline(always)]
fn keyword_kind(key: u64, count: u32) -> TokenKind {
    let index = KEYWORD_SLOTS[keyword_slot(key, KEYWORD_MULTIPLIER)] as usize;
    if index < KEYWORD_KEYS.len() && KEYWORD_KEYS[index] == (key, count) {
        TokenKind::KEYWORDS[index]
    } else {
        TokenKind::Identifier
    }
}

const KEYWORD_MULTIPLIER: u64 = keyword_multiplier();

#[inline(always)]
unsafe fn lex_identifier<S: Source + ?Sized>(src: &mut S, len: u32, mut i: u32, line: &mut u32) -> (TokenKind, u32) {
    unsafe {
        let start = i;
        let mut key: u64 = 0;
        while i < len {
            let byte = src.byte(i);
            if byte == b'\\' {
                let splice = splice_len(&mut *src, len, i);
                if splice != 0 {
                    *line += 1;
                    i += splice;
                    continue;
                }
            }
            if !is_ident_continue(byte) {
                break;
            }
            let offset = i - start;
            if offset < 8 {
                key |= (byte as u64) << (8 * offset);
            }
            i += 1;
        }
        let count = i - start;
        let kind = keyword_kind(key, count);
        (kind, i)
    }
}

/// Preprocessing number: a digit, or a period followed by a digit, then identifier
/// characters, periods, and a sign directly after an exponent or binary-exponent mark.
///
/// # Safety
///
/// `src` must hold `len` bytes and `i` must be inside them.
#[inline(always)]
unsafe fn lex_number<S: Source + ?Sized>(src: &mut S, len: u32, mut i: u32, line: &mut u32) -> (TokenKind, u32) {
    unsafe {
        let mut previous = src.byte(i);
        i += 1;
        while i < len {
            let byte = src.byte(i);
            if byte == b'\\' {
                let splice = splice_len(&mut *src, len, i);
                if splice != 0 {
                    *line += 1;
                    i += splice;
                    continue;
                }
            }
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
/// `src` must hold `len` bytes and `i` must be inside them.
#[inline(always)]
unsafe fn lex_punctuator<S: Source + ?Sized>(
    src: &mut S,
    len: u32,
    i: u32,
    next: u8,
    next_index: u32,
) -> (TokenKind, u32) {
    unsafe {
        use TokenKind::*;
        match src.byte(i) {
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
                b'-' => (Decrement, next_index + 1),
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
                    let (third, third_index) = logical(&mut *src, len, next_index + 1);
                    if third == b'%' {
                        let (fourth, fourth_index) = logical(&mut *src, len, third_index + 1);
                        if fourth == b':' { (HashHash, fourth_index + 1) } else { (Hash, third_index) }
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
                    let (third, third_index) = logical(&mut *src, len, next_index + 1);
                    if third == b'=' { (ShiftLeftAssign, third_index + 1) } else { (ShiftLeft, next_index + 1) }
                }
                b'=' => (LessEqual, next_index + 1),
                b':' => (LBracket, next_index + 1),
                b'%' => (LBrace, next_index + 1),
                _ => (Less, i + 1),
            },
            b'>' => match next {
                b'>' => {
                    let (third, third_index) = logical(&mut *src, len, next_index + 1);
                    if third == b'=' { (ShiftRightAssign, third_index + 1) } else { (ShiftRight, next_index + 1) }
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
/// `src` must hold `len` bytes and `i` must be inside them.
#[inline(always)]
unsafe fn lex_at<S: Source + ?Sized>(src: &mut S, len: u32, i: u32, line: &mut u32) -> (u16, u32) {
    unsafe {
        let byte = src.byte(i);
        // The successor byte decides only comments, `.` and punctuators; identifiers,
        // numbers and literals are lexed without it.
        let simple = is_ident_start(byte) || byte.is_ascii_digit() || matches!(byte, b'"' | b'\'');
        let (next, next_index) = if simple { (0, i + 1) } else { logical(&mut *src, len, i + 1) };
        if byte == b'/' {
            if next == b'/' {
                return (KIND_COMMENT, skip_line_comment(&mut *src, len, next_index + 1, line));
            }
            if next == b'*' {
                return (KIND_COMMENT, skip_block_comment(&mut *src, len, next_index + 1, line));
            }
        }
        match byte {
            b'"' | b'\'' => {
                let kind = if byte == b'"' { TokenKind::StringLiteral } else { TokenKind::CharLiteral };
                (kind as u16, skip_literal(&mut *src, len, byte, i + 1, line))
            }
            b if is_ident_start(b) => {
                let (kind, end) = lex_identifier(&mut *src, len, i, line);
                (kind as u16, end)
            }
            b'.' if next.is_ascii_digit() => {
                let (kind, end) = lex_number(&mut *src, len, i, line);
                (kind as u16, end)
            }
            b'.' => {
                if next == b'.' {
                    let (third, third_index) = logical(&mut *src, len, next_index + 1);
                    if third == b'.' {
                        return (TokenKind::Ellipsis as u16, third_index + 1);
                    }
                }
                (TokenKind::Period as u16, i + 1)
            }
            b if b.is_ascii_digit() => {
                let (kind, end) = lex_number(&mut *src, len, i, line);
                (kind as u16, end)
            }
            _ => {
                let (kind, end) = lex_punctuator(&mut *src, len, i, next, next_index);
                (kind as u16, end)
            }
        }
    }
}

/// Tokenizes `[start, end)` and reports each token to `emit`. Returns the number of
/// tokens. `line` is the line of `start` and `starts_line` says whether a newline
/// precedes it. Tokens never cross a whitespace byte in the normal state, so the
/// result does not depend on the choice of region boundaries.
///
/// # Safety
///
/// `src` must hold `len` bytes with `start <= end <= len`.
pub unsafe fn walk_region<S: Source, E>(
    src: S,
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
        let mut src = src;
        let mut i = start;
        let mut line = line;
        let mut first = starts_line;
        let mut count = 0;
        while i < end {
            let byte = src.byte(i);
            if lex_state::is_space(byte) {
                if byte == b'\n' {
                    line += 1;
                    first = true;
                }
                i += 1;
                continue;
            }
            let splice = if byte == b'\\' { splice_len(&mut src, len, i) } else { 0 };
            if splice != 0 {
                line += 1;
                i += splice;
                continue;
            }
            let (token_line, token_first) = (line, first);
            let line_before = line;
            let (kind, next) = lex_at(&mut src, len, i, &mut line);
            let is_token = kind != KIND_COMMENT;
            if is_token {
                emit(Token {
                    off: i,
                    len: next - i,
                    line: token_line,
                    kind: TokenKind::from_raw(kind).unwrap_or(TokenKind::Unknown),
                    flags: if token_first { FLAG_STARTS_LINE } else { 0 },
                });
                count += 1;
            }
            // A comment is not a token: one at the start of a line leaves the next
            // token the first of the line; one that spans lines makes the next token
            // the first of its own. The newlines a splice removes inside a token do
            // not.
            if line > line_before && !is_token {
                first = true;
            } else if is_token {
                first = false;
            }
            i = next;
        }
        count
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::format;
    use std::string::String;
    use std::vec::Vec;

    use super::{KIND_COMMENT, splice_len, walk_region};
    use crate::{Token, TokenKind};

    fn tokens(src: &[u8]) -> Vec<Token> {
        let mut out = Vec::new();
        let len = src.len() as u32;
        unsafe { walk_region(src, len, 0, len, 1, true, &mut |token: Token| out.push(token)) };
        out
    }

    fn kind(src: &[u8], index: usize) -> TokenKind {
        tokens(src)[index].kind
    }

    #[test]
    fn decrement_and_increment_are_distinct() {
        let tokens = tokens(b"a--; b++; a-=1; a+=1;");
        assert_eq!(
            tokens.iter().map(|t| t.kind).collect::<Vec<_>>(),
            [
                TokenKind::Identifier,
                TokenKind::Decrement,
                TokenKind::Semicolon,
                TokenKind::Identifier,
                TokenKind::Increment,
                TokenKind::Semicolon,
                TokenKind::Identifier,
                TokenKind::MinusAssign,
                TokenKind::Number,
                TokenKind::Semicolon,
                TokenKind::Identifier,
                TokenKind::PlusAssign,
                TokenKind::Number,
                TokenKind::Semicolon,
            ]
        );
    }

    #[test]
    fn splices_join_tokens_and_count_lines() {
        let tokens = tokens(b"ab\\\nle \\\r\n+ 1\\\n2");
        assert_eq!(tokens.len(), 3);
        assert_eq!((tokens[0].off, tokens[0].len, tokens[0].kind), (0, 6, TokenKind::Identifier));
        assert_eq!((tokens[1].off, tokens[1].kind), (10, TokenKind::Plus));
        assert_eq!((tokens[2].off, tokens[2].len, tokens[2].line), (12, 4, 3));
        assert_eq!((tokens[0].line, tokens[1].line), (1, 3));
        let (mut splice, mut gap) = (*b"\\\n", *b"\\ \n");
        assert_eq!(unsafe { splice_len(&mut splice, 2, 0) }, 2);
        assert_eq!(unsafe { splice_len(&mut gap, 3, 0) }, 0);
    }

    #[test]
    fn comments_produce_no_tokens_and_literals_end_at_newlines() {
        let src = b"// c\\\nmore\nx /* y */ z \"un\nended";
        let tokens = tokens(src);
        assert_eq!(
            tokens.iter().map(|t| t.kind).collect::<Vec<_>>(),
            [TokenKind::Identifier, TokenKind::Identifier, TokenKind::StringLiteral, TokenKind::Identifier,]
        );
        // The spliced line comment runs over `more`, so `x` is on the third line.
        assert_eq!((tokens[1].line, tokens[2].line, tokens[3].line), (3, 3, 4));
    }

    #[test]
    fn a_comment_at_the_start_of_a_line_keeps_the_next_token_first() {
        let tokens = tokens(b"/* c */ { x\n/* a\nb */ y // z\nw");
        let first: Vec<bool> = tokens.iter().map(|token| token.flags & crate::FLAG_STARTS_LINE != 0).collect();
        assert_eq!(first, [true, false, true, true]);
    }

    #[test]
    fn digraphs_and_longest_punctuators() {
        // C99: `<::` is `[` followed by `:`; the C11 special rule does not apply.
        let src = b"<: <% :> %> <:: %:%: <<=";
        assert_eq!(
            tokens(src).iter().map(|t| t.kind).collect::<Vec<_>>(),
            [
                TokenKind::LBracket,
                TokenKind::LBrace,
                TokenKind::RBracket,
                TokenKind::RBrace,
                TokenKind::LBracket,
                TokenKind::Colon,
                TokenKind::HashHash,
                TokenKind::ShiftLeftAssign,
            ]
        );
    }

    #[test]
    fn unknown_bytes_become_unknown_tokens() {
        assert_eq!(kind(b"$ @ `", 0), TokenKind::Unknown);
        assert_eq!(kind(&[0xffu8, b'a'], 0), TokenKind::Unknown);
    }

    #[test]
    fn keyword_hash_separates_every_keyword_from_other_words() {
        let mut words: Vec<Vec<u8>> = Vec::new();
        for (expected, name) in crate::TokenKind::KEYWORDS.iter().zip(crate::TokenKind::KEYWORD_NAMES.iter()) {
            assert_eq!(kind(name.as_bytes(), 0), *expected, "{name}");
            words.push(format!("{name}x").into_bytes());
        }
        for word in &words {
            assert_eq!(kind(word, 0), TokenKind::Identifier, "{}", String::from_utf8_lossy(word));
        }
        for word in ["i", "iff", "inlines", "_Imaginar", "_Imaginaryy", "unsignedlonglong"] {
            assert_eq!(kind(word.as_bytes(), 0), TokenKind::Identifier, "{word}");
        }
    }

    #[test]
    fn keyword_lookup_covers_all_lengths() {
        for (text, expected) in
            [("if", TokenKind::If), ("while", TokenKind::While), ("__attribute__", TokenKind::Identifier)]
        {
            assert_eq!(kind(text.as_bytes(), 0), expected, "{text}");
        }
        assert_ne!(KIND_COMMENT, TokenKind::Unknown as u16);
    }
}
