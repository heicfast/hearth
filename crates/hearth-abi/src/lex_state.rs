//! Lexical state machine shared by the host reference and the device kernels
//! (decision record `docs/adr/0004-lexer-structure.md`).
//!
//! A run of bytes maps every entry state to an exit state. That map is a function, the
//! composition of functions is associative, and so a prefix scan over per-chunk
//! functions yields the entry state of every chunk regardless of where chunk boundaries
//! fall. Fourteen states need four bits each, so a function fits in a `u64`.
//!
//! Line splicing (backslash, newline) needs no special handling at chunk boundaries:
//! the states `Backslash`, `SlashBackslash`, `LineCommentBackslash`,
//! `BlockCommentBackslash` and `BlockStarBackslash` remember the pending backslash. A
//! carriage return is transparent in those states so that a `\\r\\n` pair splices like
//! `\\n`.
//!
//! Whether the next token starts a line is tracked the same way, as an effect that
//! every byte has on it ([`line_start_effect`]): a newline that is not spliced makes
//! the next token the first of its line, the first byte of a token makes it not the
//! first, and every other byte leaves the state. Effects compose by letting the later
//! change win ([`LineStart::then`]), so a prefix scan over chunks yields the state at
//! every chunk boundary.

/// Whitespace in the normal state: the only bytes that end a region.
pub const fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

pub const STATE_COUNT: u32 = 14;
pub const STATE_BITS: u32 = 4;

pub const NORMAL: u32 = 0;
const BACKSLASH: u32 = 1;
const SLASH: u32 = 2;
const SLASH_BACKSLASH: u32 = 3;
const LINE_COMMENT: u32 = 4;
const LINE_COMMENT_BACKSLASH: u32 = 5;
pub const BLOCK_COMMENT: u32 = 6;
const BLOCK_STAR: u32 = 7;
const BLOCK_STAR_BACKSLASH: u32 = 8;
const BLOCK_COMMENT_BACKSLASH: u32 = 13;
pub const STRING: u32 = 9;
const STRING_ESCAPE: u32 = 10;
pub const CHAR: u32 = 11;
const CHAR_ESCAPE: u32 = 12;

pub const fn step(state: u32, byte: u8) -> u32 {
    match state {
        NORMAL => match byte {
            b'/' => SLASH,
            b'"' => STRING,
            b'\'' => CHAR,
            b'\\' => BACKSLASH,
            _ => NORMAL,
        },
        BACKSLASH => match byte {
            b'\n' => NORMAL,
            b'\r' => BACKSLASH,
            _ => step(NORMAL, byte),
        },
        SLASH => match byte {
            b'/' => LINE_COMMENT,
            b'*' => BLOCK_COMMENT,
            b'\\' => SLASH_BACKSLASH,
            b'"' => STRING,
            b'\'' => CHAR,
            _ => NORMAL,
        },
        SLASH_BACKSLASH => match byte {
            b'\n' => SLASH,
            b'\r' => SLASH_BACKSLASH,
            _ => step(SLASH, byte),
        },
        LINE_COMMENT => match byte {
            b'\n' => NORMAL,
            b'\\' => LINE_COMMENT_BACKSLASH,
            _ => LINE_COMMENT,
        },
        LINE_COMMENT_BACKSLASH => match byte {
            b'\n' => LINE_COMMENT,
            b'\r' => LINE_COMMENT_BACKSLASH,
            _ => step(LINE_COMMENT, byte),
        },
        BLOCK_COMMENT => match byte {
            b'*' => BLOCK_STAR,
            b'\\' => BLOCK_COMMENT_BACKSLASH,
            _ => BLOCK_COMMENT,
        },
        BLOCK_COMMENT_BACKSLASH => match byte {
            b'\n' => BLOCK_COMMENT,
            b'\r' => BLOCK_COMMENT_BACKSLASH,
            _ => step(BLOCK_COMMENT, byte),
        },
        BLOCK_STAR => match byte {
            b'/' => NORMAL,
            b'*' => BLOCK_STAR,
            b'\\' => BLOCK_STAR_BACKSLASH,
            b'\r' => BLOCK_COMMENT,
            _ => BLOCK_COMMENT,
        },
        BLOCK_STAR_BACKSLASH => match byte {
            b'\n' => BLOCK_STAR,
            b'\r' => BLOCK_STAR_BACKSLASH,
            _ => step(BLOCK_STAR, byte),
        },
        STRING => match byte {
            b'\\' => STRING_ESCAPE,
            b'"' => NORMAL,
            b'\n' => NORMAL,
            _ => STRING,
        },
        STRING_ESCAPE => STRING,
        CHAR => match byte {
            b'\\' => CHAR_ESCAPE,
            b'\'' => NORMAL,
            b'\n' => NORMAL,
            _ => CHAR,
        },
        CHAR_ESCAPE => CHAR,
        _ => NORMAL,
    }
}

/// Transition function of a single byte: state `s` maps to `step(s, byte)` in bits
/// `4 * s`.
const fn byte_function(byte: u8) -> u64 {
    let mut f = 0;
    let mut s = 0;
    while s < STATE_COUNT {
        f |= (step(s, byte) as u64) << (STATE_BITS * s);
        s += 1;
    }
    f
}

/// The function that leaves every state unchanged.
pub const IDENTITY: u64 = {
    let mut f = 0;
    let mut s = 0;
    while s < STATE_COUNT {
        f |= (s as u64) << (STATE_BITS * s);
        s += 1;
    }
    f
};

/// Transition function of each byte value.
pub static BYTE_FUNCTION: [u64; 256] = {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        table[byte] = byte_function(byte as u8);
        byte += 1;
    }
    table
};

/// The states of a block comment that is still open.
pub const BLOCK_COMMENT_FAMILY: [u32; 4] = [BLOCK_COMMENT, BLOCK_COMMENT_BACKSLASH, BLOCK_STAR, BLOCK_STAR_BACKSLASH];

/// Whether a newline met in `state` continues a line splice: the state remembers a
/// backslash, or an escape inside a literal, that the newline belongs to.
pub const fn newline_is_spliced(state: u32) -> bool {
    matches!(
        state,
        BACKSLASH
            | SLASH_BACKSLASH
            | LINE_COMMENT_BACKSLASH
            | BLOCK_COMMENT_BACKSLASH
            | BLOCK_STAR_BACKSLASH
            | STRING_ESCAPE
            | CHAR_ESCAPE
    )
}

/// What one byte does to whether the next token starts a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineStart {
    /// Leaves it as it was.
    Keep,
    /// The next token is the first of its line.
    Yes,
    /// The next token is not the first of its line.
    No,
}

impl LineStart {
    /// The effect in the low bits of a `u32`, as [`Self::from_code`] reads it.
    pub const fn code(self) -> u32 {
        match self {
            LineStart::Keep => 0,
            LineStart::No => 1,
            LineStart::Yes => 2,
        }
    }

    /// The effect with code `code`; any other value is [`LineStart::Keep`].
    pub const fn from_code(code: u32) -> Self {
        match code {
            1 => LineStart::No,
            2 => LineStart::Yes,
            _ => LineStart::Keep,
        }
    }

    /// The effect of this one followed by `later`.
    pub const fn then(self, later: Self) -> Self {
        match later {
            LineStart::Keep => self,
            _ => later,
        }
    }

    /// Whether the token after a chunk's safe point starts a line. `block_prefix` is
    /// the effect of every chunk before the chunk's block, `chunk` the effect prefix
    /// inside the block in bits 0 to 1 and the effect up to the safe point in bits 2
    /// to 3, all as [`Self::code`] values.
    pub const fn at_safe_point(block_prefix: u32, chunk: u32) -> bool {
        LineStart::from_code(block_prefix)
            .then(LineStart::from_code(chunk & 3))
            .then(LineStart::from_code(chunk >> 2))
            .resolve(true)
    }

    /// Whether the next token starts a line, given that it did (`true`) or did not
    /// when the run of bytes began.
    pub const fn resolve(self, starts_line: bool) -> bool {
        match self {
            LineStart::Keep => starts_line,
            LineStart::Yes => true,
            LineStart::No => false,
        }
    }
}

/// The effect of `byte` met in `state` on whether the next token starts a line. A
/// newline that is not part of a splice starts a line wherever it comes, also inside
/// a comment or an unterminated literal, since both end there. The first byte of a
/// token ends the line for the next token; a comment, a splice and a lone backslash
/// do not.
pub const fn line_start_effect(state: u32, byte: u8) -> LineStart {
    if byte == b'\n' {
        return if newline_is_spliced(state) { LineStart::Keep } else { LineStart::Yes };
    }
    match state {
        NORMAL if !is_space(byte) && byte != b'/' && byte != b'\\' => LineStart::No,
        SLASH if byte != b'/' && byte != b'*' && byte != b'\\' => LineStart::No,
        BACKSLASH if byte != b'\r' && byte != b'\n' => LineStart::No,
        _ => LineStart::Keep,
    }
}

/// For every state and byte: the state after the byte in bits 4 to 7 and the byte's
/// effect on the line start in bits 0 to 1. One lookup replaces [`step`] and
/// [`line_start_effect`] where both are needed for every byte.
pub static STEP_EFFECT: [[u8; 256]; STATE_COUNT as usize] = {
    let mut table = [[0u8; 256]; STATE_COUNT as usize];
    let mut state = 0;
    while state < STATE_COUNT {
        let mut byte = 0;
        while byte < 256 {
            table[state as usize][byte] =
                (step(state, byte as u8) as u8) << 4 | line_start_effect(state, byte as u8).code() as u8;
            byte += 1;
        }
        state += 1;
    }
    table
};

/// The function that enters the normal state from every state: composed in front of
/// a chunk's function, it starts a file there, whatever the file before ended in.
pub const FILE_START: u64 = {
    let mut f = 0;
    let mut s = 0;
    while s < STATE_COUNT {
        f |= (NORMAL as u64) << (STATE_BITS * s);
        s += 1;
    }
    f
};

/// The function that applies `first`, then `second`.
#[inline(always)]
pub const fn then(first: u64, second: u64) -> u64 {
    let mut result = 0;
    let mut s = 0;
    while s < STATE_COUNT {
        let middle = ((first >> (STATE_BITS * s)) & 0xf) as u32;
        result |= ((second >> (STATE_BITS * middle)) & 0xf) << (STATE_BITS * s);
        s += 1;
    }
    result
}

/// Exit state when `function` is entered in `state`.
#[inline(always)]
pub const fn apply(function: u64, state: u32) -> u32 {
    ((function >> (STATE_BITS * state)) & 0xf) as u32
}

#[cfg(test)]
mod tests {
    use super::{BYTE_FUNCTION, FILE_START, IDENTITY, LineStart, STATE_COUNT, apply, line_start_effect, step, then};

    fn composed(bytes: &[u8]) -> u64 {
        bytes.iter().fold(IDENTITY, |f, byte| then(f, BYTE_FUNCTION[*byte as usize]))
    }

    #[test]
    fn composed_functions_agree_with_stepping() {
        let samples: [&[u8]; 8] = [
            b"int x = 1; /* c */",
            b"\"str\\\" a",
            b"a\\\nb // c\\\nd",
            b"'\\z' // x",
            b"/* **/ *\\\n/ y",
            b"..0x1p+3 <:%>",
            &[0xff, b'/', b'*', b'\n', b'*', b'/', b'\r', b'\n'],
            &[],
        ];
        for bytes in samples {
            let function = composed(bytes);
            for state in 0..STATE_COUNT {
                let mut stepped = state;
                for byte in bytes {
                    stepped = step(stepped, *byte);
                }
                assert_eq!(apply(function, state), stepped, "entry {state} for {bytes:?}");
            }
        }
    }

    #[test]
    fn composition_is_associative_and_identity_neutral() {
        let (a, b, c) = (BYTE_FUNCTION[b'/' as usize], BYTE_FUNCTION[b'*' as usize], BYTE_FUNCTION[b'\n' as usize]);
        assert_eq!(then(then(a, b), c), then(a, then(b, c)));
        assert_eq!(then(IDENTITY, a), a);
        assert_eq!(then(a, IDENTITY), a);
    }

    #[test]
    fn line_start_effects_compose_like_stepping() {
        let samples: [&[u8]; 8] = [
            b"int x = 1; /* c */",
            b"\"str\\\" a",
            b"a\\\nb // c\\\nd",
            b"'\\z' // x",
            b"/* **/ *\\\n/ y",
            b"..0x1p+3 <:%>",
            &[0xff, b'/', b'*', b'\n', b'*', b'/', b'\r', b'\n'],
            b"x /* a \\\n b */ y",
        ];
        for bytes in samples {
            let mut effect = LineStart::Keep;
            let mut state = super::NORMAL;
            for byte in bytes {
                effect = effect.then(line_start_effect(state, *byte));
                state = step(state, *byte);
            }
            for entry in [false, true] {
                let mut stepped = entry;
                let mut s = super::NORMAL;
                for byte in bytes {
                    stepped = line_start_effect(s, *byte).resolve(stepped);
                    s = step(s, *byte);
                }
                assert_eq!(effect.resolve(entry), stepped, "entry {entry} for {bytes:?}");
            }
        }
    }

    #[test]
    fn a_backslash_inside_a_block_comment_remembers_a_splice() {
        let mut state = super::NORMAL;
        for byte in b"/* a \\" {
            state = step(state, *byte);
        }
        assert!(super::newline_is_spliced(state));
        assert_eq!(line_start_effect(state, b'\n'), LineStart::Keep);
        assert_eq!(step(state, b'\n'), super::BLOCK_COMMENT);
        assert_eq!(line_start_effect(super::BLOCK_COMMENT, b'\n'), LineStart::Yes);
    }

    #[test]
    fn the_step_effect_table_agrees_with_the_functions() {
        for state in 0..STATE_COUNT {
            for byte in 0..256 {
                let entry = super::STEP_EFFECT[state as usize][byte];
                assert_eq!(u32::from(entry >> 4), step(state, byte as u8));
                assert_eq!(LineStart::from_code(u32::from(entry & 3)), line_start_effect(state, byte as u8));
            }
        }
    }

    #[test]
    fn a_file_start_enters_the_normal_state() {
        for state in 0..STATE_COUNT {
            assert_eq!(apply(FILE_START, state), super::NORMAL);
        }
        // Composed after an unterminated comment, the next file starts afresh.
        let comment = composed(b"/* never closed");
        assert_eq!(apply(comment, super::NORMAL), super::BLOCK_COMMENT);
        assert_eq!(apply(then(comment, then(FILE_START, composed(b"int x;"))), super::STRING), super::NORMAL);
    }

    #[test]
    fn every_byte_function_is_well_formed() {
        for function in BYTE_FUNCTION {
            for state in 0..STATE_COUNT {
                assert!(apply(function, state) < STATE_COUNT);
            }
        }
    }
}
