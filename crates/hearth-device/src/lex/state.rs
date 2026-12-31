//! Lexical state machine (decision record `docs/adr/0004-lexer-structure.md`).
//!
//! A run of bytes maps every entry state to an exit state. That map is a function, the
//! composition of functions is associative, and so a prefix scan over per-chunk
//! functions yields the entry state of every chunk regardless of where chunk boundaries
//! fall. Thirteen states need four bits each, so a function fits in a `u64`.
//!
//! Line splicing (backslash, newline) needs no special handling at chunk boundaries:
//! the states `Backslash`, `SlashBackslash`, `LineCommentBackslash` and
//! `BlockStarBackslash` remember the pending backslash. A carriage return is transparent
//! in those states so that a `\\r\\n` pair splices like `\\n`.

pub const STATE_COUNT: u32 = 13;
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
        BLOCK_COMMENT => {
            if byte == b'*' {
                BLOCK_STAR
            } else {
                BLOCK_COMMENT
            }
        }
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

/// Reduces bytes `[chunk * LEX_CHUNK, min(chunk * LEX_CHUNK + LEX_CHUNK, len))` to its
/// transition function and newline count.
///
/// # Safety
///
/// `src` must address `len` readable bytes and not be written during the kernel.
pub unsafe fn chunk_reduce(src: *const u8, len: u32, chunk: u32) -> (u64, u32) {
    unsafe {
        let start = chunk * hearth_abi::LEX_CHUNK;
        let end = (start + hearth_abi::LEX_CHUNK).min(len);
        let mut function = IDENTITY;
        let mut newlines = 0;
        let mut i = start;
        while i < end {
            let byte = crate::simt::load_nc_u8(src.add(i as usize));
            function = then(function, BYTE_FUNCTION[byte as usize]);
            newlines += u32::from(byte == b'\n');
            i += 1;
        }
        (function, newlines)
    }
}
