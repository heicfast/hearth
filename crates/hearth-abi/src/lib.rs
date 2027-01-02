//! Data types shared across the host/device boundary in Hearth.
//!
//! Every type here is `repr(C)` with fixed-width fields: GPU kernels produce or consume
//! them and the host interprets the bytes without transformation.

#![no_std]

pub mod bind;
pub mod body;
pub mod builtins;
pub mod declare;
pub mod expr;
pub mod fold;
pub mod index;
pub mod init;
pub mod ir;
pub mod lex_state;
pub mod lower;
mod messages;
pub mod pp;
pub mod sema;
pub mod tokenizer;
pub mod types;

/// First token on its physical line. A `#` is a preprocessing directive only with this
/// flag set.
pub const FLAG_STARTS_LINE: u16 = 1;

/// A token is exactly one 16-byte, 16-byte-aligned record, so that kernels store it
/// with a single vector instruction.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    /// Byte offset of the first character in the source slab.
    pub off: u32,
    /// Number of source bytes, including any spliced line endings inside the token.
    pub len: u32,
    /// One-based physical line of the first character.
    pub line: u32,
    pub kind: TokenKind,
    pub flags: u16,
}
const _: () = assert!(core::mem::size_of::<Token>() == 16);

impl Token {
    pub const SIZE: usize = core::mem::size_of::<Self>();
    /// A token with every field zero.
    pub const EMPTY: Token = Token { off: 0, len: 0, line: 0, kind: TokenKind::Identifier, flags: 0 };
}

#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Identifier = 0,
    Auto = 1,
    Break = 2,
    Case = 3,
    Char = 4,
    Const = 5,
    Continue = 6,
    Default = 7,
    Do = 8,
    Double = 9,
    Else = 10,
    Enum = 11,
    Extern = 12,
    Float = 13,
    For = 14,
    Goto = 15,
    If = 16,
    Inline = 17,
    Int = 18,
    Long = 19,
    Register = 20,
    Restrict = 21,
    Return = 22,
    Short = 23,
    Signed = 24,
    Sizeof = 25,
    Static = 26,
    Struct = 27,
    Switch = 28,
    Typedef = 29,
    Union = 30,
    Unsigned = 31,
    Void = 32,
    Volatile = 33,
    While = 34,
    Bool = 35,
    Complex = 36,
    Imaginary = 37,
    Number = 40,
    StringLiteral = 41,
    CharLiteral = 42,
    LBracket = 50,
    RBracket = 51,
    LParen = 52,
    RParen = 53,
    LBrace = 54,
    RBrace = 55,
    Period = 56,
    Arrow = 57,
    Increment = 58,
    Decrement = 59,
    Ampersand = 60,
    Star = 61,
    Plus = 62,
    Minus = 63,
    Tilde = 64,
    Bang = 65,
    Slash = 66,
    Percent = 67,
    ShiftLeft = 68,
    ShiftRight = 69,
    Less = 70,
    Greater = 71,
    LessEqual = 72,
    GreaterEqual = 73,
    Equal = 74,
    NotEqual = 75,
    Caret = 76,
    Pipe = 77,
    LogAnd = 78,
    LogOr = 79,
    Question = 80,
    Colon = 81,
    Semicolon = 82,
    Ellipsis = 83,
    Assign = 84,
    StarAssign = 85,
    SlashAssign = 86,
    PercentAssign = 87,
    PlusAssign = 88,
    MinusAssign = 89,
    ShiftLeftAssign = 90,
    ShiftRightAssign = 91,
    AmpersandAssign = 92,
    CaretAssign = 93,
    PipeAssign = 94,
    Comma = 95,
    Hash = 96,
    HashHash = 97,
    /// A byte that cannot start any token.
    Unknown = 255,
}

impl TokenKind {
    pub const KEYWORDS: [TokenKind; 37] = [
        TokenKind::Auto,
        TokenKind::Break,
        TokenKind::Case,
        TokenKind::Char,
        TokenKind::Const,
        TokenKind::Continue,
        TokenKind::Default,
        TokenKind::Do,
        TokenKind::Double,
        TokenKind::Else,
        TokenKind::Enum,
        TokenKind::Extern,
        TokenKind::Float,
        TokenKind::For,
        TokenKind::Goto,
        TokenKind::If,
        TokenKind::Inline,
        TokenKind::Int,
        TokenKind::Long,
        TokenKind::Register,
        TokenKind::Restrict,
        TokenKind::Return,
        TokenKind::Short,
        TokenKind::Signed,
        TokenKind::Sizeof,
        TokenKind::Static,
        TokenKind::Struct,
        TokenKind::Switch,
        TokenKind::Typedef,
        TokenKind::Union,
        TokenKind::Unsigned,
        TokenKind::Void,
        TokenKind::Volatile,
        TokenKind::While,
        TokenKind::Bool,
        TokenKind::Complex,
        TokenKind::Imaginary,
    ];

    pub const KEYWORD_NAMES: [&str; 37] = [
        "auto",
        "break",
        "case",
        "char",
        "const",
        "continue",
        "default",
        "do",
        "double",
        "else",
        "enum",
        "extern",
        "float",
        "for",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "register",
        "restrict",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "struct",
        "switch",
        "typedef",
        "union",
        "unsigned",
        "void",
        "volatile",
        "while",
        "_Bool",
        "_Complex",
        "_Imaginary",
    ];

    /// Returns the keyword whose spelling is `text`, or `Identifier`.
    pub fn keyword(text: &[u8]) -> TokenKind {
        let mut i = 0;
        while i < Self::KEYWORDS.len() {
            if Self::KEYWORD_NAMES[i].as_bytes() == text {
                return Self::KEYWORDS[i];
            }
            i += 1;
        }
        TokenKind::Identifier
    }

    pub fn is_punctuator(self) -> bool {
        (self as u16) >= TokenKind::LBracket as u16 && self != TokenKind::Unknown
    }

    /// Decodes a kind produced by a kernel. `None` for values outside the enum.
    pub fn from_raw(raw: u16) -> Option<TokenKind> {
        Some(match raw {
            0 => TokenKind::Identifier,
            1 => TokenKind::Auto,
            2 => TokenKind::Break,
            3 => TokenKind::Case,
            4 => TokenKind::Char,
            5 => TokenKind::Const,
            6 => TokenKind::Continue,
            7 => TokenKind::Default,
            8 => TokenKind::Do,
            9 => TokenKind::Double,
            10 => TokenKind::Else,
            11 => TokenKind::Enum,
            12 => TokenKind::Extern,
            13 => TokenKind::Float,
            14 => TokenKind::For,
            15 => TokenKind::Goto,
            16 => TokenKind::If,
            17 => TokenKind::Inline,
            18 => TokenKind::Int,
            19 => TokenKind::Long,
            20 => TokenKind::Register,
            21 => TokenKind::Restrict,
            22 => TokenKind::Return,
            23 => TokenKind::Short,
            24 => TokenKind::Signed,
            25 => TokenKind::Sizeof,
            26 => TokenKind::Static,
            27 => TokenKind::Struct,
            28 => TokenKind::Switch,
            29 => TokenKind::Typedef,
            30 => TokenKind::Union,
            31 => TokenKind::Unsigned,
            32 => TokenKind::Void,
            33 => TokenKind::Volatile,
            34 => TokenKind::While,
            35 => TokenKind::Bool,
            36 => TokenKind::Complex,
            37 => TokenKind::Imaginary,
            40 => TokenKind::Number,
            41 => TokenKind::StringLiteral,
            42 => TokenKind::CharLiteral,
            50 => TokenKind::LBracket,
            51 => TokenKind::RBracket,
            52 => TokenKind::LParen,
            53 => TokenKind::RParen,
            54 => TokenKind::LBrace,
            55 => TokenKind::RBrace,
            56 => TokenKind::Period,
            57 => TokenKind::Arrow,
            58 => TokenKind::Increment,
            59 => TokenKind::Decrement,
            60 => TokenKind::Ampersand,
            61 => TokenKind::Star,
            62 => TokenKind::Plus,
            63 => TokenKind::Minus,
            64 => TokenKind::Tilde,
            65 => TokenKind::Bang,
            66 => TokenKind::Slash,
            67 => TokenKind::Percent,
            68 => TokenKind::ShiftLeft,
            69 => TokenKind::ShiftRight,
            70 => TokenKind::Less,
            71 => TokenKind::Greater,
            72 => TokenKind::LessEqual,
            73 => TokenKind::GreaterEqual,
            74 => TokenKind::Equal,
            75 => TokenKind::NotEqual,
            76 => TokenKind::Caret,
            77 => TokenKind::Pipe,
            78 => TokenKind::LogAnd,
            79 => TokenKind::LogOr,
            80 => TokenKind::Question,
            81 => TokenKind::Colon,
            82 => TokenKind::Semicolon,
            83 => TokenKind::Ellipsis,
            84 => TokenKind::Assign,
            85 => TokenKind::StarAssign,
            86 => TokenKind::SlashAssign,
            87 => TokenKind::PercentAssign,
            88 => TokenKind::PlusAssign,
            89 => TokenKind::MinusAssign,
            90 => TokenKind::ShiftLeftAssign,
            91 => TokenKind::ShiftRightAssign,
            92 => TokenKind::AmpersandAssign,
            93 => TokenKind::CaretAssign,
            94 => TokenKind::PipeAssign,
            95 => TokenKind::Comma,
            96 => TokenKind::Hash,
            97 => TokenKind::HashHash,
            255 => TokenKind::Unknown,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            TokenKind::Identifier => "identifier",
            TokenKind::Number => "number",
            TokenKind::StringLiteral => "string",
            TokenKind::CharLiteral => "character",
            TokenKind::Unknown => "unknown",
            kind if kind.is_punctuator() => PUNCTUATOR_NAMES[(kind as u16 - TokenKind::LBracket as u16) as usize],
            kind => Self::KEYWORD_NAMES[(kind as u16 - 1) as usize],
        }
    }
}

/// Spellings indexed by `TokenKind` starting at `LBracket`. Digraphs share the spelling
/// of the punctuator they denote.
const PUNCTUATOR_NAMES: [&str; 48] = [
    "[", "]", "(", ")", "{", "}", ".", "->", "++", "--", "&", "*", "+", "-", "~", "!", "/", "%", "<<", ">>", "<", ">",
    "<=", ">=", "==", "!=", "^", "|", "&&", "||", "?", ":", ";", "...", "=", "*=", "/=", "%=", "+=", "-=", "<<=",
    ">>=", "&=", "^=", "|=", ",", "#", "##",
];

#[cfg(test)]
mod tests {
    use super::{Token, TokenKind};

    #[test]
    fn token_is_sixteen_bytes() {
        assert_eq!(core::mem::size_of::<Token>(), 16);
    }

    #[test]
    fn keyword_lookup_matches_table() {
        for kind in TokenKind::KEYWORDS {
            assert_eq!(TokenKind::keyword(kind.name().as_bytes()), kind);
        }
        assert_eq!(TokenKind::keyword(b"identifier"), TokenKind::Identifier);
        assert_eq!(TokenKind::keyword(b"in"), TokenKind::Identifier);
    }

    #[test]
    fn punctuator_names_are_complete() {
        let first = TokenKind::LBracket as u16;
        let last = TokenKind::HashHash as u16;
        for raw in first..=last {
            let kind = TokenKind::from_raw(raw).expect("punctuator code");
            assert!(!kind.name().is_empty());
        }
    }

    #[test]
    fn punctuator_predicates() {
        assert!(TokenKind::Hash.is_punctuator());
        assert!(!TokenKind::Int.is_punctuator());
        assert!(!TokenKind::Unknown.is_punctuator());
    }
}

/// Bytes per chunk in the lexical scan. One thread reduces one chunk.
pub const LEX_CHUNK: u32 = 16;
/// Threads per block in the lexical kernels.
pub const LEX_BLOCK: u32 = 256;

/// `safe[c]` value when chunk `c` contains no whitespace in the normal state.
pub const LEX_NO_SAFE_POINT: u32 = u32::MAX;

pub const LEX_STATUS_OK: u32 = 0;
/// The token buffer was too small; `token_count` holds the required size.
pub const LEX_STATUS_TOKEN_OVERFLOW: u32 = 1;
/// `len` is zero or exceeds `u32::MAX - LEX_CHUNK`.
pub const LEX_STATUS_BAD_LENGTH: u32 = 2;

/// Arguments of every lexer kernel. Scratch arrays are allocated by the host with the
/// sizes documented on each field and are not read before the kernel that writes them.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LexParams {
    pub src: *const u8,
    pub len: u32,
    pub chunk_count: u32,
    /// The slab holds `file_count` files, whose first bytes lie at these offsets in
    /// ascending order, each on a chunk boundary; the first file starts at zero. A
    /// file starts in the normal state, with line numbers from one and its first token
    /// first on its line, whatever the file before ended in. A single file has
    /// `file_count` one and its offset zero.
    pub file_starts: *const u32,
    pub file_count: u32,
    /// Scratch, `file_count` entries: `hearth_lex_scan_counts` writes the lexical
    /// state after each file's last byte; the normal state means the file closed
    /// everything it opened.
    pub file_exit: *mut u32,
    /// Output. Capacity `token_capacity` tokens; written in source order.
    pub tokens: *mut Token,
    pub token_capacity: u32,
    /// Output. Number of tokens produced (may exceed the capacity, see overflow status).
    pub token_count: *mut u32,
    /// Output. One of the `LEX_STATUS_*` flags, or a combination of them.
    pub status: *mut u32,
    /// Scratch, `chunk_count` entries: transition function of each chunk.
    pub chunk_func: *mut u64,
    /// Scratch, `chunk_count` entries: composition of the chunk functions before
    /// each chunk in its block.
    pub chunk_func_prefix: *mut u64,
    /// Scratch, `chunk_count` entries: newlines in each chunk.
    pub chunk_newlines: *mut u32,
    /// Scratch, `chunk_count` entries: last safe byte of each chunk, or `LEX_NO_SAFE_POINT`.
    pub chunk_safe: *mut u32,
    /// Scratch, `chunk_count` entries: over this and every earlier chunk of the block,
    /// the last safe byte plus one; zero when there is none.
    pub chunk_safe_prefix: *mut u32,
    /// Scratch, `chunk_count` entries: newlines before each chunk.
    pub chunk_line_prefix: *mut u32,
    /// Scratch, `chunk_count` entries. `hearth_lex_safe_points` writes the effect of
    /// the chunks before it in its block, and of the bytes up to its safe point, on
    /// whether the next token starts a line (`LineStart` codes, two bits each).
    pub chunk_first: *mut u32,
    /// Scratch, `chunk_count` entries: tokens in each chunk's region.
    pub chunk_tokens: *mut u32,
    /// Scratch, `chunk_count` entries: where each chunk's region starts, or
    /// `LEX_NO_SAFE_POINT` when it owns nothing.
    pub chunk_region_start: *mut u32,
    /// Scratch, `block_count` entries: block totals of the function scan.
    pub block_func: *mut u64,
    /// Scratch, `block_count` entries: block totals of the newline scan.
    pub block_newlines: *mut u32,
    /// Scratch, `block_count` entries: exclusive prefix of `block_func`.
    pub block_func_prefix: *mut u64,
    /// Scratch, `block_count` entries: exclusive prefix of `block_newlines`.
    pub block_newline_prefix: *mut u32,
    /// Scratch, `block_count` entries: the block's largest `chunk_safe_prefix`.
    pub block_safe_max: *mut u32,
    /// Scratch, `block_count` entries: exclusive prefix of `block_safe_max`.
    pub block_safe_prefix: *mut u32,
    /// Scratch, `block_count` entries: `hearth_lex_safe_points` writes each block's
    /// line-start effect; `hearth_lex_safe_blocks` replaces it with the effect of
    /// every earlier block.
    pub block_first: *mut u32,
    /// Scratch, `block_count` entries: per-block token totals.
    pub block_tokens: *mut u32,
    /// Scratch, `block_count` entries: exclusive prefix of `block_tokens`.
    pub block_token_prefix: *mut u32,
}

impl LexParams {
    pub const fn block_count(chunk_count: u32) -> u32 {
        chunk_count.div_ceil(LEX_BLOCK)
    }
}

#[cfg(test)]
mod abi_tests {
    use super::{LEX_BLOCK, LexParams};

    #[test]
    fn block_count_covers_partial_blocks() {
        assert_eq!(LexParams::block_count(0), 0);
        assert_eq!(LexParams::block_count(1), 1);
        assert_eq!(LexParams::block_count(LEX_BLOCK), 1);
        assert_eq!(LexParams::block_count(LEX_BLOCK + 1), 2);
    }
}
