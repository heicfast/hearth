//! Expressions over a unit's tokens: the parser that reads an expression into nodes
//! of the context's table, the reading of integer and character constants from their
//! spellings, and the evaluation of integer constant expressions. The declaration pass
//! evaluates enumerator values, array bounds, bit-field widths and the values of static
//! initializers with them; the function bodies will be read into the same nodes.
//!
//! A cast, a `sizeof`, an `_Alignof` and a compound literal name their type as the
//! declaration grammar does, by a specifier list and an abstract declarator
//! (`hearth_abi::declare::Parser::type_name`), which the binding pass resolves.
//!
//! The parser climbs by precedence over the tokens of a range. It recurses only into
//! what the tokens balance — parentheses, brackets, braces and the operands of a
//! conditional — so its depth is the nesting of the source, and bounds it
//! ([`MAX_NESTING`]). The context answers whether an identifier names a type, as the
//! declaration grammar's does: that tells a cast's and a `sizeof`'s parenthesis from a
//! call's.

use crate::TokenKind;
use crate::declare::{Context as DeclareContext, DeclareErrorKind, NO_NAME, Parser as DeclareParser, Span};
use crate::pp::expand::name_hash;
use crate::types::{TypeKind, VARIABLE_SIZE};

/// A unary operator.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unary {
    Plus = 0,
    Minus,
    Not,
    BitNot,
    Address,
    Deref,
    PreInc,
    PreDec,
    PostInc,
    PostDec,
}

/// A binary operator, from the one that binds tightest.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Binary {
    Mul = 0,
    Div,
    Rem,
    Add,
    Sub,
    Shl,
    Shr,
    Less,
    Greater,
    LessEq,
    GreaterEq,
    Eq,
    NotEq,
    BitAnd,
    BitXor,
    BitOr,
    LogAnd,
    LogOr,
    Comma,
}

/// An assignment: plain, or compound with the operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Assign {
    Plain,
    Compound(Binary),
}

/// A conversion C applies without writing it, which the typed tree of a body makes a
/// node of its own (`hearth_abi::sema`): the operand is converted to the type the node
/// carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Convert {
    /// An lvalue read: the value of the object, of the type without its qualifiers.
    Lvalue,
    /// An array or a function designator to a pointer.
    Decay,
    /// The integer promotions, and the `float` to `double` of the default argument
    /// promotions.
    Promote,
    /// An operand of an arithmetic operator to the operands' common type.
    Arithmetic,
    /// The right operand of an assignment, an argument or a `return` to the type it is
    /// converted as by assignment.
    Assign,
}

/// A node of a parse tree, and of the typed tree `hearth_abi::sema` builds from it; its
/// operands are other nodes' indices in the tree's table.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Expr {
    /// An integer constant: the tokens of its spelling, which the evaluator reads.
    Int(Span),
    /// A character constant, its tokens.
    Char(Span),
    /// A floating constant, its tokens.
    Float(Span),
    /// A string literal, or several adjacent ones.
    Str(Span),
    Ident(u64),
    Unary(Unary, u32),
    Binary(Binary, u32, u32),
    Assign(Assign, u32, u32),
    /// The condition, then the arm taken when it holds and the other.
    Cond(u32, u32, u32),
    /// The callee and its arguments, linked in the argument table.
    Call(u32, Args),
    /// A conversion of the operand in a typed tree; the grammar never reads one.
    Convert(Convert, u32),
    /// `a[b]`: the two operands in the order written.
    Index(u32, u32),
    /// The object, the member's name, and whether it is reached through a pointer.
    Member(u32, u64, bool),
    /// A cast: the type's specifier list and abstract declarator, then the operand.
    Cast(u32, u32, u32),
    /// `sizeof(type)`.
    SizeofType(u32, u32),
    SizeofExpr(u32),
    /// `_Alignof(type)`.
    AlignofType(u32, u32),
    AlignofExpr(u32),
    /// A compound literal: its type's records and the initializer's tokens.
    Compound(u32, u32, Span),
    /// A statement expression, `({ ... })`: the tokens between the parentheses.
    StmtExpr(Span),
    /// `__builtin_va_arg(list, type)`: the list's expression, and the type's
    /// specifier list and abstract declarator.
    VaArg(u32, u32, u32),
    /// `__builtin_offsetof(type, member)`: the type's specifier list and abstract
    /// declarator, and the member designator's tokens.
    Offsetof(u32, u32, Span),
    /// An operand of an `asm` statement: its symbolic name's token, or [`NO_NODE`]
    /// when it has none; its constraint's tokens; and the expression in its
    /// parentheses. The grammar of statements reads one; the grammar of expressions
    /// never does.
    AsmOperand {
        name: u32,
        constraint: Span,
        expression: u32,
    },
}

/// An entry of the argument table: an argument's expression and the entry of the next
/// argument of the same call, or [`NO_ARG`] after the last.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arg {
    pub expr: u32,
    pub next: u32,
}

/// The entry after an argument list's last.
pub const NO_ARG: u32 = u32::MAX;

/// The arguments of a call: its first entry in the argument table and their number.
/// The arguments of a call nested in another's list are entries of their own call, so
/// the entries of one call are linked, not ranged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Args {
    pub first: u32,
    pub count: u32,
}

/// The most parentheses, brackets and braces an expression may be nested in.
pub const MAX_NESTING: u32 = 256;

/// What went wrong reading an expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExprError {
    pub kind: ExprErrorKind,
    /// The token the error is at; the range's end when it ran out of tokens.
    pub at: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExprErrorKind {
    /// A token that begins no operand where one must.
    NoOperand,
    /// The expression's tokens end before it is complete.
    CutShort,
    /// A parenthesis, bracket or brace without its partner, or a closing one that
    /// opens nothing.
    Unbalanced,
    /// A token that continues no operator after a complete expression.
    UnexpectedToken,
    /// The declaration grammar could not read the type a cast or a `sizeof` names.
    Declaration(DeclareErrorKind),
    /// An expression nested deeper than [`MAX_NESTING`].
    TooDeep,
    /// The context's table has no room for another node.
    OutOfStorage,
}

impl Expr {
    /// The name of the node's kind, for a diagnostic.
    pub const fn kind_name(self) -> &'static str {
        match self {
            Expr::Int(_) => "an integer constant",
            Expr::Char(_) => "a character constant",
            Expr::Float(_) => "a floating constant",
            Expr::Str(_) => "a string literal",
            Expr::Ident(_) => "an identifier",
            Expr::Unary(..) => "a unary operation",
            Expr::Binary(..) => "a binary operation",
            Expr::Assign(..) => "an assignment",
            Expr::Cond(..) => "a conditional",
            Expr::Call(..) => "a call",
            Expr::Convert(..) => "a conversion",
            Expr::Index(..) => "an index",
            Expr::Member(..) => "a member",
            Expr::Cast(..) => "a cast",
            Expr::SizeofType(..) => "sizeof a type",
            Expr::SizeofExpr(_) => "sizeof an expression",
            Expr::AlignofType(..) => "_Alignof a type",
            Expr::AlignofExpr(_) => "_Alignof an expression",
            Expr::Compound(..) => "a compound literal",
            Expr::StmtExpr(_) => "a statement expression",
            Expr::VaArg(..) => "va_arg",
            Expr::Offsetof(..) => "offsetof",
            Expr::AsmOperand { .. } => "an asm operand",
        }
    }
}

/// The tokens the parser reads and the tables it writes: the declaration grammar's
/// context, which names types, with a table of nodes and one of arguments.
pub trait Context: DeclareContext {
    /// Appends a node and returns its index.
    /// Appends a node read from the tokens `tokens` and returns its index.
    fn push_expr(&mut self, expr: Expr, tokens: Span) -> Result<u32, ExprError>;
    /// Appends the argument `expr` after the argument `after` of its call, [`NO_ARG`]
    /// for the call's first, and returns its index.
    fn push_arg(&mut self, expr: u32, after: u32) -> Result<u32, ExprError>;
    fn expr(&self, index: u32) -> Expr;
    fn arg(&self, index: u32) -> Arg;
    /// The entries the table holds.
    fn args(&self) -> u32;
    /// The bytes of the token `at`.
    fn spelling(&self, at: u32) -> &[u8];
}

type Parsed<T> = Result<T, ExprError>;

/// An integer constant as its spelling gives it: the value and the `TypeKind` of its
/// type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Integer {
    pub value: u64,
    pub kind: u8,
}

/// The `TypeKind` values the constants and the evaluator use, as `u8`.
pub const INT: u8 = crate::types::TypeKind::Int as u8;
pub const UINT: u8 = crate::types::TypeKind::UInt as u8;
pub const LONG: u8 = crate::types::TypeKind::Long as u8;
pub const ULONG: u8 = crate::types::TypeKind::ULong as u8;
pub const LONG_LONG: u8 = crate::types::TypeKind::LongLong as u8;
pub const ULONG_LONG: u8 = crate::types::TypeKind::ULongLong as u8;
const BOOL: u8 = crate::types::TypeKind::Bool as u8;
const CHAR: u8 = crate::types::TypeKind::Char as u8;
const SCHAR: u8 = crate::types::TypeKind::SChar as u8;
const UCHAR: u8 = crate::types::TypeKind::UChar as u8;
const SHORT: u8 = crate::types::TypeKind::Short as u8;
const USHORT: u8 = crate::types::TypeKind::UShort as u8;
const ENUM: u8 = crate::types::TypeKind::Enum as u8;

/// Reads an integer constant's spelling: decimal, octal or hexadecimal, with the
/// suffixes `u`, `l` and `ll` in either order. The type is the first of the types a
/// constant of its form may have that holds the value: `int`, `long` and `long long`
/// for a decimal constant; `int`, `unsigned int`, `long`, `unsigned long`, `long long`
/// and `unsigned long long` for the others; with `u`, the unsigned ones alone; with
/// `l`, those of at least `long`; with `ll`, `long long` or `unsigned long long`. A
/// value no 64-bit type holds reads as none.
#[must_use]
pub fn integer(spelling: &[u8]) -> Option<Integer> {
    let digits_end =
        spelling.iter().position(|byte| matches!(byte, b'u' | b'U' | b'l' | b'L')).unwrap_or(spelling.len());
    let (digits, suffix) = spelling.split_at(digits_end);
    let mut unsigned = false;
    let mut longs = 0u8;
    for letter in suffix {
        match letter {
            b'u' | b'U' if !unsigned => unsigned = true,
            b'l' | b'L' if longs < 2 => longs += 1,
            _ => return None,
        }
    }
    let (radix, digits) = if digits.len() > 2 && digits[0] == b'0' && (digits[1] | 0x20) == b'x' {
        (16, &digits[2..])
    } else if digits.len() > 2 && digits[0] == b'0' && (digits[1] | 0x20) == b'b' {
        (2, &digits[2..])
    } else if digits.len() > 1 && digits[0] == b'0' {
        (8, &digits[1..])
    } else {
        (10, digits)
    };
    if digits.is_empty() {
        // `0` alone: its digit is the zero of the prefix.
        if spelling.first() == Some(&b'0') && suffix.is_empty() {
            return Some(Integer { value: 0, kind: INT });
        }
        return None;
    }
    let mut value: u64 = 0;
    for digit in digits {
        let digit = match digit {
            b'0'..=b'9' => u64::from(digit - b'0'),
            b'a'..=b'f' => u64::from(digit - b'a' + 10),
            b'A'..=b'F' => u64::from(digit - b'A' + 10),
            b'\'' => continue,
            _ => return None,
        };
        if digit >= radix {
            return None;
        }
        value = value.checked_mul(radix)?.checked_add(digit)?;
    }
    let decimal = radix == 10;
    let fits = |kind: u8| match kind {
        INT => value <= i32::MAX as u64,
        UINT => value <= u32::MAX as u64,
        LONG | LONG_LONG => value <= i64::MAX as u64,
        _ => true,
    };
    // A suffix `l` asks for a type of at least `long`, `ll` for `long long` exactly.
    let candidates: &[u8] = match (unsigned, longs) {
        // A decimal constant beyond `long long` is GCC's extension: unsigned.
        (false, 0) if decimal => &[INT, LONG, LONG_LONG, ULONG_LONG],
        (false, 0) => &[INT, UINT, LONG, ULONG, LONG_LONG, ULONG_LONG],
        (true, 0) => &[UINT, ULONG, ULONG_LONG],
        (false, 1) if decimal => &[LONG, LONG_LONG],
        (false, 1) => &[LONG, ULONG, LONG_LONG, ULONG_LONG],
        (true, 1) => &[ULONG, ULONG_LONG],
        // A value beyond `long long` has the unsigned type, as C's rule takes it.
        (false, _) => &[LONG_LONG, ULONG_LONG],
        (true, _) => &[ULONG_LONG],
    };
    candidates.iter().copied().find(|kind| fits(*kind)).map(|kind| Integer { value, kind })
}

/// Whether the spelling is that of a floating constant: a digit and a fraction or
/// an exponent, in decimal or in hexadecimal.
#[must_use]
pub fn is_float(spelling: &[u8]) -> bool {
    let mut body = spelling;
    while matches!(body.last(), Some(b'f' | b'F' | b'l' | b'L')) && !body.ends_with(b"0x") {
        body = &body[..body.len() - 1];
    }
    let hexadecimal = body.len() > 2 && body.starts_with(b"0x") || body.len() > 2 && body.starts_with(b"0X");
    let digits = body.iter().any(u8::is_ascii_digit);
    let fraction = body.contains(&b'.');
    let exponent = body
        .iter()
        .any(|byte| if hexadecimal { *byte == b'p' || *byte == b'P' } else { *byte == b'e' || *byte == b'E' });
    digits && (fraction || exponent)
}

/// A character constant: its value and the `TypeKind` of its type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Character {
    pub value: u64,
    pub kind: u8,
}

/// The bytes a spliced line ending takes at `at`: a backslash then a newline, or a
/// backslash, a carriage return and a newline. A literal's spelling keeps them, as
/// the source wrote them; translation phase 2 removes them, and a literal's reader
/// skips them — none is a character.
#[must_use]
fn splice(body: &[u8], at: usize) -> usize {
    if body.get(at) != Some(&b'\\') {
        return 0;
    }
    if body.get(at + 1) == Some(&b'\n') {
        return 2;
    }
    if body.get(at + 1) == Some(&b'\r') && body.get(at + 2) == Some(&b'\n') { 3 } else { 0 }
}

/// The escape sequence at `at` in a literal's body, at its backslash: its value and
/// the bytes it takes. A universal character name is not read.
fn escape(body: &[u8], at: usize) -> Option<(u64, usize)> {
    let first = *body.get(at + 1)?;
    let simple = |value: u64| Some((value, 2));
    match first {
        b'n' => simple(10),
        b't' => simple(9),
        b'r' => simple(13),
        b'a' => simple(7),
        b'b' => simple(8),
        b'f' => simple(12),
        b'v' => simple(11),
        b'e' => simple(27),
        b'\\' | b'\'' | b'"' | b'?' => simple(u64::from(first)),
        b'x' => {
            // The digits are as many as there are; the value is the low bits of them
            // all, as a character's is, so the sum wraps rather than failing.
            let mut digits = 1usize;
            let mut hex = 0u64;
            while let Some(digit) = body.get(at + 1 + digits).and_then(|byte| (*byte as char).to_digit(16)) {
                hex = hex.wrapping_mul(16).wrapping_add(u64::from(digit));
                digits += 1;
            }
            (digits > 1).then_some((hex, digits + 1))
        }
        b'0'..=b'7' => {
            let mut digits = 1usize;
            let mut octal = u64::from(first - b'0');
            while digits < 3 && matches!(body.get(at + 1 + digits), Some(b'0'..=b'7')) {
                octal = octal * 8 + u64::from(body[at + 1 + digits] - b'0');
                digits += 1;
            }
            Some((octal, digits + 1))
        }
        _ => None,
    }
}

/// Reads a character constant's spelling, the prefix, the quotes and the escapes
/// included: `'a'`, `'\n'`, `'\x41'`, `'\101'`, and the wide forms `L'a'`, `u'a'`
/// and `U'a'`. A constant of several characters has the value GCC gives it, the first
/// character in the highest byte.
#[must_use]
pub fn character(spelling: &[u8]) -> Option<Character> {
    let (prefix, rest) = match spelling.first()? {
        b'L' => (b'L', &spelling[1..]),
        b'u' => (b'u', &spelling[1..]),
        b'U' => (b'U', &spelling[1..]),
        _ => (0, spelling),
    };
    if rest.len() < 2 || rest[0] != b'\'' || rest[rest.len() - 1] != b'\'' {
        return None;
    }
    let body = &rest[1..rest.len() - 1];
    let (mut value, mut count) = (0u64, 0u32);
    let mut at = 0;
    while at < body.len() {
        let spliced = splice(body, at);
        if spliced != 0 {
            at += spliced;
            continue;
        }
        let character = if body[at] == b'\\' {
            let (escaped, taken) = escape(body, at)?;
            at += taken - 1;
            escaped
        } else {
            u64::from(body[at])
        };
        value = (value << 8) | (character & 0xff);
        count += 1;
        at += 1;
    }
    if count == 0 {
        return None;
    }
    let kind = match prefix {
        b'L' => INT,
        b'u' => USHORT,
        b'U' => UINT,
        _ => INT,
    };
    Some(Character { value, kind })
}

/// What went wrong reading a string literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringError {
    /// A string of wide characters, which a `char` array cannot hold.
    Wide,
    /// An escape sequence that does not read, or a literal without its closing quote.
    Malformed,
    /// A wide string literal with a source character of several bytes.
    MultiByte,
}

/// Reads a string literal from its `at`th byte, the quotes and any `u8` prefix
/// excluded and the escapes decoded, into `out` until it is full or the literal ends,
/// never parting an escape sequence. Returns the bytes written, which are fewer than
/// `out`'s length once the literal is whole, and the literal's byte the reading stopped
/// at, one past the last byte read, from which a longer literal is read on. A string of
/// wide characters is reported, not read.
pub fn string(spelling: &[u8], at: usize, out: &mut [u8]) -> Result<(usize, usize), StringError> {
    let body = match spelling.first() {
        Some(b'"') => spelling,
        Some(b'u') if spelling.get(1) == Some(&b'8') => &spelling[2..],
        Some(b'L' | b'U' | b'u') => return Err(StringError::Wide),
        _ => return Err(StringError::Malformed),
    };
    if body.len() < 2 || body[0] != b'"' || body[body.len() - 1] != b'"' {
        return Err(StringError::Malformed);
    }
    let end = body.len() - 1;
    let mut at = at.max(1);
    let mut written = 0;
    while at < end && written < out.len() {
        let spliced = splice(body, at);
        if spliced != 0 {
            at += spliced;
            continue;
        }
        if body[at] == b'\\' {
            let (escaped, taken) = escape(body, at).ok_or(StringError::Malformed)?;
            out[written] = escaped as u8;
            at += taken;
        } else {
            out[written] = body[at];
            at += 1;
        }
        written += 1;
    }
    Ok((written, at))
}

/// The characters of the string literal `spelling`, and the `TypeKind` of its
/// element: `char` for no prefix or `u8`, `int` for `L`, `unsigned short` for `u` and
/// `unsigned int` for `U`. Each escape sequence is one character; a wide literal
/// with a multi-byte source character is reported, not counted.
pub fn string_length(spelling: &[u8]) -> Result<(u64, u8), StringError> {
    let (body, kind) = match spelling.first() {
        Some(b'"') => (spelling, CHAR),
        Some(b'u') if spelling.get(1) == Some(&b'8') => (&spelling[2..], CHAR),
        Some(b'L') => (&spelling[1..], INT),
        Some(b'U') => (&spelling[1..], UINT),
        Some(b'u') => (&spelling[1..], USHORT),
        _ => return Err(StringError::Malformed),
    };
    if body.len() < 2 || body[0] != b'"' || body[body.len() - 1] != b'"' {
        return Err(StringError::Malformed);
    }
    let end = body.len() - 1;
    let (mut at, mut chars) = (1, 0u64);
    while at < end {
        let spliced = splice(body, at);
        if spliced != 0 {
            at += spliced;
            continue;
        }
        if body[at] == b'\\' {
            at += escape(body, at).ok_or(StringError::Malformed)?.1;
        } else {
            if kind != CHAR && body[at] >= 0x80 {
                return Err(StringError::MultiByte);
            }
            at += 1;
        }
        chars += 1;
    }
    Ok((chars, kind))
}

/// A floating constant's value and its type: `f` makes `float`, `l` `long double`,
/// else `double`. A hexadecimal constant is not read.
#[must_use]
pub fn floating(spelling: &[u8]) -> Option<(f64, TypeKind)> {
    let kind = match spelling.last()? {
        b'f' | b'F' => TypeKind::Float,
        b'l' | b'L' => TypeKind::LongDouble,
        _ => TypeKind::Double,
    };
    let digits = if kind == TypeKind::Double { spelling } else { &spelling[..spelling.len() - 1] };
    if digits.starts_with(b"0x") || digits.starts_with(b"0X") {
        return None;
    }
    let parsed = if kind == TypeKind::Float {
        f64::from(core::str::from_utf8(digits).ok()?.parse::<f32>().ok()?)
    } else {
        core::str::from_utf8(digits).ok()?.parse::<f64>().ok()?
    };
    Some((parsed, kind))
}

const ALIGNOF: u64 = name_hash(b"_Alignof");
const VA_ARG: u64 = name_hash(b"__builtin_va_arg");
const OFFSETOF: u64 = name_hash(b"__builtin_offsetof");
const EXTENSION: u64 = name_hash(b"__extension__");
const ALIGNOF_GNU: u64 = name_hash(b"__alignof__");
const ALIGNOF_GNU2: u64 = name_hash(b"__alignof");

/// The expression parser over a range of tokens.
pub struct ExprParser<'c, C: Context> {
    context: &'c mut C,
    at: u32,
    end: u32,
    depth: u32,
}

impl<'c, C: Context> ExprParser<'c, C> {
    /// A parser over the tokens `span`.
    pub fn new(context: &'c mut C, span: Span) -> Self {
        Self { context, at: span.start, end: span.end, depth: 0 }
    }

    /// Where the parser stands.
    pub fn position(&self) -> u32 {
        self.at
    }

    fn kind(&mut self, at: u32) -> TokenKind {
        if at < self.end { self.context.kind(at) } else { TokenKind::Semicolon }
    }

    fn here(&mut self) -> TokenKind {
        self.kind(self.at)
    }

    fn error(&self, kind: ExprErrorKind) -> ExprError {
        ExprError { kind, at: self.at.min(self.end) }
    }

    fn take(&mut self, kind: TokenKind) -> bool {
        if self.at < self.end && self.here() == kind {
            self.at += 1;
            return true;
        }
        false
    }

    /// Takes the closing token `close`; the range ending first is a cut-short, and
    /// another token there an unbalanced bracket.
    fn close(&mut self, close: TokenKind) -> Result<(), ExprError> {
        if self.at >= self.end {
            return Err(self.error(ExprErrorKind::CutShort));
        }
        if !self.take(close) {
            return Err(self.error(ExprErrorKind::Unbalanced));
        }
        Ok(())
    }

    fn name(&mut self, at: u32) -> u64 {
        if self.kind(at) == TokenKind::Identifier { self.context.name(at) } else { NO_NAME }
    }

    fn put(&mut self, start: u32, expr: Expr) -> Parsed<u32> {
        self.context.push_expr(expr, Span { start, end: self.at })
    }

    /// Reads one expression whole, a comma expression, over the rest of the range: a
    /// token left after it is an error.
    pub fn expression(&mut self) -> Parsed<u32> {
        let root = self.comma()?;
        if self.at < self.end {
            return Err(self.error(ExprErrorKind::UnexpectedToken));
        }
        Ok(root)
    }

    /// Reads one expression without the comma operator, as a static assertion's
    /// condition, an initializer's or a case label's, up to one of `stop`, which it does
    /// not take; a token that continues no operator before one is an error.
    pub fn assignment_expression(&mut self, stop: &[TokenKind]) -> Parsed<u32> {
        let root = self.assignment()?;
        if self.at < self.end && !stop.contains(&self.here()) {
            return Err(self.error(ExprErrorKind::UnexpectedToken));
        }
        Ok(root)
    }

    /// Reads an expression up to one of `stop`, which it does not take; a token that
    /// continues no operator before one is an error.
    pub fn expression_until(&mut self, stop: &[TokenKind]) -> Parsed<u32> {
        let root = self.comma()?;
        if self.at < self.end && !stop.contains(&self.here()) {
            return Err(self.error(ExprErrorKind::UnexpectedToken));
        }
        Ok(root)
    }

    fn comma(&mut self) -> Parsed<u32> {
        let start = self.at;
        let mut left = self.assignment()?;
        while self.take(TokenKind::Comma) {
            let right = self.assignment()?;
            left = self.put(start, Expr::Binary(Binary::Comma, left, right))?;
        }
        Ok(left)
    }

    fn assignment(&mut self) -> Parsed<u32> {
        let start = self.at;
        let left = self.conditional()?;
        let assign = match self.here() {
            TokenKind::Assign => Some(Assign::Plain),
            TokenKind::StarAssign => Some(Assign::Compound(Binary::Mul)),
            TokenKind::SlashAssign => Some(Assign::Compound(Binary::Div)),
            TokenKind::PercentAssign => Some(Assign::Compound(Binary::Rem)),
            TokenKind::PlusAssign => Some(Assign::Compound(Binary::Add)),
            TokenKind::MinusAssign => Some(Assign::Compound(Binary::Sub)),
            TokenKind::ShiftLeftAssign => Some(Assign::Compound(Binary::Shl)),
            TokenKind::ShiftRightAssign => Some(Assign::Compound(Binary::Shr)),
            TokenKind::AmpersandAssign => Some(Assign::Compound(Binary::BitAnd)),
            TokenKind::CaretAssign => Some(Assign::Compound(Binary::BitXor)),
            TokenKind::PipeAssign => Some(Assign::Compound(Binary::BitOr)),
            _ => None,
        };
        let Some(assign) = assign else { return Ok(left) };
        self.at += 1;
        let right = self.assignment()?;
        self.put(start, Expr::Assign(assign, left, right))
    }

    fn conditional(&mut self) -> Parsed<u32> {
        let start = self.at;
        let condition = self.binary(0)?;
        if !self.take(TokenKind::Question) {
            return Ok(condition);
        }
        self.enter()?;
        let then = self.expression_until(&[TokenKind::Colon])?;
        self.close(TokenKind::Colon)?;
        let otherwise = self.conditional()?;
        self.leave();
        self.put(start, Expr::Cond(condition, then, otherwise))
    }

    /// A binary expression of the operators of precedence `level` and tighter, with
    /// `level` 0 the loosest. The operator of a token, by precedence from the loosest:
    /// `||`, `&&`, `|`, `^`, `&`, `==` and `!=`, the relationals, the shifts, `+` and
    /// `-`, then `*`, `/` and `%`.
    fn binary(&mut self, level: u8) -> Parsed<u32> {
        let start = self.at;
        let mut left = self.cast()?;
        loop {
            let here = self.here();
            let Some((op, precedence)) = self.operator(here) else { return Ok(left) };
            if usize::from(precedence) < usize::from(level) {
                return Ok(left);
            }
            self.at += 1;
            let right = self.binary(precedence + 1)?;
            left = self.put(start, Expr::Binary(op, left, right))?;
        }
    }

    /// The binary operator a token begins, with its precedence; the compound
    /// assignments are not among them.
    fn operator(&self, kind: TokenKind) -> Option<(Binary, u8)> {
        Some(match kind {
            TokenKind::LogOr => (Binary::LogOr, 0),
            TokenKind::LogAnd => (Binary::LogAnd, 1),
            TokenKind::Pipe => (Binary::BitOr, 2),
            TokenKind::Caret => (Binary::BitXor, 3),
            TokenKind::Ampersand => (Binary::BitAnd, 4),
            TokenKind::Equal => (Binary::Eq, 5),
            TokenKind::NotEqual => (Binary::NotEq, 5),
            TokenKind::Less => (Binary::Less, 6),
            TokenKind::Greater => (Binary::Greater, 6),
            TokenKind::LessEqual => (Binary::LessEq, 6),
            TokenKind::GreaterEqual => (Binary::GreaterEq, 6),
            TokenKind::ShiftLeft => (Binary::Shl, 7),
            TokenKind::ShiftRight => (Binary::Shr, 7),
            TokenKind::Plus => (Binary::Add, 8),
            TokenKind::Minus => (Binary::Sub, 8),
            TokenKind::Star => (Binary::Mul, 9),
            TokenKind::Slash => (Binary::Div, 9),
            TokenKind::Percent => (Binary::Rem, 9),
            _ => return None,
        })
    }

    /// A cast expression, a compound literal, or a unary expression.
    fn cast(&mut self) -> Parsed<u32> {
        let start = self.at;
        if self.here() == TokenKind::LParen && self.begins_type(self.at + 1) {
            self.at += 1;
            let (specs, declarator) = self.type_name()?;
            self.close(TokenKind::RParen)?;
            if self.here() == TokenKind::LBrace {
                let initializer = self.group(TokenKind::LBrace, TokenKind::RBrace)?;
                let literal = self.put(start, Expr::Compound(specs, declarator, initializer))?;
                return self.postfix_on(start, literal);
            }
            let operand = self.cast()?;
            return self.put(start, Expr::Cast(specs, declarator, operand));
        }
        self.unary()
    }

    /// The type a cast, a `sizeof` or a compound literal names, read by the
    /// declaration grammar.
    fn type_name(&mut self) -> Parsed<(u32, u32)> {
        let span = Span { start: self.at, end: self.end };
        let mut declarator = DeclareParser::new(&mut *self.context, span);
        let found = declarator
            .type_name()
            .map_err(|error| ExprError { kind: ExprErrorKind::Declaration(error.kind), at: error.at })?;
        self.at = declarator.position();
        Ok(found)
    }

    fn unary(&mut self) -> Parsed<u32> {
        let start = self.at;
        // `__extension__` precedes an expression GCC takes as an extension — glibc's
        // `assert` is one — and changes nothing in the tree.
        if self.here() == TokenKind::Identifier && self.context.name(self.at) == EXTENSION {
            self.at += 1;
            return self.cast();
        }
        let op = match self.here() {
            TokenKind::Plus => Some(Unary::Plus),
            TokenKind::Minus => Some(Unary::Minus),
            TokenKind::Bang => Some(Unary::Not),
            TokenKind::Tilde => Some(Unary::BitNot),
            TokenKind::Ampersand => Some(Unary::Address),
            TokenKind::Star => Some(Unary::Deref),
            TokenKind::Increment => Some(Unary::PreInc),
            TokenKind::Decrement => Some(Unary::PreDec),
            _ => None,
        };
        let Some(op) = op else { return self.postfix() };
        self.at += 1;
        self.enter()?;
        let operand = self.cast()?;
        self.leave();
        self.put(start, Expr::Unary(op, operand))
    }

    fn postfix(&mut self) -> Parsed<u32> {
        let start = self.at;
        let operand = self.primary()?;
        self.postfix_on(start, operand)
    }

    /// The postfix operators after the operand: a call, an index, a member, `++`
    /// and `--`, as many as follow. A compound literal takes them too.
    fn postfix_on(&mut self, start: u32, mut operand: u32) -> Parsed<u32> {
        loop {
            match self.here() {
                TokenKind::LParen => {
                    self.at += 1;
                    let (mut first, mut last, mut count) = (NO_ARG, NO_ARG, 0u32);
                    while self.at < self.end && self.here() != TokenKind::RParen {
                        self.enter()?;
                        let argument = self.assignment()?;
                        // The argument's entry is linked to the call's last one: a call
                        // nested in the argument has appended entries of its own.
                        last = self.context.push_arg(argument, last)?;
                        self.leave();
                        if first == NO_ARG {
                            first = last;
                        }
                        count += 1;
                        if !self.take(TokenKind::Comma) {
                            break;
                        }
                    }
                    self.close(TokenKind::RParen)?;
                    operand = self.put(start, Expr::Call(operand, Args { first, count }))?;
                }
                TokenKind::LBracket => {
                    self.at += 1;
                    self.enter()?;
                    let index = self.expression_until(&[TokenKind::RBracket])?;
                    self.close(TokenKind::RBracket)?;
                    self.leave();
                    operand = self.put(start, Expr::Index(operand, index))?;
                }
                TokenKind::Period | TokenKind::Arrow => {
                    let arrow = self.here() == TokenKind::Arrow;
                    if self.name(self.at + 1) == NO_NAME {
                        return Err(self.error(ExprErrorKind::NoOperand));
                    }
                    let member = self.context.name(self.at + 1);
                    self.at += 2;
                    operand = self.put(start, Expr::Member(operand, member, arrow))?;
                }
                TokenKind::Increment => {
                    self.at += 1;
                    operand = self.put(start, Expr::Unary(Unary::PostInc, operand))?;
                }
                TokenKind::Decrement => {
                    self.at += 1;
                    operand = self.put(start, Expr::Unary(Unary::PostDec, operand))?;
                }
                _ => return Ok(operand),
            }
        }
    }

    fn primary(&mut self) -> Parsed<u32> {
        if self.at >= self.end {
            return Err(self.error(ExprErrorKind::CutShort));
        }
        let here = self.here();
        let start = self.at;
        match here {
            TokenKind::Number => {
                let spelling = self.context.spelling(self.at);
                let node = if is_float(spelling) { Expr::Float(self.one()) } else { Expr::Int(self.one()) };
                self.put(start, node)
            }
            TokenKind::CharLiteral => {
                let tokens = self.one();
                self.put(start, Expr::Char(tokens))
            }
            TokenKind::StringLiteral => {
                while self.here() == TokenKind::StringLiteral {
                    self.at += 1;
                }
                self.put(start, Expr::Str(Span { start, end: self.at }))
            }
            TokenKind::Identifier => {
                let name = self.context.name(self.at);
                self.at += 1;
                if name == ALIGNOF || name == ALIGNOF_GNU || name == ALIGNOF_GNU2 {
                    return self.sizeof_or_alignof(false);
                }
                if name == VA_ARG || name == OFFSETOF {
                    return self.builtin_two(name);
                }
                self.put(start, Expr::Ident(name))
            }
            TokenKind::Sizeof => {
                self.at += 1;
                self.sizeof_or_alignof(true)
            }
            TokenKind::LParen => {
                self.at += 1;
                self.enter()?;
                if self.here() == TokenKind::LBrace {
                    let statements = self.group(TokenKind::LBrace, TokenKind::RBrace)?;
                    self.close(TokenKind::RParen)?;
                    self.leave();
                    return self.put(start, Expr::StmtExpr(statements));
                }
                let inner = self.comma()?;
                self.close(TokenKind::RParen)?;
                self.leave();
                Ok(inner)
            }
            _ => Err(self.error(ExprErrorKind::NoOperand)),
        }
    }

    /// `__builtin_va_arg(list, type)`, whose first operand is an expression, or
    /// `__builtin_offsetof(type, member)`, whose first operand is a type name; the
    /// parser stands past the identifier.
    fn builtin_two(&mut self, name: u64) -> Parsed<u32> {
        // The identifier is taken: the node's tokens begin there.
        let start = self.at - 1;
        self.enter()?;
        self.close(TokenKind::LParen)?;
        let found = if name == VA_ARG {
            let list = self.assignment()?;
            self.close(TokenKind::Comma)?;
            let (specs, declarator) = self.type_name()?;
            self.close(TokenKind::RParen)?;
            self.leave();
            self.put(start, Expr::VaArg(list, specs, declarator))?
        } else {
            let (specs, declarator) = self.type_name()?;
            self.close(TokenKind::Comma)?;
            // The member designator: names, `.` and `[...]` up to the parenthesis.
            let designator_start = self.at;
            let mut depth = 0u32;
            while self.at < self.end && !(depth == 0 && self.here() == TokenKind::RParen) {
                match self.here() {
                    TokenKind::LBracket => depth += 1,
                    TokenKind::RBracket => depth = depth.saturating_sub(1),
                    _ => {}
                }
                self.at += 1;
            }
            let designator = Span { start: designator_start, end: self.at };
            self.close(TokenKind::RParen)?;
            self.leave();
            self.put(start, Expr::Offsetof(specs, declarator, designator))?
        };
        Ok(found)
    }

    /// The span of the token at the parser's position, which it takes.
    fn one(&mut self) -> Span {
        let span = Span { start: self.at, end: self.at + 1 };
        self.at += 1;
        span
    }

    /// `sizeof` or `_Alignof`, the keyword behind the parser, applied to a type in
    /// parentheses or to a unary expression.
    fn sizeof_or_alignof(&mut self, sizeof: bool) -> Parsed<u32> {
        // The keyword is taken: the node's tokens begin there.
        let start = self.at - 1;
        // The parenthesis is taken only when a type follows it: `sizeof(expr)` is a
        // unary expression, which reads its own parentheses.
        if self.here() == TokenKind::LParen && self.begins_type(self.at + 1) {
            self.at += 1;
            let (specs, declarator) = self.type_name()?;
            self.close(TokenKind::RParen)?;
            return self.put(
                start,
                if sizeof { Expr::SizeofType(specs, declarator) } else { Expr::AlignofType(specs, declarator) },
            );
        }
        self.enter()?;
        let operand = self.unary()?;
        self.leave();
        self.put(start, if sizeof { Expr::SizeofExpr(operand) } else { Expr::AlignofExpr(operand) })
    }

    /// Whether the token `at` begins a type: a type keyword, a qualifier, a typedef's
    /// name, or a specifier lead.
    fn begins_type(&mut self, at: u32) -> bool {
        match self.kind(at) {
            TokenKind::Void
            | TokenKind::Char
            | TokenKind::Double
            | TokenKind::Float
            | TokenKind::Int
            | TokenKind::Long
            | TokenKind::Short
            | TokenKind::Signed
            | TokenKind::Unsigned
            | TokenKind::Struct
            | TokenKind::Union
            | TokenKind::Enum
            | TokenKind::Bool
            | TokenKind::Complex
            | TokenKind::Const
            | TokenKind::Volatile
            | TokenKind::Restrict => true,
            TokenKind::Identifier => {
                let name = self.context.name(at);
                self.context.is_typedef(name)
            }
            _ => false,
        }
    }

    /// The balanced group at the parser's `open`, the brackets included.
    fn group(&mut self, open: TokenKind, close: TokenKind) -> Parsed<Span> {
        let start = self.at;
        if !self.take(open) {
            return Err(self.error(ExprErrorKind::Unbalanced));
        }
        let mut depth = 1u32;
        while self.at < self.end {
            let here = self.here();
            if here == open {
                depth += 1;
            } else if here == close {
                depth -= 1;
                if depth == 0 {
                    self.at += 1;
                    return Ok(Span { start, end: self.at });
                }
            }
            self.at += 1;
        }
        Err(self.error(ExprErrorKind::CutShort))
    }

    /// Enters a nested operand; the nesting is bounded.
    fn enter(&mut self) -> Result<(), ExprError> {
        if self.depth == MAX_NESTING {
            return Err(self.error(ExprErrorKind::TooDeep));
        }
        self.depth += 1;
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }
}

/// The value of an integer constant expression: its bits and the `TypeKind` of its
/// type. The bits are the value's representation in the type: two's complement for a
/// signed type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Value {
    pub bits: u64,
    pub kind: u8,
}

impl Value {
    /// The value as a signed number of its type: negative when the type is signed and
    /// its top bit is set.
    pub fn as_i128(self) -> i128 {
        if is_signed(self.kind) && self.bits > (1u64 << (width(self.kind) - 1)) - 1 {
            i128::from(self.bits) - (1i128 << width(self.kind))
        } else {
            i128::from(self.bits)
        }
    }
}

/// What went wrong evaluating an integer constant expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalError {
    /// A node that is no part of an integer constant expression: a floating constant,
    /// an assignment, a call or an address, among others.
    NotConstant,
    /// An identifier that names no constant the resolver knows.
    UnknownName(u64),
    /// A constant's spelling that does not read.
    MalformedConstant,
    /// A division or a remainder by zero.
    DivisionByZero,
    /// A shift by a count that is negative or not less than the width of the left
    /// operand's type.
    BadShift,
    /// Signed arithmetic that overflows, which a constant expression may not.
    Overflow,
    /// A type the resolver could not size, which a `sizeof` or a cast names.
    UnknownType,
}

type Evaluated<T> = Result<T, EvalError>;

/// What the evaluator needs of the declaration pass: the constants identifiers name
/// and the types casts and `sizeof`s name, which resolving may add to the type table,
/// so the methods take the tables mutably.
pub trait Resolver {
    /// The value of an identifier that is an enumerator or another integer constant.
    fn constant(&mut self, name: u64) -> Option<Value>;
    /// The integer type a cast names, as the `TypeKind` of its unqualified type when
    /// it is an integer one; the type is unknown when the result is [`None`].
    fn integer_type(&mut self, specs: u32, declarator: u32) -> Option<Option<u8>>;
    /// The size in bytes of the type a `sizeof` names, and its alignment for an
    /// `_Alignof`.
    fn type_layout(&mut self, specs: u32, declarator: u32) -> Option<(u64, u32)>;
    /// The size in bytes of the type of the expression `root`, and its alignment, for a
    /// `sizeof` or an `_Alignof` of an expression; [`None`] where the expression has no
    /// type the resolver knows.
    fn expression_size(&mut self, root: u32) -> Option<(u64, u32)>;
    /// The offset in bytes of the member the designator `designator` names in the type
    /// its specifier list and abstract declarator name, for an `offsetof`; [`None`]
    /// where the type or the member is not the resolver's to know.
    fn member_offset(&mut self, specs: u32, declarator: u32, designator: Span) -> Option<u64>;
}

/// Evaluates the expression rooted at `root` as an integer constant expression.
pub fn evaluate<T: Context + Resolver>(context: &mut T, root: u32) -> Evaluated<Value> {
    match context.expr(root) {
        Expr::Int(span) => integer(context.spelling(span.start))
            .map(|found| Value { bits: found.value, kind: found.kind })
            .ok_or(EvalError::MalformedConstant),
        Expr::Char(span) => character(context.spelling(span.start))
            .map(|found| Value { bits: found.value, kind: found.kind })
            .ok_or(EvalError::MalformedConstant),
        Expr::Ident(name) => context.constant(name).ok_or(EvalError::UnknownName(name)),
        Expr::Unary(op, operand) => {
            let value = evaluate(context, operand)?;
            match op {
                Unary::Plus => Ok(value),
                Unary::Minus => negate(value),
                Unary::Not => Ok(Value { bits: u64::from(value.bits == 0), kind: INT }),
                Unary::BitNot => {
                    let promoted = promote(value);
                    Ok(Value { bits: !promoted.bits & mask(promoted.kind), kind: promoted.kind })
                }
                _ => Err(EvalError::NotConstant),
            }
        }
        Expr::Binary(op, left, right) => {
            let left = evaluate(context, left)?;
            let right = evaluate(context, right)?;
            binary(op, left, right)
        }
        Expr::Cond(condition, then, otherwise) => {
            let condition = evaluate(context, condition)?;
            if condition.bits & mask(condition.kind) == 0 {
                evaluate(context, otherwise)
            } else {
                evaluate(context, then)
            }
        }
        Expr::Cast(specs, declarator, operand) => {
            let value = evaluate(context, operand)?;
            match context.integer_type(specs, declarator) {
                Some(Some(kind)) if is_integer(kind) => Ok(convert(value, kind)),
                Some(Some(_)) => Err(EvalError::NotConstant),
                Some(None) => Ok(value),
                None => Err(EvalError::UnknownType),
            }
        }
        Expr::SizeofType(specs, declarator) => context
            .type_layout(specs, declarator)
            // The size of a variably modified type is not a constant.
            .filter(|(size, _)| *size != VARIABLE_SIZE)
            .map(|(size, _)| Value { bits: size, kind: ULONG })
            .ok_or(EvalError::UnknownType),
        Expr::AlignofType(specs, declarator) => context
            .type_layout(specs, declarator)
            .map(|(_, align)| Value { bits: u64::from(align), kind: ULONG })
            .ok_or(EvalError::UnknownType),
        Expr::Offsetof(specs, declarator, designator) => context
            .member_offset(specs, declarator, designator)
            .map(|offset| Value { bits: offset, kind: ULONG })
            .ok_or(EvalError::UnknownType),
        Expr::SizeofExpr(operand) => context
            .expression_size(operand)
            .map(|(size, _)| Value { bits: size, kind: ULONG })
            .ok_or(EvalError::UnknownType),
        Expr::AlignofExpr(operand) => context
            .expression_size(operand)
            .map(|(_, align)| Value { bits: u64::from(align), kind: ULONG })
            .ok_or(EvalError::UnknownType),
        _ => Err(EvalError::NotConstant),
    }
}

/// Whether the `TypeKind` is one of the integer types.
fn is_integer(kind: u8) -> bool {
    matches!(
        kind,
        INT | UINT | LONG | ULONG | LONG_LONG | ULONG_LONG | BOOL | CHAR | SCHAR | UCHAR | SHORT | USHORT | ENUM
    )
}

/// The value's type's width in bits.
fn width(kind: u8) -> u32 {
    if kind == LONG || kind == ULONG || kind == LONG_LONG || kind == ULONG_LONG { 64 } else { 32 }
}

/// The mask of the value's type's width.
fn mask(kind: u8) -> u64 {
    if width(kind) == 64 { u64::MAX } else { u64::from(u32::MAX) }
}

fn is_signed(kind: u8) -> bool {
    matches!(kind, INT | LONG | LONG_LONG | CHAR | SCHAR | SHORT | ENUM)
}

/// The integer promotions: a narrower type becomes `int`, or `unsigned int` when
/// `int` cannot hold all its values.
fn promote(value: Value) -> Value {
    match value.kind {
        kind if kind == INT
            || kind == UINT
            || kind == LONG
            || kind == ULONG
            || kind == LONG_LONG
            || kind == ULONG_LONG =>
        {
            value
        }
        kind if is_signed(kind) => Value { bits: value.bits, kind: INT },
        _ => Value { bits: value.bits & mask(UINT), kind: if value.bits <= i32::MAX as u64 { INT } else { UINT } },
    }
}

/// The usual arithmetic conversions of two integer operands.
fn usual(left: Value, right: Value) -> (Value, Value, u8) {
    let (left, right) = (promote(left), promote(right));
    let kind = if is_signed(left.kind) == is_signed(right.kind) {
        if width(left.kind) >= width(right.kind) { left.kind } else { right.kind }
    } else if width(left.kind) > width(right.kind) {
        left.kind
    } else if width(right.kind) > width(left.kind) || is_signed(left.kind) {
        right.kind
    } else {
        left.kind
    };
    (left, right, kind)
}

/// The value converted to the integer type `kind`.
fn convert(value: Value, kind: u8) -> Value {
    Value { bits: value.bits & mask(kind), kind }
}

fn negate(value: Value) -> Evaluated<Value> {
    let promoted = promote(value);
    if is_signed(promoted.kind) && promoted.as_i128() == -(1i128 << (width(promoted.kind) - 1)) {
        return Err(EvalError::Overflow);
    }
    Ok(Value { bits: (-promoted.as_i128() as u128 & u128::from(mask(promoted.kind))) as u64, kind: promoted.kind })
}

fn binary(op: Binary, left: Value, right: Value) -> Evaluated<Value> {
    let (left, right, kind) = usual(left, right);
    let (a, b) = (Value { kind, ..left }.as_i128(), Value { kind, ..right }.as_i128());
    let overflow = |result: i128| -> Evaluated<Value> {
        let limit = 1i128 << (width(kind) - 1);
        if is_signed(kind) && (result < -limit || result >= limit) {
            return Err(EvalError::Overflow);
        }
        let bits = (result as u128 & u128::from(mask(kind))) as u64;
        Ok(Value { bits, kind })
    };
    let comparison = |holds: bool| Value { bits: u64::from(holds), kind: INT };
    match op {
        Binary::Add => overflow(a + b),
        Binary::Sub => overflow(a - b),
        Binary::Mul => overflow(a * b),
        Binary::Div | Binary::Rem => {
            if b == 0 {
                return Err(EvalError::DivisionByZero);
            }
            if op == Binary::Div { overflow(a / b) } else { overflow(a % b) }
        }
        Binary::Shl | Binary::Shr => {
            let shift = right.bits & mask(right.kind);
            if shift >= u64::from(width(kind)) {
                return Err(EvalError::BadShift);
            }
            let bits = if op == Binary::Shl { a << shift } else { a >> shift };
            overflow(bits)
        }
        Binary::Less => Ok(comparison(a < b)),
        Binary::Greater => Ok(comparison(a > b)),
        Binary::LessEq => Ok(comparison(a <= b)),
        Binary::GreaterEq => Ok(comparison(a >= b)),
        Binary::Eq => Ok(comparison(a == b)),
        Binary::NotEq => Ok(comparison(a != b)),
        Binary::BitAnd => overflow(a & b),
        Binary::BitXor => overflow(a ^ b),
        Binary::BitOr => overflow(a | b),
        Binary::LogAnd => Ok(comparison(a != 0 && b != 0)),
        Binary::LogOr => Ok(comparison(a != 0 || b != 0)),
        Binary::Comma => Ok(right),
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::vec;
    use std::vec::Vec;

    use super::*;

    /// A context over token words, with its tables in `Vec`s.
    struct Host {
        tokens: Vec<(TokenKind, u64)>,
        typedefs: Vec<u64>,
        nodes: Vec<Expr>,
        args: Vec<Arg>,
        text: std::string::String,
        constants: Vec<(u64, Value)>,
    }

    fn kind_of(word: &str) -> TokenKind {
        match word {
            "(" => TokenKind::LParen,
            ")" => TokenKind::RParen,
            "[" => TokenKind::LBracket,
            "]" => TokenKind::RBracket,
            "{" => TokenKind::LBrace,
            "}" => TokenKind::RBrace,
            "," => TokenKind::Comma,
            ";" => TokenKind::Semicolon,
            "?" => TokenKind::Question,
            ":" => TokenKind::Colon,
            "+" => TokenKind::Plus,
            "-" => TokenKind::Minus,
            "*" => TokenKind::Star,
            "/" => TokenKind::Slash,
            "%" => TokenKind::Percent,
            "=" => TokenKind::Assign,
            "+=" => TokenKind::PlusAssign,
            "++" => TokenKind::Increment,
            "--" => TokenKind::Decrement,
            "!" => TokenKind::Bang,
            "~" => TokenKind::Tilde,
            "&" => TokenKind::Ampersand,
            "|" => TokenKind::Pipe,
            "^" => TokenKind::Caret,
            "<" => TokenKind::Less,
            ">" => TokenKind::Greater,
            "<=" => TokenKind::LessEqual,
            "<<" => TokenKind::ShiftLeft,
            ">>" => TokenKind::ShiftRight,
            "==" => TokenKind::Equal,
            "&&" => TokenKind::LogAnd,
            "||" => TokenKind::LogOr,
            "." => TokenKind::Period,
            "->" => TokenKind::Arrow,
            "sizeof" => TokenKind::Sizeof,
            "int" => TokenKind::Int,
            "unsigned" => TokenKind::Unsigned,
            "char" => TokenKind::Char,
            _ if word.starts_with('\'') => TokenKind::CharLiteral,
            _ if word.starts_with('"') => TokenKind::StringLiteral,
            _ if word.starts_with(|c: char| c.is_ascii_digit()) => TokenKind::Number,
            _ => TokenKind::Identifier,
        }
    }

    impl Host {
        fn new(source: &str) -> Self {
            let mut tokens = Vec::new();
            let mut text = std::string::String::new();
            for word in source.split_whitespace() {
                tokens.push((kind_of(word), name_hash(word.as_bytes())));
                text.push_str(word);
                text.push(' ');
            }
            Self { tokens, typedefs: Vec::new(), nodes: Vec::new(), args: Vec::new(), text, constants: Vec::new() }
        }

        fn parse(source: &str) -> (Self, u32) {
            let mut host = Self::new(source);
            let end = host.tokens.len() as u32;
            let root = ExprParser::new(&mut host, Span { start: 0, end }).expression().expect("the expression reads");
            (host, root)
        }
    }

    macro_rules! push {
        ($($method:ident, $ty:ty);* $(;)?) => {
            $(fn $method(&mut self, _record: $ty) -> Result<(), crate::declare::DeclareError> { Ok(()) })*
        };
    }

    impl DeclareContext for Host {
        fn kind(&mut self, at: u32) -> TokenKind {
            self.tokens[at as usize].0
        }

        fn name(&mut self, at: u32) -> u64 {
            self.tokens[at as usize].1
        }

        fn is_typedef(&self, name: u64) -> bool {
            self.typedefs.contains(&name)
        }

        fn len(&self, _table: crate::declare::Table) -> u32 {
            0
        }

        fn set_suffix(
            &mut self,
            _index: u32,
            _record: crate::declare::Suffix,
        ) -> Result<(), crate::declare::DeclareError> {
            Ok(())
        }

        fn set_layer(
            &mut self,
            _index: u32,
            _record: crate::declare::Layer,
        ) -> Result<(), crate::declare::DeclareError> {
            Ok(())
        }

        fn set_member_decl(
            &mut self,
            _index: u32,
            _record: crate::declare::MemberDecl,
        ) -> Result<(), crate::declare::DeclareError> {
            Ok(())
        }

        fn set_param_decl(
            &mut self,
            _index: u32,
            _record: crate::declare::ParamDecl,
        ) -> Result<(), crate::declare::DeclareError> {
            Ok(())
        }

        push! {
            push_specifiers, crate::declare::Specifiers; push_layer, crate::declare::Layer;
            push_pointer, u32; push_suffix, crate::declare::Suffix; push_declarator, crate::declare::Declarator;
            push_member, crate::declare::MemberDecl; push_enumerator, crate::declare::EnumeratorDecl;
            push_param, crate::declare::ParamDecl; push_initializer, crate::declare::Initializer;
            push_init_declarator, crate::declare::InitDeclarator; push_attribute, crate::declare::Attribute;
        }
    }

    impl Context for Host {
        fn push_expr(&mut self, expr: Expr, _: Span) -> Result<u32, ExprError> {
            self.nodes.push(expr);
            Ok(self.nodes.len() as u32 - 1)
        }

        fn push_arg(&mut self, expr: u32, after: u32) -> Result<u32, ExprError> {
            let index = self.args.len() as u32;
            self.args.push(Arg { expr, next: NO_ARG });
            if after != NO_ARG {
                self.args[after as usize].next = index;
            }
            Ok(index)
        }

        fn expr(&self, index: u32) -> Expr {
            self.nodes[index as usize]
        }

        fn arg(&self, index: u32) -> Arg {
            self.args[index as usize]
        }

        fn spelling(&self, at: u32) -> &[u8] {
            self.text.split(' ').nth(at as usize).map_or(&[], |word| word.as_bytes())
        }

        fn args(&self) -> u32 {
            self.args.len() as u32
        }
    }

    impl Resolver for Host {
        fn constant(&mut self, name: u64) -> Option<Value> {
            self.constants.iter().find(|(known, _)| *known == name).map(|(_, value)| *value)
        }

        fn integer_type(&mut self, _specs: u32, _declarator: u32) -> Option<Option<u8>> {
            Some(Some(INT))
        }

        fn type_layout(&mut self, _specs: u32, _declarator: u32) -> Option<(u64, u32)> {
            Some((4, 4))
        }

        fn expression_size(&mut self, _root: u32) -> Option<(u64, u32)> {
            None
        }

        fn member_offset(&mut self, _specs: u32, _declarator: u32, _designator: Span) -> Option<u64> {
            None
        }
    }

    fn evaluate_in(host: &mut Host, root: u32) -> Evaluated<Value> {
        evaluate(host, root)
    }

    #[test]
    fn constants_read_as_c_reads_them() {
        assert_eq!(integer(b"0"), Some(Integer { value: 0, kind: INT }));
        assert_eq!(integer(b"42"), Some(Integer { value: 42, kind: INT }));
        assert_eq!(integer(b"0x2A"), Some(Integer { value: 42, kind: INT }));
        assert_eq!(integer(b"052"), Some(Integer { value: 42, kind: INT }));
        assert_eq!(integer(b"2147483648"), Some(Integer { value: 2_147_483_648, kind: LONG }));
        assert_eq!(integer(b"0x80000000"), Some(Integer { value: 0x8000_0000, kind: UINT }));
        assert_eq!(integer(b"4294967296"), Some(Integer { value: 4_294_967_296, kind: LONG }));
        assert_eq!(integer(b"4294967296u"), Some(Integer { value: 4_294_967_296, kind: ULONG }));
        assert_eq!(integer(b"10UL"), Some(Integer { value: 10, kind: ULONG }));
        // An `ll` suffix is `long long` whatever the value; an `l` the first of `long`
        // and `long long` that holds the value.
        assert_eq!(integer(b"10LL"), Some(Integer { value: 10, kind: LONG_LONG }));
        assert_eq!(integer(b"10L"), Some(Integer { value: 10, kind: LONG }));
        assert_eq!(integer(b"10ULL"), Some(Integer { value: 10, kind: ULONG_LONG }));
        assert_eq!(integer(b"0xfffffffffc000000LL"), Some(Integer { value: 0xffff_ffff_fc00_0000, kind: ULONG_LONG }));
        assert_eq!(integer(b"18446744073709551615"), Some(Integer { value: u64::MAX, kind: ULONG_LONG }));
        assert_eq!(integer(b"18446744073709551616"), None);
        assert_eq!(integer(b"08"), None);
        assert!(is_float(b"1.5"));
        assert!(is_float(b"1e9"));
        assert!(is_float(b".5f"));
        assert!(!is_float(b"5"));
        assert_eq!(character(b"'a'"), Some(Character { value: 97, kind: INT }));
        assert_eq!(character(b"'\\n'"), Some(Character { value: 10, kind: INT }));
        assert_eq!(character(b"'\\x41'"), Some(Character { value: 65, kind: INT }));
        assert_eq!(character(b"'\\101'"), Some(Character { value: 65, kind: INT }));
        assert_eq!(character(b"'ab'"), Some(Character { value: 0x6162, kind: INT }));
        assert_eq!(character(b"L'\\0'"), Some(Character { value: 0, kind: INT }));
    }

    #[test]
    fn expressions_read_by_precedence() {
        let (host, root) = Host::parse("1 + 2 * 3");
        assert_eq!(host.nodes[root as usize], Expr::Binary(Binary::Add, 0, 3));
        assert_eq!(host.nodes[3], Expr::Binary(Binary::Mul, 1, 2));
        let (host, root) = Host::parse("a = b += 2");
        assert_eq!(host.nodes[root as usize], Expr::Assign(Assign::Plain, 0, 3));
        assert_eq!(host.nodes[3], Expr::Assign(Assign::Compound(Binary::Add), 1, 2));
        let (host, root) = Host::parse("f ( x , 1 ) [ 2 ] . y -> z ++");
        assert_eq!(host.nodes[root as usize], Expr::Unary(Unary::PostInc, 7));
        assert_eq!(host.nodes[7], Expr::Member(6, name_hash(b"z"), true));
        assert_eq!(host.nodes[6], Expr::Member(5, name_hash(b"y"), false));
        assert_eq!(host.nodes[5], Expr::Index(3, 4));
        let Expr::Call(callee, args) = host.nodes[3] else { panic!("a call") };
        assert_eq!(host.nodes[callee as usize], Expr::Ident(name_hash(b"f")));
        assert_eq!(args.count, 2);
        assert_eq!(host.arg(args.first).expr, 1);
        assert_eq!(host.arg(host.arg(args.first).next).expr, 2);
        // A call nested in another's argument list keeps its own arguments.
        let (host, root) = Host::parse("f ( x , g ( 1 , 2 ) , y )");
        let Expr::Call(_, outer) = host.nodes[root as usize] else { panic!("a call") };
        let Expr::Call(_, inner) = host.nodes[host.arg(host.arg(outer.first).next).expr as usize] else {
            panic!("a nested call")
        };
        assert_eq!(outer.count, 3);
        let nodes = |args: Args| -> Vec<Expr> {
            (0..args.count)
                .scan(args.first, |at, _| {
                    let arg = host.arg(*at);
                    *at = arg.next;
                    Some(host.nodes[arg.expr as usize])
                })
                .collect()
        };
        let (outer, nested) = (nodes(outer), nodes(inner));
        assert_eq!(outer.len(), 3);
        assert_eq!(outer[0], Expr::Ident(name_hash(b"x")));
        assert_eq!(outer[2], Expr::Ident(name_hash(b"y")));
        let Expr::Call(_, inner_args) = outer[1] else { panic!("the nested call: {outer:?}") };
        assert_eq!(inner_args, inner);
        assert!(nested.iter().all(|node| matches!(node, Expr::Int(_))));
        let (host, root) = Host::parse("a ? b : c , d");
        assert_eq!(host.nodes[root as usize], Expr::Binary(Binary::Comma, 3, 4));
        assert_eq!(host.nodes[3], Expr::Cond(0, 1, 2));
        let (host, root) = Host::parse("1 << 2 + 3");
        let Expr::Binary(Binary::Shl, _, add) = host.nodes[root as usize] else { panic!("a shift") };
        assert_eq!(host.nodes[add as usize], Expr::Binary(Binary::Add, 1, 2));
    }

    #[test]
    fn a_cast_a_sizeof_and_a_compound_literal_name_their_type() {
        let mut host = Host::new("( unsigned ) x");
        host.typedefs = vec![name_hash(b"unsigned")];
        let end = host.tokens.len() as u32;
        let root = ExprParser::new(&mut host, Span { start: 0, end }).expression().expect("the expression reads");
        assert!(matches!(host.nodes[root as usize], Expr::Cast(..)));
        let mut host = Host::new("sizeof ( int ) + sizeof y");
        let end = host.tokens.len() as u32;
        let root = ExprParser::new(&mut host, Span { start: 0, end }).expression().expect("the expression reads");
        let Expr::Binary(Binary::Add, size, expr) = host.nodes[root as usize] else { panic!("a sum") };
        assert!(matches!(host.nodes[size as usize], Expr::SizeofType(..)));
        assert_eq!(size, 0);
        assert!(matches!(host.nodes[expr as usize], Expr::SizeofExpr(_)));
        assert_eq!(expr, 2);
        let mut host = Host::new("( int ) { 1 }");
        let end = host.tokens.len() as u32;
        let root = ExprParser::new(&mut host, Span { start: 0, end }).expression().expect("the expression reads");
        assert!(matches!(host.nodes[root as usize], Expr::Compound(..)));
    }

    #[test]
    fn integer_constant_expressions_evaluate() {
        let (mut host, root) = Host::parse("( 1 + 2 ) * 3 - 4 / 2 % 3");
        assert_eq!(evaluate_in(&mut host, root), Ok(Value { bits: 7, kind: INT }));
        let (mut host, root) = Host::parse("~ 0");
        assert_eq!(evaluate_in(&mut host, root), Ok(Value { bits: u64::from(u32::MAX), kind: INT }));
        let (mut host, root) = Host::parse("1 ? 2 : 10 / 0");
        assert_eq!(evaluate_in(&mut host, root), Ok(Value { bits: 2, kind: INT }));
        let (mut host, root) = Host::parse("10 / 0");
        assert_eq!(evaluate_in(&mut host, root), Err(EvalError::DivisionByZero));
        let (mut host, root) = Host::parse("1 << 32");
        assert_eq!(evaluate_in(&mut host, root), Err(EvalError::BadShift));
        let (mut host, root) = Host::parse("2147483647 + 1");
        assert_eq!(evaluate_in(&mut host, root), Err(EvalError::Overflow));
        let (mut host, root) = Host::parse("( unsigned ) - 1");
        assert_eq!(evaluate_in(&mut host, root), Ok(Value { bits: u64::from(u32::MAX), kind: INT }));
        let (mut host, root) = Host::parse("x");
        assert_eq!(evaluate_in(&mut host, root), Err(EvalError::UnknownName(name_hash(b"x"))));
        let (mut host, root) = Host::parse("x + 1");
        host.constants = vec![(name_hash(b"x"), Value { bits: 41, kind: INT })];
        assert_eq!(evaluate_in(&mut host, root), Ok(Value { bits: 42, kind: INT }));
        let (mut host, root) = Host::parse("sizeof ( int )");
        assert_eq!(evaluate_in(&mut host, root), Ok(Value { bits: 4, kind: ULONG }));
        let (mut host, root) = Host::parse("f ( 1 )");
        assert_eq!(evaluate_in(&mut host, root), Err(EvalError::NotConstant));
        // `-2147483648` is the negation of a `long` constant, which a 64-bit long holds.
        let (mut host, root) = Host::parse("- 2147483648");
        assert_eq!(evaluate_in(&mut host, root), Ok(Value { bits: (-2_147_483_648i64) as u64, kind: LONG }));
    }

    #[test]
    fn the_errors_of_reading() {
        for (source, kind) in [
            ("1 +", ExprErrorKind::CutShort),
            ("", ExprErrorKind::CutShort),
            ("( 1", ExprErrorKind::CutShort),
            ("1 2", ExprErrorKind::UnexpectedToken),
            ("1 + )", ExprErrorKind::NoOperand),
        ] {
            let mut host = Host::new(source);
            let end = host.tokens.len() as u32;
            let error = ExprParser::new(&mut host, Span { start: 0, end }).expression().expect_err(source);
            assert_eq!(error.kind, kind, "{source}");
        }
    }
}
