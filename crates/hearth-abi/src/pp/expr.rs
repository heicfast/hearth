//! Controlling expressions of `#if` and `#elif`.
//!
//! Two steps run before the evaluation. The operand of `defined` is replaced by `0`
//! or `1` while the expression is still as written ([`replace_defined`]), because it
//! must not be macro-expanded. The expression is then expanded by the engine, and
//! the result is evaluated ([`evaluate`]) with the rules of C for `intmax_t` and
//! `uintmax_t`: an operation is unsigned when either operand is, an identifier
//! that survives the expansion is `0`, a non-zero result is true. Division by zero
//! is an error unless the division is in a branch that `&&`, `||` or `?:` skips.
//!
//! The evaluator is a recursive descent with a depth limit, so that nesting cannot
//! overflow a stack on the device.

use super::expand::{Context, NO_HIDE, PpError, PpToken, name_hash};
use crate::TokenKind;

/// Nesting of parentheses, conditions and unary operators in one expression.
pub const MAX_EXPR_DEPTH: usize = 64;
/// Longest spelling of one number or character constant that is evaluated.
pub const MAX_LITERAL: usize = 128;

const DEFINED: u64 = name_hash(b"defined");

/// A token beyond the end of a list: no kind, so that it matches nothing.
pub const END: PpToken =
    PpToken { off: 0, len: 0, line: 0, kind: TokenKind::Unknown as u16, file: 0, hide: NO_HIDE, space: false };

/// What [`replace_defined`] hands back for a token of the expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// The token as written.
    Token(PpToken),
    /// The `0` or `1` an operand of `defined` became.
    Digit(u8, PpToken),
}

/// Rewrites `defined X` and `defined(X)` among the input tokens `start .. start +
/// count`: every token goes to `push`, the two forms as a [`Part::Digit`] carrying
/// the line and spacing of the word `defined`. The macro table is read through
/// `context` as it stands.
pub fn replace_defined<C: Context>(
    context: &mut C,
    start: u32,
    count: u32,
    mut push: impl FnMut(&mut C, Part) -> Result<(), PpError>,
) -> Result<(), PpError> {
    let mut index = 0;
    while index < count {
        let token = context.input(start + index);
        if token.is_name() && context.name_of(token) == DEFINED {
            let mut operand = context.input(start + index + 1);
            let mut next = index + 2;
            if operand.is(TokenKind::LParen) {
                operand = context.input(start + index + 2);
                let closing = context.input(start + index + 3);
                if !closing.is(TokenKind::RParen) {
                    return Err(PpError::InvalidBody { line: token.line });
                }
                next = index + 4;
            }
            if !operand.is_name() {
                return Err(PpError::InvalidBody { line: token.line });
            }
            let hash = context.name_of(operand);
            let defined = context.lookup(hash).is_some();
            push(context, Part::Digit(u8::from(defined), token))?;
            index = next;
            continue;
        }
        push(context, Part::Token(token))?;
        index += 1;
    }
    Ok(())
}

/// Evaluates the tokens `0..count` of an expanded controlling expression. `copy`
/// writes a number's or character constant's spelling into a buffer and returns its
/// length.
pub fn evaluate(
    get: impl Fn(u32) -> PpToken,
    count: u32,
    copy: impl FnMut(PpToken, &mut [u8; MAX_LITERAL]) -> usize,
) -> Result<bool, PpError> {
    let mut parser = Parser { get, count, copy, next: 0, depth: 0, skipped: 0, line: 0 };
    let value = parser.conditional()?;
    let trailing = parser.peek();
    if trailing.kind != END.kind {
        return Err(PpError::InvalidExpression { line: trailing.line });
    }
    Ok(value.bits != 0)
}

struct Parser<G, C> {
    get: G,
    count: u32,
    copy: C,
    next: u32,
    depth: usize,
    /// Levels of `&&`, `||` and `?:` branches whose value is known not to matter.
    skipped: u32,
    line: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Value {
    bits: u64,
    unsigned: bool,
}

impl Value {
    const ZERO: Value = Value { bits: 0, unsigned: false };

    fn signed(bits: u64) -> Self {
        Value { bits, unsigned: false }
    }

    /// Whether an operation on the two is unsigned.
    fn merges(self, other: Self) -> bool {
        self.unsigned || other.unsigned
    }
}

impl<G: Fn(u32) -> PpToken, C: FnMut(PpToken, &mut [u8; MAX_LITERAL]) -> usize> Parser<G, C> {
    fn peek(&self) -> PpToken {
        if self.next < self.count { (self.get)(self.next) } else { END }
    }

    /// The next token; beyond the end of the expression a token that matches
    /// nothing. The line of the last real token is kept for errors there.
    fn take(&mut self) -> PpToken {
        let token = self.peek();
        if self.next < self.count {
            self.line = token.line;
            self.next += 1;
        }
        token
    }

    fn is(&self, kind: TokenKind) -> bool {
        self.peek().is(kind)
    }

    fn enter(&mut self) -> Result<(), PpError> {
        self.depth += 1;
        if self.depth > MAX_EXPR_DEPTH {
            return Err(PpError::ExpressionTooDeep { line: self.line });
        }
        Ok(())
    }

    fn conditional(&mut self) -> Result<Value, PpError> {
        self.enter()?;
        let condition = self.binary(0)?;
        if !self.is(TokenKind::Question) {
            self.depth -= 1;
            return Ok(condition);
        }
        self.take();
        // Both branches are parsed, so that a skipped one must still be well formed;
        // the one that is not taken has its faults suppressed.
        let taken = self.branch(condition.bits != 0)?;
        if !self.is(TokenKind::Colon) {
            return Err(PpError::InvalidExpression { line: self.line });
        }
        self.take();
        let otherwise = self.branch(condition.bits == 0)?;
        self.depth -= 1;
        Ok(if condition.bits != 0 { taken } else { otherwise })
    }

    /// A branch that is evaluated when `live`, and parsed with its faults
    /// suppressed otherwise.
    fn branch(&mut self, live: bool) -> Result<Value, PpError> {
        if live {
            return self.conditional();
        }
        self.skipped += 1;
        let value = self.conditional();
        self.skipped -= 1;
        value
    }

    /// Binary operators of precedence `min` and higher, by precedence climbing.
    fn binary(&mut self, min: u8) -> Result<Value, PpError> {
        let mut left = self.unary()?;
        while let Some((precedence, kind)) = self.peek().binary_operator() {
            if precedence < min {
                break;
            }
            let operator = self.take();
            // The right operand is always parsed; when the left operand already
            // decides the result of `&&` or `||`, it is parsed with its faults
            // suppressed.
            let decided = (kind == TokenKind::LogAnd && left.bits == 0) || (kind == TokenKind::LogOr && left.bits != 0);
            self.skipped += u32::from(decided);
            let right = self.binary(precedence + 1)?;
            self.skipped -= u32::from(decided);
            left = apply_binary(left, operator, right, self.skipped > 0)?;
        }
        Ok(left)
    }

    fn unary(&mut self) -> Result<Value, PpError> {
        self.enter()?;
        let token = self.peek();
        let value = match token.kind {
            k if k == TokenKind::LParen as u16 => {
                self.take();
                let inner = self.conditional()?;
                if !self.is(TokenKind::RParen) {
                    return Err(PpError::InvalidExpression { line: self.line });
                }
                self.take();
                inner
            }
            k if k == TokenKind::Bang as u16 => {
                self.take();
                let operand = self.unary()?;
                Value::signed(u64::from(operand.bits == 0))
            }
            k if k == TokenKind::Tilde as u16 => {
                self.take();
                let operand = self.unary()?;
                Value { bits: !operand.bits, unsigned: operand.unsigned }
            }
            k if k == TokenKind::Plus as u16 => {
                self.take();
                self.unary()?
            }
            k if k == TokenKind::Minus as u16 => {
                self.take();
                let operand = self.unary()?;
                Value { bits: operand.bits.wrapping_neg(), unsigned: operand.unsigned }
            }
            _ => self.primary()?,
        };
        self.depth -= 1;
        Ok(value)
    }

    fn primary(&mut self) -> Result<Value, PpError> {
        let token = self.take();
        match token.kind {
            k if k == TokenKind::Number as u16 => self.number(token),
            k if k == TokenKind::CharLiteral as u16 => self.character(token),
            _ if token.is_name() => Ok(Value::ZERO),
            _ => Err(PpError::InvalidExpression { line: token.line }),
        }
    }

    /// The longest run of `token`'s spelling that is a digit in `radix`, written
    /// into `out` from `from`.
    fn number(&mut self, token: PpToken) -> Result<Value, PpError> {
        let mut text = [0u8; MAX_LITERAL];
        let len = (self.copy)(token, &mut text);
        let text = &text[..len];
        let mut unsigned = false;
        let mut bits: u64 = 0;
        let (radix, start) = if text.starts_with(b"0x") || text.starts_with(b"0X") {
            (16, 2)
        } else if text.starts_with(b"0b") || text.starts_with(b"0B") {
            (2, 2)
        } else if text.len() > 1 && text[0] == b'0' {
            (8, 1)
        } else {
            (10, 0)
        };
        let mut index = start;
        while index < text.len() {
            let byte = text[index];
            // A digit separator (GNU, from C++14) is skipped.
            if byte == b'\'' {
                index += 1;
                continue;
            }
            let digit = match byte {
                b'0'..=b'9' => u64::from(byte - b'0'),
                b'a'..=b'f' => u64::from(byte - b'a' + 10),
                b'A'..=b'F' => u64::from(byte - b'A' + 10),
                _ => break,
            };
            if digit >= radix as u64 {
                return Err(PpError::InvalidExpression { line: token.line });
            }
            bits = bits.wrapping_mul(radix as u64).wrapping_add(digit);
            index += 1;
        }
        let mut suffix = &text[index..];
        if suffix.first() == Some(&b'.')
            || suffix.iter().take(2).any(|&byte| byte == b'.' || (radix == 10 && (byte == b'e' || byte == b'E')))
        {
            return Err(PpError::FloatingConstant { line: token.line });
        }
        // Integer suffixes, in either order and case.
        for _ in 0..2 {
            match suffix {
                [b'u' | b'U', rest @ ..] => {
                    unsigned = true;
                    suffix = rest;
                }
                [b'l' | b'L', rest @ ..] => {
                    suffix = rest;
                    if let [b'l' | b'L', rest @ ..] = rest {
                        suffix = rest;
                    }
                }
                _ => break,
            }
        }
        if !suffix.is_empty() {
            return Err(PpError::InvalidExpression { line: token.line });
        }
        Ok(Value { bits, unsigned })
    }

    fn character(&mut self, token: PpToken) -> Result<Value, PpError> {
        let mut text = [0u8; MAX_LITERAL];
        let len = (self.copy)(token, &mut text);
        let text = &text[..len];
        // `L`, `u` and `U` prefixes make a wide constant, which is not allowed.
        if !text.starts_with(b"'") {
            return Err(PpError::InvalidExpression { line: token.line });
        }
        let inner = match (text.first(), text.last()) {
            (Some(b'\''), Some(b'\'')) if text.len() >= 2 => &text[1..text.len() - 1],
            _ => return Err(PpError::InvalidExpression { line: token.line }),
        };
        let mut value: u64 = 0;
        let mut count = 0;
        let mut index = 0;
        while index < inner.len() {
            let (byte, used) = if inner[index] == b'\\' {
                unescape(&inner[index + 1..], token.line)?
            } else {
                (u64::from(inner[index]), 1)
            };
            // A multi-character constant has the value of its characters, the last
            // one in the least significant byte (the behaviour of GCC).
            value = (value << 8) | (byte & 0xff);
            count += 1;
            index += 1 + used;
        }
        if count == 0 {
            return Err(PpError::InvalidExpression { line: token.line });
        }
        // A single character is a signed int; GCC's `'\xff'` is -1.
        Ok(if count == 1 && value > 0x7f { Value::signed(value as i8 as i64 as u64) } else { Value::signed(value) })
    }
}

/// The value of the escape after a backslash, and how many bytes it takes.
fn unescape(rest: &[u8], line: u32) -> Result<(u64, usize), PpError> {
    let Some(&first) = rest.first() else { return Err(PpError::InvalidExpression { line }) };
    let simple = match first {
        b'a' => Some(0x07),
        b'b' => Some(0x08),
        b'f' => Some(0x0c),
        b'n' => Some(0x0a),
        b'r' => Some(0x0d),
        b't' => Some(0x09),
        b'v' => Some(0x0b),
        b'\\' => Some(0x5c),
        b'\'' => Some(0x27),
        b'"' => Some(0x22),
        b'?' => Some(0x3f),
        b'e' => Some(0x1b),
        _ => None,
    };
    if let Some(value) = simple {
        return Ok((value, 1));
    }
    let (radix, width) = match first {
        b'x' => (16, None),
        b'0'..=b'7' => (8, Some(3)),
        _ => return Err(PpError::InvalidExpression { line }),
    };
    let digits = &rest[usize::from(radix == 16)..];
    let mut value = 0u64;
    let mut used = 0;
    for &digit in digits.iter().take(width.unwrap_or(usize::MAX)) {
        let digit = match digit {
            b'0'..=b'9' => digit - b'0',
            b'a'..=b'f' => digit - b'a' + 10,
            b'A'..=b'F' => digit - b'A' + 10,
            _ => break,
        };
        if u64::from(digit) >= radix as u64 {
            break;
        }
        value = value * radix as u64 + u64::from(digit);
        used += 1;
    }
    if used == 0 {
        return Err(PpError::InvalidExpression { line });
    }
    Ok((value, used + 1))
}

fn apply_binary(left: Value, operator: PpToken, right: Value, skipped: bool) -> Result<Value, PpError> {
    let unsigned = left.merges(right);
    let (a, b) = (left.bits, right.bits);
    let (signed_a, signed_b) = (a as i64, b as i64);
    let result = |bits: u64| Value { bits, unsigned };
    let comparison = |truth: bool| Value::signed(u64::from(truth));
    Ok(match operator.kind {
        k if k == TokenKind::Star as u16 => result(a.wrapping_mul(b)),
        k if k == TokenKind::Slash as u16 => {
            if b == 0 {
                if skipped {
                    Value::ZERO
                } else {
                    return Err(PpError::DivisionByZero { line: operator.line });
                }
            } else if unsigned {
                result(a / b)
            } else {
                result(signed_a.wrapping_div(signed_b) as u64)
            }
        }
        k if k == TokenKind::Percent as u16 => {
            if b == 0 {
                if skipped {
                    Value::ZERO
                } else {
                    return Err(PpError::DivisionByZero { line: operator.line });
                }
            } else if unsigned {
                result(a % b)
            } else {
                result(signed_a.wrapping_rem(signed_b) as u64)
            }
        }
        k if k == TokenKind::Plus as u16 => result(a.wrapping_add(b)),
        k if k == TokenKind::Minus as u16 => result(a.wrapping_sub(b)),
        k if k == TokenKind::ShiftLeft as u16 => result(if b >= 64 { 0 } else { a << b }),
        k if k == TokenKind::ShiftRight as u16 => {
            if unsigned || b >= 64 {
                result(if b >= 64 { 0 } else { a >> b })
            } else {
                result(((a as i64) >> b) as u64)
            }
        }
        k if k == TokenKind::Less as u16 => comparison(if unsigned { a < b } else { signed_a < signed_b }),
        k if k == TokenKind::Greater as u16 => comparison(if unsigned { a > b } else { signed_a > signed_b }),
        k if k == TokenKind::LessEqual as u16 => comparison(if unsigned { a <= b } else { signed_a <= signed_b }),
        k if k == TokenKind::GreaterEqual as u16 => comparison(if unsigned { a >= b } else { signed_a >= signed_b }),
        k if k == TokenKind::Equal as u16 => comparison(a == b),
        k if k == TokenKind::NotEqual as u16 => comparison(a != b),
        k if k == TokenKind::Ampersand as u16 => result(a & b),
        k if k == TokenKind::Caret as u16 => result(a ^ b),
        k if k == TokenKind::Pipe as u16 => result(a | b),
        k if k == TokenKind::LogAnd as u16 => comparison(a != 0 && b != 0),
        k if k == TokenKind::LogOr as u16 => comparison(a != 0 || b != 0),
        _ => return Err(PpError::InvalidExpression { line: operator.line }),
    })
}

trait BinaryOperator {
    fn binary_operator(self) -> Option<(u8, TokenKind)>;
}

impl BinaryOperator for PpToken {
    /// The operator's precedence (higher binds stronger) and kind.
    fn binary_operator(self) -> Option<(u8, TokenKind)> {
        use TokenKind::*;
        let kind = TokenKind::from_raw(self.kind)?;
        Some(match kind {
            LogOr => (1, kind),
            LogAnd => (2, kind),
            Pipe => (3, kind),
            Caret => (4, kind),
            Ampersand => (5, kind),
            Equal | NotEqual => (6, kind),
            Less | Greater | LessEqual | GreaterEqual => (7, kind),
            ShiftLeft | ShiftRight => (8, kind),
            Plus | Minus => (9, kind),
            Star | Slash | Percent => (10, kind),
            _ => return None,
        })
    }
}
