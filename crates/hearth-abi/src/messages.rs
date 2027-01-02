//! The messages of the passes' errors, as the compiler's user reads them: one sentence
//! each, in the register `gcc` writes its own in. A name an error carries as a hash is
//! not spelled here — the diagnostic names the token it is at.

use core::fmt;

use crate::bind::BindErrorKind;
use crate::body::BodyErrorKind;
use crate::declare::DeclareErrorKind;
use crate::expr::{EvalError, ExprErrorKind, StringError};
use crate::init::InitErrorKind;
use crate::sema::SemaErrorKind;

impl fmt::Display for DeclareErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            DeclareErrorKind::UnexpectedToken => "a token that begins no declaration",
            DeclareErrorKind::NoName => "a declarator without a name where one is needed",
            DeclareErrorKind::CutShort => "the declaration's tokens end before it is complete",
            DeclareErrorKind::OpenList => "a list that is not closed",
            DeclareErrorKind::NoTerminator => "a declaration that neither defines a function nor ends with a `;`",
            DeclareErrorKind::NotAFunction => "a body follows a declarator that is not a function's",
            DeclareErrorKind::OldStyle => {
                "declarations between a declarator and its body, the old style of function definition"
            }
            DeclareErrorKind::TooDeep => "declarators nested too deep",
            DeclareErrorKind::OutOfStorage => "the compiler's tables have no room for another record",
        };
        write!(f, "{message}")
    }
}

impl fmt::Display for ExprErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            ExprErrorKind::NoOperand => "a token that begins no operand where one must",
            ExprErrorKind::CutShort => "the expression's tokens end before it is complete",
            ExprErrorKind::Unbalanced => "a parenthesis, bracket or brace without its partner",
            ExprErrorKind::UnexpectedToken => "a token that continues no operator after a complete expression",
            ExprErrorKind::Declaration(found) => return write!(f, "a type name that could not be read: {found}"),
            ExprErrorKind::TooDeep => "an expression nested too deep",
            ExprErrorKind::OutOfStorage => "the compiler's tables have no room for another node",
        };
        write!(f, "{message}")
    }
}

impl fmt::Display for StringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            StringError::Wide => "a string literal of wide characters, which a `char` array cannot hold",
            StringError::Malformed => "a string literal that does not read",
            StringError::MultiByte => "a wide string literal with a source character of several bytes",
        };
        write!(f, "{message}")
    }
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            EvalError::NotConstant => "an expression that is no integer constant expression",
            EvalError::UnknownName(_) => "an identifier that names no constant",
            EvalError::MalformedConstant => "a constant whose spelling does not read",
            EvalError::DivisionByZero => "a division by zero",
            EvalError::BadShift => {
                "a shift by a count that is negative or not less than the width of the left operand's type"
            }
            EvalError::Overflow => "signed arithmetic that overflows, which a constant expression may not",
            EvalError::UnknownType => "a type that could not be sized",
        };
        write!(f, "{message}")
    }
}

impl fmt::Display for InitErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            InitErrorKind::NotConstant(found) => return write!(f, "in an initializer: {found}"),
            InitErrorKind::Expression(found) => {
                return write!(f, "an initializer's expression that could not be read: {found}");
            }
            InitErrorKind::InvalidInitializer => "an initializer that does not fit what it initializes",
            InitErrorKind::ExcessInitializer => "more items than the aggregate has slots for",
            InitErrorKind::UnknownMember(_) => "a designator naming no member of the structure or union",
            InitErrorKind::InvalidDesignator => "an element designator that is negative or beyond the array's bound",
            InitErrorKind::String(found) => return write!(f, "a string literal that does not initialize: {found}"),
            InitErrorKind::Unsupported(what) => {
                return write!(f, "an initializer the compiler does not read yet: {what}");
            }
            InitErrorKind::TooDeep => "an initializer nested too deep",
            InitErrorKind::OutOfStorage => "the compiler's tables have no room for another record",
        };
        write!(f, "{message}")
    }
}

impl fmt::Display for BindErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            BindErrorKind::UnboundTypedef(_) => "a typedef's name that no declaration before it bound a type for",
            BindErrorKind::WrongTagKind(_) => "a tag used as a different kind of type than it was declared",
            BindErrorKind::Redefinition(_) => "a redefinition",
            BindErrorKind::ConflictingDeclaration(_) => "a declaration that disagrees with an earlier one",
            BindErrorKind::StaticAfterExternal(_) => {
                "a `static` declaration of a name declared before with external linkage"
            }
            BindErrorKind::InvalidMember(_) => "a member of function type or of an incomplete type",
            BindErrorKind::InvalidBitField(_) => {
                "a bit-field whose type is no integer, or whose width is negative or wider than its type"
            }
            BindErrorKind::InvalidArrayBound => "an array bound that is negative or too large",
            BindErrorKind::InvalidArrayElement => "an array whose element type is a function or an incomplete type",
            BindErrorKind::MissingArrayBound => "an array of unknown size where a complete type is needed",
            BindErrorKind::IncompleteObject => "an object of an incomplete type",
            BindErrorKind::IncompleteParameter => "a parameter of `void`, or of an incomplete type",
            BindErrorKind::ExternWithInitializer => "an object declared `extern` with an initializer",
            BindErrorKind::AliasNotExtern => "an `alias` attribute on a declaration that is not `extern`",
            BindErrorKind::WeakRefNotStatic => "a `weakref` attribute on a declaration that is not `static`",
            BindErrorKind::WeakNotPublic => "a `weak` attribute on a definition of internal linkage",
            BindErrorKind::AliasTargetUndefined(_) => "an `alias` of a name the unit does not define",
            BindErrorKind::Initializer(found) => return write!(f, "an initializer that could not be written: {found}"),
            BindErrorKind::NotAType => "type specifiers that name no type",
            BindErrorKind::NotConstant(found) => {
                return write!(f, "an expression that does not evaluate to an integer constant: {found}");
            }
            BindErrorKind::Expression(found) => return write!(f, "an expression that could not be read: {found}"),
            BindErrorKind::Declaration(found) => return write!(f, "a type name that could not be read: {found}"),
            BindErrorKind::InvalidAlignment => "an alignment that is no positive power of two",
            BindErrorKind::AssertionFailed => "a static assertion that is false",
            BindErrorKind::Unsupported(what) => {
                return write!(f, "a declaration the compiler does not read yet: {what}");
            }
            BindErrorKind::OutOfStorage => "the compiler's tables have no room for another record",
        };
        write!(f, "{message}")
    }
}

impl fmt::Display for BodyErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            BodyErrorKind::UnexpectedToken => "a token that begins no statement",
            BodyErrorKind::CutShort => "the body's tokens end before a statement is complete",
            BodyErrorKind::Unbalanced => "a parenthesis, bracket or brace without its partner",
            BodyErrorKind::Misplaced => "a `case`, `default`, `break` or `continue` where none may stand",
            BodyErrorKind::Expression(found) => return write!(f, "an expression that could not be read: {found}"),
            BodyErrorKind::Declaration(found) => return write!(f, "a declaration that could not be read: {found}"),
            BodyErrorKind::TooDeep => "statements nested too deep",
            BodyErrorKind::OutOfStorage => "the compiler's tables have no room for another record",
            BodyErrorKind::DuplicateAsmQualifier => "an `asm` qualifier written twice",
            BodyErrorKind::FunctionDefinition => "a function defined inside a function, which the reader does not take",
        };
        write!(f, "{message}")
    }
}

impl fmt::Display for SemaErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            SemaErrorKind::Unbound(_) => "use of an undeclared identifier `{}`",
            SemaErrorKind::TypeNameAsValue(_) => "a typedef's name used where a value is wanted",
            SemaErrorKind::NotAnLvalue => "something that is not an lvalue where one must be",
            SemaErrorKind::AddressOfRegister => "the address of an object declared `register`",
            SemaErrorKind::NotModifiable => "assignment to an object that may not be modified",
            SemaErrorKind::NotScalar => "a value of a structure, union or `void` type where a scalar must be",
            SemaErrorKind::NotInteger => "a value of a floating-point type where an integer must be",
            SemaErrorKind::WrongOperand(what) => return write!(f, "an operand that is not {what}"),
            SemaErrorKind::IncompatibleOperands => "operands of types that do not go together",
            SemaErrorKind::BadConversion => "a conversion the language does not have",
            SemaErrorKind::BadCall(what) => return write!(f, "a call that does not match: {what}"),
            SemaErrorKind::BadReturn => "a `return` of a value the function does not return, or without one it does",
            SemaErrorKind::UnknownLabel(_) => "a `goto` to a label the body does not have",
            SemaErrorKind::BadCase => "a `case` whose value is not an integer constant expression",
            SemaErrorKind::MalformedConstant => "a constant whose spelling does not read",
            SemaErrorKind::Declaration(found) => return write!(f, "a declaration that could not be bound: {found}"),
            SemaErrorKind::Statement(found) => return write!(f, "a statement that could not be read: {found}"),
            SemaErrorKind::String(found) => return write!(f, "a string literal that does not read: {found}"),
            SemaErrorKind::Expression(found) => return write!(f, "an expression that could not be read: {found}"),
            SemaErrorKind::Initializer(found) => return write!(f, "an initializer that could not be written: {found}"),
            SemaErrorKind::Unsupported(what) => return write!(f, "a construct the compiler does not type yet: {what}"),
            SemaErrorKind::TooDeep => "expressions nested too deep",
            SemaErrorKind::OutOfStorage => "the compiler's tables have no room for another record",
            SemaErrorKind::AsmOutputConstraint => {
                "an `asm` output operand whose constraint does not begin with `=` or `+`"
            }
            SemaErrorKind::AsmInputConstraint => "an `asm` input operand whose constraint has `=` or `+`",
            SemaErrorKind::AsmReadOnlyOutput => "an `asm` output operand that is read-only",
            SemaErrorKind::AsmInputNotAddressable => {
                "an `asm` input operand whose constraint is memory alone and whose expression has no address"
            }
            SemaErrorKind::AsmDuplicateOperand(_) => "two `asm` operands of one statement with the same name",
            SemaErrorKind::AsmUnknownOperand(_) => {
                "a name the template of an `asm` statement refers to, which no operand has"
            }
            SemaErrorKind::AsmUnterminatedName => "an `asm` template's `%[name` without its `]`",
            SemaErrorKind::VlaInitialized => "a variably modified array with an initializer",
            SemaErrorKind::VlaStorage => "a variably modified array of static storage duration or external linkage",
        };
        write!(f, "{message}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::fmt::Write;

    /// A message written into a stack buffer, as the crate has no allocator.
    struct Sink {
        bytes: [u8; 512],
        len: usize,
    }

    impl Write for Sink {
        fn write_str(&mut self, found: &str) -> fmt::Result {
            let room = self.bytes.len() - self.len;
            if found.len() > room {
                return Err(fmt::Error);
            }
            self.bytes[self.len..self.len + found.len()].copy_from_slice(found.as_bytes());
            self.len += found.len();
            Ok(())
        }
    }

    fn message(value: impl fmt::Display) -> Result<Sink, fmt::Error> {
        let mut sink = Sink { bytes: [0; 512], len: 0 };
        write!(&mut sink, "{value}")?;
        Ok(sink)
    }

    fn text(sink: &Sink) -> &str {
        core::str::from_utf8(&sink.bytes[..sink.len]).expect("the message is UTF-8")
    }

    #[test]
    fn every_kind_has_a_message_without_a_debug_spelling() {
        let messages = [
            message(DeclareErrorKind::UnexpectedToken).unwrap(),
            message(ExprErrorKind::NoOperand).unwrap(),
            message(StringError::Wide).unwrap(),
            message(EvalError::DivisionByZero).unwrap(),
            message(InitErrorKind::ExcessInitializer).unwrap(),
            message(BindErrorKind::NotAType).unwrap(),
            message(BodyErrorKind::Misplaced).unwrap(),
            message(SemaErrorKind::NotAnLvalue).unwrap(),
            message(SemaErrorKind::Unsupported("a `long double` value")).unwrap(),
            message(BindErrorKind::Declaration(DeclareErrorKind::NoName)).unwrap(),
        ];
        for found in &messages {
            let found = text(found);
            assert!(!found.is_empty());
            assert!(!found.contains("Unsupported("), "{found}");
        }
        assert_eq!(text(&messages[8]), "a construct the compiler does not type yet: a `long double` value");
        assert_eq!(
            text(&messages[9]),
            "a type name that could not be read: a declarator without a name where one is needed"
        );
    }
}
