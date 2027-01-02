//! The statements of a function body: the grammar that reads them into a statement
//! table around the expression nodes of `hearth_abi::expr` and the declaration records
//! of `hearth_abi::declare`.
//!
//! A statement is a compound statement, a declaration, an expression statement, one of
//! the selections and loops of C99 with its operands, a `switch` case, a jump, a label,
//! an empty statement or inline assembly kept as its tokens. The statements of a block
//! form a list through [`Context::set_stmt_next`], so that a block needs no count of
//! its statements before they are read. Each statement records the tokens it was read
//! from.
//!
//! The parser climbs by precedence through the expression grammar and recurses only
//! into what the tokens balance — the statements nested in a statement — and bounds
//! that nesting ([`MAX_DEPTH`]).

use crate::TokenKind;
use crate::declare::{self, Declaration, DeclareErrorKind};
use crate::expr::{self, Args, ExprErrorKind, ExprParser, NO_ARG};
use crate::sema::Scoped;

/// The statement no statement follows in a block.
pub const NO_STMT: u32 = u32::MAX;

const ASM: u64 = crate::pp::expand::name_hash(b"asm");
const ASM_GNU: u64 = crate::pp::expand::name_hash(b"__asm__");
const ASM_SHORT: u64 = crate::pp::expand::name_hash(b"__asm");
const VOLATILE_GNU: u64 = crate::pp::expand::name_hash(b"__volatile__");
const VOLATILE_GNU2: u64 = crate::pp::expand::name_hash(b"__volatile");
const INLINE_GNU: u64 = crate::pp::expand::name_hash(b"__inline__");
const INLINE_GNU2: u64 = crate::pp::expand::name_hash(b"__inline");
/// The most statements nested in statements.
pub const MAX_DEPTH: u32 = 256;

/// A statement of a function body. Its expressions are nodes of the expression table;
/// its statements, when it has them, are other statements of the table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stmt {
    /// `{ ... }`: the statements between the braces, the first of them and the rest
    /// through each one's next; [`NO_STMT`] for an empty block.
    Compound {
        first: u32,
        tokens: declare::Span,
    },
    /// An expression statement: the expression's root.
    Expr {
        root: u32,
        tokens: declare::Span,
    },
    /// A declaration among the statements: its record in the declaration table.
    Decl {
        declaration: u32,
        tokens: declare::Span,
    },
    If {
        cond: u32,
        then: u32,
        otherwise: Option<u32>,
        tokens: declare::Span,
    },
    While {
        cond: u32,
        body: u32,
        tokens: declare::Span,
    },
    DoWhile {
        body: u32,
        cond: u32,
        tokens: declare::Span,
    },
    For {
        init: Option<ForInit>,
        cond: Option<u32>,
        step: Option<u32>,
        body: u32,
        tokens: declare::Span,
    },
    Switch {
        cond: u32,
        body: u32,
        tokens: declare::Span,
    },
    Case {
        value: u32,
        body: u32,
        tokens: declare::Span,
    },
    Default {
        body: u32,
        tokens: declare::Span,
    },
    Break(declare::Span),
    Continue(declare::Span),
    Return {
        value: Option<u32>,
        tokens: declare::Span,
    },
    Goto(u64, declare::Span),
    /// A named label and the statement it labels.
    Label(u64, u32, declare::Span),
    /// `;`
    Null(declare::Span),
    /// `asm(...)`, `__asm__(...)` or `__asm(...)`: the template's tokens, the output
    /// and the input operands, each linked in the argument table from its first entry,
    /// the clobbers' tokens, the labels' tokens, and the qualifiers.
    Asm {
        template: declare::Span,
        outputs: Args,
        inputs: Args,
        clobbers: declare::Span,
        labels: declare::Span,
        qualifiers: u8,
        tokens: declare::Span,
    },
}

/// `asm volatile (...)`: the statement's side effects are not to be moved or removed.
pub const ASM_VOLATILE: u8 = 1;
/// `asm inline (...)`: the statement is inlined however large.
pub const ASM_INLINE: u8 = 2;
/// `asm goto (...)`: the statement may jump to one of its labels.
pub const ASM_GOTO: u8 = 4;

/// The initial clause of a `for`: a declaration among the statements, or an expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForInit {
    Decl { declaration: u32, tokens: declare::Span },
    Expr(u32),
}

impl Stmt {
    /// The tokens the statement was read from.
    pub fn tokens(self) -> declare::Span {
        match self {
            Stmt::Compound { tokens, .. }
            | Stmt::Expr { tokens, .. }
            | Stmt::Decl { tokens, .. }
            | Stmt::If { tokens, .. }
            | Stmt::While { tokens, .. }
            | Stmt::DoWhile { tokens, .. }
            | Stmt::For { tokens, .. }
            | Stmt::Switch { tokens, .. }
            | Stmt::Case { tokens, .. }
            | Stmt::Default { tokens, .. }
            | Stmt::Return { tokens, .. }
            | Stmt::Break(tokens)
            | Stmt::Continue(tokens)
            | Stmt::Goto(_, tokens)
            | Stmt::Label(_, _, tokens)
            | Stmt::Null(tokens)
            | Stmt::Asm { tokens, .. } => tokens,
        }
    }
}

/// What went wrong reading a body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BodyError {
    pub kind: BodyErrorKind,
    /// The token the error is at; the body's end when it ran out of tokens.
    pub at: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyErrorKind {
    /// A token that begins no statement where one must.
    UnexpectedToken,
    /// The body's tokens end before the statement is complete.
    CutShort,
    /// A parenthesis, bracket or brace without its partner.
    Unbalanced,
    /// A `case` or `default` outside a `switch`, a `break` or `continue` outside a loop
    /// or a `switch`, or a statement after a label that is none.
    Misplaced,
    /// An expression the expression grammar could not read.
    Expression(ExprErrorKind),
    /// A declaration the declaration grammar could not read.
    Declaration(DeclareErrorKind),
    /// Statements nested deeper than [`MAX_DEPTH`].
    TooDeep,
    /// A context's table has no room for another record.
    OutOfStorage,
    /// An `asm` qualifier written twice.
    DuplicateAsmQualifier,
    /// A function defined inside a function: GNU C's nested functions, which the
    /// reader does not take.
    FunctionDefinition,
}

/// An entry of a body's scope log: a name and what the block open where it was
/// appended binds it to. As the statements are read, a typedef's name is bound to
/// [`Scoped::Typedef`] without a type and an object's to [`Scoped::Object`] without
/// one, which decides whether a name begins a type; the semantic pass binds the types
/// after them, and the last entry of a name is the one in force.
pub type Binding = (u64, Scoped);

/// The tables a body's records are read and typed into, in the order a body's region
/// of memory holds them: the statements with their links, the expressions with their
/// tokens, the arguments of the calls, the scope log with the marks of its open blocks,
/// the records of the block declarations, the declaration grammar's tables in
/// [`declare::Table`]'s order; then what typing a body adds — the typed nodes with the
/// parse nodes they were read from, the typed arguments, the statements' typed operands,
/// the bindings of the scope log, the types, members, parameters and enumerators the
/// body declares, the typed items of its initializers, its sections and its static
/// objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum Records {
    Statements,
    Next,
    Expressions,
    Spans,
    Arguments,
    Bindings,
    Marks,
    Blocks,
    Specifiers,
    Layers,
    Pointers,
    Suffixes,
    Declarators,
    Members,
    Enumerators,
    Params,
    Initializers,
    InitDeclarators,
    Attributes,
    Typed,
    TypedFrom,
    TypedArgs,
    Operands,
    Types,
    TypeMembers,
    TypeParams,
    TypeEnumerators,
    InitializerTypes,
    Sections,
    Statics,
    /// The type each init-declarator of the body's declarations declares, by init-declarator.
    DeclaratorTypes,
}

/// The number of [`Records`].
pub const RECORDS: usize = Records::DeclaratorTypes as usize + 1;

impl Records {
    /// The tables, in the order a region holds them.
    pub const ALL: [Records; RECORDS] = [
        Records::Statements,
        Records::Next,
        Records::Expressions,
        Records::Spans,
        Records::Arguments,
        Records::Bindings,
        Records::Marks,
        Records::Blocks,
        Records::Specifiers,
        Records::Layers,
        Records::Pointers,
        Records::Suffixes,
        Records::Declarators,
        Records::Members,
        Records::Enumerators,
        Records::Params,
        Records::Initializers,
        Records::InitDeclarators,
        Records::Attributes,
        Records::Typed,
        Records::TypedFrom,
        Records::TypedArgs,
        Records::Operands,
        Records::Types,
        Records::TypeMembers,
        Records::TypeParams,
        Records::TypeEnumerators,
        Records::InitializerTypes,
        Records::Sections,
        Records::Statics,
        Records::DeclaratorTypes,
    ];

    /// The size of a record of the table.
    pub fn size(self) -> u32 {
        use crate::sema::{Operands, Typed};
        use crate::types::{Enumerator, Member, Param, Type};
        use declare::{
            Attribute, Declarator, EnumeratorDecl, InitDeclarator, Initializer, Layer, MemberDecl, ParamDecl, Suffix,
        };
        (match self {
            Records::Statements => core::mem::size_of::<Stmt>(),
            Records::Next | Records::Marks | Records::Pointers | Records::TypedFrom | Records::DeclaratorTypes => 4,
            Records::Sections => core::mem::size_of::<declare::Span>(),
            Records::Expressions => core::mem::size_of::<expr::Expr>(),
            Records::Spans => core::mem::size_of::<declare::Span>(),
            Records::Arguments | Records::TypedArgs | Records::InitializerTypes => core::mem::size_of::<expr::Arg>(),
            Records::Bindings => core::mem::size_of::<Binding>(),
            Records::Blocks => core::mem::size_of::<declare::Declaration>(),
            Records::Specifiers => core::mem::size_of::<declare::Specifiers>(),
            Records::Layers => core::mem::size_of::<Layer>(),
            Records::Suffixes => core::mem::size_of::<Suffix>(),
            Records::Declarators => core::mem::size_of::<Declarator>(),
            Records::Members => core::mem::size_of::<MemberDecl>(),
            Records::Enumerators => core::mem::size_of::<EnumeratorDecl>(),
            Records::Params => core::mem::size_of::<ParamDecl>(),
            Records::Initializers => core::mem::size_of::<Initializer>(),
            Records::InitDeclarators => core::mem::size_of::<InitDeclarator>(),
            Records::Attributes => core::mem::size_of::<Attribute>(),
            Records::Typed => core::mem::size_of::<Typed>(),
            Records::Operands => core::mem::size_of::<Operands>(),
            Records::Types => core::mem::size_of::<Type>(),
            Records::TypeMembers => core::mem::size_of::<Member>(),
            Records::TypeParams => core::mem::size_of::<Param>(),
            Records::TypeEnumerators => core::mem::size_of::<Enumerator>(),
            Records::Statics => core::mem::size_of::<Static>(),
        }) as u32
    }

    /// The alignment of a record of the table, which the device's loads and stores keep.
    pub fn align(self) -> u32 {
        use crate::sema::{Operands, Typed};
        use crate::types::{Enumerator, Member, Param, Type};
        use declare::{
            Attribute, Declarator, EnumeratorDecl, InitDeclarator, Initializer, Layer, MemberDecl, ParamDecl, Suffix,
        };
        (match self {
            Records::Statements => core::mem::align_of::<Stmt>(),
            Records::Next | Records::Marks | Records::Pointers | Records::TypedFrom | Records::DeclaratorTypes => {
                core::mem::align_of::<u32>()
            }
            Records::Sections => core::mem::align_of::<declare::Span>(),
            Records::Expressions => core::mem::align_of::<expr::Expr>(),
            Records::Spans => core::mem::align_of::<declare::Span>(),
            Records::Arguments | Records::TypedArgs | Records::InitializerTypes => core::mem::align_of::<expr::Arg>(),
            Records::Bindings => core::mem::align_of::<Binding>(),
            Records::Blocks => core::mem::align_of::<declare::Declaration>(),
            Records::Specifiers => core::mem::align_of::<declare::Specifiers>(),
            Records::Layers => core::mem::align_of::<Layer>(),
            Records::Suffixes => core::mem::align_of::<Suffix>(),
            Records::Declarators => core::mem::align_of::<Declarator>(),
            Records::Members => core::mem::align_of::<MemberDecl>(),
            Records::Enumerators => core::mem::align_of::<EnumeratorDecl>(),
            Records::Params => core::mem::align_of::<ParamDecl>(),
            Records::Initializers => core::mem::align_of::<Initializer>(),
            Records::InitDeclarators => core::mem::align_of::<InitDeclarator>(),
            Records::Attributes => core::mem::align_of::<Attribute>(),
            Records::Typed => core::mem::align_of::<Typed>(),
            Records::Operands => core::mem::align_of::<Operands>(),
            Records::Types => core::mem::align_of::<Type>(),
            Records::TypeMembers => core::mem::align_of::<Member>(),
            Records::TypeParams => core::mem::align_of::<Param>(),
            Records::TypeEnumerators => core::mem::align_of::<Enumerator>(),
            Records::Statics => core::mem::align_of::<Static>(),
        }) as u32
    }

    /// How many records the table holds for a body of `tokens` tokens: one per token,
    /// with two exceptions. The typed nodes and the parse nodes they were read from
    /// take four per token: a parse node is typed by one node and at most three
    /// conversions (a read, a promotion and an arithmetic conversion), and no node is
    /// typed twice. The parse nodes and their tokens take two per token: the grammar
    /// parses an expression once, and the semantic pass parses an initializer's
    /// expression or a statement expression's block into the tree again as it types
    /// it, no token being in both.
    pub fn per_token(self) -> u32 {
        match self {
            Records::Typed | Records::TypedFrom => 4,
            Records::Expressions | Records::Spans => 2,
            _ => 1,
        }
    }
}

/// A `static` object a body declares, as the device's pass records it for the host to
/// write: the host writes its image, which a body's tokens do not bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Static {
    pub name: u64,
    /// The init-declarator that declares it.
    pub declarator: u32,
    /// Its type in the body's tables, as [`crate::sema::Local::ty`] gives it.
    pub ty: crate::types::TypeId,
    /// Its initializer's record in the body's tables, [`declare::NO_NODE`] for none.
    pub initializer: u32,
    /// Its place among the body's static objects in the order of their first use, as
    /// the host's [`crate::sema::Context::uses`] numbers them; [`UNUSED`] when no
    /// expression of the body has read it while the body's scopes were open.
    pub used: u32,
    /// The block that declares it, by order of opening among the body's blocks: the
    /// objects a block declares but no expression reads are numbered after those of
    /// the blocks nested in it, which tells them apart.
    pub block: u32,
}

/// A static object no expression has read.
pub const UNUSED: u32 = u32::MAX;

/// Where each table of a body's region begins, and the region's size. A region is laid
/// out by a body's token count alone, before anything is read: every record is read
/// from at least one token, so a table holds at most [`Records::per_token`] records per
/// token, and a context that needs more reports [`BodyErrorKind::OutOfStorage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// Per table, the byte offset of its first record from the region's start.
    pub offsets: [u32; RECORDS],
    /// The number of tokens the region is laid out for.
    pub tokens: u32,
    pub bytes: u32,
}

/// The alignment of a region's start: that of the most aligned record a table holds.
pub const ALIGN: u32 = 8;

impl Layout {
    /// The layout of the region of a body of `tokens` tokens.
    pub fn of(tokens: u32) -> Self {
        let mut offsets = [0; RECORDS];
        let mut at = 0u64;
        for (table, records) in Records::ALL.iter().enumerate() {
            let align = u64::from(records.align());
            at = (at + align - 1) & !(align - 1);
            offsets[table] = at as u32;
            at += u64::from(records.size()) * u64::from(tokens) * u64::from(records.per_token());
        }
        // The region's size is a multiple of the alignment of every table, so that
        // regions packed one after another each begin aligned.
        at = (at + u64::from(ALIGN) - 1) & !(u64::from(ALIGN) - 1);
        Layout { offsets, tokens, bytes: at as u32 }
    }

    /// The records the table `records` holds.
    pub fn capacity(&self, records: Records) -> u32 {
        self.tokens * records.per_token()
    }

    /// Where a body's packed records begin, table by table: the records each table
    /// holds per `lens`, one table after another, each aligned as its records ask.
    pub fn packed_offsets(lens: &[u32; RECORDS]) -> [u32; RECORDS] {
        let mut offsets = [0; RECORDS];
        let mut at = 0u64;
        for (table, records) in Records::ALL.iter().enumerate() {
            let align = u64::from(records.align());
            offsets[table] = at as u32;
            at += (u64::from(lens[table]) * u64::from(records.size()) + align - 1) & !(align - 1);
        }
        offsets
    }

    /// The bytes a body's packed records take.
    pub fn packed_bytes(lens: &[u32; RECORDS]) -> u32 {
        let offsets = Self::packed_offsets(lens);
        let last = RECORDS - 1;
        let bytes = u64::from(lens[last]) * u64::from(Records::ALL[last].size());
        offsets[last] + bytes as u32
    }

    /// The table of [`Records`] the declaration grammar's `table` is.
    pub fn table(table: declare::Table) -> Records {
        // The declaration grammar's tables follow `Records::Specifiers` in the
        // enumeration, in its order.
        match table {
            declare::Table::Specifiers => Records::Specifiers,
            declare::Table::Layers => Records::Layers,
            declare::Table::Pointers => Records::Pointers,
            declare::Table::Suffixes => Records::Suffixes,
            declare::Table::Declarators => Records::Declarators,
            declare::Table::Members => Records::Members,
            declare::Table::Enumerators => Records::Enumerators,
            declare::Table::Params => Records::Params,
            declare::Table::Initializers => Records::Initializers,
            declare::Table::InitDeclarators => Records::InitDeclarators,
            declare::Table::Attributes => Records::Attributes,
        }
    }
}

/// The arrays the packing kernel reads and writes: each body's records as its
/// lengths say, from its region, into one buffer in the order of the bodies.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct PackParams {
    pub bodies: *const Body,
    pub body_count: u32,
    pub regions: *const u8,
    /// Per body, its [`RECORDS`] lengths, as the reading kernel wrote them.
    pub lens: *const u32,
    /// Per body, where its records begin in `packed`.
    pub packed_at: *const u32,
    pub packed: *mut u8,
}

/// A body the device's kernel reads: its tokens, the braces included, and where its
/// region of memory begins in the kernel's regions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Body {
    pub start: u32,
    pub end: u32,
    pub region: u32,
}

/// What the device's reading and typing of a body came to. [`READ`] when it was read
/// whole and not typed; [`TYPED`] when it was typed without an error; otherwise the
/// error's words: a reading error's as [`BodyError::code`] numbers them, and a typing
/// error's its token alone in `at`, the error itself being the host's to name by typing
/// the body again ([`TYPE_ERROR`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Status {
    pub state: u32,
    pub kind: u32,
    pub nested: u32,
    pub at: u32,
}

impl Status {
    /// A body that was read whole and not typed.
    pub const READ: Status = Status { state: READ, kind: 0, nested: 0, at: 0 };
    /// A body that was typed without an error.
    pub const TYPED: Status = Status { state: TYPED, kind: 0, nested: 0, at: 0 };

    /// A body the typing of which failed with an error of the kind `kind`
    /// ([`crate::sema::SemaErrorKind::code`]) at the token `at`.
    pub const fn type_error(kind: u32, at: u32) -> Status {
        Status { state: TYPE_ERROR, kind, nested: 0, at }
    }

    /// A body the reading of which failed as `error` says.
    pub fn read_error(error: BodyError) -> Status {
        let (kind, nested, at) = error.code();
        Status { state: READ_ERROR, kind, nested, at }
    }
}

/// [`Status::state`] of a body that was read whole.
pub const READ: u32 = 1;
/// [`Status::state`] of a body that was typed without an error.
pub const TYPED: u32 = 2;
/// [`Status::state`] of a body the typing of which failed.
pub const TYPE_ERROR: u32 = 3;
/// [`Status::state`] of a body the reading of which failed.
pub const READ_ERROR: u32 = 0;

/// The arrays the body kernel reads and writes.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct BodyParams {
    pub tokens: *const crate::pp::expand::PpToken,
    pub token_count: u32,
    pub slab: declare::Slab,
    /// The expansion's spelling arena, which the tokens of
    /// [`crate::pp::expand::SPELLING_ARENA`] file read.
    pub arena: *const u8,
    pub bodies: *const Body,
    pub body_count: u32,
    /// The unit's bound tables: the records of its declarations, which come before a
    /// body's own in every index, its types and its names.
    pub unit: *const crate::sema::UnitTables,
    /// Per body, the type of its function ([`crate::sema::type_body`]'s `function`),
    /// read when `typing` is set.
    pub functions: *const crate::types::TypeId,
    /// The most statements and expressions nested in one another a thread types
    /// ([`crate::sema::Context::depth_limit`]): the host sets it by the stack it gives
    /// a thread.
    pub max_depth: u32,
    /// Whether the threads type each body after reading it: [`TYPE`] or [`READ_ONLY`].
    pub typing: u32,
    /// The regions of the bodies, each at its [`Body::region`].
    pub regions: *mut u8,
    /// Per body, [`RECORDS`] lengths: how many records each of its tables holds.
    pub lens: *mut u32,
    pub statuses: *mut Status,
    /// The counter the threads take bodies from.
    pub taken: *mut u32,
}

/// [`BodyParams::typing`]: the threads read each body and type it.
pub const TYPE: u32 = 1;
/// [`BodyParams::typing`]: the threads read each body and do not type it.
pub const READ_ONLY: u32 = 0;

/// An expression kind's number in a body error's code: [`BodyErrorKind::Expression`]'s
/// kind, plus [`EXPRESSION_KINDS`] when it is a declaration's kind.
pub const EXPRESSION_KINDS: u32 = 1000;

/// A declaration kind's number within an expression's, in a body error's code.
pub const DECLARATION_IN_EXPRESSION: u32 = 2000;

impl BodyError {
    /// The error as a device reports it in words: the kind's number ([`BodyErrorKind::code`]),
    /// the number of the kind a kind of the expression or declaration grammar nests, and
    /// the token.
    pub fn code(self) -> (u32, u32, u32) {
        let nested = match self.kind {
            BodyErrorKind::Expression(ExprErrorKind::Declaration(found)) => DECLARATION_IN_EXPRESSION + found.code(),
            BodyErrorKind::Expression(found) => EXPRESSION_KINDS + found.code(),
            BodyErrorKind::Declaration(found) => found.code(),
            _ => 0,
        };
        (self.kind.code(), nested, self.at)
    }

    /// The error of the words a device reported: none when `kind` is not one.
    pub fn from_code(kind: u32, nested: u32, at: u32) -> Option<BodyError> {
        let kind = match kind {
            0 => return None,
            1 => BodyErrorKind::UnexpectedToken,
            2 => BodyErrorKind::CutShort,
            3 => BodyErrorKind::Unbalanced,
            4 => BodyErrorKind::Misplaced,
            5 => {
                let declaration = nested >= DECLARATION_IN_EXPRESSION;
                let number = if declaration { nested - DECLARATION_IN_EXPRESSION } else { nested - EXPRESSION_KINDS };
                let found = if declaration {
                    ExprErrorKind::Declaration(DeclareErrorKind::from_code(number)?)
                } else {
                    ExprErrorKind::from_code(number)?
                };
                BodyErrorKind::Expression(found)
            }
            6 => BodyErrorKind::Declaration(DeclareErrorKind::from_code(nested)?),
            7 => BodyErrorKind::TooDeep,
            8 => BodyErrorKind::OutOfStorage,
            9 => BodyErrorKind::DuplicateAsmQualifier,
            10 => BodyErrorKind::FunctionDefinition,
            _ => return None,
        };
        Some(BodyError { kind, at })
    }
}

impl BodyErrorKind {
    /// The kind's number as a device reports it.
    pub fn code(self) -> u32 {
        match self {
            BodyErrorKind::UnexpectedToken => 1,
            BodyErrorKind::CutShort => 2,
            BodyErrorKind::Unbalanced => 3,
            BodyErrorKind::Misplaced => 4,
            BodyErrorKind::Expression(_) => 5,
            BodyErrorKind::Declaration(_) => 6,
            BodyErrorKind::TooDeep => 7,
            BodyErrorKind::OutOfStorage => 8,
            BodyErrorKind::DuplicateAsmQualifier => 9,
            BodyErrorKind::FunctionDefinition => 10,
        }
    }
}

impl ExprErrorKind {
    /// The kind's number within a body error's code.
    pub fn code(self) -> u32 {
        match self {
            ExprErrorKind::NoOperand => 0,
            ExprErrorKind::CutShort => 1,
            ExprErrorKind::Unbalanced => 2,
            ExprErrorKind::UnexpectedToken => 3,
            ExprErrorKind::Declaration(_) => u32::MAX,
            ExprErrorKind::TooDeep => 4,
            ExprErrorKind::OutOfStorage => 5,
        }
    }

    /// The kind of its number, as [`Self::code`] numbers it.
    pub fn from_code(code: u32) -> Option<ExprErrorKind> {
        Some(match code {
            0 => ExprErrorKind::NoOperand,
            1 => ExprErrorKind::CutShort,
            2 => ExprErrorKind::Unbalanced,
            3 => ExprErrorKind::UnexpectedToken,
            4 => ExprErrorKind::TooDeep,
            5 => ExprErrorKind::OutOfStorage,
            _ => return None,
        })
    }
}

/// The tables the body grammar reads and writes: the expression grammar's context, with
/// a table of statements and one of the block declarations.
pub trait Context: declare::Context + expr::Context {
    /// Appends a statement and returns its index.
    fn push_stmt(&mut self, stmt: Stmt) -> Result<u32, BodyError>;
    /// Makes `next` the statement after `at` in its block.
    fn set_stmt_next(&mut self, at: u32, next: u32) -> Result<(), BodyError>;
    /// Appends a block declaration's record and returns its index.
    fn push_declaration(&mut self, declaration: Declaration) -> Result<u32, BodyError>;
    /// The tokens the statement `at` was read from.
    fn stmt_tokens(&self, at: u32) -> declare::Span;
    /// A block opens: the names its declarations bind are not known outside it.
    fn open_scope(&mut self);
    /// The block closes: the names it bound are forgotten.
    fn close_scope(&mut self);
    /// Every block is closed: a body begins, or begins again after an error.
    fn clear_scopes(&mut self);
}

type Read<T> = Result<T, BodyError>;

/// The statement grammar over the tokens of one function body.
pub struct Parser<'c, C: Context> {
    context: &'c mut C,
    at: u32,
    end: u32,
    depth: u32,
    /// Whether the statement being read is within a `switch`, and within a loop.
    switches: u32,
    loops: u32,
}

impl<'c, C: Context> Parser<'c, C> {
    /// A parser over the tokens `span`, the braces of the body included.
    pub fn new(context: &'c mut C, span: declare::Span) -> Self {
        Parser { context, at: span.start, end: span.end, depth: 0, switches: 0, loops: 0 }
    }

    fn kind(&mut self, at: u32) -> TokenKind {
        if at < self.end { self.context.kind(at) } else { TokenKind::Semicolon }
    }

    fn error(&self, kind: BodyErrorKind, at: u32) -> BodyError {
        BodyError { kind, at: at.min(self.end) }
    }

    fn take(&mut self, kind: TokenKind) -> bool {
        if self.kind(self.at) == kind && self.at < self.end {
            self.at += 1;
            return true;
        }
        false
    }

    /// Takes the token `close`, which must be the parser's; the tokens ending first is
    /// a cut-short.
    fn close(&mut self, close: TokenKind) -> Read<()> {
        if self.at >= self.end {
            return Err(self.error(BodyErrorKind::CutShort, self.at));
        }
        if !self.take(close) {
            return Err(self.error(BodyErrorKind::Unbalanced, self.at));
        }
        Ok(())
    }

    /// Whether the token `at` begins a declaration: a storage class, a type, an
    /// attribute, `_Alignas`, `typedef`, or a typedef's name.
    fn begins_declaration(&mut self, at: u32) -> bool {
        match self.kind(at) {
            TokenKind::Typedef | TokenKind::Extern | TokenKind::Static | TokenKind::Auto | TokenKind::Register => true,
            _ => {
                let mut declarations =
                    declare::Parser::new(&mut *self.context, declare::Span { start: at, end: self.end });
                declarations.begins_type(at)
            }
        }
    }

    /// Reads the body whole: its compound statement, which the parser returns.
    pub fn function(&mut self) -> Read<u32> {
        let body = self.compound()?;
        if self.at < self.end {
            return Err(self.error(BodyErrorKind::UnexpectedToken, self.at));
        }
        Ok(body)
    }

    /// A declaration at the parser's position, read by the declaration grammar; the
    /// parser stands past its `;`.
    fn declaration(&mut self) -> Read<Declaration> {
        let end = self.end;
        let mut declarations = declare::Parser::new(&mut *self.context, declare::Span { start: self.at, end });
        let found = declarations.declaration();
        self.at = declarations.position();
        let found = found.map_err(|found| self.error(BodyErrorKind::Declaration(found.kind), found.at))?;
        // A function defined in the body — GNU C's nested function — would else
        // read as a declaration whose body nothing binds.
        if found.kind == declare::DeclarationKind::Function {
            return Err(self.error(BodyErrorKind::FunctionDefinition, found.body));
        }
        Ok(found)
    }

    /// A compound statement at the parser's position.
    fn compound(&mut self) -> Read<u32> {
        let open = self.at;
        if !self.take(TokenKind::LBrace) {
            return Err(self.error(BodyErrorKind::UnexpectedToken, open));
        }
        self.enter()?;
        self.context.open_scope();
        let mut first = NO_STMT;
        let mut last = NO_STMT;
        while self.at < self.end && self.kind(self.at) != TokenKind::RBrace {
            let statement = self.statement()?;
            if last == NO_STMT {
                first = statement;
            } else {
                self.context.set_stmt_next(last, statement).map_err(|found| self.error(found.kind, found.at))?;
            }
            last = statement;
        }
        self.close(TokenKind::RBrace)?;
        self.leave();
        self.context.close_scope();
        self.context
            .push_stmt(Stmt::Compound { first, tokens: declare::Span { start: open, end: self.at } })
            .map_err(|found| self.error(found.kind, found.at))
    }

    /// A statement at the parser's position.
    fn statement(&mut self) -> Read<u32> {
        let start = self.at;
        if self.depth == MAX_DEPTH {
            return Err(self.error(BodyErrorKind::TooDeep, start));
        }
        if self.kind(start) == TokenKind::LBrace {
            return self.compound();
        }
        if self.begins_declaration(start) {
            let found = self.declaration()?;
            let declaration = self.context.push_declaration(found).map_err(|found| self.error(found.kind, found.at))?;
            let tokens = declare::Span { start, end: self.at };
            return self
                .context
                .push_stmt(Stmt::Decl { declaration, tokens })
                .map_err(|found| self.error(found.kind, found.at));
        }
        if self.kind(start) == TokenKind::Identifier && self.kind(start + 1) == TokenKind::Colon {
            let name = self.context.name(start);
            self.at += 2;
            let labeled = self.statement()?;
            let tokens = declare::Span { start, end: self.stmt_end(labeled) };
            return self
                .context
                .push_stmt(Stmt::Label(name, labeled, tokens))
                .map_err(|found| self.error(found.kind, found.at));
        }
        if matches!(self.kind(start), TokenKind::Case | TokenKind::Default) {
            return self.case();
        }
        let stmt = match self.kind(start) {
            TokenKind::If => return self.if_statement(),
            TokenKind::While => return self.while_statement(),
            TokenKind::Do => return self.do_while(),
            TokenKind::For => return self.for_statement(),
            TokenKind::Switch => return self.switch_statement(),
            TokenKind::Break => {
                if self.switches == 0 && self.loops == 0 {
                    return Err(self.error(BodyErrorKind::Misplaced, start));
                }
                self.at += 1;
                self.close(TokenKind::Semicolon)?;
                Stmt::Break(declare::Span { start, end: self.at })
            }
            TokenKind::Continue => {
                if self.loops == 0 {
                    return Err(self.error(BodyErrorKind::Misplaced, start));
                }
                self.at += 1;
                self.close(TokenKind::Semicolon)?;
                Stmt::Continue(declare::Span { start, end: self.at })
            }
            TokenKind::Return => {
                self.at += 1;
                let value = if self.kind(self.at) == TokenKind::Semicolon {
                    None
                } else {
                    Some(self.expression(TokenKind::Semicolon)?)
                };
                self.close(TokenKind::Semicolon)?;
                Stmt::Return { value, tokens: declare::Span { start, end: self.at } }
            }
            TokenKind::Goto => {
                if self.kind(self.at + 1) != TokenKind::Identifier {
                    return Err(self.error(BodyErrorKind::UnexpectedToken, self.at + 1));
                }
                let name = self.context.name(self.at + 1);
                self.at += 2;
                self.close(TokenKind::Semicolon)?;
                Stmt::Goto(name, declare::Span { start, end: self.at })
            }
            TokenKind::Semicolon => {
                self.at += 1;
                Stmt::Null(declare::Span { start, end: self.at })
            }
            TokenKind::Identifier if matches!(self.context.name(start), ASM | ASM_GNU | ASM_SHORT) => {
                return self.assembly();
            }
            _ => {
                let root = self.expression(TokenKind::Semicolon)?;
                self.close(TokenKind::Semicolon)?;
                Stmt::Expr { root, tokens: declare::Span { start, end: self.at } }
            }
        };
        self.context.push_stmt(stmt).map_err(|found| self.error(found.kind, found.at))
    }

    /// The token after the statement `at`, from its own tokens.
    fn stmt_end(&self, at: u32) -> u32 {
        self.context.stmt_tokens(at).end
    }

    /// Reads an expression up to `stop`, which the parser stands at afterwards.
    fn expression(&mut self, stop: TokenKind) -> Read<u32> {
        let start = self.at;
        // The expression's tokens end at the stop, outside every bracket.
        let mut depth = 0u32;
        let mut at = start;
        while at < self.end {
            match self.kind(at) {
                _ if depth == 0 && self.kind(at) == stop => break,
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => depth += 1,
                TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace => depth = depth.saturating_sub(1),
                _ => {}
            }
            at += 1;
        }
        if depth != 0 || at >= self.end {
            return Err(self.error(BodyErrorKind::CutShort, at));
        }
        let mut expressions = ExprParser::new(&mut *self.context, declare::Span { start, end: at });
        let root =
            expressions.expression().map_err(|found| self.error(BodyErrorKind::Expression(found.kind), found.at))?;
        self.at = at;
        Ok(root)
    }

    /// The balanced parenthesis group at the parser's position, and the expression in it.
    fn parenthesized(&mut self) -> Read<u32> {
        if !self.take(TokenKind::LParen) {
            return Err(self.error(BodyErrorKind::Unbalanced, self.at));
        }
        let root = self.expression(TokenKind::RParen)?;
        self.close(TokenKind::RParen)?;
        Ok(root)
    }

    fn if_statement(&mut self) -> Read<u32> {
        let start = self.at;
        self.at += 1;
        let cond = self.parenthesized()?;
        let then = self.statement()?;
        let otherwise = if self.take(TokenKind::Else) { Some(self.statement()?) } else { None };
        let end = otherwise.map_or_else(|| self.stmt_end(then), |statement| self.stmt_end(statement));
        self.context
            .push_stmt(Stmt::If { cond, then, otherwise, tokens: declare::Span { start, end } })
            .map_err(|found| self.error(found.kind, found.at))
    }

    fn while_statement(&mut self) -> Read<u32> {
        let start = self.at;
        self.at += 1;
        let cond = self.parenthesized()?;
        self.enter_loop();
        let body = self.statement()?;
        self.leave_loop();
        let end = self.stmt_end(body);
        self.context
            .push_stmt(Stmt::While { cond, body, tokens: declare::Span { start, end } })
            .map_err(|found| self.error(found.kind, found.at))
    }

    fn do_while(&mut self) -> Read<u32> {
        let start = self.at;
        self.at += 1;
        self.enter_loop();
        let body = self.statement()?;
        self.leave_loop();
        if self.kind(self.at) != TokenKind::While {
            return Err(self.error(BodyErrorKind::UnexpectedToken, self.at));
        }
        self.at += 1;
        let cond = self.parenthesized()?;
        self.close(TokenKind::Semicolon)?;
        self.context
            .push_stmt(Stmt::DoWhile { body, cond, tokens: declare::Span { start, end: self.at } })
            .map_err(|found| self.error(found.kind, found.at))
    }

    fn for_statement(&mut self) -> Read<u32> {
        let start = self.at;
        self.at += 1;
        if !self.take(TokenKind::LParen) {
            return Err(self.error(BodyErrorKind::Unbalanced, self.at));
        }
        // The initial clause: a declaration (which reads its own `;`), an expression
        // and `;`, or `;` alone. A declaration opens the scope of the whole `for`,
        // which its condition, step and body see.
        let init = if self.kind(self.at) == TokenKind::Semicolon {
            self.close(TokenKind::Semicolon)?;
            None
        } else if self.begins_declaration(self.at) {
            self.context.open_scope();
            let start = self.at;
            let found = self.declaration()?;
            let declaration = self.context.push_declaration(found).map_err(|found| self.error(found.kind, found.at))?;
            Some(ForInit::Decl { declaration, tokens: declare::Span { start, end: self.at } })
        } else {
            let init = self.expression(TokenKind::Semicolon)?;
            self.close(TokenKind::Semicolon)?;
            Some(ForInit::Expr(init))
        };
        let cond = if self.kind(self.at) == TokenKind::Semicolon {
            None
        } else {
            Some(self.expression(TokenKind::Semicolon)?)
        };
        self.close(TokenKind::Semicolon)?;
        let step =
            if self.kind(self.at) == TokenKind::RParen { None } else { Some(self.expression(TokenKind::RParen)?) };
        self.close(TokenKind::RParen)?;
        self.enter_loop();
        let body = self.statement()?;
        self.leave_loop();
        if matches!(init, Some(ForInit::Decl { .. })) {
            self.context.close_scope();
        }
        let end = self.stmt_end(body);
        self.context
            .push_stmt(Stmt::For { init, cond, step, body, tokens: declare::Span { start, end } })
            .map_err(|found| self.error(found.kind, found.at))
    }

    fn switch_statement(&mut self) -> Read<u32> {
        let start = self.at;
        self.at += 1;
        let cond = self.parenthesized()?;
        self.switches += 1;
        let body = self.statement()?;
        self.switches -= 1;
        let end = self.stmt_end(body);
        self.context
            .push_stmt(Stmt::Switch { cond, body, tokens: declare::Span { start, end } })
            .map_err(|found| self.error(found.kind, found.at))
    }

    fn case(&mut self) -> Read<u32> {
        let start = self.at;
        if self.switches == 0 {
            return Err(self.error(BodyErrorKind::Misplaced, start));
        }
        let stmt = if self.take(TokenKind::Case) {
            let value = self.expression(TokenKind::Colon)?;
            self.close(TokenKind::Colon)?;
            let body = self.statement()?;
            let end = self.stmt_end(body);
            Stmt::Case { value, body, tokens: declare::Span { start, end } }
        } else {
            self.at += 1;
            self.close(TokenKind::Colon)?;
            let body = self.statement()?;
            let end = self.stmt_end(body);
            Stmt::Default { body, tokens: declare::Span { start, end } }
        };
        self.context.push_stmt(stmt).map_err(|found| self.error(found.kind, found.at))
    }

    /// `asm(...)`, `__asm__(...)` or `__asm(...)`: the qualifiers, then in the
    /// parentheses the template, the output operands, the input operands, the clobbers
    /// and the labels, each list after a colon.
    fn assembly(&mut self) -> Read<u32> {
        let start = self.at;
        self.at += 1;
        let mut qualifiers = 0u8;
        self.assembly_qualifiers(&mut qualifiers)?;
        if !self.take(TokenKind::LParen) {
            return Err(self.error(BodyErrorKind::Unbalanced, self.at));
        }
        let template = self.strings()?;
        let outputs = if self.take(TokenKind::Colon) { self.operands()? } else { Args { first: NO_ARG, count: 0 } };
        let inputs = if self.take(TokenKind::Colon) { self.operands()? } else { Args { first: NO_ARG, count: 0 } };
        let clobbers = if self.take(TokenKind::Colon) { self.strings_list()? } else { declare::Span::NONE };
        // The labels are the fourth list, which only `asm goto` has.
        let labels = if self.take(TokenKind::Colon) {
            if qualifiers & ASM_GOTO == 0 {
                return Err(self.error(BodyErrorKind::UnexpectedToken, self.at - 1));
            }
            self.labels()?
        } else {
            // A `goto` has its labels' colon, though it names one label at the least.
            if qualifiers & ASM_GOTO != 0 {
                return Err(self.error(BodyErrorKind::UnexpectedToken, self.at));
            }
            declare::Span::NONE
        };
        self.close(TokenKind::RParen)?;
        self.close(TokenKind::Semicolon)?;
        let stmt = Stmt::Asm {
            template,
            outputs,
            inputs,
            clobbers,
            labels,
            qualifiers,
            tokens: declare::Span { start, end: self.at },
        };
        self.context.push_stmt(stmt).map_err(|found| self.error(found.kind, found.at))
    }

    /// The qualifiers of an `asm` statement from the parser's position, set in
    /// `qualifiers`; their GNU spellings are identifiers, not keywords. A qualifier
    /// twice is an error.
    fn assembly_qualifiers(&mut self, qualifiers: &mut u8) -> Read<()> {
        loop {
            let at = self.at;
            let flag = match self.kind(at) {
                TokenKind::Volatile => ASM_VOLATILE,
                TokenKind::Inline => ASM_INLINE,
                TokenKind::Goto => ASM_GOTO,
                TokenKind::Identifier => match self.context.name(at) {
                    VOLATILE_GNU | VOLATILE_GNU2 => ASM_VOLATILE,
                    INLINE_GNU | INLINE_GNU2 => ASM_INLINE,
                    _ => break,
                },
                _ => break,
            };
            if *qualifiers & flag != 0 {
                return Err(self.error(BodyErrorKind::DuplicateAsmQualifier, at));
            }
            *qualifiers |= flag;
            self.at += 1;
        }
        Ok(())
    }

    /// One or more string literals, which concatenate, from the parser's position.
    fn strings(&mut self) -> Read<declare::Span> {
        let start = self.at;
        while self.kind(self.at) == TokenKind::StringLiteral {
            self.at += 1;
        }
        if self.at == start {
            return Err(self.error(BodyErrorKind::UnexpectedToken, start));
        }
        Ok(declare::Span { start, end: self.at })
    }

    /// The clobbers: string literals separated by commas, their tokens; none when the
    /// list is empty.
    fn strings_list(&mut self) -> Read<declare::Span> {
        let start = self.at;
        if self.kind(self.at) != TokenKind::StringLiteral {
            return Ok(declare::Span { start, end: start });
        }
        loop {
            self.strings()?;
            if !self.take(TokenKind::Comma) {
                break;
            }
        }
        Ok(declare::Span { start, end: self.at })
    }

    /// The labels of an `asm goto`: names separated by commas, their tokens.
    fn labels(&mut self) -> Read<declare::Span> {
        let start = self.at;
        loop {
            if self.kind(self.at) != TokenKind::Identifier {
                return Err(self.error(BodyErrorKind::UnexpectedToken, self.at));
            }
            self.at += 1;
            if !self.take(TokenKind::Comma) {
                break;
            }
        }
        Ok(declare::Span { start, end: self.at })
    }

    /// The operands of one list: a symbolic name, its constraint as string literals,
    /// and the expression in parentheses. Each is a node linked in the argument table;
    /// the list's first entry and its length are returned, empty when the list is.
    fn operands(&mut self) -> Read<Args> {
        let mut first = NO_ARG;
        let mut last = NO_ARG;
        let mut count = 0u32;
        while self.kind(self.at) == TokenKind::LBracket || self.kind(self.at) == TokenKind::StringLiteral {
            let start = self.at;
            let name = if self.take(TokenKind::LBracket) {
                let name = self.at;
                if self.kind(self.at) != TokenKind::Identifier {
                    return Err(self.error(BodyErrorKind::UnexpectedToken, name));
                }
                self.at += 1;
                self.close(TokenKind::RBracket)?;
                name
            } else {
                declare::NO_NODE
            };
            let constraint = self.strings()?;
            self.close(TokenKind::LParen)?;
            let expression = self.expression(TokenKind::RParen)?;
            self.close(TokenKind::RParen)?;
            let node = self
                .context
                .push_expr(
                    expr::Expr::AsmOperand { name, constraint, expression },
                    declare::Span { start, end: self.at },
                )
                .map_err(|found| self.error(BodyErrorKind::Expression(found.kind), found.at))?;
            last = self
                .context
                .push_arg(node, last)
                .map_err(|found| self.error(BodyErrorKind::Expression(found.kind), found.at))?;
            if first == NO_ARG {
                first = last;
            }
            count += 1;
            if !self.take(TokenKind::Comma) {
                break;
            }
        }
        Ok(Args { first, count })
    }

    fn enter(&mut self) -> Read<()> {
        if self.depth == MAX_DEPTH {
            return Err(self.error(BodyErrorKind::TooDeep, self.at));
        }
        self.depth += 1;
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    fn enter_loop(&mut self) {
        self.loops += 1;
    }

    fn leave_loop(&mut self) {
        self.loops -= 1;
    }
}

#[cfg(test)]
extern crate std;

#[cfg(test)]
mod layout_tests {
    use super::{ALIGN, Layout, RECORDS, Records};

    #[test]
    fn every_table_starts_aligned_whatever_the_body_and_its_place() {
        for records in Records::ALL {
            assert!(records.align() <= ALIGN, "{records:?} is aligned beyond a region's start");
            assert!(records.size() % records.align() == 0, "{records:?} has a size its alignment does not divide");
        }
        let mut packed = 0u64;
        for tokens in [1, 2, 3, 5, 17, 64, 1000, 6000] {
            let layout = Layout::of(tokens);
            assert_eq!(layout.bytes % ALIGN, 0, "{tokens} tokens");
            for (table, records) in Records::ALL.iter().enumerate() {
                let start = packed + u64::from(layout.offsets[table]);
                assert_eq!(start % u64::from(records.align()), 0, "{records:?} of a body of {tokens} tokens");
            }
            packed += u64::from(layout.bytes);
        }
        assert_eq!(Layout::of(0).bytes, 0);
    }

    #[test]
    fn a_regions_tables_do_not_overlap() {
        let layout = Layout::of(100);
        let mut end = 0u32;
        for (table, records) in Records::ALL.iter().enumerate() {
            assert!(layout.offsets[table] >= end, "{records:?} begins within the table before it");
            end = layout.offsets[table] + records.size() * layout.capacity(*records);
        }
        assert_eq!(layout.bytes, end);
        assert_eq!(RECORDS, Records::ALL.len());
    }
}
