//! The types of a function body: a pass over the statements and expressions a body
//! read into (`hearth_abi::body`, `hearth_abi::expr`) that gives every expression its
//! type and makes every conversion C applies a node of its own.
//!
//! The pass builds a typed tree beside the parse tree: a typed node ([`Typed`]) carries
//! its type, whether it is an lvalue, the parse node it was read from and its kind with
//! its operands re-indexed into the typed tree. Where C converts an operand — the
//! lvalue conversion, the decay of an array or a function designator to a pointer, the
//! integer promotions, the usual arithmetic conversions, the conversions of an
//! assignment, an argument or a `return` — the pass inserts an [`Expr::Convert`] node
//! over the operand, so that nothing in the typed tree is implicit. The statements keep
//! their places; the typed operands of each statement are kept beside them
//! ([`Operands`]).
//!
//! The bindings of the body are a log the context keeps: a name means its last entry,
//! and a block's end truncates the log to where the block began. The log holds the
//! objects, typedefs, enumerators and tags a block declares ([`Scoped`]); the tables'
//! own lookups see the log first, so the declaration grammar resolves a block's
//! typedefs and tags through it as the unit's pass resolves the unit's.
//!
//! What does not type is reported: an operand of the wrong kind, an assignment to
//! something that is not a modifiable lvalue, a name that is not bound, a conversion
//! that does not exist, a call that does not match its prototype.

use crate::TokenKind;
use crate::bind::{self, BindErrorKind, Scope, SymbolKind, Tables, unqualified};
use crate::body::{self, ForInit, Stmt};
use crate::declare::{self, Declaration, Initializer, NO_NAME, NO_NODE, Span};
use crate::expr::{self, Arg, Args, Binary, Convert, Expr, NO_ARG, Unary, Value};
use crate::pp::expand::{NameHasher, name_hash};
use core::cmp::Ordering;

use crate::types::{self, NO_TYPE, Type, TypeId, TypeKind};

/// The most statements and expressions nested in one another a body may hold.
pub const MAX_DEPTH: u32 = 1024;

/// Set in [`Local::storage`] for an object declared `register`.
pub const REGISTER: u8 = 1 << 6;

/// A name's binding in a function body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Local {
    pub ty: TypeId,
    /// The `STATIC`, `EXTERN` and `REGISTER` flags of `hearth_abi::declare`.
    pub storage: u8,
    /// The initializer's record in the initializer table, for an object the body
    /// initializes; [`NO_NODE`] for none.
    pub initializer: u32,
    /// The init-declarator that declares the object in the body; [`NO_NODE`] for a
    /// parameter.
    pub declarator: u32,
}

/// An entry of a body's scope log: what a block declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scoped {
    /// An object or a function of the block.
    Object(Local),
    /// A typedef the block declares, and its type; [`NO_TYPE`] while the grammar has
    /// read its name but not yet its declaration.
    Typedef(TypeId),
    /// A tag the block declares, and its type.
    Tag(TypeId),
    /// The value of an enumerator the block declares, whose type is the value's kind,
    /// and the enumerator's index in the enumerator table ([[`NO_BINDING`]] when the
    /// binding is not a body's).
    Constant(Value, u32),
}

/// The binding of a typed node that is not an identifier, or one that names a symbol
/// of the unit: a function, an enumerator of the file scope or an object declared
/// `extern` in a body, each by its identifier.
pub const NO_BINDING: u32 = u32::MAX;
/// With a parameter's number: the binding of a typed node that names a parameter.
pub const PARAMETER: u32 = 1 << 31;
/// With an enumerator's index in the enumerator table: the binding of a typed node that
/// names an enumerator a block declares.
pub const ENUMERATOR: u32 = 1 << 30;
/// With an initializer's index in the initializer table: the binding of a typed node of
/// a compound literal, whose typed items are its value's.
pub const INITIALIZER: u32 = 1 << 29;
/// With a body's static object's declarator: the binding of a typed node that names a
/// `static` object a block declares. It is a symbol of the unit, not a place in the
/// frame, under the private name the object file gives it, which its declarator tells
/// from the other bodies' objects of the same name.
pub const STATIC_OBJECT: u32 = 1 << 28;
/// With a string constant's index in the unit's string table: the binding of a typed
/// node that names the enclosing function, as `__func__` does (C 6.4.2.2) and as GCC's
/// `__FUNCTION__` and `__PRETTY_FUNCTION__` do: a `const` array of the characters of
/// its spelling, an lvalue in the unit's constants.
pub const FUNCTION_NAME: u32 = 1 << 27;
/// A string constant of the unit naming the enclosing function ([`Context::function_string`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FunctionString {
    /// Its bytes, the zero after them not counted.
    pub len: u32,
    /// Its index in the unit's string constants.
    pub index: u32,
}

/// The flags a binding's high bits carry; what remains is the index they qualify.
pub const BINDING_FLAGS: u32 = PARAMETER | ENUMERATOR | INITIALIZER | STATIC_OBJECT | FUNCTION_NAME;

/// A typed expression node: its type, whether it is an lvalue, its kind with its
/// operands in the typed tree, and, for a statement expression, the compound statement
/// that is its statements ([`body::NO_STMT`] for every other node).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Typed {
    pub ty: TypeId,
    pub lvalue: bool,
    pub node: Expr,
    pub block: u32,
    /// What an identifier names, as the pass bound it: the init-declarator of the
    /// object in the body, [`PARAMETER`] with a parameter's number, [`ENUMERATOR`] with
    /// an enumerator's index, [`STATIC_OBJECT`] with a body's static object's
    /// init-declarator; the byte offset for an `offsetof` node, the size or the
    /// alignment for a `sizeof` or an `_Alignof` of a type; [`NO_BINDING`] for every
    /// other node, for an identifier that names a symbol of the unit (a function, an
    /// object declared `extern`, an enumerator of the file scope), and for a variably
    /// modified type's `sizeof`.
    pub binding: u32,
}

/// The typed operands of a statement, in the order its parse node names them: the
/// expression of an expression statement; the condition of an `if`, a `while`, a
/// `do` or a `switch`; the initial expression, the condition and the step of a `for`;
/// the value of a `case` or a `return`; the value of a statement expression's block.
/// [`NO_NODE`] for a place the statement has not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Operands {
    pub first: u32,
    pub second: u32,
    pub third: u32,
}

impl Operands {
    /// No operand.
    pub const NONE: Operands = Operands { first: NO_NODE, second: NO_NODE, third: NO_NODE };

    /// One operand.
    pub const fn one(first: u32) -> Operands {
        Operands { first, ..Operands::NONE }
    }
}

/// What went wrong typing a body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemaError {
    pub kind: SemaErrorKind,
    /// The token the error is at.
    pub at: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SemaErrorKind {
    /// A name that no declaration binds.
    Unbound(u64),
    /// A typedef's name used where a value is wanted.
    TypeNameAsValue(u64),
    /// Something that is not an lvalue where one must be: the operand of `&`, of an
    /// assignment or of `++`.
    NotAnLvalue,
    /// The address of an object declared `register`, which cannot be taken.
    AddressOfRegister,
    /// An lvalue of a `const` type, an array, a function or an incomplete type where a
    /// modifiable lvalue must be.
    NotModifiable,
    /// A value of a structure, union or `void` type where a scalar must be.
    NotScalar,
    /// A value of a floating-point type where an integer must be.
    NotInteger,
    /// An operand of a type the construct does not take.
    WrongOperand(&'static str),
    /// Two operands of types that do not go together.
    IncompatibleOperands,
    /// A conversion the language does not have: a floating-point value to a pointer,
    /// an integer that is not a null pointer constant to a pointer, a pointer to a
    /// floating-point type, or a structure to a different one.
    BadConversion,
    /// A call of something that is not a function, or arguments that do not match a
    /// prototype.
    BadCall(&'static str),
    /// A `return` of a value the function does not return, or without one it does.
    BadReturn,
    /// A `goto` to a label the body does not have.
    UnknownLabel(u64),
    /// A `case` whose value is not an integer constant expression.
    BadCase,
    /// A constant whose spelling does not read.
    MalformedConstant,
    /// A declaration of the body the binding pass could not bind.
    Declaration(BindErrorKind),
    /// The statements of a statement expression, which the grammar could not read.
    Statement(body::BodyErrorKind),
    /// A string literal that does not read.
    String(expr::StringError),
    /// An initializer's expression the grammar could not read.
    Expression(expr::ExprErrorKind),
    /// The initializer of a `static` object of the body, which the writer could not read.
    Initializer(crate::init::InitErrorKind),
    /// A construct the pass does not type yet.
    Unsupported(&'static str),
    /// Statements and expressions nested deeper than [`MAX_DEPTH`].
    TooDeep,
    /// A table has no room for another record.
    OutOfStorage,
    /// An `asm` output operand whose constraint does not begin with `=` or `+`, or has
    /// one of them again after its first byte.
    AsmOutputConstraint,
    /// An `asm` input operand whose constraint has `=` or `+`.
    AsmInputConstraint,
    /// An `asm` output operand that is read-only.
    AsmReadOnlyOutput,
    /// An `asm` input operand whose constraint is memory alone and whose expression
    /// has no address.
    AsmInputNotAddressable,
    /// Two `asm` operands of one statement with the same symbolic name.
    AsmDuplicateOperand(u64),
    /// A name the template of an `asm` statement refers to, which no operand has.
    AsmUnknownOperand(u64),
    /// A template's `%[name` whose `]` does not come.
    AsmUnterminatedName,
    /// A variably modified object with an initializer that is not empty.
    VlaInitialized,
    /// A variably modified object of static storage duration or external linkage.
    VlaStorage,
}

type Typed_<T> = Result<T, SemaError>;

impl SemaErrorKind {
    /// The kind's number, as a device reports it in a body's status; the payload of
    /// a kind that has one is not reported, the host naming the error by typing the
    /// body again.
    pub const fn code(self) -> u32 {
        match self {
            SemaErrorKind::Unbound(_) => 1,
            SemaErrorKind::TypeNameAsValue(_) => 2,
            SemaErrorKind::NotAnLvalue => 3,
            SemaErrorKind::AddressOfRegister => 4,
            SemaErrorKind::NotModifiable => 5,
            SemaErrorKind::NotScalar => 6,
            SemaErrorKind::NotInteger => 7,
            SemaErrorKind::WrongOperand(_) => 8,
            SemaErrorKind::IncompatibleOperands => 9,
            SemaErrorKind::BadConversion => 10,
            SemaErrorKind::BadCall(_) => 11,
            SemaErrorKind::BadReturn => 12,
            SemaErrorKind::UnknownLabel(_) => 13,
            SemaErrorKind::BadCase => 14,
            SemaErrorKind::MalformedConstant => 15,
            SemaErrorKind::Declaration(_) => 16,
            SemaErrorKind::Statement(_) => 17,
            SemaErrorKind::String(_) => 18,
            SemaErrorKind::Expression(_) => 19,
            SemaErrorKind::Initializer(_) => 20,
            SemaErrorKind::Unsupported(_) => 21,
            SemaErrorKind::TooDeep => 22,
            SemaErrorKind::OutOfStorage => 23,
            SemaErrorKind::AsmOutputConstraint => 24,
            SemaErrorKind::AsmInputConstraint => 25,
            SemaErrorKind::AsmReadOnlyOutput => 26,
            SemaErrorKind::AsmInputNotAddressable => 27,
            SemaErrorKind::AsmDuplicateOperand(_) => 28,
            SemaErrorKind::AsmUnknownOperand(_) => 29,
            SemaErrorKind::AsmUnterminatedName => 30,
            SemaErrorKind::VlaInitialized => 31,
            SemaErrorKind::VlaStorage => 32,
        }
    }
}

/// The unit's bound tables as the device reads them: the host's, uploaded. The records
/// of the declarations the body's grammar reads are the body's own, in its region, and
/// come after these in the index space: an index below a count names the unit's record,
/// above it the body's.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct UnitTables {
    pub declarations: *const Declaration,
    pub declaration_count: u32,
    pub specifiers: *const declare::Specifiers,
    pub specifier_count: u32,
    pub layers: *const declare::Layer,
    pub layer_count: u32,
    pub pointers: *const u32,
    pub pointer_count: u32,
    pub suffixes: *const declare::Suffix,
    pub suffix_count: u32,
    pub declarators: *const declare::Declarator,
    pub declarator_count: u32,
    pub member_decls: *const declare::MemberDecl,
    pub member_decl_count: u32,
    pub enumerator_decls: *const declare::EnumeratorDecl,
    pub enumerator_decl_count: u32,
    pub param_decls: *const declare::ParamDecl,
    pub param_decl_count: u32,
    pub initializers: *const declare::Initializer,
    pub initializer_count: u32,
    pub init_declarators: *const declare::InitDeclarator,
    pub init_declarator_count: u32,
    pub attributes: *const declare::Attribute,
    pub attribute_count: u32,
    /// The types, members, parameters and enumerators the binding pass bound.
    pub types: *const Type,
    pub type_count: u32,
    pub members: *const types::Member,
    pub member_count: u32,
    pub params: *const types::Param,
    pub param_count: u32,
    pub enumerators: *const types::Enumerator,
    pub enumerator_count: u32,
    pub symbols: *const bind::Symbol,
    /// The names the unit binds, each an open-addressed table.
    pub typedef_types: bind::Names<TypeId>,
    pub tags: bind::Names<TypeId>,
    pub constants: bind::Names<Value>,
    pub symbol_at: bind::Names<u32>,
}

/// The tables the pass reads and writes: the binding pass's tables, the body's, a
/// typed-node table with its arguments and the statements' typed operands, and the log
/// of the body's bindings.
pub trait Context: Tables + body::Context {
    /// Appends a typed node read from the parse node `from`; [`None`] without room.
    fn push_typed(&mut self, from: u32, typed: Typed) -> Option<u32>;
    fn typed(&self, index: u32) -> Typed;
    /// The parse node the typed node `index` was read from.
    fn typed_from(&self, index: u32) -> u32;
    /// Appends the typed argument `node` after the argument `after` of its call or
    /// initializer ([`expr::NO_ARG`] for the first) and returns its index; [`None`]
    /// without room. As the parse table's, the entries are linked: a call nested in an
    /// argument or an item appends entries of its own between them.
    fn push_typed_arg(&mut self, node: u32, after: u32) -> Option<u32>;
    fn typed_arg(&self, index: u32) -> Arg;
    /// Makes the typed argument `after` lead to `next`.
    fn link_typed_arg(&mut self, after: u32, next: u32);
    /// Sets the typed operands of the statement `at`.
    fn set_operands(&mut self, at: u32, operands: Operands);
    /// The typed operands of the statement `at`, as set or [`Operands::NONE`].
    fn operands(&self, at: u32) -> Operands;
    /// The most statements and expressions nested in one another the pass types over
    /// these tables, beyond which it stops with [`SemaErrorKind::TooDeep`]: the host's
    /// tables take [`MAX_DEPTH`]; a device thread's stack is bounded, and its tables
    /// take the depth that stack holds.
    fn depth_limit(&self) -> u32 {
        MAX_DEPTH
    }
    /// The tokens the parse node `index` was read from.
    fn expr_tokens(&self, index: u32) -> Span;
    /// The record of the block declaration `index`, as [`body::Context::push_declaration`]
    /// kept it.
    fn body_declaration(&self, index: u32) -> Declaration;
    fn stmt(&self, index: u32) -> Stmt;
    /// The statement after `index` in its block.
    fn next_stmt(&self, index: u32) -> u32;
    /// Appends a binding to the log of the body's bindings.
    fn bind_scoped(&mut self, name: u64, scoped: Scoped);
    /// The last binding of `name` in the log that is not a tag's.
    fn scoped(&self, name: u64) -> Option<Scoped>;
    /// Reads the compound statement of the tokens `span` into the statement table and
    /// returns it: a statement expression's statements, read as the pass reaches them.
    fn read_block(&mut self, span: Span) -> Result<u32, body::BodyError>;
    /// Reads the expression of the tokens `span` into the parse tree and returns its root.
    fn read_expression(&mut self, span: Span) -> Result<u32, expr::ExprError>;
    /// Sets the typed arguments of the initializer `initializer`: the converted value of
    /// one that is not braced, the values of the items of one that is, linked in order.
    fn set_initializer_types(&mut self, initializer: u32, args: Args);
    /// The typed arguments of the initializer `initializer`: none recorded as an empty
    /// list.
    fn initializer_types(&self, initializer: u32) -> Args;
    /// Records the type the init-declarator `at` declares, an object's or a typedef's.
    fn set_declarator_type(&mut self, at: u32, ty: TypeId);
    /// The type the init-declarator `at` declares; [`NO_TYPE`] when none was recorded.
    fn declarator_type(&self, at: u32) -> TypeId;
    /// Writes the initializer `initializer` of the `static` object `name` of the body
    /// declared as `local`, whose scope is open: its image, as the unit's static
    /// initializers are written.
    fn static_object(&mut self, name: u64, local: Local, initializer: u32) -> Result<(), crate::init::InitError>;
    /// Records that the `static` object of the body the init-declarator `declarator`
    /// declares is used, the first time it is: the uses of a unit are numbered as the
    /// pass reaches them, which is the order the objects' private names follow.
    fn static_used(&mut self, declarator: u32);
    /// The number of uses recorded so far.
    fn uses(&self) -> u32;
    /// Makes the use of the `static` object of the body the init-declarator
    /// `declarator` declares the latest of those recorded since the use `since`: an
    /// assignment stores into its left object after its right operand is read, an
    /// index is read before the array it indexes, a call names the address of an
    /// object after its other arguments. A use recorded before `since`, or none, is
    /// left as it is.
    fn static_used_last(&mut self, declarator: u32, since: u32);
    /// Whether a call may name a function nothing declares, as the gnu modes and
    /// C90's implicit function declarations do.
    fn implicit_functions(&self) -> bool;
    /// Declares the function `name`, which nothing declares, as `int name()`: the
    /// implicit declaration a call at the token `at` makes; its type, or [`None`]
    /// when the tables have no room for it.
    fn implicit_function(&mut self, name: u64, at: u32) -> Option<TypeId>;
    /// Appends the name of the function whose body the pass types to the unit's string
    /// constants — the one `__func__` names (C 6.4.2.2), as GCC's `__FUNCTION__` and
    /// `__PRETTY_FUNCTION__` name it too — and returns its length in bytes and its
    /// index; [`None`] outside a function's body, where the identifiers are undeclared,
    /// or without room.
    fn function_string(&mut self) -> Option<FunctionString>;
}

/// Types the body `body`, a compound statement, of the function of type `function`:
/// every expression of every statement, resolving names through the body's scopes and
/// the unit's bindings. The parameters are bound in the body's outermost scope, as C
/// declares them, which is open while the body is typed and closed after it.
pub fn type_body<T: Context>(tables: &mut T, function: TypeId, body: u32) -> Result<(), SemaError> {
    let function = tables.ty(function);
    let mut pass = Pass {
        returns: function.target,
        switch: NO_TYPE,
        root: body,
        depth: 0,
        limit: tables.depth_limit(),
        discarded: 0,
        unevaluated: 0,
    };
    tables.clear_scopes();
    for index in function.record..function.record + function.record_len {
        let param = tables.param(index);
        if param.name != NO_NAME {
            tables.bind_scoped(
                param.name,
                Scoped::Object(Local { ty: param.ty, storage: 0, initializer: NO_NODE, declarator: PARAMETER | index }),
            );
        }
    }
    let Stmt::Compound { first, .. } = tables.stmt(body) else {
        return Err(SemaError {
            kind: SemaErrorKind::Unsupported("a body that is not a block"),
            at: tables.stmt_tokens(body).start,
        });
    };
    tables.open_scope();
    let found = block(&mut pass, tables, first);
    tables.close_scope();
    found
}

/// The type of the expression `root` as written, for a `sizeof` or an `_Alignof` of
/// it in a constant expression: the expression is typed as a body's would be, with the
/// scopes open at the time, and keeps the type it has before any conversion.
pub fn type_expression<T: Context>(tables: &mut T, root: u32) -> Result<TypeId, SemaError> {
    let mut pass = Pass {
        returns: TypeKind::Void as TypeId,
        switch: NO_TYPE,
        root: body::NO_STMT,
        depth: 0,
        limit: tables.depth_limit(),
        discarded: 0,
        unevaluated: 0,
    };
    let value = expression(&mut pass, tables, root)?;
    Ok(value.ty)
}

/// The size in bytes of the type of the expression `root`, and its alignment, for a
/// `sizeof` or an `_Alignof` of an expression; [`None`] where the expression has no type
/// the pass finds.
pub fn expression_size<T: Context>(tables: &mut T, root: u32) -> Option<(u64, u32)> {
    let typed = type_expression(tables, root).ok()?;
    let ty = tables.ty(typed);
    // The size of a variably modified type is computed where the object is declared.
    (!ty.is_variable() && ty.size != 0).then_some((ty.size, ty.align))
}

/// An expression as typed so far: its typed node, the parse node it was read from, its
/// type and whether it is an lvalue.
#[derive(Debug, Clone, Copy)]
struct Val {
    node: u32,
    from: u32,
    ty: TypeId,
    lvalue: bool,
}

/// Types the statements and expressions of a function body over the tables.
struct Pass {
    /// The type the function returns.
    returns: TypeId,
    /// The promoted type of the operand of the `switch` whose body is being typed.
    switch: TypeId,
    /// The body's compound statement, where a label is looked for.
    root: u32,
    depth: u32,
    /// The most statements and expressions nested in one another ([`Context::depth_limit`]).
    limit: u32,
    /// How many expressions whose value is discarded the pass is within: a statement's
    /// expression or the left operand of a comma. Their reads are no use of an object,
    /// as the statement is dropped when nothing in it has a side effect.
    discarded: u32,
    /// How many operands not evaluated the pass is within, as `sizeof` takes.
    unevaluated: u32,
}

impl Pass {
    fn error(&self, kind: SemaErrorKind, at: u32) -> SemaError {
        SemaError { kind, at }
    }
}

/// Types the statements of a block from `first`, each statement's expressions typed
/// into the typed tree and its operands recorded.
fn block<T: Context>(pass: &mut Pass, tables: &mut T, first: u32) -> Typed_<()> {
    let mut at = first;
    while at != body::NO_STMT {
        statement(pass, tables, at)?;
        at = tables.next_stmt(at);
    }
    Ok(())
}

/// Types the statement `at`; its nesting is bounded.
fn statement<T: Context>(pass: &mut Pass, tables: &mut T, at: u32) -> Typed_<()> {
    if pass.depth == pass.limit {
        return Err(pass.error(SemaErrorKind::TooDeep, tables.stmt_tokens(at).start));
    }
    pass.depth += 1;
    let found = statement_inner(pass, tables, at);
    pass.depth -= 1;
    found
}

fn statement_inner<T: Context>(pass: &mut Pass, tables: &mut T, at: u32) -> Typed_<()> {
    match tables.stmt(at) {
        Stmt::Compound { first, .. } => {
            tables.open_scope();
            let found = block(pass, tables, first);
            tables.close_scope();
            found
        }
        Stmt::Expr { root, .. } => {
            pass.discarded += 1;
            let value = rvalue(pass, tables, root);
            pass.discarded -= 1;
            let value = value?;
            tables.set_operands(at, Operands::one(value.node));
            Ok(())
        }
        Stmt::Decl { declaration, .. } => bind_declaration(pass, tables, declaration),
        Stmt::If { cond, then, otherwise, .. } => {
            let value = scalar(pass, tables, cond)?;
            tables.set_operands(at, Operands::one(value.node));
            statement(pass, tables, then)?;
            match otherwise {
                Some(otherwise) => statement(pass, tables, otherwise),
                None => Ok(()),
            }
        }
        Stmt::While { cond, body, .. } | Stmt::DoWhile { cond, body, .. } => {
            let value = scalar(pass, tables, cond)?;
            tables.set_operands(at, Operands::one(value.node));
            statement(pass, tables, body)
        }
        Stmt::For { init, cond, step, body, .. } => {
            let (mut operands, closed) = match init {
                Some(ForInit::Decl { declaration, .. }) => {
                    tables.open_scope();
                    bind_declaration(pass, tables, declaration)?;
                    (Operands::NONE, true)
                }
                Some(ForInit::Expr(root)) => (Operands::one(rvalue(pass, tables, root)?.node), false),
                None => (Operands::NONE, false),
            };
            if let Some(cond) = cond {
                operands.second = scalar(pass, tables, cond)?.node;
            }
            if let Some(step) = step {
                operands.third = rvalue(pass, tables, step)?.node;
            }
            tables.set_operands(at, operands);
            let found = statement(pass, tables, body);
            if closed {
                tables.close_scope();
            }
            found
        }
        Stmt::Switch { cond, body, .. } => {
            let value = rvalue(pass, tables, cond)?;
            integer(pass, tables, value, cond)?;
            let promoted = promote(pass, tables, value)?;
            let outer = pass.switch;
            pass.switch = tables.typed(promoted.node).ty;
            tables.set_operands(at, Operands::one(promoted.node));
            let found = statement(pass, tables, body);
            pass.switch = outer;
            found
        }
        Stmt::Case { value, body, .. } => {
            let found = rvalue(pass, tables, value)?;
            integer(pass, tables, found, value)?;
            if expr::evaluate(&mut *tables, value).is_err() {
                return Err(pass.error(SemaErrorKind::BadCase, tables.expr_tokens(value).start));
            }
            let ty = tables.typed(found.node).ty;
            let converted =
                convert(pass, tables, found.node, ty, pass.switch, Convert::Assign, tables.expr_tokens(value).start)?;
            tables.set_operands(at, Operands::one(converted));
            statement(pass, tables, body)
        }
        Stmt::Default { body, .. } => statement(pass, tables, body),
        Stmt::Return { value, .. } => {
            let at_value = tables.stmt_tokens(at).start;
            let returns = bare(tables, pass.returns);
            let operands = match value {
                None if returns.kind == TypeKind::Void => Operands::NONE,
                None => return Err(pass.error(SemaErrorKind::BadReturn, at_value)),
                Some(value) => {
                    if returns.kind == TypeKind::Void {
                        return Err(pass.error(SemaErrorKind::BadReturn, at_value));
                    }
                    let found = rvalue(pass, tables, value)?;
                    let converted = assign(pass, tables, found, pass.returns, tables.expr_tokens(value).start)?;
                    Operands::one(converted)
                }
            };
            tables.set_operands(at, operands);
            Ok(())
        }
        Stmt::Goto(name, tokens) => {
            if !has_label(tables, pass.root, name) {
                return Err(pass.error(SemaErrorKind::UnknownLabel(name), tokens.start));
            }
            Ok(())
        }
        Stmt::Label(_, labeled, ..) => statement(pass, tables, labeled),
        Stmt::Break(..) | Stmt::Continue(..) | Stmt::Null(..) => Ok(()),
        Stmt::Asm { template, outputs, inputs, labels, tokens, .. } => {
            // The operands' typed nodes, linked in the statement's order, for the
            // lowering; the lists of the parse tree name the operands' constraints.
            let typed = Operands {
                first: asm_operands(pass, tables, outputs, true)?,
                second: asm_operands(pass, tables, inputs, false)?,
                third: NO_NODE,
            };
            asm_names(pass, tables, outputs, inputs, tokens.start)?;
            asm_template(pass, tables, template, outputs, inputs)?;
            // Every label is one of the body's, and is named once among the labels
            // and the inputs' symbolic names, as an output's may repeat a label's.
            for at in labels.start..labels.end {
                if tables.kind(at) != TokenKind::Identifier {
                    continue;
                }
                let name = tables.name(at);
                if !has_label(tables, pass.root, name) {
                    return Err(pass.error(SemaErrorKind::UnknownLabel(name), at));
                }
                let twice = (labels.start..at)
                    .any(|other| tables.kind(other) == TokenKind::Identifier && tables.name(other) == name)
                    || asm_named(tables, Args { first: NO_ARG, count: 0 }, inputs, name);
                if twice {
                    return Err(pass.error(SemaErrorKind::AsmDuplicateOperand(name), at));
                }
            }
            tables.set_operands(at, typed);
            Ok(())
        }
    }
}

/// The bytes of one string of an `asm` statement read at once: a constraint, or a
/// piece of its template.
const ASM_STRING_BYTES: usize = 256;

/// Types the operands of an `asm` statement's list `list`, linking their typed nodes
/// as the lowering reads them; the first of the list, or [`NO_ARG`]. An output is an
/// lvalue that is not read-only, and its constraint begins with `=` or `+`; an input is
/// a value, and its constraint begins with neither, or an lvalue when every
/// alternative of its constraint is a memory class, as such an operand is addressed,
/// not loaded. Each operand's typed node is its own record over its expression's typed
/// node, with the expression's type and lvalue-ness.
fn asm_operands<T: Context>(pass: &mut Pass, tables: &mut T, list: Args, output: bool) -> Typed_<u32> {
    let (mut first, mut last) = (NO_ARG, NO_ARG);
    let mut at = list.first;
    while at != NO_ARG {
        let entry = tables.arg(at);
        at = entry.next;
        let node = entry.expr;
        let Expr::AsmOperand { name, constraint, expression: operand } = tables.expr(node) else {
            let where_ = tables.expr_tokens(node).start;
            return Err(pass.error(SemaErrorKind::Unsupported("an asm operand outside its statement"), where_));
        };
        let markers = asm_constraint(pass, tables, constraint)?;
        // An output's constraint has its marker at its first byte and nowhere else;
        // an input's has none.
        if output {
            if markers.first.is_none() || markers.later {
                return Err(pass.error(SemaErrorKind::AsmOutputConstraint, constraint.start));
            }
        } else if markers.first.is_some() || markers.later {
            return Err(pass.error(SemaErrorKind::AsmInputConstraint, constraint.start));
        }
        let tokens = tables.expr_tokens(operand);
        let value = if output {
            let value = expression(pass, tables, operand)?;
            if !value.lvalue {
                return Err(pass.error(SemaErrorKind::NotAnLvalue, tokens.start));
            }
            if tables.ty(value.ty).kind == TypeKind::Void {
                return Err(pass.error(SemaErrorKind::WrongOperand("a void value as an asm operand"), tokens.start));
            }
            // An array is read-only when its elements are.
            let mut ty = value.ty;
            while tables.ty(ty).qualifiers & types::QUAL_CONST == 0 && tables.ty(ty).kind == TypeKind::Array {
                ty = tables.ty(ty).target;
            }
            if tables.ty(ty).qualifiers & types::QUAL_CONST != 0 {
                return Err(pass.error(SemaErrorKind::AsmReadOnlyOutput, tokens.start));
            }
            value
        } else if asm_memory_only(pass, tables, constraint)? {
            let value = expression(pass, tables, operand)?;
            if !value.lvalue {
                return Err(pass.error(SemaErrorKind::AsmInputNotAddressable, tokens.start));
            }
            value
        } else {
            rvalue(pass, tables, operand)?
        };
        if tables.ty(value.ty).kind == TypeKind::Void {
            return Err(pass.error(SemaErrorKind::WrongOperand("a void value as an asm operand"), tokens.start));
        }
        let operand = put(
            pass,
            tables,
            node,
            value.ty,
            value.lvalue,
            Expr::AsmOperand { name, constraint, expression: value.node },
        )?;
        last = tables
            .push_typed_arg(operand.node, last)
            .ok_or_else(|| pass.error(SemaErrorKind::OutOfStorage, tokens.start))?;
        if first == NO_ARG {
            first = last;
        }
    }
    Ok(first)
}

/// The `=` and `+` of an `asm` operand's constraint: which of them is the first
/// byte, when one is, and whether one stands later.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Markers {
    first: Option<u8>,
    later: bool,
}

/// Reads the constraint `constraint` through its string literals, one or more that
/// concatenate, for the `=` and `+` in it: an output's must begin with one, and an
/// input's must have none.
fn asm_constraint<T: Context>(pass: &mut Pass, tables: &mut T, constraint: Span) -> Typed_<Markers> {
    let mut buffer = [0u8; ASM_STRING_BYTES];
    let mut markers = Markers { first: None, later: false };
    let mut position = 0usize;
    for token in constraint.start..constraint.end {
        let mut at = 1;
        loop {
            let (count, next) = {
                let spelling = tables.spelling(token);
                expr::string(spelling, at, &mut buffer)
                    .map_err(|found| pass.error(SemaErrorKind::String(found), token))?
            };
            for &byte in &buffer[..count] {
                if byte == b'=' || byte == b'+' {
                    if position == 0 {
                        markers.first = Some(byte);
                    } else {
                        markers.later = true;
                    }
                }
                position += 1;
            }
            at = next;
            if count < buffer.len() {
                break;
            }
        }
    }
    Ok(markers)
}

/// Whether every alternative of the constraint `constraint` names a memory class and no
/// other: `m`, `o`, `V`, `<` or `>` alone in each, as the alternatives are separated by
/// commas. Such an operand is addressed, not loaded, so its expression must have an
/// address; a constraint with an alternative of another class, as `rm` or `g`, takes the
/// value in a register or as a constant instead. The letters are read a chunk at a time.
fn asm_memory_only<T: Context>(pass: &mut Pass, tables: &mut T, constraint: Span) -> Typed_<bool> {
    let mut buffer = [0u8; ASM_STRING_BYTES];
    // The alternative being read: whether it names a memory class, and whether it names
    // another.
    let (mut memory, mut other) = (false, false);
    let mut letters = 0usize;
    for token in constraint.start..constraint.end {
        let mut at = 1;
        loop {
            let (count, next) = {
                let spelling = tables.spelling(token);
                expr::string(spelling, at, &mut buffer)
                    .map_err(|found| pass.error(SemaErrorKind::String(found), token))?
            };
            for &letter in &buffer[..count] {
                letters += 1;
                match letter {
                    b',' => {
                        if !(memory && !other) {
                            return Ok(false);
                        }
                        (memory, other) = (false, false);
                    }
                    b'm' | b'o' | b'V' | b'<' | b'>' => memory = true,
                    b'a'..=b'z' | b'A'..=b'Z' => other = true,
                    _ => {}
                }
            }
            at = next;
            if count < buffer.len() {
                break;
            }
        }
    }
    Ok(letters > 0 && memory && !other)
}

/// The operand `which` of an `asm` statement, its outputs first: the token of its
/// symbolic name, or [`NO_NODE`] when it has none, and the entry of its list.
fn asm_operand<T: Context>(tables: &mut T, outputs: Args, inputs: Args, which: u32) -> Option<(u32, u32)> {
    let (list, steps) = if which < outputs.count { (outputs, which) } else { (inputs, which - outputs.count) };
    let mut at = list.first;
    for _ in 0..steps {
        at = tables.arg(at).next;
    }
    if at == NO_ARG {
        return None;
    }
    let node = tables.arg(at).expr;
    let name = match tables.expr(node) {
        Expr::AsmOperand { name, .. } => name,
        _ => NO_NODE,
    };
    Some((name, at))
}

/// The symbolic names of an `asm` statement's operands are each the operands' once.
fn asm_names<T: Context>(pass: &mut Pass, tables: &mut T, outputs: Args, inputs: Args, at: u32) -> Typed_<()> {
    for which in 0..outputs.count.saturating_add(inputs.count) {
        let Some((name, _)) = asm_operand(tables, outputs, inputs, which) else {
            return Err(pass.error(SemaErrorKind::Unsupported("an asm operand outside its statement"), at));
        };
        if name == NO_NODE {
            continue;
        }
        let hash = tables.name(name);
        for before in 0..which {
            if let Some((other, _)) = asm_operand(tables, outputs, inputs, before)
                && other != NO_NODE
                && tables.name(other) == hash
            {
                return Err(pass.error(SemaErrorKind::AsmDuplicateOperand(hash), name));
            }
        }
    }
    Ok(())
}

/// Whether one of the operands has the symbolic name whose hash is `hash`.
fn asm_named<T: Context>(tables: &mut T, outputs: Args, inputs: Args, hash: u64) -> bool {
    for list in [outputs, inputs] {
        let mut at = list.first;
        while at != NO_ARG {
            let entry = tables.arg(at);
            at = entry.next;
            if let Expr::AsmOperand { name, .. } = tables.expr(entry.expr)
                && name != NO_NODE
                && tables.name(name) == hash
            {
                return true;
            }
        }
    }
    false
}

/// Every name the template of an `asm` statement refers to, as `%[name]`, is the
/// symbolic name of one of its operands. The template is a string literal or several
/// adjacent ones, read a chunk at a time with the escapes decoded; `%%` is a percent.
fn asm_template<T: Context>(
    pass: &mut Pass,
    tables: &mut T,
    template: Span,
    outputs: Args,
    inputs: Args,
) -> Typed_<()> {
    let mut buffer = [0u8; ASM_STRING_BYTES];
    let mut hasher = NameHasher::new();
    // Whether a `%` was just read, and whether a `[` followed it: a name is being read.
    let (mut percent, mut naming) = (false, false);
    for token in template.start..template.end {
        let mut at = 1;
        loop {
            let (count, next) = {
                let spelling = tables.spelling(token);
                expr::string(spelling, at, &mut buffer)
                    .map_err(|found| pass.error(SemaErrorKind::String(found), token))?
            };
            for &byte in &buffer[..count] {
                match (percent, naming, byte) {
                    (false, false, b'%') => percent = true,
                    (true, false, b'[') => {
                        hasher = NameHasher::new();
                        naming = true;
                    }
                    (true, false, _) => percent = false,
                    (_, true, b']') => {
                        let hash = hasher.finish();
                        if !asm_named(tables, outputs, inputs, hash) {
                            return Err(pass.error(SemaErrorKind::AsmUnknownOperand(hash), token));
                        }
                        (percent, naming) = (false, false);
                    }
                    (_, true, byte) => hasher.push(byte),
                    _ => {}
                }
            }
            at = next;
            if count < buffer.len() {
                break;
            }
        }
    }
    if naming {
        return Err(pass.error(SemaErrorKind::AsmUnterminatedName, template.start));
    }
    Ok(())
}

/// Binds the block declaration `declaration`: its enumerators, typedefs and tags to the
/// scope's log, its objects with their types and initializers, and its assertions.
#[cfg_attr(feature = "device", inline(never))]
fn bind_declaration<T: Context>(pass: &mut Pass, tables: &mut T, declaration: u32) -> Typed_<()> {
    let record = tables.body_declaration(declaration);
    let is_typedef = record.specs != NO_NODE && tables.specifier(record.specs).storage & declare::TYPEDEF != 0;
    let specs = if record.specs == NO_NODE { None } else { Some(tables.specifier(record.specs)) };
    let storage = specs.map_or(0, |specs| specs.storage | (u8::from(specs.register_) * REGISTER))
        & (declare::EXTERN | declare::STATIC | REGISTER);
    let before = tables.enumerator_count();
    // The bounds of the declaration's arrays that are not constants are typed first:
    // the binder makes a variably modified type's bound of the typed node.
    for at in record.declarators.start..record.declarators.end {
        type_bounds(pass, tables, tables.init_declarator(at).declarator)?;
    }
    // An initializer the pass cannot type is kept, and reported once the record is
    // bound: the callback cannot stop the binding.
    let mut fault = None;
    bind::bind_record(tables, record, declaration, Scope::Block, &mut |_, _, _| Ok(()), &mut |tables, at, ty| {
        let init = tables.init_declarator(at);
        let name = tables.declarator(init.declarator).name;
        tables.set_declarator_type(at, ty);
        if !is_typedef && name != NO_NAME && tables.ty(ty).is_variable() {
            // A variably modified object has automatic storage, and an initializer
            // only when it is empty.
            let initializer = init.initializer != NO_NODE
                && tables.initializer(init.initializer).span.end - tables.initializer(init.initializer).span.start > 2;
            if storage & (declare::EXTERN | declare::STATIC) != 0 {
                fault = Some(pass.error(SemaErrorKind::VlaStorage, tables.declarator(init.declarator).span.start));
            } else if initializer {
                fault =
                    Some(pass.error(SemaErrorKind::VlaInitialized, tables.initializer(init.initializer).span.start));
            }
        }
        if !is_typedef && name != NO_NAME {
            let local = Local { ty, storage, initializer: init.initializer, declarator: at };
            tables.bind_scoped(name, Scoped::Object(local));
            // A `static` object of the body has static storage duration: its
            // initializer is written as the unit's are, while its scope is open.
            if local.storage & declare::STATIC != 0 && fault.is_none() {
                fault = tables
                    .static_object(name, local, init.initializer)
                    .err()
                    .map(|found| SemaError { kind: SemaErrorKind::Initializer(found.kind), at: found.at });
            }
            // The object is in scope from its declarator on, as its initializer may
            // name it: `int a = a + 1;` reads it (undefined, but typed).
            if init.initializer != NO_NODE && fault.is_none() {
                // The expression of a static initializer is data: it uses no object.
                pass.unevaluated += u32::from(local.storage & declare::STATIC != 0);
                fault = initializer(pass, tables, init.initializer, ty).err();
                pass.unevaluated -= u32::from(local.storage & declare::STATIC != 0);
            }
        }
    })
    .map_err(|found| pass.error(SemaErrorKind::Declaration(found.kind), found.at))?;
    if let Some(found) = fault {
        return Err(found);
    }
    for index in before..tables.enumerator_count() {
        let enumerator = tables.enumerator(index);
        let value = Value { bits: enumerator.value as u64, kind: tables.ty(enumerator.ty).kind as u8 };
        tables.bind_scoped(enumerator.name, Scoped::Constant(value, index));
    }
    Ok(())
}

/// Types the bounds of the array suffixes of the declarator `declarator` that are not
/// integer constant expressions, where a variably modified type may be declared: each
/// is typed as a value of an integer type, and its typed node is recorded for the
/// suffix, of which the binder makes the type's bound.
fn type_bounds<T: Context>(pass: &mut Pass, tables: &mut T, declarator: u32) -> Typed_<()> {
    if declarator == NO_NODE {
        return Ok(());
    }
    let record = tables.declarator(declarator);
    for layer in record.layers.start..record.layers.end {
        let layer = tables.layer(layer);
        for which in layer.suffixes.start..layer.suffixes.end {
            let suffix = tables.suffix(which);
            if suffix.kind != declare::SuffixKind::Array
                || suffix.expr.is_empty()
                || bind::is_constant(tables, suffix.expr)
            {
                continue;
            }
            let at = suffix.expr.start;
            let root = tables
                .read_expression(suffix.expr)
                .map_err(|found| pass.error(SemaErrorKind::Expression(found.kind), found.at))?;
            let value = rvalue(pass, tables, root)?;
            if !bare(tables, value.ty).is_integer() {
                return Err(pass.error(SemaErrorKind::NotInteger, at));
            }
            if !tables.set_runtime_bound(which, value.node) {
                return Err(pass.error(SemaErrorKind::OutOfStorage, at));
            }
        }
    }
    Ok(())
}

/// Types the initializer `which` of an object of the type `ty`: a value that is not
/// braced is converted to the object's type as an assignment does, except a string
/// literal that initializes an array of its element type, which fills it; the items of
/// a braced one are typed as the values they are, their conversion to their element's
/// type being the initializer writer's.
#[cfg_attr(feature = "device", inline(never))]
fn initializer<T: Context>(pass: &mut Pass, tables: &mut T, which: u32, ty: TypeId) -> Typed_<()> {
    let record = tables.initializer(which);
    let first = if !record.braced {
        let root = tables
            .read_expression(record.span)
            .map_err(|found| pass.error(SemaErrorKind::Expression(found.kind), found.at))?;
        let at = record.span.start;
        let literal = matches!(tables.expr(root), Expr::Str(_)) && bare(tables, ty).kind == TypeKind::Array;
        let node = if literal {
            expression(pass, tables, root)?.node
        } else {
            let value = rvalue(pass, tables, root)?;
            assign(pass, tables, value, ty, at)?
        };
        tables.push_typed_arg(node, NO_ARG).ok_or_else(|| pass.error(SemaErrorKind::OutOfStorage, at))?
    } else {
        items(pass, tables, record.span)?.0
    };
    let count = linked_count(tables, first);
    tables.set_initializer_types(which, Args { first, count });
    Ok(())
}

/// The entries of the linked list of typed arguments from `first`.
fn linked_count<T: Context>(tables: &T, first: u32) -> u32 {
    let mut count = 0u32;
    let mut at = first;
    while at != NO_ARG {
        count += 1;
        at = tables.typed_arg(at).next;
    }
    count
}

/// Types the items of the braced initializer of the tokens `span`, each as the value it
/// is; a nested braced item's items in turn. The typed arguments of the items are
/// linked in order, from the first entry to the last.
fn items<T: Context>(pass: &mut Pass, tables: &mut T, span: Span) -> Typed_<(u32, u32)> {
    // Past the `{`; an empty initializer ends at once.
    let (mut first, mut last) = (NO_ARG, NO_ARG);
    let mut at = span.start + 1;
    while at < span.end && tables.kind(at) != TokenKind::RBrace {
        // A designator, `.name`, `[expression]` or both, ends at its `=`.
        while matches!(tables.kind(at), TokenKind::Period | TokenKind::LBracket) {
            at = group_end(tables, at)?;
        }
        if tables.kind(at) == TokenKind::Assign {
            at += 1;
        }
        let end = item_end(tables, at, span.end)?;
        let inner = Span { start: at, end };
        let node = if tables.kind(at) == TokenKind::LBrace {
            let (nested_first, nested_last) = items(pass, tables, inner)?;
            if first == NO_ARG {
                first = nested_first;
            } else {
                link(tables, last, nested_first);
            }
            last = nested_last;
            None
        } else {
            let root = tables
                .read_expression(inner)
                .map_err(|found| pass.error(SemaErrorKind::Expression(found.kind), found.at))?;
            Some(rvalue(pass, tables, root)?.node)
        };
        if let Some(node) = node {
            last = tables.push_typed_arg(node, last).ok_or_else(|| pass.error(SemaErrorKind::OutOfStorage, at))?;
            if first == NO_ARG {
                first = last;
            }
        }
        at = end;
        if tables.kind(at) == TokenKind::Comma {
            at += 1;
        }
    }
    Ok((first, last))
}

/// Makes `next` follow the typed argument `after` in its list.
fn link<T: Context>(tables: &mut T, after: u32, next: u32) {
    let mut at = after;
    while tables.typed_arg(at).next != NO_ARG {
        at = tables.typed_arg(at).next;
    }
    tables.link_typed_arg(at, next);
}

/// The token after the bracket group or designator at `at`, which is one of `(`, `[`
/// or `.` followed by a name.
pub(crate) fn group_end<T: Context>(tables: &mut T, at: u32) -> Typed_<u32> {
    let (open, close) = match tables.kind(at) {
        TokenKind::LParen => (TokenKind::LParen, TokenKind::RParen),
        TokenKind::LBracket => (TokenKind::LBracket, TokenKind::RBracket),
        _ => return Ok(at + 2),
    };
    let mut depth = 0u32;
    let mut at = at;
    loop {
        match tables.kind(at) {
            kind if kind == open => depth += 1,
            kind if kind == close => {
                depth -= 1;
                if depth == 0 {
                    return Ok(at + 1);
                }
            }
            _ => {}
        }
        at += 1;
    }
}

/// The token after the item at `at`: the `,` or `}` that ends it, outside every bracket
/// of its own.
pub(crate) fn item_end<T: Context>(tables: &mut T, at: u32, end: u32) -> Typed_<u32> {
    let mut depth = 0u32;
    let mut at = at;
    while at < end {
        match tables.kind(at) {
            TokenKind::Comma | TokenKind::RBrace if depth == 0 => return Ok(at),
            TokenKind::LBrace | TokenKind::LBracket | TokenKind::LParen => depth += 1,
            TokenKind::RBrace | TokenKind::RBracket | TokenKind::RParen => depth = depth.saturating_sub(1),
            _ => {}
        }
        at += 1;
    }
    Ok(end)
}

/// Whether the statements of the block rooted at `root` label `name`.
fn has_label<T: Context>(tables: &T, at: u32, name: u64) -> bool {
    let stmt = tables.stmt(at);
    if let Stmt::Label(labeled, ..) = stmt
        && labeled == name
    {
        return true;
    }
    let body = |body| has_label(tables, body, name);
    match stmt {
        Stmt::Compound { first, .. } => {
            let mut next = first;
            while next != body::NO_STMT {
                if has_label(tables, next, name) {
                    return true;
                }
                next = tables.next_stmt(next);
            }
            false
        }
        Stmt::If { then, otherwise, .. } => body(then) || otherwise.is_some_and(body),
        Stmt::While { body: inner, .. }
        | Stmt::DoWhile { body: inner, .. }
        | Stmt::For { body: inner, .. }
        | Stmt::Switch { body: inner, .. }
        | Stmt::Case { body: inner, .. }
        | Stmt::Default { body: inner, .. }
        | Stmt::Label(_, inner, ..) => body(inner),
        _ => false,
    }
}

fn out_of_storage(at: u32) -> SemaError {
    SemaError { kind: SemaErrorKind::OutOfStorage, at }
}

/// The type `ty` without its qualifiers.
fn bare<T: Tables>(tables: &T, ty: TypeId) -> Type {
    tables.ty(unqualified(tables, ty))
}

/// Appends the type to the table.
fn add<T: Tables>(tables: &mut T, ty: Type, at: u32) -> Typed_<TypeId> {
    tables.add_type(ty).ok_or(out_of_storage(at))
}

/// The member `name` of the structure or union `record`, through a member that is a
/// structure or union without a name.
pub fn member<T: Tables>(tables: &T, record: TypeId, name: u64) -> Option<types::Member> {
    let ty = tables.ty(record);
    tables.members(ty.record, ty.record_len).iter().find_map(|found| {
        if found.name == name {
            Some(*found)
        } else if found.name == NO_NAME && matches!(bare(tables, found.ty).kind, TypeKind::Struct | TypeKind::Union) {
            member(tables, unqualified(tables, found.ty), name)
        } else {
            None
        }
    })
}

/// The type both promoted operands of an arithmetic operator take: the one of greater
/// rank, the floating one over an integer one, and for integers of equal rank the
/// unsigned one.
fn common(a: Type, b: Type) -> TypeId {
    if a.kind == b.kind {
        return a.kind as TypeId;
    }
    if a.is_floating() || b.is_floating() {
        let (high, low) = if rank(a.kind) >= rank(b.kind) { (a, b) } else { (b, a) };
        return if high.is_floating() { high.kind } else { low.kind } as TypeId;
    }
    match rank(a.kind).cmp(&rank(b.kind)) {
        Ordering::Greater => wider(a, b),
        Ordering::Less => wider(b, a),
        Ordering::Equal if a.is_signed() == b.is_signed() => a.kind as TypeId,
        Ordering::Equal => unsigned(a.kind) as TypeId,
    }
}

/// The type of two integer operands of different rank, `high` the one of greater rank:
/// it, unless it is signed and of no more width than the unsigned `low`, when the
/// unsigned type of its rank holds both.
fn wider(high: Type, low: Type) -> TypeId {
    (if high.is_signed() && !low.is_signed() && high.size <= low.size { unsigned(high.kind) } else { high.kind })
        as TypeId
}

/// The rank of a promoted integer or floating type.
fn rank(kind: TypeKind) -> u8 {
    use TypeKind::*;
    match kind {
        Char | SChar | UChar => 2,
        Short | UShort => 3,
        Int | UInt => 4,
        Long | ULong => 5,
        LongLong | ULongLong => 6,
        Int128 | UInt128 => 7,
        Float => 10,
        Double => 11,
        LongDouble => 12,
        Float128 | Float32x | Float64x => 13,
        _ => 0,
    }
}

/// The unsigned type of the same width.
fn unsigned(kind: TypeKind) -> TypeKind {
    use TypeKind::*;
    match kind {
        Char | SChar => UChar,
        Short => UShort,
        Int => UInt,
        Long => ULong,
        LongLong => ULongLong,
        Int128 => UInt128,
        other => other,
    }
}

/// Whether the pointees of two pointers may be compared or assigned: compatible types
/// without their qualifiers, or `void` on either side.
fn pointees_agree<T: Tables>(tables: &T, a: TypeId, b: TypeId) -> bool {
    a == TypeKind::Void as TypeId || b == TypeKind::Void as TypeId || bind::compatible(tables, a, b)
}

/// Appends the typed node of the parse node `from`: its kind, with its operands in the
/// typed tree.
fn put<T: Context>(pass: &Pass, tables: &mut T, from: u32, ty: TypeId, lvalue: bool, node: Expr) -> Typed_<Val> {
    put_bound(pass, tables, from, ty, lvalue, node, NO_BINDING)
}

/// [`put`], with the binding of an identifier.
fn put_bound<T: Context>(
    pass: &Pass,
    tables: &mut T,
    from: u32,
    ty: TypeId,
    lvalue: bool,
    node: Expr,
    binding: u32,
) -> Typed_<Val> {
    let at = tables.expr_tokens(from).start;
    let typed = Typed { ty, lvalue, node, block: body::NO_STMT, binding };
    let index = tables.push_typed(from, typed).ok_or_else(|| pass.error(SemaErrorKind::OutOfStorage, at))?;
    Ok(Val { node: index, from, ty, lvalue })
}

/// Converts the typed node `node`, of the type `from`, to `target`: a node of the kind
/// `convert` over it, or `node` itself when its type already is the target's.
fn convert<T: Context>(
    pass: &Pass,
    tables: &mut T,
    node: u32,
    from: TypeId,
    target: TypeId,
    convert: Convert,
    at: u32,
) -> Typed_<u32> {
    if unqualified(tables, from) == target {
        return Ok(node);
    }
    let typed = Typed {
        ty: target,
        lvalue: false,
        node: Expr::Convert(convert, node),
        block: body::NO_STMT,
        binding: NO_BINDING,
    };
    let source = tables.typed_from(node);
    tables.push_typed(source, typed).ok_or_else(|| pass.error(SemaErrorKind::OutOfStorage, at))
}

/// Reads the value of the expression `value`, an lvalue or of a qualified type: the
/// node of the lvalue conversion over it, of the type without its qualifiers.
fn read<T: Context>(pass: &Pass, tables: &mut T, value: Val, at: u32) -> Typed_<Val> {
    let ty = unqualified(tables, value.ty);
    let node = tables
        .push_typed(
            value.from,
            Typed {
                ty,
                lvalue: false,
                node: Expr::Convert(Convert::Lvalue, value.node),
                block: body::NO_STMT,
                binding: NO_BINDING,
            },
        )
        .ok_or_else(|| pass.error(SemaErrorKind::OutOfStorage, at))?;
    Ok(Val { node, from: value.from, ty, lvalue: false })
}

const FUNC: u64 = name_hash(b"__func__");
const FUNCTION: u64 = name_hash(b"__FUNCTION__");
const PRETTY_FUNCTION: u64 = name_hash(b"__PRETTY_FUNCTION__");

/// `__func__`, or GCC's `__FUNCTION__` or `__PRETTY_FUNCTION__`, which in C are the
/// one name: the enclosing function's name, a string constant of the unit typed
/// `const char[count]` as C declares it (6.4.2.2).
fn named_function<T: Context>(pass: &Pass, tables: &mut T, from: u32, name: u64, at: u32, parsed: Expr) -> Typed_<Val> {
    let Some(text) = tables.function_string() else {
        return Err(pass.error(SemaErrorKind::Unbound(name), at));
    };
    // The array holds the name's characters and the zero after them.
    let count = text.len.checked_add(1).ok_or_else(|| pass.error(SemaErrorKind::OutOfStorage, at))?;
    let element = TypeKind::Char as TypeId;
    let character = tables.ty(element);
    let array = add(tables, Type::array(element, count, character.size, character.align), at)?;
    let array = bind::qualified(tables, array, types::QUAL_CONST, at)
        .map_err(|found| pass.error(SemaErrorKind::Declaration(found.kind), found.at))?;
    put_bound(pass, tables, from, array, true, parsed, FUNCTION_NAME | text.index)
}

/// Types with `f` an expression that has a side effect or decides control flow: the
/// reads within it are uses of their objects even where the value of the whole is
/// discarded, as the statement it is part of is kept.
fn kept<T: Context>(pass: &mut Pass, tables: &mut T, f: impl FnOnce(&mut Pass, &mut T) -> Typed_<Val>) -> Typed_<Val> {
    let discarded = core::mem::replace(&mut pass.discarded, 0);
    let found = f(pass, tables);
    pass.discarded = discarded;
    found
}

/// The value of the expression `from` ([`value_of`]).
fn rvalue<T: Context>(pass: &mut Pass, tables: &mut T, from: u32) -> Typed_<Val> {
    let value = expression(pass, tables, from)?;
    value_of(pass, tables, value, tables.expr_tokens(from).start)
}

/// Whether `ty` is the type `__builtin_va_list` names or a pointer to its element: the
/// two GCC takes as the list of `va_arg`.
fn is_va_list<T: Tables>(tables: &T, ty: TypeId) -> bool {
    let Some(list) = tables.typedef(name_hash(b"__builtin_va_list")) else {
        return false;
    };
    let ty = unqualified(tables, ty);
    if ty == list {
        return true;
    }
    let (found, list) = (tables.ty(ty), tables.ty(list));
    found.kind == TypeKind::Pointer && unqualified(tables, found.target) == list.target
}

/// The value of the expression `from`, which must be a scalar: arithmetic or a pointer.
fn scalar<T: Context>(pass: &mut Pass, tables: &mut T, from: u32) -> Typed_<Val> {
    let value = rvalue(pass, tables, from)?;
    let ty = bare(tables, value.ty);
    if !ty.is_arithmetic() && ty.kind != TypeKind::Pointer {
        return Err(pass.error(SemaErrorKind::NotScalar, tables.expr_tokens(from).start));
    }
    Ok(value)
}

/// Checks that the value `value`, the expression `from`, is of an integer type, and
/// returns the type.
fn integer<T: Context>(pass: &Pass, tables: &T, value: Val, from: u32) -> Typed_<TypeId> {
    if !bare(tables, value.ty).is_integer() {
        return Err(pass.error(SemaErrorKind::NotInteger, tables.expr_tokens(from).start));
    }
    Ok(value.ty)
}

/// The integer promotions of the value `value`, of an integer type: the node itself
/// when its type needs none, else one of the promoted type over it.
fn promote<T: Context>(pass: &Pass, tables: &mut T, value: Val) -> Typed_<Val> {
    let target = match bare(tables, value.ty).kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::SChar
        | TypeKind::UChar
        | TypeKind::Short
        | TypeKind::UShort
        | TypeKind::Enum => TypeKind::Int as TypeId,
        _ => return Ok(value),
    };
    let at = tables.expr_tokens(value.from).start;
    let node = convert(pass, tables, value.node, value.ty, target, Convert::Promote, at)?;
    Ok(Val { node, from: value.from, ty: target, lvalue: false })
}

/// The usual arithmetic conversions of two arithmetic values: their nodes, both of
/// their common type.
fn usual<T: Context>(pass: &Pass, tables: &mut T, left: Val, right: Val, at: u32) -> Typed_<(u32, u32, TypeId)> {
    let left = promote(pass, tables, left)?;
    let right = promote(pass, tables, right)?;
    let target = common(bare(tables, left.ty), bare(tables, right.ty));
    let left = convert(pass, tables, left.node, left.ty, target, Convert::Arithmetic, at)?;
    let right = convert(pass, tables, right.node, right.ty, target, Convert::Arithmetic, at)?;
    Ok((left, right, target))
}

/// The default argument promotions of a value: the integer promotions, and `float` to
/// `double`.
fn default_argument<T: Context>(pass: &Pass, tables: &mut T, value: Val) -> Typed_<Val> {
    let value = promote(pass, tables, value)?;
    if bare(tables, value.ty).kind == TypeKind::Float {
        let at = tables.expr_tokens(value.from).start;
        let node = convert(pass, tables, value.node, value.ty, TypeKind::Double as TypeId, Convert::Promote, at)?;
        return Ok(Val { node, from: value.from, ty: TypeKind::Double as TypeId, lvalue: false });
    }
    Ok(value)
}

/// Whether the value is a null pointer constant: an integer constant expression of
/// value zero, or such a constant cast to `void *`.
fn is_null_pointer<T: Context>(tables: &mut T, value: &Val) -> bool {
    let ty = bare(tables, value.ty);
    let zero = matches!(expr::evaluate(&mut *tables, value.from), Ok(found) if found.bits == 0);
    match tables.expr(value.from) {
        Expr::Cast(..) => {
            ty.kind == TypeKind::Pointer && unqualified(tables, ty.target) == TypeKind::Void as TypeId && zero
        }
        _ => ty.is_integer() && zero,
    }
}

/// Converts the value `right` to the type `target` as an assignment does, when the
/// language has the conversion; the converted node.
fn assign<T: Context>(pass: &Pass, tables: &mut T, right: Val, target: TypeId, at: u32) -> Typed_<u32> {
    let from = bare(tables, right.ty);
    let to = bare(tables, target);
    let record = |ty: Type| matches!(ty.kind, TypeKind::Struct | TypeKind::Union);
    let pointer = from.kind == TypeKind::Pointer
        && to.kind == TypeKind::Pointer
        && pointees_agree(tables, unqualified(tables, from.target), unqualified(tables, to.target));
    let allowed = from.is_arithmetic() && to.is_arithmetic()
        || pointer
        || from.kind == TypeKind::Pointer && to.kind == TypeKind::Bool
        || is_null_pointer(tables, &right) && to.kind == TypeKind::Pointer
        || record(from) && unqualified(tables, right.ty) == unqualified(tables, target);
    if !allowed {
        return Err(pass.error(SemaErrorKind::BadConversion, at));
    }
    convert(pass, tables, right.node, right.ty, unqualified(tables, target), Convert::Assign, at)
}

/// The expression `from` as a modifiable lvalue: an lvalue of an unqualified, complete
/// type that is neither an array nor a function, and not of an object declared
/// `register` when its address is taken.
fn modifiable<T: Context>(pass: &mut Pass, tables: &mut T, from: u32) -> Typed_<Val> {
    let value = expression(pass, tables, from)?;
    let at = tables.expr_tokens(from).start;
    let ty = tables.ty(value.ty);
    if !value.lvalue {
        return Err(pass.error(SemaErrorKind::NotAnLvalue, at));
    }
    // `volatile` and `restrict` do not keep an lvalue from being assigned to; `const`
    // does.
    if ty.qualifiers & types::QUAL_CONST != 0
        || matches!(ty.kind, TypeKind::Array | TypeKind::Function)
        || !ty.is_complete()
    {
        return Err(pass.error(SemaErrorKind::NotModifiable, at));
    }
    Ok(value)
}

/// Types the expression `from` as the parse tree gives it, bottom-up: its typed node,
/// its type and whether it is an lvalue. Conversions the context asks for are nodes
/// over it; this node is the expression's own.
fn expression<T: Context>(pass: &mut Pass, tables: &mut T, from: u32) -> Typed_<Val> {
    let at = tables.expr_tokens(from).start;
    if pass.depth == pass.limit {
        return Err(pass.error(SemaErrorKind::TooDeep, at));
    }
    pass.depth += 1;
    let found = expression_inner(pass, tables, from, at);
    pass.depth -= 1;
    found
}

fn expression_inner<T: Context>(pass: &mut Pass, tables: &mut T, from: u32, at: u32) -> Typed_<Val> {
    let parsed = tables.expr(from);
    match parsed {
        Expr::Int(span) => {
            let found = expr::integer(tables.spelling(span.start))
                .ok_or_else(|| pass.error(SemaErrorKind::MalformedConstant, at))?;
            put(pass, tables, from, u32::from(found.kind), false, parsed)
        }
        Expr::Char(span) => {
            let found = expr::character(tables.spelling(span.start))
                .ok_or_else(|| pass.error(SemaErrorKind::MalformedConstant, at))?;
            put(pass, tables, from, u32::from(found.kind), false, parsed)
        }
        Expr::Float(span) => {
            let found = expr::floating(tables.spelling(span.start))
                .ok_or_else(|| pass.error(SemaErrorKind::MalformedConstant, at))?;
            put(pass, tables, from, found.1 as TypeId, false, parsed)
        }
        Expr::Str(span) => {
            // The array of the literals' characters and the terminator, of the
            // element type the prefix gives.
            let (mut count, mut element) = (0u32, TypeKind::Char as TypeId);
            for literal in span.start..span.end {
                let found = expr::string_length(tables.spelling(literal))
                    .map_err(|found| pass.error(SemaErrorKind::String(found), tables.expr_tokens(literal).start))?;
                count += found.0 as u32;
                element = u32::from(found.1);
            }
            let under = tables.ty(element);
            let ty = add(tables, Type::array(element, count + 1, under.size, under.align), at)?;
            put(pass, tables, from, ty, true, parsed)
        }
        Expr::Ident(name) => {
            if name == FUNC || name == FUNCTION || name == PRETTY_FUNCTION {
                return named_function(pass, tables, from, name, at, parsed);
            }
            let scoped = tables.scoped(name);
            let binding = match scoped {
                // An object declared `extern` in a body is not in the frame: it is the
                // unit's symbol its identifier names. A `static` object of a body is a
                // symbol too, under the private name the object file gives it: the
                // binding keeps the object's declarator, which tells it from another
                // body's object of the same name.
                Some(Scoped::Object(local)) if local.storage & declare::EXTERN != 0 => NO_BINDING,
                Some(Scoped::Object(local)) if local.storage & declare::STATIC != 0 => STATIC_OBJECT | local.declarator,
                Some(Scoped::Object(local)) => local.declarator,
                Some(Scoped::Constant(_, index)) => ENUMERATOR | index,
                _ => NO_BINDING,
            };
            let (ty, lvalue) = match scoped {
                Some(Scoped::Typedef(_)) => return Err(pass.error(SemaErrorKind::TypeNameAsValue(name), at)),
                Some(Scoped::Object(local)) => (local.ty, true),
                Some(Scoped::Constant(value, _)) => (u32::from(value.kind), false),
                Some(Scoped::Tag(_)) | None => match tables.symbol(name) {
                    Some(symbol) if symbol.kind == SymbolKind::Typedef => {
                        return Err(pass.error(SemaErrorKind::TypeNameAsValue(name), at));
                    }
                    Some(symbol) => {
                        (symbol.ty, symbol.kind != SymbolKind::Function && symbol.kind != SymbolKind::Enumerator)
                    }
                    None => return Err(pass.error(SemaErrorKind::Unbound(name), at)),
                },
            };
            // An object of the body with static storage duration is used where its
            // value or address is taken, unless the value is discarded and the
            // object is not volatile, whose read is a side effect kept.
            if let Some(Scoped::Object(local)) = scoped
                && local.storage & declare::STATIC != 0
                && pass.unevaluated == 0
                && (pass.discarded == 0 || tables.ty(ty).qualifiers & types::QUAL_VOLATILE != 0)
            {
                tables.static_used(local.declarator);
            }
            let lvalue = lvalue && bare(tables, ty).kind != TypeKind::Function;
            put_bound(pass, tables, from, ty, lvalue, parsed, binding)
        }
        Expr::Unary(op, operand) => unary(pass, tables, from, op, operand, at),
        Expr::Binary(op, left, right) => binary(pass, tables, from, op, left, right, at),
        Expr::Assign(kind, left, right) => assigned(pass, tables, from, kind, left, right, at),
        Expr::Cond(condition, then, otherwise) => conditional(pass, tables, from, condition, then, otherwise, at),
        Expr::Call(callee, args) => call(pass, tables, from, callee, args, at),
        Expr::Index(object, index) => indexed(pass, tables, from, object, index, at),
        Expr::Member(object, name, arrow) => member_of(pass, tables, from, object, name, arrow, at),
        Expr::Cast(specs, declarator, operand) => {
            let target = bind::named_type(tables, specs, declarator)
                .ok_or_else(|| pass.error(SemaErrorKind::WrongOperand("a type"), at))?;
            let value = rvalue(pass, tables, operand)?;
            let from_type = bare(tables, value.ty);
            let to = bare(tables, target);
            // A cast to `void` takes any operand; a cast to an arithmetic or a pointer
            // type takes a scalar, and a floating-point value never becomes a pointer
            // nor a pointer a floating-point value.
            let scalar = from_type.is_arithmetic() || from_type.kind == TypeKind::Pointer;
            let converts = to.is_arithmetic() || to.kind == TypeKind::Pointer || to.kind == TypeKind::Void;
            let floating = to.is_floating() && from_type.kind == TypeKind::Pointer
                || to.kind == TypeKind::Pointer && from_type.is_floating();
            // A cast to a structure or union type is the operand of that type, its
            // qualifiers dropped: ISO C forbids the spelling, GNU C takes it.
            let aggregate = matches!(to.kind, TypeKind::Struct | TypeKind::Union) && from_type == to;
            if !aggregate && (!converts || to.kind != TypeKind::Void && (!scalar || floating)) {
                return Err(pass.error(SemaErrorKind::BadConversion, at));
            }
            put(pass, tables, from, target, false, Expr::Cast(specs, declarator, value.node))
        }
        Expr::SizeofType(specs, declarator) | Expr::AlignofType(specs, declarator) => {
            // A variably modified type's size is computed from its bound.
            type_bounds(pass, tables, declarator)?;
            let ty = bind::named_type(tables, specs, declarator)
                .ok_or_else(|| pass.error(SemaErrorKind::WrongOperand("a type"), at))?;
            if tables.ty(ty).kind == TypeKind::Function
                || tables.ty(ty).size == 0 && tables.ty(ty).kind != TypeKind::Void
            {
                return Err(pass.error(SemaErrorKind::WrongOperand("a complete type"), at));
            }
            // The size or the alignment is kept in the node's binding, read while the
            // type's tags are in scope; a variably modified type's size is computed by
            // the lowering from its bound, and is not kept.
            let of = tables.ty(ty);
            let kept = if matches!(parsed, Expr::AlignofType(..)) { u64::from(of.align) } else { of.size };
            let binding = u32::try_from(kept).unwrap_or(NO_BINDING);
            put_bound(pass, tables, from, TypeKind::ULong as TypeId, false, parsed, binding)
        }
        Expr::SizeofExpr(operand) | Expr::AlignofExpr(operand) => {
            // The operand is not evaluated, and keeps the type it has as written.
            pass.unevaluated += 1;
            let value = expression(pass, tables, operand);
            pass.unevaluated -= 1;
            let value = value?;
            let ty = tables.ty(value.ty);
            if ty.kind == TypeKind::Function || ty.size == 0 && ty.kind != TypeKind::Void {
                return Err(pass.error(SemaErrorKind::WrongOperand("a complete type"), at));
            }
            let node = match parsed {
                Expr::SizeofExpr(_) => Expr::SizeofExpr(value.node),
                Expr::AlignofExpr(_) => Expr::AlignofExpr(value.node),
                _ => parsed,
            };
            put(pass, tables, from, TypeKind::ULong as TypeId, false, node)
        }
        Expr::Offsetof(specs, declarator, designator) => {
            let ty = bind::named_type(tables, specs, declarator)
                .ok_or_else(|| pass.error(SemaErrorKind::WrongOperand("a type"), at))?;
            let record = bare(tables, ty);
            let name = tables.name(designator.start);
            if !matches!(record.kind, TypeKind::Struct | TypeKind::Union)
                || member(tables, unqualified(tables, ty), name).is_none()
            {
                return Err(pass.error(SemaErrorKind::Unbound(name), designator.start));
            }
            // The offset is computed here, while the block's tags are in scope: the
            // lowering reads it from the node's binding, which for this node is the
            // offset and not an identifier's.
            let offset = bind::member_offset(&mut *tables, specs, declarator, designator)
                .ok_or_else(|| pass.error(SemaErrorKind::WrongOperand("a member"), designator.start))?;
            let offset = u32::try_from(offset)
                .map_err(|_| pass.error(SemaErrorKind::WrongOperand("a member within 4 GB"), at))?;
            put_bound(pass, tables, from, TypeKind::ULong as TypeId, false, parsed, offset)
        }
        Expr::Compound(specs, declarator, list) => {
            // An unnamed object of the type the records name, initialized as a declared
            // one is: its items are typed as an initializer's, and it is an lvalue.
            let record = Initializer { span: list, braced: true };
            let ty = bind::literal_type(tables, specs, declarator, record)
                .map_err(|found| pass.error(SemaErrorKind::Declaration(found.kind), found.at))?;
            let which = tables.len(declare::Table::Initializers);
            tables.push_initializer(record).map_err(|_| pass.error(SemaErrorKind::OutOfStorage, at))?;
            initializer(pass, tables, which, ty)?;
            put_bound(pass, tables, from, ty, true, parsed, INITIALIZER | which)
        }
        Expr::StmtExpr(span) => {
            let compound =
                tables.read_block(span).map_err(|found| pass.error(SemaErrorKind::Statement(found.kind), found.at))?;
            let Stmt::Compound { first, .. } = tables.stmt(compound) else {
                return Err(pass.error(SemaErrorKind::Unsupported("a statement expression's block"), at));
            };
            tables.open_scope();
            let found = block(pass, tables, first);
            tables.close_scope();
            found?;
            // The value of the last statement, when it is an expression statement's, is
            // the one the block's typing gave it: within the block's scope, where what
            // the block declares is bound.
            let mut last = first;
            while tables.next_stmt(last) != body::NO_STMT {
                last = tables.next_stmt(last);
            }
            let node = match tables.stmt(last) {
                Stmt::Expr { .. } => tables.operands(last).first,
                _ => NO_NODE,
            };
            let ty = if node == NO_NODE { TypeKind::Void as TypeId } else { tables.typed(node).ty };
            tables.set_operands(compound, Operands::one(node));
            let index = tables
                .push_typed(from, Typed { ty, lvalue: false, node: parsed, block: compound, binding: NO_BINDING })
                .ok_or_else(|| pass.error(SemaErrorKind::OutOfStorage, at))?;
            Ok(Val { node: index, from, ty, lvalue: false })
        }
        Expr::VaArg(list, specs, declarator) => {
            // The list is a `va_list`, as GCC takes one: the type `__builtin_va_list`
            // names, or a pointer to its element. The operand is the pointer to the
            // element, as an array's value is.
            let named = expression(pass, tables, list)?;
            if !is_va_list(tables, named.ty) {
                return Err(pass.error(SemaErrorKind::WrongOperand("a va_list"), at));
            }
            let value = value_of(pass, tables, named, at)?;
            let ty = bind::named_type(tables, specs, declarator)
                .ok_or_else(|| pass.error(SemaErrorKind::WrongOperand("a type"), at))?;
            if !tables.ty(ty).is_complete() {
                return Err(pass.error(SemaErrorKind::WrongOperand("a complete type"), at));
            }
            put(pass, tables, from, ty, false, Expr::VaArg(value.node, specs, declarator))
        }
        Expr::Convert(..) => Err(pass.error(SemaErrorKind::Unsupported("a conversion node in a parse tree"), at)),
        Expr::AsmOperand { .. } => {
            Err(pass.error(SemaErrorKind::Unsupported("an asm operand outside its statement"), at))
        }
    }
}

/// The pointer arithmetic `pointer` takes part in: the pointed-to type is complete or
/// `void`, as GCC's extension has it.
fn pointable<T: Context>(pass: &Pass, tables: &T, pointer: Val) -> Typed_<Val> {
    let pointed = bare(tables, pointer.ty).target;
    if !tables.ty(pointed).is_complete() && pointed != TypeKind::Void as TypeId {
        return Err(pass.error(SemaErrorKind::IncompatibleOperands, tables.expr_tokens(pointer.from).start));
    }
    Ok(pointer)
}

/// Types a unary operation.
fn unary<T: Context>(pass: &mut Pass, tables: &mut T, from: u32, op: Unary, operand: u32, at: u32) -> Typed_<Val> {
    match op {
        Unary::Address => {
            let value = expression(pass, tables, operand)?;
            let function = !value.lvalue && tables.ty(value.ty).kind == TypeKind::Function;
            // The member the operand is, when it is one: a bit-field has no address.
            let bit_field = match tables.typed(value.node).node {
                Expr::Member(base, name, arrow) => {
                    let base = tables.typed(base).ty;
                    let record = if arrow { bare(tables, base).target } else { base };
                    member(tables, unqualified(tables, record), name).is_some_and(|found| found.bit_width != 0)
                }
                _ => false,
            };
            if !value.lvalue && !function {
                return Err(pass.error(SemaErrorKind::NotAnLvalue, at));
            }
            if bit_field {
                return Err(pass.error(SemaErrorKind::NotAnLvalue, at));
            }
            let register = match tables.expr(operand) {
                Expr::Ident(name) => {
                    matches!(tables.scoped(name), Some(Scoped::Object(local)) if local.storage & REGISTER != 0)
                }
                _ => false,
            };
            if register {
                return Err(pass.error(SemaErrorKind::AddressOfRegister, at));
            }
            let pointer = add(tables, Type::pointer(value.ty), at)?;
            put(pass, tables, from, pointer, false, Expr::Unary(op, value.node))
        }
        Unary::Deref => {
            let pointer = rvalue(pass, tables, operand)?;
            let pointed = bare(tables, pointer.ty);
            if pointed.kind != TypeKind::Pointer {
                return Err(pass.error(SemaErrorKind::WrongOperand("a pointer"), at));
            }
            let ty = pointed.target;
            put(pass, tables, from, ty, bare(tables, ty).kind != TypeKind::Function, Expr::Unary(op, pointer.node))
        }
        Unary::Not => {
            let value = scalar(pass, tables, operand)?;
            put(pass, tables, from, TypeKind::Int as TypeId, false, Expr::Unary(op, value.node))
        }
        Unary::Plus | Unary::Minus | Unary::BitNot => {
            let value = rvalue(pass, tables, operand)?;
            if op == Unary::BitNot {
                integer(pass, tables, value, operand)?;
            } else if !bare(tables, value.ty).is_arithmetic() {
                return Err(pass.error(SemaErrorKind::WrongOperand("an arithmetic operand"), at));
            }
            let value = promote(pass, tables, value)?;
            put(pass, tables, from, value.ty, false, Expr::Unary(op, value.node))
        }
        Unary::PreInc | Unary::PreDec | Unary::PostInc | Unary::PostDec => {
            let value = kept(pass, tables, |pass, tables| modifiable(pass, tables, operand))?;
            let ty = bare(tables, value.ty);
            if !ty.is_arithmetic() && ty.kind != TypeKind::Pointer {
                return Err(pass.error(SemaErrorKind::NotScalar, at));
            }
            if ty.kind == TypeKind::Pointer {
                pointable(pass, tables, value)?;
            }
            let ty = unqualified(tables, value.ty);
            put(pass, tables, from, ty, false, Expr::Unary(op, value.node))
        }
    }
}

/// Types a binary operation: its operands converted as the operator takes them, and
/// the type of its result.
fn binary<T: Context>(
    pass: &mut Pass,
    tables: &mut T,
    from: u32,
    op: Binary,
    left: u32,
    right: u32,
    at: u32,
) -> Typed_<Val> {
    // The left operand of a comma is a statement of its own, whose value is discarded;
    // a logical operator's operands are the conditions of statements: kept.
    let logical = op == Binary::LogAnd || op == Binary::LogOr;
    pass.discarded += u32::from(op == Binary::Comma);
    let l = rvalue(pass, tables, left);
    pass.discarded -= u32::from(op == Binary::Comma);
    let l = l?;
    let r = if logical {
        kept(pass, tables, |pass, tables| rvalue(pass, tables, right))?
    } else {
        rvalue(pass, tables, right)?
    };
    let (l, r, ty) = binary_values(pass, tables, op, l, r, at)?;
    put(pass, tables, from, ty, false, Expr::Binary(op, l, r))
}

/// The operands of the operation `op` on the values `left` and `right`, converted as
/// the operator takes them, and the type of the result.
fn binary_values<T: Context>(
    pass: &mut Pass,
    tables: &mut T,
    op: Binary,
    left: Val,
    right: Val,
    at: u32,
) -> Typed_<(u32, u32, TypeId)> {
    let integer_result = TypeKind::Int as TypeId;
    let (lt, rt) = (bare(tables, left.ty), bare(tables, right.ty));
    let pointers = lt.kind == TypeKind::Pointer && rt.kind == TypeKind::Pointer;
    match op {
        Binary::LogAnd | Binary::LogOr => {
            scalar_value(pass, tables, left, at)?;
            scalar_value(pass, tables, right, at)?;
            Ok((left.node, right.node, integer_result))
        }
        Binary::Comma => Ok((left.node, right.node, right.ty)),
        Binary::Less | Binary::Greater | Binary::LessEq | Binary::GreaterEq | Binary::Eq | Binary::NotEq => {
            if lt.is_arithmetic() && rt.is_arithmetic() {
                let (l, r, _) = usual(pass, tables, left, right, at)?;
                return Ok((l, r, integer_result));
            }
            if pointers && pointees_agree(tables, unqualified(tables, lt.target), unqualified(tables, rt.target)) {
                return Ok((left.node, right.node, integer_result));
            }
            if lt.kind == TypeKind::Pointer && is_null_pointer(tables, &right) {
                return Ok((left.node, assign(pass, tables, right, left.ty, at)?, integer_result));
            }
            if rt.kind == TypeKind::Pointer && is_null_pointer(tables, &left) {
                return Ok((assign(pass, tables, left, right.ty, at)?, right.node, integer_result));
            }
            Err(pass.error(SemaErrorKind::IncompatibleOperands, at))
        }
        Binary::Shl | Binary::Shr => {
            integer(pass, tables, left, left.from)?;
            integer(pass, tables, right, right.from)?;
            let left = promote(pass, tables, left)?;
            let right = promote(pass, tables, right)?;
            Ok((left.node, right.node, left.ty))
        }
        Binary::Add | Binary::Sub if pointers && op == Binary::Sub => {
            if !pointees_agree(tables, unqualified(tables, lt.target), unqualified(tables, rt.target)) {
                return Err(pass.error(SemaErrorKind::IncompatibleOperands, at));
            }
            Ok((left.node, right.node, TypeKind::Long as TypeId))
        }
        Binary::Add | Binary::Sub if lt.kind == TypeKind::Pointer && rt.is_integer() => {
            Ok((pointable(pass, tables, left)?.node, right.node, left.ty))
        }
        Binary::Add if rt.kind == TypeKind::Pointer && lt.is_integer() => {
            Ok((left.node, pointable(pass, tables, right)?.node, right.ty))
        }
        Binary::Mul
        | Binary::Div
        | Binary::Add
        | Binary::Sub
        | Binary::Rem
        | Binary::BitAnd
        | Binary::BitXor
        | Binary::BitOr => {
            if !lt.is_arithmetic() || !rt.is_arithmetic() {
                return Err(pass.error(SemaErrorKind::IncompatibleOperands, at));
            }
            let (l, r, ty) = usual(pass, tables, left, right, at)?;
            if matches!(op, Binary::Rem | Binary::BitAnd | Binary::BitXor | Binary::BitOr)
                && !tables.ty(ty).is_integer()
            {
                return Err(pass.error(SemaErrorKind::NotInteger, at));
            }
            Ok((l, r, ty))
        }
    }
}

/// Checks that the value is a scalar: arithmetic or a pointer.
fn scalar_value<T: Context>(pass: &Pass, tables: &T, value: Val, at: u32) -> Typed_<Val> {
    let ty = bare(tables, value.ty);
    if !ty.is_arithmetic() && ty.kind != TypeKind::Pointer {
        return Err(pass.error(SemaErrorKind::NotScalar, at));
    }
    Ok(value)
}

/// Types an assignment: the left operand as a modifiable lvalue, the right converted
/// to the left's type as an assignment does, and the result of the left's type without
/// its qualifiers.
fn assigned<T: Context>(
    pass: &mut Pass,
    tables: &mut T,
    from: u32,
    kind: expr::Assign,
    left: u32,
    right: u32,
    at: u32,
) -> Typed_<Val> {
    let since = tables.uses();
    let l = kept(pass, tables, |pass, tables| modifiable(pass, tables, left))?;
    let ty = unqualified(tables, l.ty);
    let r = kept(pass, tables, |pass, tables| rvalue(pass, tables, right))?;
    let converted = match kind {
        expr::Assign::Plain => {
            let converted = assign(pass, tables, r, l.ty, at)?;
            // The store into the object on the left comes after the right operand is
            // read; the indexes and pointers within the left operand come before it.
            if let Some(declarator) = stored(tables, left) {
                tables.static_used_last(declarator, since);
            }
            converted
        }
        expr::Assign::Compound(op) => {
            // The operation on the value of the left operand and the right operand,
            // converted back to the left's type.
            let value = read(pass, tables, l, at)?;
            let (a, b, result) = binary_values(pass, tables, op, value, r, at)?;
            let computed = tables
                .push_typed(
                    from,
                    Typed {
                        ty: result,
                        lvalue: false,
                        node: Expr::Binary(op, a, b),
                        block: body::NO_STMT,
                        binding: NO_BINDING,
                    },
                )
                .ok_or_else(|| pass.error(SemaErrorKind::OutOfStorage, at))?;
            assign(pass, tables, Val { node: computed, from, ty: result, lvalue: false }, l.ty, at)?
        }
    };
    put(pass, tables, from, ty, false, Expr::Assign(kind, l.node, converted))
}

/// Types a conditional expression: its arms converted to their common type.
fn conditional<T: Context>(
    pass: &mut Pass,
    tables: &mut T,
    from: u32,
    condition: u32,
    then: u32,
    otherwise: u32,
    at: u32,
) -> Typed_<Val> {
    // The arms are read into the statement's result whichever is taken: kept.
    let c = kept(pass, tables, |pass, tables| scalar(pass, tables, condition))?;
    let l = kept(pass, tables, |pass, tables| rvalue(pass, tables, then))?;
    let r = kept(pass, tables, |pass, tables| rvalue(pass, tables, otherwise))?;
    let (lt, rt) = (bare(tables, l.ty), bare(tables, r.ty));
    let record = |ty: Type| matches!(ty.kind, TypeKind::Struct | TypeKind::Union);
    let (l, r, ty) = if lt.is_arithmetic() && rt.is_arithmetic() {
        usual(pass, tables, l, r, at)?
    } else if lt.kind == TypeKind::Pointer && rt.kind == TypeKind::Pointer {
        if !pointees_agree(tables, unqualified(tables, lt.target), unqualified(tables, rt.target)) {
            return Err(pass.error(SemaErrorKind::IncompatibleOperands, at));
        }
        // The composite type: a pointer to `void` when either points to it, else a
        // pointer to the pointee with the qualifiers of both.
        let target = if unqualified(tables, lt.target) == TypeKind::Void as TypeId {
            l.ty
        } else if unqualified(tables, rt.target) == TypeKind::Void as TypeId {
            r.ty
        } else {
            let pointee = tables.ty(lt.target).qualifiers | tables.ty(rt.target).qualifiers;
            let qualified = bind::qualified(tables, unqualified(tables, lt.target), pointee, at)
                .map_err(|found| pass.error(SemaErrorKind::Declaration(found.kind), found.at))?;
            add(tables, Type::pointer(qualified), at)?
        };
        (assign(pass, tables, l, target, at)?, assign(pass, tables, r, target, at)?, target)
    } else if lt.kind == TypeKind::Pointer && is_null_pointer(tables, &r) {
        (l.node, assign(pass, tables, r, l.ty, at)?, l.ty)
    } else if rt.kind == TypeKind::Pointer && is_null_pointer(tables, &l) {
        (assign(pass, tables, l, r.ty, at)?, r.node, r.ty)
    } else if record(lt) && record(rt) && unqualified(tables, l.ty) == unqualified(tables, r.ty) {
        (l.node, r.node, unqualified(tables, l.ty))
    } else if lt.kind == TypeKind::Void && rt.kind == TypeKind::Void {
        // Both arms are void, as a statement's value may be: the conditional is void.
        (l.node, r.node, l.ty)
    } else {
        return Err(pass.error(SemaErrorKind::IncompatibleOperands, at));
    };
    put(pass, tables, from, ty, false, Expr::Cond(c.node, l, r))
}

/// The builtins of GCC's atomic and sync families, whose result is the type their
/// first argument points to and whose arguments are taken as they are written: whether
/// each stores (and returns nothing) or compares (and returns `_Bool`), and whether a
/// memory order follows the operands.
/// The atomic builtin of the hashed `name`: the sync ones, whose memory order is
/// the strongest, and the atomic ones, whose last argument names it.
pub(crate) fn atomic(name: u64) -> Option<Atomic> {
    use crate::pp::expand::name_hash;
    const LOAD: Atomic = Atomic { result: AtomicResult::Pointed, order: true };
    const STORE: Atomic = Atomic { result: AtomicResult::None, order: true };
    const COMPARE: Atomic = Atomic { result: AtomicResult::Bool, order: true };
    const SYNC: Atomic = Atomic { result: AtomicResult::Pointed, order: false };
    const SYNC_BOOL: Atomic = Atomic { result: AtomicResult::Bool, order: false };
    const SYNC_FENCE: Atomic = Atomic { result: AtomicResult::Fence, order: false };
    const FENCE: Atomic = Atomic { result: AtomicResult::Fence, order: true };
    [
        (&b"__sync_synchronize"[..], SYNC_FENCE),
        (&b"__atomic_thread_fence"[..], FENCE),
        (&b"__atomic_signal_fence"[..], FENCE),
        (&b"__atomic_load_n"[..], LOAD),
        (&b"__atomic_store_n"[..], STORE),
        (&b"__atomic_exchange_n"[..], LOAD),
        (&b"__atomic_compare_exchange_n"[..], COMPARE),
        (&b"__atomic_add_fetch"[..], LOAD),
        (&b"__atomic_sub_fetch"[..], LOAD),
        (&b"__atomic_and_fetch"[..], LOAD),
        (&b"__atomic_or_fetch"[..], LOAD),
        (&b"__atomic_xor_fetch"[..], LOAD),
        (&b"__atomic_fetch_add"[..], LOAD),
        (&b"__atomic_fetch_sub"[..], LOAD),
        (&b"__atomic_fetch_and"[..], LOAD),
        (&b"__atomic_fetch_or"[..], LOAD),
        (&b"__atomic_fetch_xor"[..], LOAD),
        (&b"__sync_fetch_and_add"[..], SYNC),
        (&b"__sync_fetch_and_sub"[..], SYNC),
        (&b"__sync_fetch_and_and"[..], SYNC),
        (&b"__sync_fetch_and_or"[..], SYNC),
        (&b"__sync_fetch_and_xor"[..], SYNC),
        (&b"__sync_add_and_fetch"[..], SYNC),
        (&b"__sync_sub_and_fetch"[..], SYNC),
        (&b"__sync_and_and_fetch"[..], SYNC),
        (&b"__sync_or_and_fetch"[..], SYNC),
        (&b"__sync_xor_and_fetch"[..], SYNC),
        (&b"__sync_lock_test_and_set"[..], SYNC),
        (&b"__sync_val_compare_and_swap"[..], SYNC),
        (&b"__sync_bool_compare_and_swap"[..], SYNC_BOOL),
    ]
    .into_iter()
    .find(|(known, _)| name_hash(known) == name)
    .map(|(_, found)| found)
}

/// An atomic builtin's call: what its result is, and whether its last argument is
/// the memory order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Atomic {
    pub(crate) result: AtomicResult,
    pub(crate) order: bool,
}

/// The result of an atomic builtin's call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AtomicResult {
    /// None: the builtin returns nothing.
    None,
    /// The value of the object its pointer argument points to.
    Pointed,
    /// Whether the exchange happened.
    Bool,
    /// None, and no pointer: a fence.
    Fence,
}

/// Types a call: the callee as a pointer to its function, the arguments converted as
/// the prototype takes them or by the default argument promotions, and the result of
/// the function's return type. An atomic or sync builtin's result is the type its
/// pointer argument points to.
fn call<T: Context>(pass: &mut Pass, tables: &mut T, from: u32, callee: u32, args: expr::Args, at: u32) -> Typed_<Val> {
    // A call naming a function nothing declares declares it, `int name()`, where the
    // mode allows the implicit declarations; the diagnostic is the driver's.
    if let Expr::Ident(name) = tables.expr(callee)
        && tables.scoped(name).is_none()
        && tables.symbol(name).is_none()
        && tables.implicit_functions()
    {
        tables.implicit_function(name, at);
    }
    let callee_value = kept(pass, tables, |pass, tables| expression(pass, tables, callee))?;
    let callee_value = value_of(pass, tables, callee_value, at)?;
    let pointed = bare(tables, callee_value.ty);
    if pointed.kind != TypeKind::Pointer || bare(tables, pointed.target).kind != TypeKind::Function {
        return Err(pass.error(SemaErrorKind::BadCall("a function or a pointer to one"), at));
    }
    let function = unqualified(tables, pointed.target);
    let callee_node = callee_value.node;
    let ty = tables.ty(function);
    let prototyped = ty.count & types::PROTOTYPED != 0;
    let atomic = match tables.expr(callee) {
        Expr::Ident(name) => atomic(name),
        _ => None,
    };
    // An atomic builtin's pointer argument is taken as written, and the values after
    // it are converted to the type it points to; the memory order is an `int`.
    let pointee = match atomic {
        Some(Atomic { result: AtomicResult::Fence, .. }) => None,
        Some(_) => {
            let at = tables.arg(args.first).expr;
            let pointer = kept(pass, tables, |pass, tables| rvalue(pass, tables, at))?;
            if bare(tables, pointer.ty).kind != TypeKind::Pointer {
                return Err(pass.error(SemaErrorKind::WrongOperand("a pointer"), tables.expr_tokens(at).start));
            }
            Some(unqualified(tables, bare(tables, pointer.ty).target))
        }
        None => None,
    };
    let (mut first, mut last) = (NO_ARG, NO_ARG);
    let since = tables.uses();
    let mut entry = args.first;
    for index in 0..args.count {
        let at = tables.arg(entry).expr;
        let value = kept(pass, tables, |pass, tables| rvalue(pass, tables, at))?;
        let node = if let (Some(found), Some(pointee)) = (atomic, pointee) {
            let last_value = args.count - u32::from(found.order);
            match index {
                0 => value.node,
                index if index < last_value => assign(pass, tables, value, pointee, tables.expr_tokens(at).start)?,
                _ => assign(pass, tables, value, TypeKind::Int as TypeId, tables.expr_tokens(at).start)?,
            }
        } else if prototyped && index < ty.record_len {
            let param = tables.param(ty.record + index);
            assign(pass, tables, value, param.ty, tables.expr_tokens(at).start)?
        } else {
            default_argument(pass, tables, value)?.node
        };
        last = tables
            .push_typed_arg(node, last)
            .ok_or_else(|| pass.error(SemaErrorKind::OutOfStorage, tables.expr_tokens(at).start))?;
        if first == NO_ARG {
            first = last;
        }
        entry = tables.arg(entry).next;
    }
    // An argument that is the address of a static object of the body is named by the
    // call's statement, which is built after the other arguments are read.
    let mut entry = args.first;
    for _ in 0..args.count {
        let at = tables.arg(entry).expr;
        if let Some(declarator) = addressed_static(tables, at) {
            tables.static_used_last(declarator, since);
        }
        entry = tables.arg(entry).next;
    }
    if prototyped && args.count < ty.record_len {
        return Err(pass.error(SemaErrorKind::BadCall("too few arguments"), at));
    }
    if atomic.is_none() && prototyped && ty.count & types::VARIADIC == 0 && args.count > ty.record_len {
        return Err(pass.error(SemaErrorKind::BadCall("too many arguments"), at));
    }
    let result = match atomic.map(|found| found.result) {
        Some(AtomicResult::None | AtomicResult::Fence) => TypeKind::Void as TypeId,
        Some(AtomicResult::Pointed) => pointee.unwrap_or(TypeKind::Int as TypeId),
        Some(AtomicResult::Bool) => TypeKind::Bool as TypeId,
        None => ty.target,
    };
    put(pass, tables, from, result, false, Expr::Call(callee_node, Args { first, count: args.count }))
}

/// Types `object[index]`, which is `*(object + index)`: an lvalue of the element type.
fn indexed<T: Context>(pass: &mut Pass, tables: &mut T, from: u32, object: u32, index: u32, at: u32) -> Typed_<Val> {
    let since = tables.uses();
    let l = rvalue(pass, tables, object)?;
    let r = rvalue(pass, tables, index)?;
    // An element of an array is found by its index before the array is read.
    if let Some(declarator) = stored(tables, object) {
        tables.static_used_last(declarator, since);
    }
    let (lt, rt) = (bare(tables, l.ty), bare(tables, r.ty));
    let pointer = if lt.kind == TypeKind::Pointer && rt.is_integer() {
        l
    } else if lt.is_integer() && rt.kind == TypeKind::Pointer {
        r
    } else {
        return Err(pass.error(SemaErrorKind::IncompatibleOperands, at));
    };
    let element = bare(tables, pointable(pass, tables, pointer)?.ty).target;
    put(pass, tables, from, element, bare(tables, element).kind != TypeKind::Function, Expr::Index(l.node, r.node))
}

/// The `static` object of the body whose address the expression `root` is: the object
/// itself, as an array decays to a pointer, or the operand of `&`.
fn addressed_static<T: Context>(tables: &T, root: u32) -> Option<u32> {
    let (name, array) = match tables.expr(root) {
        Expr::Ident(name) => (name, true),
        Expr::Unary(Unary::Address, operand) => match tables.expr(operand) {
            Expr::Ident(name) => (name, false),
            _ => return None,
        },
        _ => return None,
    };
    match tables.scoped(name) {
        Some(Scoped::Object(local))
            if local.storage & declare::STATIC != 0 && (!array || bare(tables, local.ty).kind == TypeKind::Array) =>
        {
            Some(local.declarator)
        }
        _ => None,
    }
}

/// The `static` object of the body the expression `root` is an element or a member of,
/// reached through arrays and members only: the object an assignment to it stores into,
/// read after its index and the right operand of the assignment. [`None`] for any other
/// expression, in particular one reached through a pointer, which is read first.
fn stored<T: Context>(tables: &T, root: u32) -> Option<u32> {
    match tables.expr(root) {
        Expr::Index(object, _) | Expr::Member(object, _, false) => stored(tables, object),
        Expr::Ident(name) => match tables.scoped(name) {
            Some(Scoped::Object(local))
                if local.storage & declare::STATIC != 0 && bare(tables, local.ty).kind != TypeKind::Pointer =>
            {
                Some(local.declarator)
            }
            _ => None,
        },
        _ => None,
    }
}

/// Types a member access through the object `object`: the member's type, qualified as
/// the object's type is, an lvalue when the object is one.
fn member_of<T: Context>(
    pass: &mut Pass,
    tables: &mut T,
    from: u32,
    object: u32,
    name: u64,
    arrow: bool,
    at: u32,
) -> Typed_<Val> {
    let base = if arrow {
        let pointer = rvalue(pass, tables, object)?;
        let pointed = bare(tables, pointer.ty);
        if pointed.kind != TypeKind::Pointer
            || !matches!(bare(tables, pointed.target).kind, TypeKind::Struct | TypeKind::Union)
        {
            return Err(pass.error(SemaErrorKind::WrongOperand("a pointer to a structure or union"), at));
        }
        Val { ty: pointed.target, lvalue: true, node: pointer.node, from: object }
    } else {
        let value = expression(pass, tables, object)?;
        if !matches!(bare(tables, value.ty).kind, TypeKind::Struct | TypeKind::Union) {
            return Err(pass.error(SemaErrorKind::WrongOperand("a structure or union"), at));
        }
        value
    };
    let member = member(tables, unqualified(tables, base.ty), name)
        .ok_or_else(|| pass.error(SemaErrorKind::Unbound(name), at))?;
    let qualifiers = tables.ty(base.ty).qualifiers;
    let ty = if qualifiers != 0 {
        bind::qualified(tables, member.ty, qualifiers, at)
            .map_err(|found| pass.error(SemaErrorKind::Declaration(found.kind), found.at))?
    } else {
        member.ty
    };
    let lvalue = base.lvalue && bare(tables, ty).kind != TypeKind::Function;
    put(pass, tables, from, ty, lvalue, Expr::Member(base.node, name, arrow))
}

/// The decay of the array or function designator `value` to a pointer.
fn decay<T: Context>(pass: &Pass, tables: &mut T, value: Val, at: u32) -> Typed_<Val> {
    let (qualifiers, array) = (tables.ty(value.ty).qualifiers, tables.ty(unqualified(tables, value.ty)));
    let element = if array.kind == TypeKind::Array { array.target } else { unqualified(tables, value.ty) };
    // A qualified array qualifies its elements, which the pointer then points to.
    let element = if array.kind == TypeKind::Array && qualifiers != 0 {
        bind::qualified(tables, element, qualifiers, at)
            .map_err(|found| pass.error(SemaErrorKind::Declaration(found.kind), found.at))?
    } else {
        element
    };
    let pointer = add(tables, Type::pointer(element), at)?;
    let typed = Typed {
        ty: pointer,
        lvalue: false,
        node: Expr::Convert(Convert::Decay, value.node),
        block: body::NO_STMT,
        binding: NO_BINDING,
    };
    let node = tables.push_typed(value.from, typed).ok_or_else(|| pass.error(SemaErrorKind::OutOfStorage, at))?;
    Ok(Val { node, from: value.from, ty: pointer, lvalue: false })
}

/// The value of the expression typed as `value`: an array or a function designator
/// decays to a pointer, an lvalue is read and a qualified type loses its qualifiers.
fn value_of<T: Context>(pass: &mut Pass, tables: &mut T, value: Val, at: u32) -> Typed_<Val> {
    let kind = bare(tables, value.ty).kind;
    if kind == TypeKind::Function || kind == TypeKind::Array && value.lvalue {
        return decay(pass, tables, value, at);
    }
    if value.lvalue || tables.ty(value.ty).qualifiers != 0 {
        return read(pass, tables, value, at);
    }
    Ok(value)
}
