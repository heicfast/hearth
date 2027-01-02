//! The binding pass: the declarations of a unit, as the grammar of `hearth_abi::declare`
//! read them into tables, resolved in order of position into types, layouts and names.
//! The pass folds over the declarations: each is resolved with the typedefs, tags and
//! enumerators the declarations before it bound, and binds its own. Everything it reads
//! and writes goes through [`Tables`], which the host backs with maps and vectors and a
//! device kernel with open-addressed tables: the rules are written once.
//!
//! A specifier list resolves to a base type; a declarator derives its type from the
//! base through its layers, from the outermost in: the pointers, then the arrays and
//! the functions, each bound evaluated where it is written. A structure or union
//! defined in a specifier list is laid out as its members resolve, by
//! [`types::layout`], with the `packed` and `aligned` attributes the specifier list
//! carries; an enumeration's enumerators are valued as they are read, each visible to
//! the next. A name is bound unless an earlier declaration of it disagrees in kind or
//! in type.
//!
//! Constant expressions are evaluated by [`expr::evaluate`] through the tables
//! themselves, which are [`expr::Resolver`]s: names resolve to the enumerators
//! bound so far, and the types casts and `sizeof`s name through the same rules, in the
//! x86-64 model's integers of 64 bits at most.

use crate::TokenKind;
use crate::declare::Span;
use crate::declare::{
    self, Base, DeclarationKind, DeclareErrorKind, InitDeclarator, Layer, MemberDecl, NO_NAME, NO_NODE, ParamDecl,
    Suffix, SuffixKind,
};
use crate::expr::{self, ExprParser, Value};
use crate::pp::expand::{NameHasher, name_hash};
use crate::types::{
    self, Enumerator, INCOMPLETE, Member, NO_BOUND, NO_TYPE, PROTOTYPED, Param, QUAL_ATOMIC, Type, TypeId, TypeKind,
    VARIADIC,
};

/// What a name of the unit names.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolKind {
    Object = 0,
    Function,
    Typedef,
    Enumerator,
}

/// The body of a function that has none.
pub const NO_BODY: u32 = u32::MAX;
/// The section of a symbol that names none.
pub const NO_SECTION: u32 = u32::MAX;
/// Set in [`Symbol::flags`] for `__attribute__((weak))`.
pub const WEAK: u8 = 1;
/// Set in [`Symbol::flags`] for `__attribute__((weakref))`.
pub const WEAK_REF: u8 = 2;
/// Set in [`Symbol::flags`] for a function declared `inline`.
pub const INLINE: u8 = 4;

/// A name the unit binds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Symbol {
    pub name: u64,
    pub kind: SymbolKind,
    /// The type of the object or function; of a typedef, the type it names; of an
    /// enumerator, the type of its value.
    pub ty: TypeId,
    /// The declaration that first bound the name, by number of position.
    pub declaration: u32,
    /// The `EXTERN`, `STATIC` and `THREAD_LOCAL` flags of `hearth_abi::declare`.
    pub storage: u8,
    /// Whether a declaration of the name defines it: a function definition, or an
    /// object declared without `extern`.
    pub definition: bool,
    /// The `{` of a function definition's body, else [`NO_BODY`].
    pub body: u32,
    /// An enumerator's value; else zero.
    pub value: u64,
    /// Whether an object's declaration has an initializer: a second one of a name is
    /// a redefinition, where a second declaration without one is a tentative
    /// definition's.
    pub initialized: bool,
    /// An object's least alignment: its type's, raised by `_Alignas` or `aligned`.
    /// Zero for a function, a typedef or an enumerator.
    pub align: u32,
    /// The name an `asm("...")` after the declarator gives the symbol in the object
    /// file, as [`name_hash`] of its spelling; [`NO_NAME`] when none was written.
    pub assembly: u64,
    /// [`WEAK`] and [`WEAK_REF`].
    pub flags: u8,
    /// The target of `alias("...")` or `weakref("...")`, by name; [`NO_NAME`] for none.
    pub alias: u64,
    /// The section `section("...")` names, in the tables' section names; [`NO_SECTION`]
    /// for the default one.
    pub section: u32,
}

/// What went wrong binding a declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindError {
    pub kind: BindErrorKind,
    /// The declaration, by number of position, and the token the error is at.
    pub declaration: u32,
    pub at: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindErrorKind {
    /// A typedef's name that no declaration before it bound a type for: one of GCC's
    /// predefined types Hearth has no kind for, among others.
    UnboundTypedef(u64),
    /// A tag used as a different kind of type than it was bound as.
    WrongTagKind(u64),
    /// A tag, an enumerator or a typedef of another type bound again.
    Redefinition(u64),
    /// Two declarations of a name with kinds or types that disagree.
    ConflictingDeclaration(u64),
    /// A `static` declaration of a name declared before with external linkage.
    StaticAfterExternal(u64),
    /// A member of function type or of an incomplete type, or an array of unknown size
    /// that is not the last member.
    InvalidMember(u64),
    /// A bit-field whose declared type is no integer or enumeration, whose width is
    /// negative or wider than its type, or a named one of width zero.
    InvalidBitField(u64),
    /// An array bound that is negative or beyond the table's range.
    InvalidArrayBound,
    /// An array whose element type is a function or an incomplete type.
    InvalidArrayElement,
    /// An array of unknown size for a type name.
    MissingArrayBound,
    /// An object declared without `extern` of an incomplete type.
    IncompleteObject,
    /// A parameter of `void`, which stands alone, or of an incomplete type.
    IncompleteParameter,
    /// An object declared `extern` with an initializer.
    ExternWithInitializer,
    /// An `alias` attribute on a declaration that is not `extern`.
    AliasNotExtern,
    /// A `weakref` attribute on a declaration that is not `static`.
    WeakRefNotStatic,
    /// A `weak` attribute on a definition of internal linkage.
    WeakNotPublic,
    /// An `alias` whose target the unit does not define.
    AliasTargetUndefined(u64),
    /// An initializer the writer could not read.
    Initializer(crate::init::InitErrorKind),
    /// A list of type specifiers that names no type.
    NotAType,
    /// An expression that does not evaluate to an integer constant.
    NotConstant(expr::EvalError),
    /// An expression the grammar could not read.
    Expression(expr::ExprErrorKind),
    /// A type name the declaration grammar could not read.
    Declaration(DeclareErrorKind),
    /// An `_Alignas` or `aligned` operand that is no positive power of two.
    InvalidAlignment,
    /// A static assertion whose condition is false.
    AssertionFailed,
    /// A construct the pass does not read yet.
    Unsupported(&'static str),
    /// A table has no room for another record.
    OutOfStorage,
}

/// What went wrong, at a token, before the declaration is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fault {
    pub kind: BindErrorKind,
    pub at: u32,
}

type Resolved<T> = core::result::Result<T, Fault>;

/// The tables the binding pass reads and writes: the grammar's records, by index, and
/// the types, members, parameters and names the pass builds.
pub trait Tables: declare::Context + expr::Context + expr::Resolver {
    fn declaration(&self, index: u32) -> declare::Declaration;
    fn specifier(&self, index: u32) -> declare::Specifiers;
    fn attribute(&self, index: u32) -> declare::Attribute;
    fn declarator(&self, index: u32) -> declare::Declarator;
    fn layer(&self, index: u32) -> Layer;
    fn pointer(&self, index: u32) -> u32;
    fn suffix(&self, index: u32) -> Suffix;
    fn param_decl(&self, index: u32) -> ParamDecl;
    fn member_decl(&self, index: u32) -> MemberDecl;
    fn enumerator_decl(&self, index: u32) -> declare::EnumeratorDecl;
    fn init_declarator(&self, index: u32) -> InitDeclarator;
    fn initializer(&self, index: u32) -> declare::Initializer;

    /// The typed node of the bound of the array suffix `suffix`, which the typing pass
    /// records for a bound that is not an integer constant expression in a scope where
    /// a variably modified type may be declared; [`None`] when it recorded none.
    fn runtime_bound(&self, suffix: u32) -> Option<u32>;
    /// Records the typed node `node` of the bound of the array suffix `suffix`; `false`
    /// when the tables have no room for it.
    fn set_runtime_bound(&mut self, suffix: u32, node: u32) -> bool;

    /// Appends a type; [`None`] when the table has no room.
    fn add_type(&mut self, ty: Type) -> Option<TypeId>;
    fn ty(&self, id: TypeId) -> Type;
    /// Rewrites a type the pass completes: a structure's, union's or enumeration's
    /// record, size and alignment.
    fn complete(&mut self, id: TypeId, ty: Type);
    /// Appends the section the attribute `section("...")` names, whose string literals
    /// are the tokens `tokens`, and returns its index; [`None`] without room.
    fn add_section(&mut self, name: &[u8], tokens: declare::Span) -> Option<u32>;
    /// Appends `count` members without a type: a structure reserves its range in the
    /// table before its members resolve, as a member's type may be a structure defined
    /// inline, whose members would else stand among them. [`None`] without room.
    fn reserve_members(&mut self, count: u32) -> Option<u32>;
    fn set_member(&mut self, index: u32, member: Member);
    /// The `count` members from `start`, as the pass laid them out.
    fn members(&self, start: u32, count: u32) -> &[Member];
    /// Lays out the `count` members from `start` by [`types::layout`] over the
    /// table's types, and returns the size and the alignment.
    fn lay_out(&mut self, start: u32, count: u32, union: bool, packed: bool) -> (u64, u32);
    /// Appends `count` parameters without a type, as [`Tables::reserve_members`] does.
    fn reserve_params(&mut self, count: u32) -> Option<u32>;
    fn set_param(&mut self, index: u32, param: Param);
    fn param(&self, index: u32) -> Param;
    fn add_enumerator(&mut self, enumerator: Enumerator) -> Option<u32>;
    fn enumerator_count(&self) -> u32;
    fn enumerator(&self, index: u32) -> Enumerator;
    /// Binds an enumerator's value, for the constant expressions that name it.
    /// Binds the enumerator of the index `index` in the enumerator table to its value.
    fn bind_enumerator(&mut self, name: u64, value: Value, index: u32);
    /// The value bound for the enumerator `name`.
    fn enumerator_value(&self, name: u64) -> Option<Value>;
    fn typedef(&self, name: u64) -> Option<TypeId>;
    fn bind_typedef(&mut self, name: u64, ty: TypeId);
    fn tag(&self, name: u64) -> Option<TypeId>;
    fn bind_tag(&mut self, name: u64, ty: TypeId);
    fn symbol(&self, name: u64) -> Option<Symbol>;
}

/// The tables a unit's binding writes beyond a body's: a body's declarations bind no
/// symbol of the unit, so a body's tables need not write them.
pub trait FileTables: Tables {
    fn declaration_count(&self) -> u32;
    /// Binds `symbol`, or merges it with the symbol of the same name bound before:
    /// the name keeps its first declaration and gains the later's definition, and an
    /// object of an array of unknown size gains the complete type a later declaration
    /// gives it.
    fn bind_symbol(&mut self, symbol: Symbol);
}

/// The offset in bytes of the member the designator `designator` names in the type its
/// specifier list and abstract declarator name, for an `offsetof`; [`None`] where the
/// type or the member does not resolve.
pub fn member_offset<T: Tables>(tables: &mut T, specs: u32, declarator: u32, designator: Span) -> Option<u64> {
    let mut ty = named_type(tables, specs, declarator)?;
    // The designator: a member's name, then `.name` and `[expression]` in turn.
    let member = |tables: &mut T, ty: TypeId, at: u32| -> Option<Member> {
        let name = tables.name(at);
        crate::sema::member(tables, unqualified(tables, ty), name)
    };
    let mut found = member(tables, ty, designator.start)?;
    let mut offset = u64::from(found.offset);
    let mut at = designator.start + 1;
    while at < designator.end {
        let kind = tables.kind(at);
        match kind {
            TokenKind::Period => {
                ty = unqualified(tables, found.ty);
                found = member(tables, ty, at + 1)?;
                offset += u64::from(found.offset);
                at += 2;
            }
            TokenKind::LBracket => {
                // The index expression, to the `]` that closes the `[`.
                let (mut depth, mut close) = (1u32, at + 1);
                while close < designator.end && depth != 0 {
                    match tables.kind(close) {
                        TokenKind::LBracket => depth += 1,
                        TokenKind::RBracket => depth -= 1,
                        _ => {}
                    }
                    if depth != 0 {
                        close += 1;
                    }
                }
                let span = Span { start: at + 1, end: close };
                let root = expr::ExprParser::new(tables, span).expression().ok()?;
                let index = expr::evaluate(tables, root).ok()?;
                ty = unqualified(tables, found.ty);
                let array = tables.ty(ty);
                let element = tables.ty(unqualified(tables, array.target)).size;
                offset = offset.checked_add((index.as_i128() as u64).checked_mul(element)?)?;
                at = close + 1;
            }
            _ => return None,
        }
    }
    Some(offset)
}

/// A slot of [`Names`]: a name and what it maps to; a name of zero is a free slot.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Slot<V> {
    pub name: u64,
    pub value: V,
}

/// An open-addressed table from a name to a value, the device's form of the host's
/// maps: a power-of-two capacity, a name at the first free slot from its hash. A name
/// of zero is a free slot: only the empty spelling hashes to zero, and no name is
/// empty.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Names<V> {
    pub slots: *mut Slot<V>,
    pub capacity: u32,
}

impl<V: Copy> Names<V> {
    /// The capacity that holds `count` names with room to probe: the next power of two
    /// from twice the count, sixty-four at least.
    pub fn capacity_for(count: usize) -> u32 {
        (2 * count + 64).next_power_of_two() as u32
    }

    /// Where `name` is or would go: the slot's index, and whether the name is there.
    ///
    /// # Safety
    ///
    /// `slots` must hold `capacity` slots.
    pub unsafe fn slot(&self, name: u64) -> (u32, bool) {
        let mask = u64::from(self.capacity - 1);
        let mut slot = name & mask;
        for _ in 0..self.capacity {
            // SAFETY: `slot` is below the capacity.
            let found = unsafe { (*self.slots.add(slot as usize)).name };
            if found == name {
                return (slot as u32, true);
            }
            if found == 0 {
                return (slot as u32, false);
            }
            slot = (slot + 1) & mask;
        }
        (0, false)
    }

    /// The value `name` maps to, when it is in the table.
    ///
    /// # Safety
    ///
    /// As [`Self::slot`]'s.
    pub unsafe fn get(&self, name: u64) -> Option<V> {
        let (slot, found) = unsafe { self.slot(name) };
        // SAFETY: `slot` is below the capacity when found.
        found.then(|| unsafe { (*self.slots.add(slot as usize)).value })
    }

    /// Maps `name` to `value`, over what it mapped to; `false` when the table is full.
    ///
    /// # Safety
    ///
    /// As [`Self::slot`]'s.
    pub unsafe fn insert(&self, name: u64, value: V) -> bool {
        let (slot, found) = unsafe { self.slot(name) };
        if !found && unsafe { (*self.slots.add(slot as usize)).name } != 0 {
            return false;
        }
        unsafe { self.slots.add(slot as usize).write(Slot { name, value }) };
        true
    }
}

impl<V: Copy> Names<V> {
    /// Fills `slots` with `names`, each placed as the device places it; `false` when a
    /// name has no slot.
    pub fn fill(slots: &mut [Slot<V>], names: impl IntoIterator<Item = (u64, V)>) -> bool {
        slots.iter_mut().for_each(|slot| slot.name = 0);
        let table = Names { slots: slots.as_mut_ptr(), capacity: slots.len() as u32 };
        // SAFETY: `slots` holds `capacity` slots.
        names.into_iter().all(|(name, value)| unsafe { table.insert(name, value) })
    }
}

/// The integer type a cast names, as the `TypeKind` of its unqualified type when it is
/// an integer one; the type is unknown when the result is [`None`].
pub fn integer_type<T: Tables>(tables: &mut T, specs: u32, declarator: u32) -> Option<Option<u8>> {
    let named = named_type(tables, specs, declarator)?;
    let ty = tables.ty(named);
    Some(match ty.kind {
        TypeKind::Enum => Some(if ty.size == 4 { crate::expr::INT } else { crate::expr::LONG }),
        kind if ty.is_integer() => Some(kind as u8),
        _ => None,
    })
}

/// The size in bytes of the type a `sizeof` names, and its alignment for an `_Alignof`;
/// [`None`] where the type does not resolve or is incomplete.
pub fn type_layout<T: Tables>(tables: &mut T, specs: u32, declarator: u32) -> Option<(u64, u32)> {
    let named = named_type(tables, specs, declarator)?;
    let ty = tables.ty(named);
    (ty.size != 0).then_some((ty.size, ty.align))
}

/// The type a cast, a `sizeof` or a `typeof` names by its records, when it resolves.
pub fn named_type<T: Tables>(tables: &mut T, specs: u32, declarator: u32) -> Option<TypeId> {
    let base = resolve_specifiers(tables, specs).ok()?;
    resolve_declarator(tables, declarator, base, Role::TypeName).ok()
}

/// The type of a compound literal: the type its records name, resolved as a defined
/// object's is, with an array of unknown size completed by the initializer `init` as
/// an object's initializer completes it.
pub fn literal_type<T: Tables>(
    tables: &mut T,
    specs: u32,
    declarator: u32,
    init: declare::Initializer,
) -> Resolved<TypeId> {
    let base = resolve_specifiers(tables, specs)?;
    let mut ty = resolve_declarator(tables, declarator, base, Role::Object { external: false })?;
    let declared = tables.ty(ty);
    if declared.kind == TypeKind::Array && declared.count == INCOMPLETE {
        let element = tables.ty(declared.target);
        let count = crate::init::element_count(tables, declared.target, init)
            .map_err(|found| Fault { kind: BindErrorKind::Initializer(found.kind), at: found.at })?;
        ty = add(tables, Type::array(declared.target, count, element.size, element.align), init.span.start)?;
    }
    Ok(ty)
}

/// Binds the declaration `which` of the unit with the names the declarations before
/// it bound, and binds its own. Each declarator's type is given to `declared` as it
/// resolves; the declarators after one that fails are given none.
pub fn bind_declaration<T: FileTables>(
    tables: &mut T,
    which: u32,
    declared: &mut impl FnMut(TypeId),
) -> Result<(), BindError> {
    let declaration = tables.declaration(which);
    bind_record(
        tables,
        declaration,
        which,
        Scope::File,
        &mut |tables, symbol, at| bind_name(tables, symbol, at),
        &mut |_, _, ty| declared(ty),
    )
}

/// The scope a declaration is bound in: the unit's, where its names are the unit's
/// symbols, or a block's, where the objects are the block's alone and the enumerators,
/// typedefs and tags go to the block's scope through the tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// The unit's: the functions and objects it declares are its symbols, which `bind`
    /// binds as each declarator resolves.
    File,
    /// A block's: its functions and objects are its own, bound by the caller as the
    /// semantic pass reaches the declarator.
    Block,
}

/// Binds the declaration record `declaration`, by number of position `which`, with the
/// names bound before it. In the unit's scope, each function and object is given to
/// `bind` with the tables and the token its declarator begins at, as it resolves. Each
/// init-declarator's type is given to `declared` with the tables and its index as it
/// resolves; the declarators after one that fails are given none.
pub fn bind_record<T: Tables>(
    tables: &mut T,
    declaration: declare::Declaration,
    which: u32,
    scope: Scope,
    bind: &mut impl FnMut(&mut T, Symbol, u32) -> Resolved<()>,
    declared: &mut impl FnMut(&mut T, u32, TypeId),
) -> Result<(), BindError> {
    let fault = |Fault { kind, at }| BindError { kind, declaration: which, at };
    if declaration.kind == DeclarationKind::Empty {
        // An empty declaration binds nothing.
        return Ok(());
    }
    if declaration.kind == DeclarationKind::Assertion {
        // The condition ends at the comma before the message, when there is one.
        let condition = declare::Span { start: declaration.assertion.start + 1, end: declaration.assertion.end - 1 };
        let holds = condition_value(tables, condition).map(|value| value.bits != 0);
        return match holds {
            Ok(true) => Ok(()),
            Ok(false) => Err(fault(Fault { kind: BindErrorKind::AssertionFailed, at: condition.start })),
            Err(found) => Err(fault(found)),
        };
    }
    let specs = tables.specifier(declaration.specs);
    let enumerators = tables.enumerator_count();
    let base = resolve_specifiers(tables, declaration.specs).map_err(fault)?;
    // The enumerators an enumeration of the specifier list valued: names of the unit.
    for at in enumerators..tables.enumerator_count() {
        let enumerator = tables.enumerator(at);
        let symbol = Symbol {
            name: enumerator.name,
            kind: SymbolKind::Enumerator,
            ty: enumerator.ty,
            declaration: which,
            storage: 0,
            definition: true,
            body: NO_BODY,
            value: enumerator.value as u64,
            initialized: false,
            align: 0,
            assembly: NO_NAME,
            flags: 0,
            alias: NO_NAME,
            section: NO_SECTION,
        };
        if scope == Scope::File {
            bind(tables, symbol, specs.span.start).map_err(fault)?;
        }
    }
    let is_typedef = specs.storage & declare::TYPEDEF != 0;
    let storage = specs.storage & (declare::EXTERN | declare::STATIC | declare::THREAD_LOCAL);
    for at in declaration.declarators.start..declaration.declarators.end {
        let init = tables.init_declarator(at);
        let declarator = tables.declarator(init.declarator);
        let role = if is_typedef { Role::Typedef } else { Role::Object { external: storage & declare::EXTERN != 0 } };
        let mut resolved = resolve_declarator(tables, init.declarator, base, role).map_err(fault)?;
        if init.initializer != NO_NODE {
            let initializer = tables.initializer(init.initializer);
            if storage & declare::EXTERN != 0 {
                return Err(fault(Fault { kind: BindErrorKind::ExternWithInitializer, at: initializer.span.start }));
            }
            // An initializer completes an array of unknown size: its element count is
            // the initializer's, read as the writer reads it.
            let declared = tables.ty(resolved);
            if declared.kind == TypeKind::Array && declared.count == INCOMPLETE {
                let element = tables.ty(declared.target);
                let count = crate::init::element_count(tables, declared.target, initializer)
                    .map_err(|found| fault(Fault { kind: BindErrorKind::Initializer(found.kind), at: found.at }))?;
                resolved = add(
                    tables,
                    Type::array(declared.target, count, element.size, element.align),
                    declarator.span.start,
                )
                .map_err(fault)?;
            }
        }
        // The attributes after the declarator and in the specifier list may give the
        // declared type a machine mode, the object a greater alignment, and the symbol
        // a binding, an alias or a section.
        let layout = attribute_layout(tables, declarator.attributes).map_err(fault)?;
        let list = attribute_layout(tables, specs.attributes).map_err(fault)?;
        let leading = attribute_layout(tables, declaration.attributes).map_err(fault)?;
        let mut layout = layout.with_list(list).with_list(leading);
        layout.align = layout.align.max(alignas(tables, &specs).map_err(fault)?);
        let ty = match layout.mode {
            Some(mode) => apply_mode(tables, resolved, mode, declarator.span.start).map_err(fault)?,
            None => resolved,
        };
        declared(tables, at, ty);
        let function = tables.ty(ty).kind == TypeKind::Function;
        let align = if function { 0 } else { layout.align.max(tables.ty(ty).align) };
        let assembly = assembly_name(tables, declarator.attributes).map_err(fault)?;
        // The bindings the attributes give, by GCC's rules: an alias is no definition
        // — an object's is declared `extern`, as a declaration without it would be a
        // tentative one — a weak reference has internal linkage, and no definition of
        // internal linkage is weak. A weak reference is no definition, an alias is one.
        let external = storage & declare::EXTERN != 0;
        let internal = storage & declare::STATIC != 0;
        let at = declarator.span.start;
        let defines = is_typedef || function && declaration.kind == DeclarationKind::Function || !function && !external;
        if layout.alias != NO_NAME && !layout.weakref && defines {
            return Err(fault(Fault { kind: BindErrorKind::AliasNotExtern, at }));
        }
        if layout.weakref && (!internal || is_typedef) {
            return Err(fault(Fault { kind: BindErrorKind::WeakRefNotStatic, at }));
        }
        if layout.weak && internal && !external && !is_typedef {
            return Err(fault(Fault { kind: BindErrorKind::WeakNotPublic, at }));
        }
        let alias = layout.alias != NO_NAME;
        let symbol = Symbol {
            name: declarator.name,
            kind: if is_typedef {
                SymbolKind::Typedef
            } else if function {
                SymbolKind::Function
            } else {
                SymbolKind::Object
            },
            ty,
            declaration: which,
            storage,
            definition: !layout.weakref && (alias || defines),
            body: if declaration.kind == DeclarationKind::Function { declaration.body } else { NO_BODY },
            value: 0,
            align,
            initialized: init.initializer != NO_NODE,
            assembly,
            flags: (u8::from(layout.weak) * WEAK)
                | (u8::from(layout.weakref) * WEAK_REF)
                | (u8::from(function && specs.function & 1 != 0) * INLINE),
            alias: layout.alias,
            section: layout.section,
        };
        if scope == Scope::File {
            bind(tables, symbol, declarator.span.start).map_err(fault)?;
        }
        if is_typedef {
            tables.bind_typedef(declarator.name, ty);
        }
    }
    Ok(())
}

/// Completes the definition of the object `name` when it is of an array of unknown
/// size and no initializer gave the array its bound: a tentative definition, which GCC
/// takes for an array of one element; and checks that an alias names a symbol the unit
/// defines. Called for every name once the unit is bound, as the later declarations an
/// alias's target or an array's bound may come in are then all bound. [`Err`] names the
/// target of an alias the unit does not define, or that the type table has no room.
pub fn complete_definition<T: FileTables>(tables: &mut T, name: u64) -> Result<(), BindErrorKind> {
    let Some(symbol) = tables.symbol(name) else { return Ok(()) };
    if symbol.alias != NO_NAME && symbol.flags & WEAK_REF == 0 {
        let defined = tables.symbol(symbol.alias).is_some_and(|target| target.definition);
        if !defined {
            return Err(BindErrorKind::AliasTargetUndefined(symbol.alias));
        }
    }
    if symbol.kind != SymbolKind::Object || !symbol.definition {
        return Ok(());
    }
    let declared = tables.ty(symbol.ty);
    if declared.kind != TypeKind::Array || declared.count != INCOMPLETE {
        return Ok(());
    }
    let element = tables.ty(declared.target);
    let Some(completed) = tables.add_type(Type::array(declared.target, 1, element.size, element.align)) else {
        return Err(BindErrorKind::OutOfStorage);
    };
    tables.bind_symbol(Symbol { ty: completed, ..symbol });
    Ok(())
}

/// Binds `symbol`'s name, unless an earlier declaration of it disagrees: in kind, or
/// in type. A typedef of the same type again binds nothing new. Otherwise the name's
/// record becomes what the declarations say together, by C 6.2.7 and as GCC applies
/// it: a definition's storage is the name's, as a `static` function's is after its
/// plain declaration, and otherwise a declaration after an `extern` one gives it; a
/// prototype after a declaration without one gives a function its parameters; the
/// greatest alignment, the first assembler name and the body stand; an object of an
/// array of unknown size gains the bound a later declaration gives it; and `static`
/// follows no external linkage. A second body or initializer is a redefinition.
fn bind_name<T: FileTables>(tables: &mut T, symbol: Symbol, at: u32) -> Resolved<()> {
    let conflict = |kind: BindErrorKind| Err(Fault { kind, at });
    if let Some(previous) = tables.symbol(symbol.name) {
        match (previous.kind, symbol.kind) {
            (SymbolKind::Typedef, SymbolKind::Typedef) if compatible(tables, previous.ty, symbol.ty) => return Ok(()),
            (SymbolKind::Enumerator, SymbolKind::Enumerator) => {
                return conflict(BindErrorKind::Redefinition(symbol.name));
            }
            (before, now) if before != now => return conflict(BindErrorKind::ConflictingDeclaration(symbol.name)),
            (SymbolKind::Typedef, _) => return conflict(BindErrorKind::Redefinition(symbol.name)),
            _ if compatible(tables, previous.ty, symbol.ty) => {}
            _ => return conflict(BindErrorKind::ConflictingDeclaration(symbol.name)),
        }
        if previous.storage & declare::STATIC == 0 && symbol.storage & declare::STATIC != 0 {
            return conflict(BindErrorKind::StaticAfterExternal(symbol.name));
        }
        // A function's body or an object's initializer stands once.
        let aliased = |symbol: &Symbol| symbol.alias != NO_NAME && symbol.flags & WEAK_REF == 0;
        if previous.body != NO_BODY && symbol.body != NO_BODY
            || previous.initialized && symbol.initialized
            || previous.definition && aliased(&symbol) && !aliased(&previous)
            || aliased(&previous) && symbol.definition && !aliased(&symbol)
        {
            return conflict(BindErrorKind::Redefinition(symbol.name));
        }
        let (before, now) = (tables.ty(previous.ty), tables.ty(symbol.ty));
        let prototyped = previous.kind == SymbolKind::Function && now.count & types::PROTOTYPED != 0;
        // An object of an array of unknown size gains the bound a later declaration
        // gives it.
        let completed = previous.kind == SymbolKind::Object
            && before.kind == TypeKind::Array
            && before.count == INCOMPLETE
            && now.kind == TypeKind::Array
            && now.count != INCOMPLETE;
        tables.bind_symbol(Symbol {
            definition: previous.definition || symbol.definition,
            body: if symbol.body == NO_BODY { previous.body } else { symbol.body },
            storage: if symbol.definition || previous.storage & declare::EXTERN != 0 {
                symbol.storage
            } else {
                previous.storage
            },
            align: previous.align.max(symbol.align),
            assembly: if previous.assembly == NO_NAME { symbol.assembly } else { previous.assembly },
            flags: previous.flags | symbol.flags,
            alias: if previous.alias == NO_NAME { symbol.alias } else { previous.alias },
            section: if previous.section == NO_SECTION { symbol.section } else { previous.section },
            ty: if prototyped || completed { symbol.ty } else { previous.ty },
            ..previous
        });
        return Ok(());
    }
    tables.bind_symbol(symbol);
    Ok(())
}

/// Whether two types agree for two declarations of one name to be compatible: the same
/// kind and qualifiers and, recursively, the same targets; arrays agree when a bound is
/// unknown on either side; functions agree in their return type and, when both are
/// prototypes, in their parameters.
/// Whether the types `a` and `b` are compatible, as C's rules take them: the same
/// qualified type, pointers to compatible types, arrays of compatible element types
/// and equal or unknown bounds, the same tag, and functions of compatible return and
/// parameter types.
pub(crate) fn compatible<T: Tables>(tables: &T, a: TypeId, b: TypeId) -> bool {
    if a == b {
        return true;
    }
    let (a, b) = (tables.ty(a), tables.ty(b));
    if a.kind != b.kind || a.qualifiers != b.qualifiers {
        return false;
    }
    match a.kind {
        TypeKind::Pointer | TypeKind::Qualified => compatible(tables, a.target, b.target),
        TypeKind::Array => {
            (a.count == b.count || a.count == INCOMPLETE || b.count == INCOMPLETE)
                && compatible(tables, a.target, b.target)
        }
        TypeKind::Struct | TypeKind::Union | TypeKind::Enum => a.record != 0 && a.record == b.record,
        TypeKind::Function => {
            compatible(tables, a.target, b.target)
                && (a.count & PROTOTYPED == 0
                    || b.count & PROTOTYPED == 0
                    || a.count & VARIADIC == b.count & VARIADIC
                        && a.record_len == b.record_len
                        && (0..a.record_len).all(|at| {
                            compatible(tables, tables.param(a.record + at).ty, tables.param(b.record + at).ty)
                        }))
        }
        _ => true,
    }
}

/// What a declarator declares, which tells whether a type may be incomplete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    /// An object or function declared in the unit.
    Object { external: bool },
    /// A member of a structure or union; `last` when no member follows it, as only
    /// the last may be an array of unknown size.
    Member { last: bool },
    /// A parameter of a function's type.
    Parameter,
    /// A typedef's name: of any type, complete or not.
    Typedef,
    /// A type name: a cast's, a `sizeof`'s, a `typeof`'s.
    TypeName,
}

/// Resolves the specifier list `index` to the type it names, its qualifiers included.
pub(crate) fn resolve_specifiers<T: Tables>(tables: &mut T, index: u32) -> Resolved<TypeId> {
    let specs = tables.specifier(index);
    let at = specs.span.start;
    let ty = match specs.kind {
        declare::SpecKind::Default => Ok(TypeKind::Int as TypeId),
        declare::SpecKind::Basic if specs.base & Base::Complex as u8 != 0 => {
            Err(Fault { kind: BindErrorKind::Unsupported("_Complex"), at })
        }
        declare::SpecKind::Basic => basic_type(&specs).ok_or(Fault { kind: BindErrorKind::NotAType, at }),
        declare::SpecKind::TypedefName => {
            tables.typedef(specs.name).ok_or(Fault { kind: BindErrorKind::UnboundTypedef(specs.name), at })
        }
        declare::SpecKind::Struct | declare::SpecKind::Union => {
            let union = specs.kind == declare::SpecKind::Union;
            let kind = if union { TypeKind::Union } else { TypeKind::Struct };
            let ty = match specs.name {
                NO_NAME => add(tables, record(kind), at)?,
                name => match tables.tag(name) {
                    Some(ty) if tables.ty(ty).kind == kind => ty,
                    Some(_) => return Err(Fault { kind: BindErrorKind::WrongTagKind(name), at }),
                    None => {
                        let ty = add(tables, record(kind), at)?;
                        tables.bind_tag(name, ty);
                        ty
                    }
                },
            };
            if !specs.record.is_empty() {
                define_record(tables, ty, &specs)?;
            }
            Ok(ty)
        }
        declare::SpecKind::Enum => {
            let ty = match specs.name {
                NO_NAME => add(tables, record(TypeKind::Enum), at)?,
                name => match tables.tag(name) {
                    Some(ty) if tables.ty(ty).kind == TypeKind::Enum => ty,
                    Some(_) => return Err(Fault { kind: BindErrorKind::WrongTagKind(name), at }),
                    None => {
                        let ty = add(tables, record(TypeKind::Enum), at)?;
                        tables.bind_tag(name, ty);
                        ty
                    }
                },
            };
            if !specs.record.is_empty() {
                define_enum(tables, ty, &specs)?;
            }
            Ok(ty)
        }
        declare::SpecKind::Typeof | declare::SpecKind::Atomic => {
            // The operand is a type name here; the type of an expression is known once
            // the bodies are read.
            let operand = declare::Span { start: specs.operand.start + 1, end: specs.operand.end - 1 };
            let mut parser = declare::Parser::new(tables, operand);
            if !parser.begins_type(operand.start) {
                return Err(Fault { kind: BindErrorKind::Unsupported("typeof of an expression"), at });
            }
            let (inner_specs, inner_declarator) = parser
                .type_name()
                .map_err(|found| Fault { kind: BindErrorKind::Declaration(found.kind), at: found.at })?;
            let inner = resolve_specifiers(tables, inner_specs)?;
            let ty = resolve_declarator(tables, inner_declarator, inner, Role::TypeName)?;
            if specs.kind == declare::SpecKind::Atomic { qualified(tables, ty, QUAL_ATOMIC, at) } else { Ok(ty) }
        }
        declare::SpecKind::Auto => Err(Fault { kind: BindErrorKind::Unsupported("__auto_type"), at }),
    }?;
    if specs.qualifiers == 0 { Ok(ty) } else { qualified(tables, ty, specs.qualifiers, at) }
}

/// A structure, union or enumeration before its record is bound: of no size.
fn record(kind: TypeKind) -> Type {
    Type { kind, qualifiers: 0, target: NO_TYPE, count: 0, record: 0, record_len: 0, size: 0, align: 0 }
}

fn add<T: Tables>(tables: &mut T, ty: Type, at: u32) -> Resolved<TypeId> {
    tables.add_type(ty).ok_or(Fault { kind: BindErrorKind::OutOfStorage, at })
}

/// The type `qualifiers` qualifies; `ty` itself when there are none. A qualified
/// type's qualifiers merge with the ones it has.
pub(crate) fn qualified<T: Tables>(tables: &mut T, ty: TypeId, qualifiers: u8, at: u32) -> Resolved<TypeId> {
    if qualifiers == 0 {
        return Ok(ty);
    }
    let under = tables.ty(ty);
    let (target, merged) = if under.kind == TypeKind::Qualified {
        (under.target, under.qualifiers | qualifiers)
    } else {
        (ty, qualifiers)
    };
    add(
        tables,
        Type {
            kind: TypeKind::Qualified,
            qualifiers: merged,
            target,
            count: 0,
            record: under.record,
            record_len: under.record_len,
            size: under.size,
            align: under.align,
        },
        at,
    )
}

/// The type of a qualified one: itself when it is not one.
pub fn unqualified<T: Tables>(tables: &T, mut ty: TypeId) -> TypeId {
    while tables.ty(ty).kind == TypeKind::Qualified {
        ty = tables.ty(ty).target;
    }
    ty
}

/// The basic type a list of the basic type keywords names.
fn basic_type(specs: &declare::Specifiers) -> Option<TypeId> {
    use TypeKind::{
        Bool, Char, Double, Float, Int, Int128, Long, LongDouble, LongLong, SChar, Short, UChar, UInt, UInt128, ULong,
        ULongLong, UShort, Void,
    };
    let base = |flag: Base| specs.base == flag as u8;
    // The sign the keywords give: none, `signed` or `unsigned`; both is no type.
    let sign = match (specs.signed, specs.unsigned) {
        (false, false) => 0,
        (true, false) => 1,
        (false, true) => 2,
        (true, true) => return None,
    };
    let pick = |plain: TypeKind, signed: TypeKind, unsigned: TypeKind| [plain, signed, unsigned][sign] as TypeId;
    if specs.short {
        return (specs.base == 0 || base(Base::Int)).then(|| pick(Short, Short, UShort));
    }
    Some(match specs.longs {
        0 if specs.base == 0 || base(Base::Int) => pick(Int, Int, UInt),
        0 if base(Base::Char) => pick(Char, SChar, UChar),
        0 if base(Base::Void) && sign == 0 => Void as TypeId,
        0 if base(Base::Bool) && sign == 0 => Bool as TypeId,
        0 if base(Base::Float) && sign == 0 => Float as TypeId,
        0 if base(Base::Double) && sign == 0 => Double as TypeId,
        0 if base(Base::Int128) => pick(Int128, Int128, UInt128),
        1 if base(Base::Double) && sign == 0 => LongDouble as TypeId,
        1 if specs.base == 0 || base(Base::Int) => pick(Long, Long, ULong),
        2 if specs.base == 0 || base(Base::Int) => pick(LongLong, LongLong, ULongLong),
        _ => return None,
    })
}

const ASM: u64 = name_hash(b"asm");
const ASM_GNU: u64 = name_hash(b"__asm__");

const WEAK_WORD: u64 = name_hash(b"weak");
const WEAK_GNU: u64 = name_hash(b"__weak__");
const ALIAS_WORD: u64 = name_hash(b"alias");
const ALIAS_GNU: u64 = name_hash(b"__alias__");
const WEAKREF_WORD: u64 = name_hash(b"weakref");
const WEAKREF_GNU: u64 = name_hash(b"__weakref__");
const SECTION_WORD: u64 = name_hash(b"section");
const SECTION_GNU: u64 = name_hash(b"__section__");

/// The string literal an attribute's parentheses hold, `alias("...")`'s or
/// `section("...")`'s: the bytes of its literals concatenated, 256 at most, in a buffer
/// of that size and the bytes' count.
#[cfg_attr(feature = "device", inline(never))]
fn string_operand<T: Tables>(tables: &mut T, tokens: declare::Span, at: u32) -> Resolved<([u8; 256], usize)> {
    let mut name = [0u8; 256];
    let mut length = 0usize;
    let mut buffer = [0u8; 64];
    for token in tokens.start..tokens.end {
        if tables.kind(token) != TokenKind::StringLiteral {
            return Err(Fault { kind: BindErrorKind::Declaration(DeclareErrorKind::UnexpectedToken), at: token });
        }
        let mut from = 1;
        loop {
            let (count, next) = expr::string(tables.spelling(token), from, &mut buffer).map_err(|found| Fault {
                kind: BindErrorKind::Initializer(crate::init::InitErrorKind::String(found)),
                at,
            })?;
            for &byte in &buffer[..count] {
                if length == name.len() {
                    return Err(Fault { kind: BindErrorKind::Unsupported("a name longer than 256 bytes"), at });
                }
                name[length] = byte;
                length += 1;
            }
            from = next;
            if count < buffer.len() {
                break;
            }
        }
    }
    Ok((name, length))
}

/// The name an `asm("...")` or `__asm__("...")` after a declarator gives its symbol:
/// the bytes of the string literals in its parentheses, concatenated, as [`name_hash`]
/// of them; [`NO_NAME`] for none. The name is at most 256 bytes.
fn assembly_name<T: Tables>(tables: &mut T, head: u32) -> Resolved<u64> {
    const LONGEST: usize = 256;
    let mut found = NO_NAME;
    let mut next = head;
    while next != NO_NODE {
        let attribute = tables.attribute(next);
        let tokens = attribute.tokens;
        next = attribute.next;
        let name = if tables.kind(tokens.start) == TokenKind::Identifier { tables.name(tokens.start) } else { NO_NAME };
        if name != ASM && name != ASM_GNU {
            continue;
        }
        if tokens.len() < 4 || tables.kind(tokens.start + 1) != TokenKind::LParen {
            return Err(Fault {
                kind: BindErrorKind::Declaration(DeclareErrorKind::UnexpectedToken),
                at: tokens.start,
            });
        }
        let mut hasher = NameHasher::new();
        let (mut length, mut buffer) = (0usize, [0u8; 64]);
        for at in tokens.start + 2..tokens.end - 1 {
            if tables.kind(at) != TokenKind::StringLiteral {
                return Err(Fault { kind: BindErrorKind::Declaration(DeclareErrorKind::UnexpectedToken), at });
            }
            let mut from = 1;
            loop {
                let (count, next) = expr::string(tables.spelling(at), from, &mut buffer).map_err(|found| Fault {
                    kind: BindErrorKind::Initializer(crate::init::InitErrorKind::String(found)),
                    at,
                })?;
                for &byte in &buffer[..count] {
                    if length == LONGEST {
                        return Err(Fault {
                            kind: BindErrorKind::Unsupported("an assembler name longer than 256 bytes"),
                            at,
                        });
                    }
                    hasher.push(byte);
                    length += 1;
                }
                from = next;
                if count < buffer.len() {
                    break;
                }
            }
        }
        found = hasher.finish();
    }
    Ok(found)
}

/// The alignment `aligned` gives without an operand: GCC's for x86-64.
const BIGGEST_ALIGNMENT: u32 = 16;

const PACKED: u64 = name_hash(b"packed");
const PACKED_GNU: u64 = name_hash(b"__packed__");
const ALIGNED: u64 = name_hash(b"aligned");
const ALIGNED_GNU: u64 = name_hash(b"__aligned__");
const MODE: u64 = name_hash(b"mode");
const MODE_GNU: u64 = name_hash(b"__mode__");
const VECTOR_SIZE: u64 = name_hash(b"vector_size");
const VECTOR_SIZE_GNU: u64 = name_hash(b"__vector_size__");

/// A machine mode the `mode` attribute names, by the type's width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Byte,
    Half,
    Single,
    Double,
    Quad,
    /// The machine word, 64 bits on x86-64.
    Word,
    /// A pointer, 64 bits on x86-64.
    Pointer,
}

impl Mode {
    /// The mode the identifier `name` names, in GCC's spellings and their underscored
    /// forms.
    fn named(name: u64) -> Option<Mode> {
        const SPELLINGS: [(&[u8], Mode); 16] = [
            (b"QI", Mode::Byte),
            (b"__QI__", Mode::Byte),
            (b"byte", Mode::Byte),
            (b"__byte__", Mode::Byte),
            (b"HI", Mode::Half),
            (b"__HI__", Mode::Half),
            (b"SI", Mode::Single),
            (b"__SI__", Mode::Single),
            (b"DI", Mode::Double),
            (b"__DI__", Mode::Double),
            (b"TI", Mode::Quad),
            (b"__TI__", Mode::Quad),
            (b"word", Mode::Word),
            (b"__word__", Mode::Word),
            (b"pointer", Mode::Pointer),
            (b"__pointer__", Mode::Pointer),
        ];
        SPELLINGS.iter().find(|(spelling, _)| name_hash(spelling) == name).map(|(_, mode)| *mode)
    }
}

/// What the attributes of a declaration say of its type or layout: whether `packed`
/// applies, the least alignment `aligned` gives, and the machine mode `mode` names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    packed: bool,
    align: u32,
    mode: Option<Mode>,
    weak: bool,
    weakref: bool,
    alias: u64,
    section: u32,
}

impl Layout {
    const EMPTY: Layout = Layout {
        packed: false,
        align: 0,
        mode: None,
        weak: false,
        weakref: false,
        alias: NO_NAME,
        section: NO_SECTION,
    };

    /// What the attributes of a specifier list add to those of its declarator: the
    /// flags join, and the declarator's names stand.
    fn with_list(self, list: Layout) -> Layout {
        Layout {
            packed: self.packed || list.packed,
            align: self.align.max(list.align),
            mode: self.mode.or(list.mode),
            weak: self.weak || list.weak,
            weakref: self.weakref || list.weakref,
            alias: if self.alias == NO_NAME { list.alias } else { self.alias },
            section: if self.section == NO_SECTION { list.section } else { self.section },
        }
    }
}

/// Reads the attributes in the chain from `head`, in the attribute table.
#[cfg_attr(feature = "device", inline(never))]
fn attribute_layout<T: Tables>(tables: &mut T, head: u32) -> Resolved<Layout> {
    let mut found = Layout::EMPTY;
    let mut next = head;
    while next != NO_NODE {
        let attribute = tables.attribute(next);
        let mut token = attribute.tokens.start;
        while token < attribute.tokens.end {
            if tables.kind(token) == TokenKind::Identifier {
                let name = tables.name(token);
                if name == PACKED || name == PACKED_GNU {
                    found.packed = true;
                } else if name == ALIGNED || name == ALIGNED_GNU {
                    if tables.kind(token + 1) == TokenKind::LParen {
                        let end = closing(tables, token + 1, attribute.tokens.end)?;
                        let operand = constant(tables, declare::Span { start: token + 2, end })?;
                        found.align = found.align.max(operand.bits as u32);
                        token = end + 1;
                        continue;
                    }
                    found.align = found.align.max(BIGGEST_ALIGNMENT);
                } else if (name == MODE || name == MODE_GNU)
                    && tables.kind(token + 1) == TokenKind::LParen
                    && tables.kind(token + 2) == TokenKind::Identifier
                {
                    found.mode = Mode::named(tables.name(token + 2));
                    token = closing(tables, token + 1, attribute.tokens.end)? + 1;
                    continue;
                } else if name == VECTOR_SIZE || name == VECTOR_SIZE_GNU {
                    return Err(Fault { kind: BindErrorKind::Unsupported("vector_size"), at: token });
                } else if name == WEAK_WORD || name == WEAK_GNU {
                    found.weak = true;
                } else if (name == ALIAS_WORD || name == ALIAS_GNU) && tables.kind(token + 1) == TokenKind::LParen {
                    let end = closing(tables, token + 1, attribute.tokens.end)?;
                    let (target, len) = string_operand(tables, declare::Span { start: token + 2, end }, token)?;
                    found.alias = name_hash(&target[..len]);
                    token = end + 1;
                    continue;
                } else if (name == WEAKREF_WORD || name == WEAKREF_GNU) && tables.kind(token + 1) == TokenKind::LParen {
                    let end = closing(tables, token + 1, attribute.tokens.end)?;
                    let (target, len) = string_operand(tables, declare::Span { start: token + 2, end }, token)?;
                    found.weakref = true;
                    found.alias = name_hash(&target[..len]);
                    token = end + 1;
                    continue;
                } else if name == WEAKREF_WORD || name == WEAKREF_GNU {
                    found.weakref = true;
                } else if (name == SECTION_WORD || name == SECTION_GNU) && tables.kind(token + 1) == TokenKind::LParen {
                    let end = closing(tables, token + 1, attribute.tokens.end)?;
                    let (section, len) = string_operand(tables, declare::Span { start: token + 2, end }, token)?;
                    found.section = tables
                        .add_section(&section[..len], declare::Span { start: token + 2, end })
                        .ok_or(Fault { kind: BindErrorKind::OutOfStorage, at: token })?;
                    token = end + 1;
                    continue;
                }
            }
            token += 1;
        }
        next = attribute.next;
    }
    Ok(found)
}

/// The alignment `_Alignas` gives in the specifier list `specs`, zero for none: a
/// constant, or the alignment of a type name.
fn alignas<T: Tables>(tables: &mut T, specs: &declare::Specifiers) -> Resolved<u32> {
    let operand = specs.alignas;
    if operand.is_empty() {
        return Ok(0);
    }
    let inner = declare::Span { start: operand.start + 1, end: operand.end - 1 };
    let mut parser = declare::Parser::new(tables, inner);
    let align = if parser.begins_type(inner.start) {
        let (specs, declarator) =
            parser.type_name().map_err(|found| Fault { kind: BindErrorKind::Declaration(found.kind), at: found.at })?;
        let base = resolve_specifiers(tables, specs)?;
        let ty = resolve_declarator(tables, declarator, base, Role::TypeName)?;
        tables.ty(ty).align
    } else {
        constant(tables, inner)?.bits as u32
    };
    if align == 0 || !align.is_power_of_two() {
        return Err(Fault { kind: BindErrorKind::InvalidAlignment, at: operand.start });
    }
    Ok(align)
}

/// The type the `mode` attribute gives the integer type `ty`: one of the mode's width
/// and the type's signedness.
fn apply_mode<T: Tables>(tables: &mut T, ty: TypeId, mode: Mode, at: u32) -> Resolved<TypeId> {
    let kind = unqualified(tables, ty);
    let signed = match tables.ty(kind).kind {
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::SChar
        | TypeKind::Short
        | TypeKind::Int
        | TypeKind::Long
        | TypeKind::LongLong => true,
        TypeKind::UChar | TypeKind::UShort | TypeKind::UInt | TypeKind::ULong | TypeKind::ULongLong => false,
        _ => return Err(Fault { kind: BindErrorKind::Unsupported("mode on a type that is no integer"), at }),
    };
    use TypeKind::{Int, Long, SChar, Short, UChar, UInt, ULong, UShort};
    Ok(match (mode, signed) {
        (Mode::Byte, true) => SChar,
        (Mode::Byte, false) => UChar,
        (Mode::Half, true) => Short,
        (Mode::Half, false) => UShort,
        (Mode::Single, true) => Int,
        (Mode::Single, false) => UInt,
        (Mode::Double | Mode::Word | Mode::Pointer, true) => Long,
        (Mode::Double | Mode::Word | Mode::Pointer, false) => ULong,
        (Mode::Quad, true) => TypeKind::Int128,
        (Mode::Quad, false) => TypeKind::UInt128,
    } as TypeId)
}

/// The token that closes the parenthesis group opening at `open`, within the tokens
/// before `limit`: an attribute's tokens are balanced, as the grammar records only a
/// group it read whole.
fn closing<T: Tables>(tables: &mut T, open: u32, limit: u32) -> Resolved<u32> {
    let mut depth = 1u32;
    let mut at = open + 1;
    while at < limit {
        match tables.kind(at) {
            TokenKind::LParen => depth += 1,
            TokenKind::RParen => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return Ok(at);
        }
        at += 1;
    }
    Err(Fault { kind: BindErrorKind::Declaration(DeclareErrorKind::CutShort), at: open })
}

/// Lays out the members of the structure or union `ty` the specifier list `specs`
/// defines, and completes the type.
fn define_record<T: Tables>(tables: &mut T, ty: TypeId, specs: &declare::Specifiers) -> Resolved<()> {
    if tables.ty(ty).record_len != 0 {
        return Err(Fault { kind: BindErrorKind::Redefinition(specs.name), at: specs.span.start });
    }
    let record = attribute_layout(tables, specs.attributes)?;
    let (packed, attribute_align) = (record.packed, record.align);
    // The members' range is reserved before any resolves: a member's type may be a
    // structure defined inline, whose members would else stand among them.
    let members = specs.record;
    let start = tables
        .reserve_members(members.len())
        .ok_or(Fault { kind: BindErrorKind::OutOfStorage, at: specs.span.start })?;
    // The specifier list of a declaration with several declarators resolves once,
    // with its first: a structure the list defines is defined then, and resolving
    // it again would be a second definition.
    let mut resolved = (NO_NODE, TypeKind::Int as TypeId);
    for at in members.start..members.end {
        let member = tables.member_decl(at);
        // The member's own attributes: those after its declarator, those of its
        // specifier list when it defines no type of its own, and its `_Alignas`.
        let member_specs = tables.specifier(member.specs);
        let mut own = attribute_layout(
            tables,
            if member.declarator == NO_NODE { NO_NODE } else { tables.declarator(member.declarator).attributes },
        )?;
        if member_specs.record.is_empty() {
            let list = attribute_layout(tables, member_specs.attributes)?;
            own.packed |= list.packed;
            own.align = own.align.max(list.align);
            own.mode = own.mode.or(list.mode);
        }
        own.align = own.align.max(alignas(tables, &member_specs)?);
        let base = if resolved.0 == member.specs {
            resolved.1
        } else {
            let base = resolve_specifiers(tables, member.specs)?;
            resolved = (member.specs, base);
            base
        };
        let (mut ty_of, name) = if member.declarator == NO_NODE && member.bits.is_empty() {
            // An anonymous structure or union, whose members belong to the enclosing
            // one: its size and alignment are the member's here.
            let inner = unqualified(tables, base);
            if !matches!(tables.ty(inner).kind, TypeKind::Struct | TypeKind::Union) {
                return Err(Fault { kind: BindErrorKind::InvalidMember(NO_NAME), at: member.span.start });
            }
            (base, NO_NAME)
        } else {
            let role = Role::Member { last: at + 1 == members.end };
            let ty = resolve_declarator(tables, member.declarator, base, role)?;
            // A bit-field without a declarator, `int : 3`, is unnamed.
            (ty, if member.declarator == NO_NODE { NO_NAME } else { tables.declarator(member.declarator).name })
        };
        if let Some(mode) = own.mode {
            ty_of = apply_mode(tables, ty_of, mode, member.span.start)?;
        }
        let declared = tables.ty(unqualified(tables, ty_of));
        // An array of unknown size is a flexible member: at the end alone, and not
        // the structure's only member.
        let flexible = declared.kind == TypeKind::Array && declared.count == INCOMPLETE;
        if !declared.is_complete() && !flexible || flexible && (at + 1 != members.end || members.len() == 1) {
            return Err(Fault { kind: BindErrorKind::InvalidMember(name), at: member.span.start });
        }
        let (bit_offset, bit_width) = if member.bits.is_empty() {
            (0, 0)
        } else {
            let width = constant(tables, member.bits)?.as_i128();
            // A bit-field's declared type is an integer or enumeration type its width
            // fits; a `_Bool`'s width is one bit at most; a width of zero is unnamed.
            let valid = width >= 0
                && (declared.kind == TypeKind::Bool && width <= 1
                    || declared.is_integer() && width <= declared.size as i128 * 8)
                && (width != 0 || name == NO_NAME);
            if !valid {
                return Err(Fault { kind: BindErrorKind::InvalidBitField(name), at: member.bits.start });
            }
            (if width == 0 { types::BIT_FIELD } else { 0 }, width as u8)
        };
        tables.set_member(
            start + at - members.start,
            Member { name, ty: ty_of, offset: 0, bit_offset, bit_width, align: own.align, packed: own.packed },
        );
    }
    let (size, align) = tables.lay_out(start, members.len(), specs.kind == declare::SpecKind::Union, packed);
    let align = align.max(attribute_align);
    let mut defined = tables.ty(ty);
    defined.record = start;
    defined.record_len = members.len();
    defined.size = size.div_ceil(u64::from(align)) * u64::from(align);
    defined.align = align;
    tables.complete(ty, defined);
    Ok(())
}

/// Values the enumerators of the enumeration `ty` the specifier list `specs` defines,
/// each visible to the next; the enumeration's representation is `int` unless the
/// values need eight bytes.
fn define_enum<T: Tables>(tables: &mut T, ty: TypeId, specs: &declare::Specifiers) -> Resolved<()> {
    if tables.ty(ty).record_len != 0 {
        return Err(Fault { kind: BindErrorKind::Redefinition(specs.name), at: specs.span.start });
    }
    let start = tables.enumerator_count();
    let mut next: i128 = 0;
    let (mut low, mut high) = (0i128, -1i128);
    for at in specs.record.start..specs.record.end {
        let enumerator = tables.enumerator_decl(at);
        let value = if enumerator.value.is_empty() { next } else { constant(tables, enumerator.value)?.as_i128() };
        if !(i64::MIN as i128..=u64::MAX as i128).contains(&value) {
            return Err(Fault {
                kind: BindErrorKind::Unsupported("an enumeration value beyond 64 bits"),
                at: specs.record.start,
            });
        }
        next = value + 1;
        low = low.min(value);
        high = high.max(value);
        let kind = if (i32::MIN as i128..=i32::MAX as i128).contains(&value) {
            expr::INT
        } else if (0..=u32::MAX as i128).contains(&value) {
            expr::UINT
        } else if value <= i64::MAX as i128 {
            expr::LONG
        } else {
            expr::ULONG
        };
        tables
            .add_enumerator(Enumerator { name: enumerator.name, value: value as i64, ty: kind as TypeId })
            .ok_or(Fault { kind: BindErrorKind::OutOfStorage, at: specs.record.start })?;
        tables.bind_enumerator(enumerator.name, Value { bits: value as u64, kind }, tables.enumerator_count() - 1);
    }
    let fits_32 = (i32::MIN as i128..=i32::MAX as i128).contains(&low) && high <= i32::MAX as i128
        || low >= 0 && high <= u32::MAX as i128;
    let mut defined = tables.ty(ty);
    defined.record = start;
    defined.record_len = tables.enumerator_count() - start;
    defined.size = if fits_32 { 4 } else { 8 };
    defined.align = defined.size as u32;
    tables.complete(ty, defined);
    Ok(())
}

/// Resolves the declarator `index` to the type it declares over the `base` type, or
/// `base` when there is no declarator. The declarator's layers apply from the
/// outermost in; in each, the pointers from the left, then the suffixes from the
/// right.
pub(crate) fn resolve_declarator<T: Tables>(tables: &mut T, index: u32, base: TypeId, role: Role) -> Resolved<TypeId> {
    if index == NO_NODE {
        return Ok(base);
    }
    let declarator = tables.declarator(index);
    let at = declarator.span.start;
    let parameter = role == Role::Parameter;
    let mut ty = base;
    for layer in (declarator.layers.start..declarator.layers.end).rev() {
        let layer = tables.layer(layer);
        // The pointers of a layer, left to right: the leftmost is the innermost level
        // of indirection, the pointee's; the qualifiers after a `*` qualify that
        // pointer type itself.
        for pointer in layer.pointers.start..layer.pointers.end {
            let pointee = ty;
            ty = add(tables, Type::pointer(pointee), at)?;
            ty = qualified(tables, ty, tables.pointer(pointer) as u8, at)?;
        }
        for which in (layer.suffixes.start..layer.suffixes.end).rev() {
            let suffix = tables.suffix(which);
            ty = match suffix.kind {
                SuffixKind::Array => array(tables, suffix, which, ty, parameter, at)?,
                SuffixKind::Function => function(tables, &suffix, ty, at)?,
            };
        }
    }
    let declared = tables.ty(ty);
    match role {
        Role::Object { external: false } if declared.kind != TypeKind::Function => {
            // A definition needs a complete type, but for an array of unknown size,
            // which an initializer completes or, failing one, the unit's end does
            // ([`complete_definition`]).
            if !(declared.kind == TypeKind::Array && declared.count == INCOMPLETE) && !declared.is_complete() {
                return Err(Fault { kind: BindErrorKind::IncompleteObject, at });
            }
        }
        Role::TypeName if declared.kind == TypeKind::Array && declared.count == INCOMPLETE => {
            return Err(Fault { kind: BindErrorKind::MissingArrayBound, at });
        }
        _ => {}
    }
    Ok(ty)
}

/// An array of the suffix `which`'s bound over the `element` type; a bound of zero is
/// the GNU extension's empty array, no bound an array of unknown size. A bound that is
/// not an integer constant expression makes a variably modified type in a scope where
/// the typing pass recorded the bound's typed node; a parameter's bound is not
/// evaluated, and the parameter's type is adjusted as an array's is; elsewhere the
/// bound is the error the reading of the constant gives.
fn array<T: Tables>(
    tables: &mut T,
    suffix: Suffix,
    which: u32,
    element: TypeId,
    parameter: bool,
    at: u32,
) -> Resolved<TypeId> {
    let under = tables.ty(element);
    // An array's element type is complete: not `void`, not a function, not an array of
    // unknown size.
    if !under.is_complete() {
        return Err(Fault { kind: BindErrorKind::InvalidArrayElement, at });
    }
    let count = if suffix.expr.is_empty() {
        INCOMPLETE
    } else {
        match constant(tables, suffix.expr) {
            Ok(bound) => {
                let bound = bound.as_i128();
                if !(0..=u32::MAX as i128).contains(&bound) {
                    return Err(Fault { kind: BindErrorKind::InvalidArrayBound, at: suffix.expr.start });
                }
                bound as u32
            }
            Err(_) if parameter => return add(tables, Type::variable_array(element, NO_BOUND, under.align), at),
            Err(found) => {
                let bound = tables.runtime_bound(which).ok_or(Fault { kind: found.kind, at: found.at })?;
                return add(tables, Type::variable_array(element, bound, under.align), at);
            }
        }
    };
    add(tables, Type::array(element, count, under.size, under.align), at)
}

/// A function returning the `returns` type with the suffix's parameters. `(void)` names
/// none; a list of identifiers is no prototype; a parameter of array or function type
/// has the pointer type the adjustment gives it.
fn function<T: Tables>(tables: &mut T, suffix: &Suffix, returns: TypeId, at: u32) -> Resolved<TypeId> {
    let params = suffix.params;
    let only_void = if params.len() == 1 {
        let param = tables.param_decl(params.start);
        if param.declarator != NO_NODE || param.name != NO_NAME {
            false
        } else {
            let named = resolve_specifiers(tables, param.specs)?;
            unqualified(tables, named) == TypeKind::Void as TypeId
        }
    } else {
        false
    };
    // The parameters' range is reserved before any resolves, as a parameter's type
    // may hold a function whose parameters would else stand among them. A name of the
    // old style's list has no type here, as the declarations between the declarator
    // and the body would give it: such a list is no prototype.
    let typed = if only_void {
        0
    } else {
        (params.start..params.end).filter(|&at_param| tables.param_decl(at_param).specs != NO_NODE).count() as u32
    };
    let start = tables.reserve_params(typed).ok_or(Fault { kind: BindErrorKind::OutOfStorage, at })?;
    let mut next = start;
    if !only_void {
        for at_param in params.start..params.end {
            let param = tables.param_decl(at_param);
            if param.specs == NO_NODE {
                continue;
            }
            let base = resolve_specifiers(tables, param.specs)?;
            let ty = resolve_declarator(tables, param.declarator, base, Role::Parameter)?;
            let adjusted = adjusted(tables, ty, at)?;
            tables.set_param(next, Param { ty: adjusted, name: param.name });
            next += 1;
        }
    }
    let flags = if only_void || typed != 0 { PROTOTYPED } else { 0 } | if suffix.variadic { VARIADIC } else { 0 };
    add(
        tables,
        Type {
            kind: TypeKind::Function,
            qualifiers: 0,
            target: returns,
            count: flags,
            record: start,
            record_len: typed,
            size: 0,
            align: 0,
        },
        at,
    )
}

/// A parameter's type as the function's type records it: an array or a function
/// becomes a pointer, as a parameter's does.
fn adjusted<T: Tables>(tables: &mut T, ty: TypeId, at: u32) -> Resolved<TypeId> {
    let declared = tables.ty(ty);
    match declared.kind {
        TypeKind::Array => add(tables, Type::pointer(declared.target), at),
        TypeKind::Function => add(tables, Type::pointer(ty), at),
        _ if tables.ty(unqualified(tables, ty)).is_complete() => Ok(ty),
        _ => Err(Fault { kind: BindErrorKind::IncompleteParameter, at }),
    }
}

/// Reads the tokens of `span` as an expression and evaluates it as an integer constant.
/// Whether the tokens `span` are an integer constant expression, as an array's bound
/// must be to be a constant's.
pub fn is_constant<T: Tables>(tables: &mut T, span: declare::Span) -> bool {
    constant(tables, span).is_ok()
}

fn constant<T: Tables>(tables: &mut T, span: declare::Span) -> Resolved<Value> {
    let root = {
        let mut parser = ExprParser::new(tables, span);
        parser.expression().map_err(|found| Fault { kind: BindErrorKind::Expression(found.kind), at: found.at })?
    };
    expr::evaluate(tables, root).map_err(|eval| Fault { kind: BindErrorKind::NotConstant(eval), at: span.start })
}

/// Reads the tokens of `span` up to a comma as an expression and evaluates it as an
/// integer constant: a static assertion's condition.
fn condition_value<T: Tables>(tables: &mut T, span: declare::Span) -> Resolved<Value> {
    let root = {
        let mut parser = ExprParser::new(tables, span);
        parser
            .assignment_expression(&[TokenKind::Comma])
            .map_err(|found| Fault { kind: BindErrorKind::Expression(found.kind), at: found.at })?
    };
    expr::evaluate(tables, root).map_err(|eval| Fault { kind: BindErrorKind::NotConstant(eval), at: span.start })
}

#[cfg(test)]
mod names_tests {
    extern crate std;
    use std::vec;

    use super::{Names, Slot};

    #[test]
    fn every_name_is_found_whatever_it_collides_with() {
        let capacity = Names::<u32>::capacity_for(40);
        let mut slots = vec![Slot { name: 0, value: 0 }; capacity as usize];
        // Names that share a slot: the capacity is a power of two, so names equal
        // below it collide.
        let names = (0..40u64).map(|index| (index * u64::from(capacity) + 7, index as u32 + 1));
        assert!(Names::fill(&mut slots, names), "every name has a slot");
        let table = Names { slots: slots.as_mut_ptr(), capacity };
        for index in 0..40u64 {
            let name = index * u64::from(capacity) + 7;
            assert_eq!(unsafe { table.get(name) }, Some(index as u32 + 1));
        }
        assert_eq!(unsafe { table.get(8) }, None);
    }

    #[test]
    fn a_full_table_refuses_a_name() {
        let mut slots = vec![Slot { name: 0, value: 0 }; 4];
        assert!(Names::<u32>::fill(&mut slots, [(1, 1), (5, 5), (9, 9), (13, 13)]));
        let table = Names { slots: slots.as_mut_ptr(), capacity: 4 };
        assert!(!unsafe { table.insert(17, 17) });
        assert!(unsafe { table.insert(5, 6) }, "a name already in the table is mapped anew");
        assert_eq!(unsafe { table.get(5) }, Some(6));
    }
}
