//! The binding pass's host side: a [`Unit`] as the tables of `hearth_abi::bind`, every
//! table a vector and every name a map; the pass over a unit; and the types of GCC's
//! predefined typedefs that Hearth has kinds for.

use hearth_abi::bind::{BindError, FileTables, Symbol, Tables};
use hearth_abi::declare::{self, NO_NAME, Span};
use hearth_abi::expr::Value;
use hearth_abi::pp::expand::name_hash;
use hearth_abi::sema::Scoped;
use hearth_abi::types::{self, Enumerator, INCOMPLETE, Member, NO_TYPE, Param, Type, TypeId, TypeKind};

use crate::declare::Unit;

/// What the binding pass produced for a unit's declarators.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Bound {
    /// The type of every init-declarator, in the table's order, or [`NO_TYPE`] for
    /// one whose declaration the pass could not bind.
    pub declared: Vec<TypeId>,
    /// The declarations the pass could not bind, in order of position.
    pub errors: Vec<BindError>,
}

impl Unit<'_> {
    /// Appends a type to the table: a structure, union or enumeration is a type of
    /// its own, and every other type declared again is the one declared before, except
    /// an array of unknown size, which an initializer may complete.
    pub(crate) fn insert_type(&mut self, ty: Type) -> TypeId {
        if let Some(&id) = self.type_ids.get(&ty) {
            return id;
        }
        let id = self.types.len() as TypeId;
        self.types.push(ty);
        let shared = !matches!(ty.kind, TypeKind::Struct | TypeKind::Union | TypeKind::Enum)
            && !(ty.kind == TypeKind::Array && ty.count == INCOMPLETE);
        if shared {
            self.type_ids.insert(ty, id);
        }
        id
    }
}

impl Tables for Unit<'_> {
    fn declaration(&self, index: u32) -> declare::Declaration {
        self.records.declarations[index as usize]
    }

    fn specifier(&self, index: u32) -> declare::Specifiers {
        self.records.specifiers[index as usize]
    }

    fn attribute(&self, index: u32) -> declare::Attribute {
        self.records.attributes[index as usize]
    }

    fn declarator(&self, index: u32) -> declare::Declarator {
        self.records.declarators[index as usize]
    }

    fn layer(&self, index: u32) -> declare::Layer {
        self.records.layers[index as usize]
    }

    fn pointer(&self, index: u32) -> u32 {
        self.records.pointers[index as usize]
    }

    fn suffix(&self, index: u32) -> declare::Suffix {
        self.records.suffixes[index as usize]
    }

    fn param_decl(&self, index: u32) -> declare::ParamDecl {
        self.records.params[index as usize]
    }

    fn member_decl(&self, index: u32) -> declare::MemberDecl {
        self.records.members[index as usize]
    }

    fn enumerator_decl(&self, index: u32) -> declare::EnumeratorDecl {
        self.records.enumerators[index as usize]
    }

    fn init_declarator(&self, index: u32) -> declare::InitDeclarator {
        self.records.init_declarators[index as usize]
    }

    fn initializer(&self, index: u32) -> declare::Initializer {
        self.records.initializers[index as usize]
    }

    fn runtime_bound(&self, suffix: u32) -> Option<u32> {
        self.vla_bounds.iter().find(|(at, _)| *at == suffix).map(|(_, node)| *node)
    }

    fn set_runtime_bound(&mut self, suffix: u32, node: u32) -> bool {
        self.vla_bounds.push((suffix, node));
        true
    }

    fn add_type(&mut self, ty: Type) -> Option<TypeId> {
        Some(self.insert_type(ty))
    }

    fn ty(&self, id: TypeId) -> Type {
        self.types[id as usize]
    }

    fn complete(&mut self, id: TypeId, ty: Type) {
        self.types[id as usize] = ty;
    }

    fn add_section(&mut self, name: &[u8], _: Span) -> Option<u32> {
        let index = self.sections.len() as u32;
        self.sections.push(name.to_vec());
        Some(index)
    }

    fn reserve_members(&mut self, count: u32) -> Option<u32> {
        let index = self.members.len() as u32;
        self.members.resize(
            index as usize + count as usize,
            Member { name: NO_NAME, ty: NO_TYPE, offset: 0, bit_offset: 0, bit_width: 0, align: 0, packed: false },
        );
        Some(index)
    }

    fn set_member(&mut self, index: u32, member: Member) {
        self.members[index as usize] = member;
    }

    fn members(&self, start: u32, count: u32) -> &[Member] {
        &self.members[start as usize..(start + count) as usize]
    }

    fn lay_out(&mut self, start: u32, count: u32, union: bool, packed: bool) -> (u64, u32) {
        let types = &self.types;
        types::layout(
            &mut self.members[start as usize..(start + count) as usize],
            |ty| types[ty as usize],
            union,
            packed,
        )
    }

    fn reserve_params(&mut self, count: u32) -> Option<u32> {
        let index = self.params.len() as u32;
        self.params.resize(index as usize + count as usize, Param { ty: NO_TYPE, name: NO_NAME });
        Some(index)
    }

    fn set_param(&mut self, index: u32, param: Param) {
        self.params[index as usize] = param;
    }

    fn param(&self, index: u32) -> Param {
        self.params[index as usize]
    }

    fn add_enumerator(&mut self, enumerator: Enumerator) -> Option<u32> {
        let index = self.enumerators.len() as u32;
        self.enumerators.push(enumerator);
        Some(index)
    }

    fn enumerator_count(&self) -> u32 {
        self.enumerators.len() as u32
    }

    fn enumerator(&self, index: u32) -> Enumerator {
        self.enumerators[index as usize]
    }

    // A body's declarations bind into its scope log while a block is open, and the
    // lookups see the log before the unit's bindings.
    fn bind_enumerator(&mut self, name: u64, value: Value, index: u32) {
        if self.scope_marks.is_empty() {
            self.constants.insert(name, value);
        } else {
            self.scopes.push((name, Scoped::Constant(value, index)));
        }
    }

    fn enumerator_value(&self, name: u64) -> Option<Value> {
        match self.scopes.iter().rev().find(|(bound, _)| *bound == name) {
            Some((_, Scoped::Constant(value, _))) => Some(*value),
            Some(_) => None,
            None => self.constants.get(&name).copied(),
        }
    }

    fn typedef(&self, name: u64) -> Option<TypeId> {
        match self.scopes.iter().rev().find(|(bound, _)| *bound == name) {
            Some((_, Scoped::Typedef(ty))) => Some(*ty),
            Some(_) => None,
            None => self.typedef_types.get(&name).copied(),
        }
    }

    fn bind_typedef(&mut self, name: u64, ty: TypeId) {
        if self.scope_marks.is_empty() {
            self.typedef_types.insert(name, ty);
        } else {
            self.scopes.push((name, Scoped::Typedef(ty)));
        }
    }

    fn tag(&self, name: u64) -> Option<TypeId> {
        match self.scopes.iter().rev().find(|(bound, _)| *bound == name) {
            Some((_, Scoped::Tag(ty))) => Some(*ty),
            Some(_) => None,
            None => self.tags.get(&name).copied(),
        }
    }

    fn bind_tag(&mut self, name: u64, ty: TypeId) {
        if self.scope_marks.is_empty() {
            self.tags.insert(name, ty);
        } else {
            self.scopes.push((name, Scoped::Tag(ty)));
        }
    }

    fn symbol(&self, name: u64) -> Option<Symbol> {
        self.symbol_at.get(&name).map(|&at| self.symbols[at as usize])
    }
}

/// The evaluator's resolution of names and types through the unit: the enumerators
/// bound before, the types named as the declaration pass names them, and the types of
/// expressions as the semantic pass types them.
impl hearth_abi::expr::Resolver for Unit<'_> {
    fn constant(&mut self, name: u64) -> Option<Value> {
        self.enumerator_value(name)
    }

    fn integer_type(&mut self, specs: u32, declarator: u32) -> Option<Option<u8>> {
        hearth_abi::bind::integer_type(self, specs, declarator)
    }

    fn type_layout(&mut self, specs: u32, declarator: u32) -> Option<(u64, u32)> {
        hearth_abi::bind::type_layout(self, specs, declarator)
    }

    fn expression_size(&mut self, root: u32) -> Option<(u64, u32)> {
        hearth_abi::sema::expression_size(self, root)
    }

    fn member_offset(&mut self, specs: u32, declarator: u32, designator: Span) -> Option<u64> {
        hearth_abi::bind::member_offset(self, specs, declarator, designator)
    }
}

impl FileTables for Unit<'_> {
    fn declaration_count(&self) -> u32 {
        self.records.declarations.len() as u32
    }

    fn bind_symbol(&mut self, symbol: Symbol) {
        // What the declarations of a name say together, `hearth_abi::bind::bind_name`
        // composes before it comes here.
        match self.symbol_at.get(&symbol.name) {
            Some(&at) => self.symbols[at as usize] = symbol,
            None => {
                self.symbol_at.insert(symbol.name, self.symbols.len() as u32);
                self.symbols.push(symbol);
            }
        }
    }
}

/// The builtins GCC declares before a unit's first token with fixed types: the name,
/// the return type and the parameter types.
const BUILTINS: &[(&str, TypeKind, &[TypeKind])] = &[
    ("__builtin_bswap16", TypeKind::UShort, &[TypeKind::UShort]),
    ("__builtin_bswap32", TypeKind::UInt, &[TypeKind::UInt]),
    ("__builtin_bswap64", TypeKind::ULong, &[TypeKind::ULong]),
    ("__builtin_clz", TypeKind::Int, &[TypeKind::UInt]),
    ("__builtin_clzl", TypeKind::Int, &[TypeKind::ULong]),
    ("__builtin_clzll", TypeKind::Int, &[TypeKind::ULongLong]),
    ("__builtin_ctz", TypeKind::Int, &[TypeKind::UInt]),
    ("__builtin_ctzl", TypeKind::Int, &[TypeKind::ULong]),
    ("__builtin_ctzll", TypeKind::Int, &[TypeKind::ULongLong]),
    ("__builtin_popcount", TypeKind::Int, &[TypeKind::UInt]),
    ("__builtin_popcountl", TypeKind::Int, &[TypeKind::ULong]),
    ("__builtin_popcountll", TypeKind::Int, &[TypeKind::ULongLong]),
    ("__builtin_ffs", TypeKind::Int, &[TypeKind::Int]),
    ("__builtin_parity", TypeKind::Int, &[TypeKind::UInt]),
    ("__builtin_expect", TypeKind::Long, &[TypeKind::Long, TypeKind::Long]),
    ("__builtin_expect_with_probability", TypeKind::Long, &[TypeKind::Long, TypeKind::Long, TypeKind::Double]),
    ("__builtin_alloca", TypeKind::Pointer, &[TypeKind::ULong]),
    ("__builtin_alloca_with_align", TypeKind::Pointer, &[TypeKind::ULong, TypeKind::ULong]),
    ("__builtin_frame_address", TypeKind::Pointer, &[TypeKind::UInt]),
    ("__builtin_return_address", TypeKind::Pointer, &[TypeKind::UInt]),
    ("__builtin_extract_return_addr", TypeKind::Pointer, &[TypeKind::Pointer]),
    ("__builtin_object_size", TypeKind::ULong, &[TypeKind::Pointer, TypeKind::Int]),
    ("__builtin_constant_p", TypeKind::Int, &[]),
    ("__sync_synchronize", TypeKind::Void, &[]),
    ("__builtin_unreachable", TypeKind::Void, &[]),
    ("__builtin_trap", TypeKind::Void, &[]),
    ("__builtin_abort", TypeKind::Void, &[]),
    ("__builtin_sqrt", TypeKind::Double, &[TypeKind::Double]),
    ("__builtin_fabs", TypeKind::Double, &[TypeKind::Double]),
    ("__builtin_fabsf", TypeKind::Float, &[TypeKind::Float]),
    ("__builtin_fabsl", TypeKind::LongDouble, &[TypeKind::LongDouble]),
    ("__builtin_abs", TypeKind::Int, &[TypeKind::Int]),
    ("__builtin_labs", TypeKind::Long, &[TypeKind::Long]),
    ("__builtin_llabs", TypeKind::LongLong, &[TypeKind::LongLong]),
    ("__builtin_ffsl", TypeKind::Int, &[TypeKind::Long]),
    ("__builtin_ffsll", TypeKind::Int, &[TypeKind::LongLong]),
    ("__builtin_parityl", TypeKind::Int, &[TypeKind::ULong]),
    ("__builtin_parityll", TypeKind::Int, &[TypeKind::ULongLong]),
    ("__builtin_inf", TypeKind::Double, &[]),
    ("__builtin_inff", TypeKind::Float, &[]),
    ("__builtin_huge_val", TypeKind::Double, &[]),
    ("__builtin_huge_valf", TypeKind::Float, &[]),
    ("__builtin_nan", TypeKind::Double, &[TypeKind::Pointer]),
    ("__builtin_nanf", TypeKind::Float, &[TypeKind::Pointer]),
    ("__builtin_isnan", TypeKind::Int, &[TypeKind::Double]),
    ("__builtin_isinf", TypeKind::Int, &[TypeKind::Double]),
    ("__builtin_signbit", TypeKind::Int, &[TypeKind::Double]),
    ("__builtin_signbitf", TypeKind::Int, &[TypeKind::Float]),
    ("__builtin_memcpy", TypeKind::Pointer, &[TypeKind::Pointer, TypeKind::Pointer, TypeKind::ULong]),
    ("__builtin_memmove", TypeKind::Pointer, &[TypeKind::Pointer, TypeKind::Pointer, TypeKind::ULong]),
    ("__builtin_memset", TypeKind::Pointer, &[TypeKind::Pointer, TypeKind::Int, TypeKind::ULong]),
    ("__builtin_memcmp", TypeKind::Int, &[TypeKind::Pointer, TypeKind::Pointer, TypeKind::ULong]),
    ("__builtin_strlen", TypeKind::ULong, &[TypeKind::Pointer]),
    ("__builtin_strcpy", TypeKind::Pointer, &[TypeKind::Pointer, TypeKind::Pointer]),
    ("__builtin_strncpy", TypeKind::Pointer, &[TypeKind::Pointer, TypeKind::Pointer, TypeKind::ULong]),
    ("__builtin_strcat", TypeKind::Pointer, &[TypeKind::Pointer, TypeKind::Pointer]),
    ("__builtin_strncat", TypeKind::Pointer, &[TypeKind::Pointer, TypeKind::Pointer, TypeKind::ULong]),
    ("__builtin_strcmp", TypeKind::Int, &[TypeKind::Pointer, TypeKind::Pointer]),
    ("__builtin_strncmp", TypeKind::Int, &[TypeKind::Pointer, TypeKind::Pointer, TypeKind::ULong]),
    ("__builtin_strchr", TypeKind::Pointer, &[TypeKind::Pointer, TypeKind::Int]),
    ("__builtin_strrchr", TypeKind::Pointer, &[TypeKind::Pointer, TypeKind::Int]),
    ("__builtin_strstr", TypeKind::Pointer, &[TypeKind::Pointer, TypeKind::Pointer]),
    ("__builtin_exit", TypeKind::Void, &[TypeKind::Int]),
    ("__builtin_malloc", TypeKind::Pointer, &[TypeKind::ULong]),
    ("__builtin_calloc", TypeKind::Pointer, &[TypeKind::ULong, TypeKind::ULong]),
    ("__builtin_realloc", TypeKind::Pointer, &[TypeKind::Pointer, TypeKind::ULong]),
    ("__builtin_free", TypeKind::Void, &[TypeKind::Pointer]),
    ("__builtin_puts", TypeKind::Int, &[TypeKind::Pointer]),
    ("__builtin_putchar", TypeKind::Int, &[TypeKind::Int]),
    ("__builtin_sqrtf", TypeKind::Float, &[TypeKind::Float]),
    ("__builtin_sin", TypeKind::Double, &[TypeKind::Double]),
    ("__builtin_cos", TypeKind::Double, &[TypeKind::Double]),
    ("__builtin_exp", TypeKind::Double, &[TypeKind::Double]),
    ("__builtin_log", TypeKind::Double, &[TypeKind::Double]),
    ("__builtin_pow", TypeKind::Double, &[TypeKind::Double, TypeKind::Double]),
    ("__builtin_fmod", TypeKind::Double, &[TypeKind::Double, TypeKind::Double]),
    ("__builtin_floor", TypeKind::Double, &[TypeKind::Double]),
    ("__builtin_ceil", TypeKind::Double, &[TypeKind::Double]),
];

/// The builtins GCC declares whose parameter types vary with their use: the name and
/// the return type. They are bound without a prototype, so their arguments take the
/// default argument promotions and their count is not checked.
const GENERIC_BUILTINS: &[(&str, TypeKind)] = &[
    ("__builtin_add_overflow", TypeKind::Bool),
    ("__builtin_sub_overflow", TypeKind::Bool),
    ("__builtin_mul_overflow", TypeKind::Bool),
    ("__builtin_add_overflow_p", TypeKind::Bool),
    ("__builtin_sub_overflow_p", TypeKind::Bool),
    ("__builtin_mul_overflow_p", TypeKind::Bool),
    ("__atomic_load_n", TypeKind::ULong),
    ("__atomic_store_n", TypeKind::Void),
    ("__atomic_exchange_n", TypeKind::ULong),
    ("__atomic_compare_exchange_n", TypeKind::Bool),
    ("__atomic_add_fetch", TypeKind::ULong),
    ("__atomic_sub_fetch", TypeKind::ULong),
    ("__atomic_and_fetch", TypeKind::ULong),
    ("__atomic_or_fetch", TypeKind::ULong),
    ("__atomic_xor_fetch", TypeKind::ULong),
    ("__atomic_fetch_add", TypeKind::ULong),
    ("__atomic_fetch_sub", TypeKind::ULong),
    ("__atomic_fetch_and", TypeKind::ULong),
    ("__atomic_fetch_or", TypeKind::ULong),
    ("__atomic_fetch_xor", TypeKind::ULong),
    ("__sync_synchronize", TypeKind::Void),
    ("__atomic_thread_fence", TypeKind::Void),
    ("__atomic_signal_fence", TypeKind::Void),
    ("__sync_fetch_and_add", TypeKind::ULong),
    ("__sync_fetch_and_sub", TypeKind::ULong),
    ("__sync_fetch_and_and", TypeKind::ULong),
    ("__sync_fetch_and_or", TypeKind::ULong),
    ("__sync_fetch_and_xor", TypeKind::ULong),
    ("__sync_add_and_fetch", TypeKind::ULong),
    ("__sync_sub_and_fetch", TypeKind::ULong),
    ("__sync_and_and_fetch", TypeKind::ULong),
    ("__sync_or_and_fetch", TypeKind::ULong),
    ("__sync_xor_and_fetch", TypeKind::ULong),
    ("__sync_lock_test_and_set", TypeKind::ULong),
    ("__sync_val_compare_and_swap", TypeKind::ULong),
    ("__sync_bool_compare_and_swap", TypeKind::Bool),
    ("__builtin_va_start", TypeKind::Void),
    ("__builtin_va_end", TypeKind::Void),
    ("__builtin_va_copy", TypeKind::Void),
];
/// The builtins that are variadic, bound without a prototype so their arguments take
/// the default argument promotions: the name and the return type.
const VARIADIC_BUILTINS: &[(&str, TypeKind)] = &[
    ("__builtin_printf", TypeKind::Int),
    ("__builtin_fprintf", TypeKind::Int),
    ("__builtin_sprintf", TypeKind::Int),
    ("__builtin_snprintf", TypeKind::Int),
    ("__builtin_fputs", TypeKind::Int),
    ("__builtin_fputc", TypeKind::Int),
];

/// Binds every declaration of the unit in order of position
/// ([`hearth_abi::bind`]), after the predefined typedefs and builtins.
pub fn bind(unit: &mut Unit<'_>) -> Bound {
    bind_predefined(unit);
    bind_builtins(unit);
    let mut bound = Bound::default();
    for which in 0..unit.declaration_count() {
        let total = bound.declared.len() + unit.declaration(which).declarators.len() as usize;
        let mut declared = |ty| bound.declared.push(ty);
        if let Err(error) = hearth_abi::bind::bind_declaration(unit, which, &mut declared) {
            bound.errors.push(error);
            bound.declared.resize(total, NO_TYPE);
        }
    }
    // The arrays of unknown size no initializer completed: one element each.
    let names: Vec<u64> = unit.symbols.iter().map(|symbol| symbol.name).collect();
    for name in names {
        let declaration = unit.symbol(name).map(|symbol| symbol.declaration).unwrap_or(0);
        if let Err(kind) = hearth_abi::bind::complete_definition(unit, name) {
            bound.errors.push(BindError { kind, declaration, at: 0 });
        }
    }
    bound
}

/// Binds GCC's builtins as functions without a declaration: a prototype where GCC
/// fixes the parameter types, none where they vary with the use.
fn bind_builtins(unit: &mut Unit<'_>) {
    let pointer = |unit: &mut Unit<'_>, target: TypeId| unit.insert_type(Type::pointer(target));
    let bind = |unit: &mut Unit<'_>, name: &str, returns: TypeId, params: &[TypeId]| {
        let start = unit.reserve_params(params.len() as u32).expect("the host's tables grow");
        for (index, &ty) in params.iter().enumerate() {
            unit.set_param(start + index as u32, Param { ty, name: NO_NAME });
        }
        let ty = unit.insert_type(Type {
            kind: TypeKind::Function,
            qualifiers: 0,
            target: returns,
            count: if params.is_empty() { 0 } else { types::PROTOTYPED },
            record: start,
            record_len: params.len() as u32,
            size: 0,
            align: 0,
        });
        unit.bind_symbol(Symbol {
            name: name_hash(name.as_bytes()),
            kind: hearth_abi::bind::SymbolKind::Function,
            ty,
            declaration: u32::MAX,
            storage: 0,
            definition: false,
            body: hearth_abi::bind::NO_BODY,
            value: 0,
            initialized: false,
            align: 0,
            assembly: NO_NAME,
            flags: 0,
            alias: NO_NAME,
            section: hearth_abi::bind::NO_SECTION,
        });
    };
    for (name, returns, params) in BUILTINS {
        let returns =
            if *returns == TypeKind::Pointer { pointer(unit, TypeKind::Void as TypeId) } else { *returns as TypeId };
        let params: Vec<TypeId> = params
            .iter()
            .map(
                |&kind| {
                    if kind == TypeKind::Pointer { pointer(unit, TypeKind::Void as TypeId) } else { kind as TypeId }
                },
            )
            .collect();
        bind(unit, name, returns, &params);
    }
    for (name, returns) in GENERIC_BUILTINS {
        bind(unit, name, *returns as TypeId, &[]);
    }
    // The variadic ones take a pointer and then anything: the prototype is the one
    // parameter and `...`, so the arguments after it are checked as a variadic call's.
    let pointer = pointer(unit, TypeKind::Void as TypeId);
    for (name, returns) in VARIADIC_BUILTINS {
        let start = unit.reserve_params(1).expect("the host's tables grow");
        unit.set_param(start, Param { ty: pointer, name: NO_NAME });
        let ty = unit.insert_type(Type {
            kind: TypeKind::Function,
            qualifiers: 0,
            target: *returns as TypeId,
            count: types::PROTOTYPED | types::VARIADIC,
            record: start,
            record_len: 1,
            size: 0,
            align: 0,
        });
        unit.bind_symbol(Symbol {
            name: name_hash(name.as_bytes()),
            kind: hearth_abi::bind::SymbolKind::Function,
            ty,
            declaration: u32::MAX,
            storage: 0,
            definition: false,
            body: hearth_abi::bind::NO_BODY,
            value: 0,
            initialized: false,
            align: 0,
            assembly: NO_NAME,
            flags: 0,
            alias: NO_NAME,
            section: hearth_abi::bind::NO_SECTION,
        });
    }
}

/// Binds the types of GCC's predefined typedefs that Hearth has kinds for:
/// `__builtin_va_list`, an array of one structure of 24 bytes laid out as GCC's
/// `<stdarg.h>` words; `__builtin_ms_va_list`, a pointer; `__int128_t` and
/// `__uint128_t`; and `_Float32` and `_Float64`, which have the representation of
/// `float` and `double`. The other names stay typedefs without a type: a declaration
/// that uses one is reported.
fn bind_predefined(unit: &mut Unit<'_>) {
    let uint = TypeKind::UInt as TypeId;
    let void_pointer = unit.insert_type(Type::pointer(TypeKind::Void as TypeId));
    let start = unit.members.len() as u32;
    let words = [
        (b"gp_offset".as_slice(), uint),
        (b"fp_offset", uint),
        (b"overflow_arg_area", void_pointer),
        (b"reg_save_area", void_pointer),
    ];
    for (name, ty) in words {
        unit.members.push(Member::new(name_hash(name), ty));
    }
    let types = &unit.types;
    let (size, align) = types::layout(&mut unit.members[start as usize..], |ty| types[ty as usize], false, false);
    let record = Type {
        kind: TypeKind::Struct,
        qualifiers: 0,
        target: NO_TYPE,
        count: 0,
        record: start,
        record_len: words.len() as u32,
        size,
        align,
    };
    let tag = unit.insert_type(record);
    let list = unit.insert_type(Type::array(tag, 1, size, align));
    unit.bind_typedef(name_hash(b"__builtin_va_list"), list);
    let microsoft = unit.insert_type(Type::pointer(TypeKind::Char as TypeId));
    unit.bind_typedef(name_hash(b"__builtin_ms_va_list"), microsoft);
    unit.bind_typedef(name_hash(b"__int128_t"), TypeKind::Int128 as TypeId);
    unit.bind_typedef(name_hash(b"__uint128_t"), TypeKind::UInt128 as TypeId);
    unit.bind_typedef(name_hash(b"_Float32"), TypeKind::Float as TypeId);
    unit.bind_typedef(name_hash(b"_Float64"), TypeKind::Double as TypeId);
    unit.bind_typedef(name_hash(b"__float128"), TypeKind::Float128 as TypeId);
    unit.bind_typedef(name_hash(b"_Float128"), TypeKind::Float128 as TypeId);
    unit.bind_typedef(name_hash(b"_Float32x"), TypeKind::Float32x as TypeId);
    unit.bind_typedef(name_hash(b"_Float64x"), TypeKind::Float64x as TypeId);
}
