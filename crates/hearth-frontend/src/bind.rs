//! The binding pass's host side: a [`Unit`] as the tables of `hearth_abi::bind`, every
//! table a vector and every name a map; the pass over a unit; and the types of GCC's
//! predefined typedefs that Hearth has kinds for.

use hearth_abi::bind::{BindError, Symbol, Tables};
use hearth_abi::declare::{self, NO_NAME};
use hearth_abi::expr::Value;
use hearth_abi::pp::expand::name_hash;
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
    fn insert_type(&mut self, ty: Type) -> TypeId {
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

    fn declaration_count(&self) -> u32 {
        self.records.declarations.len() as u32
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

    fn add_type(&mut self, ty: Type) -> Option<TypeId> {
        Some(self.insert_type(ty))
    }

    fn ty(&self, id: TypeId) -> Type {
        self.types[id as usize]
    }

    fn complete(&mut self, id: TypeId, ty: Type) {
        self.types[id as usize] = ty;
    }

    fn add_section(&mut self, name: &[u8]) -> Option<u32> {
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
        types::layout(&mut self.members[start as usize..(start + count) as usize], &self.types, union, packed)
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

    fn bind_enumerator(&mut self, name: u64, value: Value) {
        self.constants.insert(name, value);
    }

    fn enumerator_value(&self, name: u64) -> Option<Value> {
        self.constants.get(&name).copied()
    }

    fn typedef(&self, name: u64) -> Option<TypeId> {
        self.typedef_types.get(&name).copied()
    }

    fn bind_typedef(&mut self, name: u64, ty: TypeId) {
        self.typedef_types.insert(name, ty);
    }

    fn tag(&self, name: u64) -> Option<TypeId> {
        self.tags.get(&name).copied()
    }

    fn bind_tag(&mut self, name: u64, ty: TypeId) {
        self.tags.insert(name, ty);
    }

    fn symbol(&self, name: u64) -> Option<Symbol> {
        self.symbol_at.get(&name).map(|&at| self.symbols[at as usize])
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

/// Binds every declaration of the unit in order of position
/// ([`hearth_abi::bind`]), after the predefined typedefs.
pub fn bind(unit: &mut Unit<'_>) -> Bound {
    bind_predefined(unit);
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
    let (size, align) = types::layout(&mut unit.members[start as usize..], &unit.types, false, false);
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
