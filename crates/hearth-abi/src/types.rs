//! The types of a unit and the layout of its structures, as the declaration pass
//! builds them for the x86-64 System V ABI. A type is an index into the unit's type
//! table, whose first entries are the basic types ([`Type::BASICS`]); the others are
//! built as the declarations are read: pointers, arrays, functions, structures,
//! unions and enumerations, each one record.
//!
//! A record of a structure, union or enumeration is a range of the unit's member or
//! enumerator table, [`Member`] and [`Enumerator`] here. The layout of a structure is
//! [`layout`]: the offsets of its members by GCC's rules for the ABI, which the
//! declaration pass checks against GCC's own `sizeof` and `offsetof`.

/// A type: an index into the unit's type table.
pub type TypeId = u32;

/// No type, as an absent target or a type not resolved yet.
pub const NO_TYPE: TypeId = u32::MAX;

/// The kinds of types; the first [`BASIC_TYPES`] of them are the basic types, in the
/// order of [`Type::BASICS`], so that a basic type's kind is its index in every type
/// table.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TypeKind {
    Void = 0,
    Bool,
    Char,
    SChar,
    UChar,
    Short,
    UShort,
    Int,
    UInt,
    Long,
    ULong,
    LongLong,
    ULongLong,
    Float,
    Double,
    LongDouble,
    /// `__int128`, which GCC's ABI gives sixteen bytes aligned sixteen.
    Int128,
    UInt128,
    /// `__float128` and `_Float128`: sixteen bytes aligned sixteen.
    Float128,
    /// `_Float32x`, a pair of `float`: eight bytes aligned eight.
    Float32x,
    /// `_Float64x`, a pair of `double`: sixteen bytes aligned sixteen.
    Float64x,
    /// `target` is the type pointed to, as declared: qualified when the pointee is.
    Pointer,
    /// `target` is the element type and `count` the number of elements, or
    /// [`INCOMPLETE`] for an array of unknown size.
    Array,
    /// `target` is the type returned and `record` the range of [`Param`] in the
    /// parameter table; `count` has bit 0 set when the list ends with `...` and bit 1
    /// set when it is a prototype: an empty list `()` and a list of names are not.
    Function,
    /// `record` is the range of [`Member`] in the member table; the type is complete
    /// once [`layout`] has set its size and alignment.
    Struct,
    /// As [`TypeKind::Struct`], every member at offset zero.
    Union,
    /// `record` is the range of [`Enumerator`] in the enumerator table; the type has
    /// the representation of `int` unless the values need more.
    Enum,
    /// `target` is the type qualified and `qualifiers` the qualifiers; a qualified
    /// type has its type's size, alignment and record.
    Qualified,
}

/// The number of basic types at the start of every type table.
pub const BASIC_TYPES: usize = 21;

/// An array of unknown size.
pub const INCOMPLETE: u32 = u32::MAX;

/// The element count of an array whose bound is not an integer constant expression: a
/// variably modified type, whose size is computed where it is declared, from the
/// bound's typed node, which the type's `record` names.
pub const VARIABLE: u32 = u32::MAX - 1;

/// The size of a variably modified type: not a number until its bound is evaluated.
pub const VARIABLE_SIZE: u64 = u64::MAX;

/// The `record` of a variably modified type whose bound is not evaluated where the type
/// is declared, as a parameter's is not.
pub const NO_BOUND: u32 = u32::MAX;

/// `const`.
pub const QUAL_CONST: u8 = 1;
/// `volatile`.
pub const QUAL_VOLATILE: u8 = 2;
/// `restrict`, on a pointer type.
pub const QUAL_RESTRICT: u8 = 4;
/// `_Atomic` as a type qualifier, written `_Atomic(type-name)`.
pub const QUAL_ATOMIC: u8 = 8;

/// A member of a structure or a union.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Member {
    /// The member's name; [`NO_NAME`] for an unnamed bit-field.
    pub name: u64,
    pub ty: TypeId,
    /// The member's offset from the structure's start, in bytes.
    pub offset: u32,
    /// The member's offset in bits from `offset` when it is a bit-field, and its width
    /// in bits; zero for a member that is not one.
    pub bit_offset: u8,
    pub bit_width: u8,
    /// The least alignment the member's `_Alignas` or `aligned` attribute gives it, in
    /// bytes; zero for none.
    pub align: u32,
    /// Whether a `packed` attribute on the member places it at the next free bit.
    pub packed: bool,
}

impl Member {
    /// A member with no attribute of its own.
    pub const fn new(name: u64, ty: TypeId) -> Member {
        Member { name, ty, offset: 0, bit_offset: 0, bit_width: 0, align: 0, packed: false }
    }
}

/// The name of no member: an unnamed bit-field.
pub const NO_NAME: u64 = u64::MAX;

/// Set in a function type's `count` when its parameter list ends with `...`.
pub const VARIADIC: u32 = 1;
/// Set in a function type's `count` when its parameter list is a prototype.
pub const PROTOTYPED: u32 = 2;

/// An enumerator of an enumeration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Enumerator {
    pub name: u64,
    pub value: i64,
    /// The type of the value, as GCC gives an enumerator: `int` when it holds the
    /// value, else the first of `unsigned int`, `long` and `unsigned long` that does.
    pub ty: TypeId,
}

/// A parameter of a function type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Param {
    /// The parameter's type as declared; a parameter of array or function type has
    /// the pointer type the conversion to an adjusted parameter type gives it.
    pub ty: TypeId,
    pub name: u64,
}

/// A record of the type table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct Type {
    pub kind: TypeKind,
    pub qualifiers: u8,
    /// For a pointer, array, function or qualified type: the target, as the kind says.
    pub target: TypeId,
    /// For an array: its element count; for a function: 1 when its parameter list
    /// ends with `...`.
    pub count: u32,
    /// For a structure, union, enumeration or function: the first entry of its range
    /// in its table. For a variably modified array: the typed node of its bound, or
    /// [`NO_BOUND`] when the bound is not evaluated where the type is declared.
    pub record: u32,
    /// For a structure, union or enumeration: the entries of its range; for a
    /// function: the parameters.
    pub record_len: u32,
    /// The size in bytes and the alignment in bytes of an object of the type, as
    /// laid out for the ABI.
    pub size: u64,
    pub align: u32,
}

impl Type {
    /// The basic types, in the order of [`TypeKind`] up to [`TypeKind::Pointer`].
    pub const BASICS: [Type; BASIC_TYPES] = [
        Type::basic(TypeKind::Void, 1, 1),
        Type::basic(TypeKind::Bool, 1, 1),
        Type::basic(TypeKind::Char, 1, 1),
        Type::basic(TypeKind::SChar, 1, 1),
        Type::basic(TypeKind::UChar, 1, 1),
        Type::basic(TypeKind::Short, 2, 2),
        Type::basic(TypeKind::UShort, 2, 2),
        Type::basic(TypeKind::Int, 4, 4),
        Type::basic(TypeKind::UInt, 4, 4),
        Type::basic(TypeKind::Long, 8, 8),
        Type::basic(TypeKind::ULong, 8, 8),
        Type::basic(TypeKind::LongLong, 8, 8),
        Type::basic(TypeKind::ULongLong, 8, 8),
        Type::basic(TypeKind::Float, 4, 4),
        Type::basic(TypeKind::Double, 8, 8),
        Type::basic(TypeKind::LongDouble, 16, 16),
        Type::basic(TypeKind::Int128, 16, 16),
        Type::basic(TypeKind::UInt128, 16, 16),
        Type::basic(TypeKind::Float128, 16, 16),
        Type::basic(TypeKind::Float32x, 8, 8),
        Type::basic(TypeKind::Float64x, 16, 16),
    ];

    const fn basic(kind: TypeKind, size: u64, align: u32) -> Type {
        Type { kind, qualifiers: 0, target: NO_TYPE, count: 0, record: 0, record_len: 0, size, align }
    }

    /// A pointer to `target`.
    pub const fn pointer(target: TypeId) -> Type {
        Type { kind: TypeKind::Pointer, qualifiers: 0, target, count: 0, record: 0, record_len: 0, size: 8, align: 8 }
    }

    /// An array of `count` elements of `target`, or of an unknown number
    /// ([`INCOMPLETE`]).
    pub const fn array(target: TypeId, count: u32, element_size: u64, element_align: u32) -> Type {
        Type {
            kind: TypeKind::Array,
            qualifiers: 0,
            target,
            count,
            record: 0,
            record_len: 0,
            size: if count == INCOMPLETE { 0 } else { element_size * count as u64 },
            align: element_align,
        }
    }

    /// An array of a bound that is not an integer constant expression, a variably
    /// modified type: its size is computed where it is declared from the typed node
    /// `bound` of its bound.
    pub const fn variable_array(target: TypeId, bound: u32, element_align: u32) -> Type {
        Type {
            kind: TypeKind::Array,
            qualifiers: 0,
            target,
            count: VARIABLE,
            record: bound,
            record_len: 0,
            size: VARIABLE_SIZE,
            align: element_align,
        }
    }

    /// Whether the type is an array whose bound is evaluated where it is declared.
    pub const fn is_variable(&self) -> bool {
        self.kind as u8 == TypeKind::Array as u8 && self.count == VARIABLE
    }

    /// Whether an object of the type can exist: not `void` or a function, and of a
    /// known size. An array of unknown size is incomplete; one of no elements, the GNU
    /// extension's, is complete. `void` has a size for `sizeof` alone.
    pub fn is_complete(&self) -> bool {
        !matches!(self.kind, TypeKind::Void | TypeKind::Function)
            && (self.size != 0 || self.kind == TypeKind::Array && self.count != INCOMPLETE)
    }

    /// Whether the type is an integer type: a standard integer type, a `Bool`, an
    /// enumeration or a 128-bit integer.
    pub fn is_integer(&self) -> bool {
        matches!(
            self.kind,
            TypeKind::Bool
                | TypeKind::Char
                | TypeKind::SChar
                | TypeKind::UChar
                | TypeKind::Short
                | TypeKind::UShort
                | TypeKind::Int
                | TypeKind::UInt
                | TypeKind::Long
                | TypeKind::ULong
                | TypeKind::LongLong
                | TypeKind::ULongLong
                | TypeKind::Enum
                | TypeKind::Int128
                | TypeKind::UInt128
        )
    }

    /// Whether the type is a floating-point type.
    pub fn is_floating(&self) -> bool {
        matches!(
            self.kind,
            TypeKind::Float
                | TypeKind::Double
                | TypeKind::LongDouble
                | TypeKind::Float128
                | TypeKind::Float32x
                | TypeKind::Float64x
        )
    }

    /// Whether the type is arithmetic: an integer or a floating-point type.
    pub fn is_arithmetic(&self) -> bool {
        self.is_integer() || self.is_floating()
    }

    /// Whether a value of the type is signed.
    pub fn is_signed(&self) -> bool {
        matches!(
            self.kind,
            TypeKind::Char
                | TypeKind::SChar
                | TypeKind::Short
                | TypeKind::Int
                | TypeKind::Long
                | TypeKind::LongLong
                | TypeKind::Enum
                | TypeKind::Int128
        )
    }
}

/// The layout of a structure or a union: its members' offsets, and its size and
/// alignment, written into the member records and returned.
///
/// The rules are GCC's for the x86-64 System V ABI. A member that is not a bit-field
/// stands at the next offset that is a multiple of its alignment. A bit-field of
/// width `w` and declared type `T` stands at the next free bit unless it would cross
/// a boundary of `T`'s alignment, where it stands at the next such boundary; it never
/// crosses one. A named bit-field raises the structure's alignment to `T`'s; an
/// unnamed one does not. A bit-field of width zero moves to the next boundary of its
/// type's alignment. The size is rounded up to the alignment.
///
/// `members` are the structure's members with their types; their offsets are set.
/// `packed` lays them out with no padding: every member at the next free bit, and a
/// bit-field of width zero still ends its storage unit.
#[must_use]
pub fn layout(members: &mut [Member], type_of: impl Fn(TypeId) -> Type, union: bool, packed: bool) -> (u64, u32) {
    // Every member's type is the table's: the binding pass resolved it before it laid
    // the member out.
    let of = type_of;
    let round_up = |value: u64, to: u64| value.div_ceil(to) * to;
    let (mut bit, mut align) = (0u64, 8u64);
    let mut size = 0u64;
    for member in members.iter_mut() {
        let ty = of(member.ty);
        // A member of no size, a flexible array member, adds none to the structure's
        // but its alignment. The member's own attributes pack it or raise its
        // alignment above its type's.
        let packed = packed || member.packed;
        let bytes = ty.size.saturating_mul(8);
        let alignment = (ty.align.max(member.align).max(1) as u64) * 8;
        if member.bit_width != 0 || member.bit_offset == BIT_FIELD {
            // A bit-field: declared with a width, or with the width zero.
            let named = member.name != NO_NAME;
            let width = u64::from(member.bit_width);
            let unit = if packed { 8 } else { alignment };
            if union {
                bit = 0;
            } else if width == 0 {
                // A width of zero ends the storage unit: the next bit-field starts at
                // the declared type's next boundary, packed or not, as GCC lays it out.
                bit = round_up(bit, alignment);
                member.bit_offset = 0;
            } else {
                if bit % unit + width > unit {
                    bit = round_up(bit, unit);
                }
                member.offset = (bit / 8) as u32;
                member.bit_offset = (bit % 8) as u8;
                bit += width;
                if named && !packed {
                    align = align.max(alignment);
                }
                size = size.max(round_up(bit, 8) / 8);
                continue;
            }
            if union {
                member.offset = 0;
                member.bit_offset = 0;
                size = size.max(if width == 0 { 0 } else { ty.size });
            }
            continue;
        }
        if union {
            member.offset = 0;
            size = size.max(ty.size);
        } else {
            bit = if packed { bit } else { round_up(bit, alignment) };
            member.offset = (bit / 8) as u32;
            bit += bytes;
            size = round_up(bit, 8) / 8;
        }
        if !packed {
            align = align.max(alignment);
        }
    }
    if union {
        for member in members.iter_mut() {
            let ty = of(member.ty);
            if member.bit_width != 0 && member.name != NO_NAME && !packed && !member.packed {
                align = align.max((ty.align.max(member.align).max(1) as u64) * 8);
            }
        }
    }
    (round_up(size, align / 8), (align / 8) as u32)
}

/// The mark in [`Member::bit_offset`] of a member declared a bit-field of width zero;
/// [`layout`] clears it.
pub const BIT_FIELD: u8 = u8::MAX;

#[cfg(test)]
mod tests {
    extern crate std;

    use std::vec;
    use std::vec::Vec;

    use super::*;

    fn basic(kind: TypeKind) -> TypeId {
        kind as TypeId
    }

    /// A bit-field member of the basic types, before layout.
    fn field(name: u64, ty: TypeId, width: u8) -> Member {
        Member { bit_width: width, ..Member::new(name, ty) }
    }

    /// Lays out `members` over the basic types and returns the offsets, the size and
    /// the alignment.
    fn offsets(members: &mut [Member], union: bool) -> (Vec<u32>, u64, u32) {
        let (size, align) = layout(members, |ty| Type::BASICS[ty as usize], union, false);
        (members.iter().map(|member| member.offset).collect(), size, align)
    }

    #[test]
    fn bit_fields_follow_gcc() {
        // struct A { char a; int b:3; }: 4 bytes, aligned 4, b at bit 8.
        let mut a = [Member::new(1, basic(TypeKind::Char)), field(2, basic(TypeKind::Int), 3)];
        assert_eq!(offsets(&mut a, false), (vec![0, 1], 4, 4));
        assert_eq!((a[1].bit_offset, a[1].bit_width), (0, 3));
        // struct B { int a:30; int b:3; }: b crosses a boundary, so it stands at bit 32.
        let mut b = [field(1, basic(TypeKind::Int), 30), field(2, basic(TypeKind::Int), 3)];
        assert_eq!(offsets(&mut b, false), (vec![0, 4], 8, 4));
        // struct C { char a:6; char b:6; }
        let mut c = [field(1, basic(TypeKind::Char), 6), field(2, basic(TypeKind::Char), 6)];
        assert_eq!(offsets(&mut c, false), (vec![0, 1], 2, 1));
        assert_eq!(c[1].bit_offset, 0);
        // struct D { int a:5; int :0; int b:5; }
        let mut d = [
            field(1, basic(TypeKind::Int), 5),
            Member { bit_offset: BIT_FIELD, ..field(NO_NAME, basic(TypeKind::Int), 0) },
            field(2, basic(TypeKind::Int), 5),
        ];
        assert_eq!(layout(&mut d, |ty| Type::BASICS[ty as usize], false, false), (8, 4));
        assert_eq!((d[0].offset, d[2].offset, d[2].bit_offset), (0, 4, 0));
        // struct E { char a; int :3; }: an unnamed bit-field raises no alignment.
        let mut e = [Member::new(1, basic(TypeKind::Char)), field(NO_NAME, basic(TypeKind::Int), 3)];
        assert_eq!(offsets(&mut e, false), (vec![0, 1], 2, 1));
        // struct F { char a; int :3; int b; }
        let mut f = [e[0], e[1], Member::new(2, basic(TypeKind::Int))];
        assert_eq!(offsets(&mut f, false), (vec![0, 1, 4], 8, 4));
        // struct G { long long a:33; int b; }
        let mut g = [field(1, basic(TypeKind::LongLong), 33), Member::new(2, basic(TypeKind::Int))];
        assert_eq!(offsets(&mut g, false), (vec![0, 8], 16, 8));
        // struct J { short a:9; short b:9; }
        let mut j = [field(1, basic(TypeKind::Short), 9), field(2, basic(TypeKind::Short), 9)];
        assert_eq!(offsets(&mut j, false), (vec![0, 2], 4, 2));
        // struct P { char a:7; char b:7; char c:7; }
        let mut p = [1, 2, 3].map(|name| field(name, basic(TypeKind::Char), 7));
        assert_eq!(offsets(&mut p, false), (vec![0, 1, 2], 3, 1));
        // struct I { char a; long long :3; }
        let mut i = [Member::new(1, basic(TypeKind::Char)), field(NO_NAME, basic(TypeKind::LongLong), 3)];
        assert_eq!(offsets(&mut i, false), (vec![0, 1], 2, 1));
        // struct H { unsigned a:31; unsigned b:2; }
        let mut h = [field(1, basic(TypeKind::UInt), 31), field(2, basic(TypeKind::UInt), 2)];
        assert_eq!(offsets(&mut h, false), (vec![0, 4], 8, 4));
        // struct N { enum E { ... } a:3; char b; }: an enumeration's bit-field is an int's.
        let mut types = Type::BASICS.to_vec();
        types.push(Type::basic(TypeKind::Enum, 4, 4));
        let mut n = [field(1, types.len() as TypeId - 1, 3), Member::new(2, basic(TypeKind::Char))];
        let (size, align) = layout(&mut n, |ty| types[ty as usize], false, false);
        assert_eq!((n[1].offset, size, align), (1, 4, 4));
    }

    #[test]
    fn members_and_unions_follow_the_abi() {
        // struct K { int a; char b; short c; char d; long e; }: 24 bytes, aligned 8.
        let mut k = [
            Member::new(1, basic(TypeKind::Int)),
            Member::new(2, basic(TypeKind::Char)),
            Member::new(3, basic(TypeKind::Short)),
            Member::new(4, basic(TypeKind::Char)),
            Member::new(5, basic(TypeKind::Long)),
        ];
        assert_eq!(offsets(&mut k, false), (vec![0, 4, 6, 8, 16], 24, 8));
        // union UM { char a[5]; int b; double c; }: 8 bytes, aligned 8.
        let mut types = Type::BASICS.to_vec();
        types.push(Type::array(basic(TypeKind::Char), 5, 1, 1));
        let mut um = [
            Member::new(1, types.len() as TypeId - 1),
            Member::new(2, basic(TypeKind::Int)),
            Member::new(3, basic(TypeKind::Double)),
        ];
        assert_eq!(layout(&mut um, |ty| types[ty as usize], true, false), (8, 8));
        // struct Q { int a; struct K k; char b; }: 40 bytes, k at 8, b at 32.
        types.push(Type {
            kind: TypeKind::Struct,
            qualifiers: 0,
            target: NO_TYPE,
            count: 0,
            record: 0,
            record_len: 5,
            size: 24,
            align: 8,
        });
        let mut q = [
            Member::new(1, basic(TypeKind::Int)),
            Member::new(2, types.len() as TypeId - 1),
            Member::new(3, basic(TypeKind::Char)),
        ];
        assert_eq!(layout(&mut q, |ty| types[ty as usize], false, false), (40, 8));
        assert_eq!(q.iter().map(|member| member.offset).collect::<Vec<_>>(), [0, 8, 32]);
        // struct O { _Bool a:1; _Bool b:1; char c; }: 2 bytes.
        let mut o = [
            field(1, basic(TypeKind::Bool), 1),
            field(2, basic(TypeKind::Bool), 1),
            Member::new(3, basic(TypeKind::Char)),
        ];
        assert_eq!(offsets(&mut o, false), (vec![0, 0, 1], 2, 1));
        // struct L { char a[3]; int b; short c[2]; }: 12 bytes, b at 4, c at 8.
        let mut types = Type::BASICS.to_vec();
        types.push(Type::array(basic(TypeKind::Char), 3, 1, 1));
        types.push(Type::array(basic(TypeKind::Short), 2, 2, 2));
        let mut l = [
            Member::new(1, types.len() as TypeId - 2),
            Member::new(2, basic(TypeKind::Int)),
            Member::new(3, types.len() as TypeId - 1),
        ];
        assert_eq!(layout(&mut l, |ty| types[ty as usize], false, false), (12, 4));
        assert_eq!(l.iter().map(|member| member.offset).collect::<Vec<_>>(), [0, 4, 8]);
    }

    #[test]
    fn packed_leaves_no_padding() {
        // struct __attribute__((packed)) { char a; int b; short c; }: 7 bytes.
        let mut packed = [
            Member::new(1, basic(TypeKind::Char)),
            Member::new(2, basic(TypeKind::Int)),
            Member::new(3, basic(TypeKind::Short)),
        ];
        assert_eq!(layout(&mut packed, |ty| Type::BASICS[ty as usize], false, true), (7, 1));
        assert_eq!(packed.iter().map(|member| member.offset).collect::<Vec<_>>(), [0, 1, 5]);
    }
}
