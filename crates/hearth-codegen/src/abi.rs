//! The x86-64 System V ABI's classification of a type's bytes: whether an argument
//! or a return value of the type travels in registers — and of what class — or in
//! memory (ABI document, §3.2.3). The emitter asks this of every parameter, every
//! argument and every return value.

use hearth_abi::types::{Member, Type, TypeId, TypeKind};

/// The unit's tables the classification reads.
pub trait Layout {
    /// The type `id` names, qualifiers removed.
    fn ty(&self, id: TypeId) -> Type;
    /// The members of the structure or union `id`.
    fn members(&self, of: TypeId) -> &[Member];
}

/// The class of an eightbyte: a general-purpose register, or an SSE register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    Integer,
    Sse,
}

/// How a type's bytes travel between a caller and a callee.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Passing {
    /// On the stack, as the type's bytes in order.
    Memory,
    /// In `count` eightbytes of the given classes, the first in the first free register
    /// of its class.
    Registers { eightbytes: [Class; 2], count: usize },
}

/// How a value of the type `id` travels.
pub fn classify(layout: &dyn Layout, id: TypeId) -> Passing {
    let ty = layout.ty(id);
    let size = ty.size;
    if size > 16 {
        return Passing::Memory;
    }
    let count = size.div_ceil(8) as usize;
    match ty.kind {
        TypeKind::Void => Passing::Registers { eightbytes: [Class::Integer; 2], count: 0 },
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
        | TypeKind::Int128
        | TypeKind::UInt128
        | TypeKind::Pointer
        | TypeKind::Enum => Passing::Registers { eightbytes: [Class::Integer; 2], count },
        TypeKind::Float | TypeKind::Double => Passing::Registers { eightbytes: [Class::Sse; 2], count: 1 },
        TypeKind::LongDouble | TypeKind::Float128 | TypeKind::Float32x | TypeKind::Float64x => Passing::Memory,
        TypeKind::Qualified => classify(layout, ty.target),
        TypeKind::Function => Passing::Registers { eightbytes: [Class::Integer; 2], count: 1 },
        TypeKind::Array => {
            // Each element's eightbytes, merged where the element lies.
            let element = layout.ty(ty.target);
            let mut eightbytes = [None; 2];
            if ty.count != hearth_abi::types::INCOMPLETE {
                for index in 0..ty.count as usize {
                    if !merge(layout, &mut eightbytes, index * element.size as usize, ty.target) {
                        return Passing::Memory;
                    }
                }
            }
            Passing::Registers {
                eightbytes: [eightbytes[0].unwrap_or(Class::Integer), eightbytes[1].unwrap_or(Class::Integer)],
                count,
            }
        }
        TypeKind::Struct | TypeKind::Union => {
            let mut eightbytes = [None; 2];
            for member in layout.members(id) {
                if !merge(layout, &mut eightbytes, member.offset as usize, member.ty) {
                    return Passing::Memory;
                }
            }
            Passing::Registers {
                eightbytes: [eightbytes[0].unwrap_or(Class::Integer), eightbytes[1].unwrap_or(Class::Integer)],
                count,
            }
        }
    }
}

/// Merges the classes of a value of the type `id` lying at `offset` into the
/// `eightbytes` of the aggregate that holds it; `false` when the value travels in
/// memory, and so does the aggregate.
fn merge(layout: &dyn Layout, eightbytes: &mut [Option<Class>; 2], offset: usize, id: TypeId) -> bool {
    let (parts, count) = match classify(layout, id) {
        Passing::Registers { eightbytes, count } => (eightbytes, count),
        Passing::Memory => return false,
    };
    let size = layout.ty(id).size as usize;
    for (at, class) in parts.iter().enumerate().take(count) {
        // The eightbytes the part's bytes lie in; a part that straddles two (a packed
        // field) touches both.
        let start = offset + at * 8;
        let end = offset + size.min((at + 1) * 8);
        let (first, last) = (start / 8, (end.saturating_sub(1)) / 8);
        if last >= 2 {
            return false;
        }
        for slot in &mut eightbytes[first..=last] {
            *slot = Some(match (*slot, class) {
                (Some(Class::Integer), _) | (_, Class::Integer) => Class::Integer,
                _ => Class::Sse,
            });
        }
    }
    true
}

impl Passing {
    /// The eightbytes' classes and their count, for a value in registers.
    pub fn registers(self) -> ([Class; 2], usize) {
        match self {
            Passing::Registers { eightbytes, count } => (eightbytes, count),
            Passing::Memory => ([Class::Integer; 2], 0),
        }
    }

    /// Whether the value travels in registers.
    pub fn in_registers(self) -> bool {
        matches!(self, Passing::Registers { .. })
    }
}
