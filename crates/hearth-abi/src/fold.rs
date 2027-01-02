//! The arithmetic of constant folding: an operation whose operands the lowering
//! knows as integer constants is the constant of its result. An operation whose
//! result the program's run decides is left to the instructions — a division by
//! zero, a quotient that overflows, a shift by the width or more — as they raise
//! what the program expects them to raise.

use crate::expr::{Binary, Unary};
use crate::types::{Type, TypeKind};

/// An integer constant as its type reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Constant {
    bits: u64,
    signed: bool,
    /// The type's width in bytes.
    width: u8,
}

impl Constant {
    /// The constant `bits` of the integer type `ty`; none for a value of any other
    /// type, or wider than sixty-four bits.
    pub fn of(bits: u64, ty: &Type) -> Option<Constant> {
        if !ty.is_integer() || ty.size > 8 {
            return None;
        }
        Some(Constant { bits: bits & mask(ty.size), signed: ty.is_signed(), width: ty.size as u8 })
    }

    /// The value as a signed integer, sign-extended when the type is signed.
    fn signed(self) -> i64 {
        if !self.signed {
            return self.bits as i64;
        }
        let shift = 64 - 8 * u32::from(self.width);
        ((self.bits << shift) as i64) >> shift
    }
}

/// The bits a type of `size` bytes keeps.
fn mask(size: u64) -> u64 {
    if size >= 8 { u64::MAX } else { (1u64 << (8 * size)) - 1 }
}

/// The bits of a value of the integer type `ty` as an instruction's sixty-four bits
/// hold them: the type's own bits, extended as the type reads them — sign-extended
/// when it is signed, zero-extended otherwise.
pub fn of_type(bits: u64, ty: &Type) -> u64 {
    let bits = bits & mask(ty.size);
    let shift = 64 - 8 * ty.size.min(8);
    if ty.is_signed() { ((bits << shift) as i64 >> shift) as u64 } else { bits }
}

/// Whether the comparison `op` holds between `a` and `b`, of one type, which both
/// read as unsigned when either is.
fn compares(op: Binary, a: Constant, b: Constant) -> bool {
    if a.signed && b.signed {
        let (a, b) = (a.signed(), b.signed());
        match op {
            Binary::Less => a < b,
            Binary::Greater => a > b,
            Binary::LessEq => a <= b,
            Binary::GreaterEq => a >= b,
            Binary::Eq => a == b,
            _ => a != b,
        }
    } else {
        let (a, b) = (a.bits, b.bits);
        match op {
            Binary::Less => a < b,
            Binary::Greater => a > b,
            Binary::LessEq => a <= b,
            Binary::GreaterEq => a >= b,
            Binary::Eq => a == b,
            _ => a != b,
        }
    }
}

/// `a op b`, operands of one integer type, as a constant of the integer type `ty`;
/// a comparison's result is 0 or 1. None when the run decides the result.
pub fn binary(op: Binary, a: Constant, b: Constant, ty: &Type) -> Option<u64> {
    let result = match op {
        Binary::Mul => a.bits.wrapping_mul(b.bits),
        Binary::Div | Binary::Rem => {
            let (x, y) = (a.signed(), b.signed());
            // The quotient of the smallest value by -1 has no place in the type.
            let smallest = -(1i64 << (8 * u32::from(a.width) - 1));
            if a.signed && (y == 0 || (y == -1 && x == smallest)) || !a.signed && b.bits == 0 {
                return None;
            }
            if a.signed {
                if op == Binary::Div { (x / y) as u64 } else { (x % y) as u64 }
            } else if op == Binary::Div {
                a.bits / b.bits
            } else {
                a.bits % b.bits
            }
        }
        Binary::Add => a.bits.wrapping_add(b.bits),
        Binary::Sub => a.bits.wrapping_sub(b.bits),
        Binary::Shl | Binary::Shr => {
            let width = 8 * u64::from(a.width.max(b.width));
            if b.bits >= width {
                return None;
            }
            match (op, a.signed) {
                (Binary::Shl, _) => a.bits << b.bits,
                (Binary::Shr, true) => (a.signed() >> b.bits) as u64,
                _ => a.bits >> b.bits,
            }
        }
        Binary::Less | Binary::Greater | Binary::LessEq | Binary::GreaterEq | Binary::Eq | Binary::NotEq => {
            u64::from(compares(op, a, b))
        }
        Binary::BitAnd => a.bits & b.bits,
        Binary::BitXor => a.bits ^ b.bits,
        Binary::BitOr => a.bits | b.bits,
        Binary::LogAnd => u64::from(a.bits != 0 && b.bits != 0),
        Binary::LogOr => u64::from(a.bits != 0 || b.bits != 0),
        Binary::Comma => return None,
    };
    Some(of_type(result, ty))
}

/// The operation `op` applied to the integer constant `a`, as a constant of the
/// integer type `ty`: `!a` is 0 or 1.
pub fn unary(op: Unary, a: Constant, ty: &Type) -> Option<u64> {
    let result = match op {
        Unary::Minus => a.bits.wrapping_neg(),
        Unary::BitNot => !a.bits,
        Unary::Not => u64::from(a.bits == 0),
        _ => return None,
    };
    Some(of_type(result, ty))
}

/// The integer constant `a` converted to the integer type `ty`: extended as its own
/// type reads it, or truncated; to a `bool`, whether it is not zero.
pub fn convert(a: Constant, ty: &Type) -> Option<u64> {
    if !ty.is_integer() || ty.size > 8 {
        return None;
    }
    let extended = if a.signed { a.signed() as u64 } else { a.bits };
    Some(if ty.kind == TypeKind::Bool { u64::from(extended != 0) } else { of_type(extended, ty) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Type, TypeKind};

    fn of(kind: TypeKind, bits: u64) -> Constant {
        Constant::of(bits, &Type::BASICS[kind as usize]).expect("an integer constant")
    }

    fn int(bits: i64) -> Constant {
        of(TypeKind::Int, bits as u64)
    }

    fn long(bits: i64) -> Constant {
        of(TypeKind::Long, bits as u64)
    }

    fn uint(bits: u64) -> Constant {
        of(TypeKind::UInt, bits)
    }

    fn ty(kind: TypeKind) -> Type {
        Type::BASICS[kind as usize]
    }

    #[test]
    fn the_operations_fold_as_the_types_compute_them() {
        let int_ty = ty(TypeKind::Int);
        assert_eq!(binary(Binary::Add, int(-1), int(1), &int_ty), Some(0));
        // A signed type's result is its value sign-extended to sixty-four bits.
        assert_eq!(binary(Binary::Mul, int(3), int(-2), &int_ty), Some((-6i64) as u64));
        assert_eq!(binary(Binary::Sub, int(0), int(1), &int_ty), Some(u64::MAX));
        assert_eq!(binary(Binary::Div, int(-7), int(2), &int_ty), Some((-3i64) as u64));
        assert_eq!(binary(Binary::Rem, int(-7), int(2), &int_ty), Some(u64::MAX));
        assert_eq!(binary(Binary::Div, uint(7), uint(2), &int_ty), Some(3));
        assert_eq!(binary(Binary::Shl, int(1), int(31), &int_ty), Some(0xFFFF_FFFF_8000_0000));
        assert_eq!(binary(Binary::Shr, int(-8), int(1), &int_ty), Some((-4i64) as u64));
        assert_eq!(binary(Binary::Shr, uint(0x8000_0000), uint(1), &int_ty), Some(0x4000_0000));
        assert_eq!(binary(Binary::BitXor, int(0xF0), int(0xFF), &int_ty), Some(0xF));
        assert_eq!(binary(Binary::LogAnd, int(2), int(0), &int_ty), Some(0));
        assert_eq!(binary(Binary::LogOr, int(2), int(0), &int_ty), Some(1));
        assert_eq!(binary(Binary::Mul, long(-1), long(-1), &ty(TypeKind::Long)), Some(1));
    }

    #[test]
    fn the_comparisons_read_the_operands_as_their_type_does() {
        let int_ty = ty(TypeKind::Int);
        assert_eq!(binary(Binary::Less, int(-1), int(1), &int_ty), Some(1));
        assert_eq!(binary(Binary::Less, uint(u32::MAX as u64), uint(1), &int_ty), Some(0));
        assert_eq!(binary(Binary::Greater, uint(u32::MAX as u64), int(1), &int_ty), Some(1));
        assert_eq!(binary(Binary::Eq, int(5), int(5), &int_ty), Some(1));
        assert_eq!(binary(Binary::NotEq, int(5), int(5), &int_ty), Some(0));
    }

    #[test]
    fn what_the_run_decides_is_not_folded() {
        let int_ty = ty(TypeKind::Int);
        assert_eq!(binary(Binary::Div, int(1), int(0), &int_ty), None);
        assert_eq!(binary(Binary::Rem, uint(1), uint(0), &int_ty), None);
        assert_eq!(binary(Binary::Div, int(i32::MIN as i64), int(-1), &int_ty), None);
        assert_eq!(binary(Binary::Rem, int(i32::MIN as i64), int(-1), &int_ty), None);
        assert_eq!(binary(Binary::Shl, int(1), int(32), &int_ty), None);
        assert_eq!(binary(Binary::Shr, long(1), long(64), &ty(TypeKind::Long)), None);
        assert_eq!(binary(Binary::Comma, int(1), int(2), &int_ty), None);
        assert_eq!(binary(Binary::Div, uint(1), uint(u32::MAX as u64), &int_ty), Some(0));
        // An unsigned type's result is zero-extended.
        let uint_ty = ty(TypeKind::UInt);
        assert_eq!(binary(Binary::Sub, uint(0), uint(1), &uint_ty), Some(u32::MAX as u64));
        assert_eq!(binary(Binary::BitAnd, int(0xFF), int(0xF0), &uint_ty), Some(0xF0));
    }

    #[test]
    fn the_unary_operations_and_conversions_fold() {
        let int_ty = ty(TypeKind::Int);
        assert_eq!(unary(Unary::Minus, int(1), &int_ty), Some(u64::MAX));
        assert_eq!(unary(Unary::BitNot, int(0), &int_ty), Some(u64::MAX));
        assert_eq!(unary(Unary::Not, int(0), &int_ty), Some(1));
        assert_eq!(unary(Unary::Not, int(7), &int_ty), Some(0));
        assert_eq!(unary(Unary::Plus, int(7), &int_ty), None);
        assert_eq!(convert(int(-1), &ty(TypeKind::Long)), Some(u64::MAX));
        assert_eq!(convert(uint(u32::MAX as u64), &ty(TypeKind::ULong)), Some(u32::MAX as u64));
        assert_eq!(convert(long(-1), &int_ty), Some(u64::MAX));
        assert_eq!(convert(int(9), &ty(TypeKind::Bool)), Some(1));
        assert_eq!(Constant::of(1, &ty(TypeKind::Double)), None);
        let pointer = Type { kind: TypeKind::Pointer, size: 8, ..Type::BASICS[0] };
        assert_eq!(Constant::of(1, &pointer), None);
    }
}
