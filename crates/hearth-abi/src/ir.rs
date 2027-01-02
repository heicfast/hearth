//! The IR a body's typed tree lowers to: one record an instruction, a virtual register
//! the result of one, a label a position among them. The records are flat, so that the
//! thread that types a body can write them into the body's region on the device, and
//! the host downloads them with the body's other records; the host allocates registers
//! and emits x86-64 from them.
//!
//! The IR has the semantics of `-O0`: every object has its place in memory — a frame
//! slot or a static object — and is loaded when read and stored when written; every
//! value an expression computes lives in a virtual register of its type; every
//! conversion is an instruction of its own. The optimizer (M7) works on these records.

use crate::expr::{Binary, Unary};
use crate::types::TypeId;

/// A virtual register: the result of one instruction of a function's IR, of the type
/// the instruction names.
pub type VReg = u32;

/// The operand an instruction has not.
pub const NO_REG: VReg = u32::MAX;

/// A label of a function's IR: a number the lowering assigns, which one [`Op::Label`]
/// marks the position of among the instructions.
pub type Label = u32;

/// The label an instruction does not name.
pub const NO_LABEL: Label = u32::MAX;

/// The operation of an instruction, with the meaning of its record's fields:
/// `a` is the result, `b` and `c` the operands, `bits` what the operation takes besides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// `a` holds the constant `bits`, of the type `ty`.
    Const,
    /// `a` holds the address of the frame slot `bits`: an object of the body's, by its
    /// binding ([`crate::sema::Typed::binding`]), or a parameter's, by its number with
    /// [`crate::sema::PARAMETER`].
    Local,
    /// `a` holds the address of the static object or the function whose name's hash is
    /// `bits`.
    Symbol,
    /// `a` holds the address of the string constant `bits` of the unit, of the type
    /// `ty`: an array of `char` the literals spell.
    String,
    /// `a` holds the value of the type `ty` at the address `b`.
    Load,
    /// The value `a`, of the type `ty`, is stored at the address `b`.
    Store,
    /// `a` holds `b` and `c` combined by the operation `bits` holds ([`Op::binary`])
    /// on integers, of the type `ty`.
    Bin,
    /// `a` holds `b` and `c` combined by the operation `bits` holds on `float` or
    /// `double`, of the type `ty`.
    Fbin,
    /// `a` holds the comparison of `b` with `c` as the operation `bits` holds says, of
    /// the type `ty`: 1 or 0. A floating comparison is of `ty` `int` over operands of
    /// a floating type.
    Cmp,
    /// `a` holds the operation `bits` holds ([`Unary`]) applied to `b`: a negation or
    /// a bitwise complement on integers, of the type `ty`; a logical not of a scalar,
    /// of type `int`.
    Un,
    /// `a` holds `b` of the type in the high half of `bits` converted to the type `ty`.
    Convert,
    /// `a` holds the value the call returns, of the type `ty`: of the function whose
    /// address is `b`, with the arguments linked from the argument record `c`
    /// ([`IrArg`]), in the order written; `bits` is 1 for a call to a variadic
    /// function's `...`.
    Call,
    /// The function returns the value `a`, or nothing when `a` is [`NO_REG`].
    Ret,
    /// The thread of control goes to the label `bits` when `a` is not zero, and to the
    /// label `c` otherwise.
    Br,
    /// The thread of control goes to the label `bits`.
    Jmp,
    /// The label `bits`: the position a [`Op::Br`] or an [`Op::Jmp`] names.
    Label,
    /// The `c` bytes at the address `b` are copied to the address `a`: a structure's,
    /// a union's or an array's value, of the type `ty`.
    Memcpy,
    /// `a` holds the address of `bits` bytes taken from the stack for the block the
    /// instruction is in, of a variably modified object; [`Op::Free`] gives them back.
    Alloca,
    /// The bytes the block's [`Op::Alloca`] took are given back.
    Free,
    /// `a` holds the address of a temporary of `bits` bytes for the function's
    /// duration: where a structure's, a union's or an array's value is held as it is
    /// assigned, returned, passed or chosen.
    Temp,
    /// `a` holds the value of the type `ty` that `va_arg` takes from the list whose
    /// address is `b`.
    VaArg,
}

/// The binary operation as the byte an instruction's `bits` hold.
pub const fn binary(op: Binary) -> u64 {
    op as u64
}

/// The unary operation as the byte an instruction's `bits` hold.
pub const fn unary(op: Unary) -> u64 {
    op as u64
}

/// An instruction of a function's IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ir {
    pub op: Op,
    /// The type of the instruction's result, or of the value it stores or copies.
    pub ty: TypeId,
    pub a: VReg,
    pub b: VReg,
    pub c: VReg,
    pub bits: u64,
}

impl Ir {
    /// An instruction of the operation `op`, without operands or bits.
    pub const fn new(op: Op, ty: TypeId) -> Self {
        Ir { op, ty, a: NO_REG, b: NO_REG, c: NO_REG, bits: 0 }
    }

    /// The instruction with the result `a`.
    pub const fn into(mut self, a: VReg) -> Self {
        self.a = a;
        self
    }

    /// The instruction with the operands `b` and `c`.
    pub const fn over(mut self, b: VReg, c: VReg) -> Self {
        self.b = b;
        self.c = c;
        self
    }

    /// The instruction with the bits `bits`.
    pub const fn with(mut self, bits: u64) -> Self {
        self.bits = bits;
        self
    }

    /// The binary or unary operation the instruction's `bits` hold, or [`None`] for an
    /// operation it does not hold one of.
    pub const fn operation(self) -> Option<Binary> {
        if matches!(self.op, Op::Bin | Op::Fbin | Op::Cmp) { operation((self.bits & 0xff) as u8) } else { None }
    }

    /// The type an [`Op::Convert`] converts from, which the high half of `bits` holds.
    pub const fn from(self) -> TypeId {
        (self.bits >> 32) as TypeId
    }

    /// The [`Op::Convert`] to the type `ty` from the type `from`.
    pub const fn converting(ty: TypeId, from: TypeId) -> Self {
        Ir::new(Op::Convert, ty).with((from as u64) << 32)
    }

    /// The label the instruction names, or [`NO_LABEL`].
    pub const fn label(self) -> Label {
        if matches!(self.op, Op::Br | Op::Jmp | Op::Label) { self.bits as Label } else { NO_LABEL }
    }

    /// The label an [`Op::Br`] goes to when its condition is zero, or [`NO_LABEL`].
    pub const fn otherwise(self) -> Label {
        if matches!(self.op, Op::Br) { self.c } else { NO_LABEL }
    }
}

/// The binary operation of its number, as [`binary`] numbers them.
pub const fn operation(number: u8) -> Option<Binary> {
    Some(match number {
        0 => Binary::Mul,
        1 => Binary::Div,
        2 => Binary::Rem,
        3 => Binary::Add,
        4 => Binary::Sub,
        5 => Binary::Shl,
        6 => Binary::Shr,
        7 => Binary::Less,
        8 => Binary::Greater,
        9 => Binary::LessEq,
        10 => Binary::GreaterEq,
        11 => Binary::Eq,
        12 => Binary::NotEq,
        13 => Binary::BitAnd,
        14 => Binary::BitXor,
        15 => Binary::BitOr,
        16 => Binary::LogAnd,
        17 => Binary::LogOr,
        18 => Binary::Comma,
        _ => return None,
    })
}

/// An entry of a call's argument list in a function's IR: an argument's value and the
/// entry of the next argument of the same call, or [`NO_REG`] after the last. The
/// entries of one call are linked, as a call's arguments may hold calls of their own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrArg {
    pub value: VReg,
    pub next: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_instructions_bits_hold_its_operation_and_its_type() {
        let add = Ir::new(Op::Bin, 7).over(1, 2).into(3).with(binary(Binary::Add));
        assert_eq!(add.operation(), Some(Binary::Add));
        assert_eq!(add.label(), NO_LABEL);
        let convert = Ir::converting(9, 4).over(1, NO_REG).into(5);
        assert_eq!((convert.ty, convert.from()), (9, 4));
        assert_eq!(convert.operation(), None);
        let branch = Ir::new(Op::Br, 0).over(4, 20).with(10);
        assert_eq!((branch.label(), branch.otherwise()), (10, 20));
        assert_eq!(Ir::new(Op::Label, 0).with(10).label(), 10);
    }
}
