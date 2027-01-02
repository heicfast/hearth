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
use crate::types::{NO_NAME, NO_TYPE, TypeId};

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
    /// `a` holds the bits of `b`, of the type in the high half of `bits`, as the type
    /// `ty` reads them: a floating value's as an integer's, which `__builtin_signbit`
    /// reads the sign through, or an integer's as a floating value's.
    Reinterpret,
    /// `a` holds the value the call returns, of the type `ty`: of the function whose
    /// address is `b`, with the arguments linked from the argument record `c`
    /// ([`IrArg`]), in the order written; `bits` is 1 for a call to a variadic
    /// function's `...`.
    Call,
    /// `a` holds 1 when the operation `bits` names — an addition, a subtraction or a
    /// multiplication — of `b` and `c`, both of the type `ty`, overflows the type as
    /// `__builtin_*_overflow` reports it, else 0: the operands are converted to the
    /// type beforehand where the conversion loses nothing. The wrapped result is
    /// [`Op::Bin`]'s.
    Checked,
    /// The function returns the value `a`, or nothing when `a` is [`NO_REG`].
    Ret,
    /// The thread of control goes to the label `bits` when `a` is not zero, and to the
    /// label `c` otherwise.
    Br,
    /// The thread of control goes to the label `bits`.
    Jmp,
    /// The label `bits`: the position a [`Op::Br`] or an [`Op::Jmp`] names.
    Label,
    /// `a` holds the value `b`, of the type `ty`: a value moved from one register to
    /// another, as each arm of a conditional's into its result.
    Copy,
    /// `a` holds the address `b` as the object of the type `ty` there: a member's or an
    /// element's address, computed as a pointer, becomes the object itself, which a
    /// call passes by its bytes and a store copies.
    Object,
    /// The `c` bytes at the address `b` are copied to the address `a`: a structure's,
    /// a union's or an array's value, of the type `ty`.
    Memcpy,
    /// `a` holds the address of the `b` bytes taken from the stack for the block the
    /// instruction is in, of the variably modified object the declarator `c` declares;
    /// `bits` names the block's scope, whose first [`Op::Alloca`] the emitter keeps the
    /// stack pointer under. [`Op::Free`] gives the bytes back.
    Alloca,
    /// The stack the scope `bits` took is given back to where the scope's first
    /// [`Op::Alloca`] found it.
    Free,
    /// `a` holds the address of a temporary of `bits` bytes for the function's
    /// duration: where a structure's, a union's or an array's value is held as it is
    /// assigned, returned, passed or chosen.
    Temp,
    /// `a` holds the value of the type `ty` that `va_arg` takes from the list whose
    /// address is `b`.
    VaArg,
    /// The template, the string constant the low half of `bits` names, is run by the
    /// processor where the statement stands: `a` is the first entry of the operands'
    /// list ([`IrAsm`]), the outputs' objects' addresses in their order and then the
    /// inputs' values; `b` is the first entry of the clobbers' and `c` the first of the
    /// labels an `asm goto` may reach; the high half of `bits` is the statement's
    /// qualifiers ([`crate::body::ASM_VOLATILE`] and its kind). An empty list starts at
    /// [`NO_REG`].
    Asm,
    /// `a` holds the machine operation `bits` holds ([`Machine`]) applied to `b`, of
    /// the type `ty`: the operations of GCC's builtins that are one instruction or
    /// one short sequence on the target — a byte swap, a count of leading or trailing
    /// zeros, a population count, the first set bit, an absolute value, a floating
    /// absolute value — and a trap, which has no operand and no result.
    Machine,
}

/// A machine operation an [`Op::Machine`] record names in its `bits`: what GCC's
/// builtins of the same names compute, by the operand's type.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Machine {
    /// The bytes of `b` reversed, of the type `ty` (`__builtin_bswap16` and its kin).
    Bswap = 0,
    /// The count of zero bits before the first one of `b` (`__builtin_clz` and its kin);
    /// of zero, undefined, as GCC's is.
    Clz,
    /// The count of zero bits before the first one from the end of `b`
    /// (`__builtin_ctz` and its kin).
    Ctz,
    /// The count of one bits in `b` (`__builtin_popcount` and its kin).
    Popcount,
    /// One past the place of the first set bit from the end, or zero when there is
    /// none (`__builtin_ffs` and its kin).
    Ffs,
    /// The parity of `b`: its population count's low bit (`__builtin_parity` and its
    /// kin).
    Parity,
    /// The absolute value of the integer `b`, of the type `ty` (`__builtin_abs` and
    /// its kin).
    Abs,
    /// The absolute value of the floating value `b`, of the type `ty` (`__builtin_fabs`
    /// and its kin).
    Fabs,
    /// The program stops as a trap does (`__builtin_trap`); `a` and `b` are [`NO_REG`].
    Trap,
    /// A full memory barrier (`__sync_synchronize`, and a sequentially consistent
    /// atomic store's): no load nor store of the program passes it; `a` and `b` are
    /// [`NO_REG`].
    Fence,
}

/// The machine operation as the byte an instruction's `bits` hold.
pub const fn machine(op: Machine) -> u64 {
    op as u64
}

impl Machine {
    /// The operation the value `bits` names, by [`machine`]'s numbering.
    pub const fn from_bits(bits: u64) -> Option<Machine> {
        Some(match bits {
            0 => Machine::Bswap,
            1 => Machine::Clz,
            2 => Machine::Ctz,
            3 => Machine::Popcount,
            4 => Machine::Ffs,
            5 => Machine::Parity,
            6 => Machine::Abs,
            7 => Machine::Fabs,
            8 => Machine::Trap,
            9 => Machine::Fence,
            _ => return None,
        })
    }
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
        if matches!(self.op, Op::Bin | Op::Fbin | Op::Cmp | Op::Checked) {
            operation((self.bits & 0xff) as u8)
        } else {
            None
        }
    }

    /// The type an [`Op::Convert`] converts from, which the high half of `bits` holds.
    pub const fn from(self) -> TypeId {
        (self.bits >> 32) as TypeId
    }

    /// The [`Op::Convert`] to the type `ty` from the type `from`.
    pub const fn converting(ty: TypeId, from: TypeId) -> Self {
        Ir::new(Op::Convert, ty).with((from as u64) << 32)
    }

    /// The [`Op::Reinterpret`] to the type `ty` of the bits of the type `from`.
    pub const fn reinterpreting(ty: TypeId, from: TypeId) -> Self {
        Ir::new(Op::Reinterpret, ty).with((from as u64) << 32)
    }

    /// The label the instruction names, or [`NO_LABEL`].
    pub const fn label(self) -> Label {
        if matches!(self.op, Op::Br | Op::Jmp | Op::Label) { self.bits as Label } else { NO_LABEL }
    }

    /// The label an [`Op::Br`] goes to when its condition is zero, or [`NO_LABEL`].
    pub const fn otherwise(self) -> Label {
        if matches!(self.op, Op::Br) { self.c } else { NO_LABEL }
    }

    /// The string constant an [`Op::Asm`] statement's template is, or [`NO_REG`].
    pub const fn template(self) -> u32 {
        if matches!(self.op, Op::Asm) { self.bits as u32 } else { NO_REG }
    }

    /// The qualifiers of an [`Op::Asm`] statement, or zero.
    pub const fn qualifiers(self) -> u8 {
        if matches!(self.op, Op::Asm) { (self.bits >> 32) as u8 } else { 0 }
    }

    /// An [`Op::Asm`] statement whose template is the string constant `template`, with
    /// the qualifiers `qualifiers`.
    pub const fn assembling(template: u32, qualifiers: u8) -> Self {
        Ir::new(Op::Asm, NO_TYPE).with((qualifiers as u64) << 32 | template as u64)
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

/// An entry of one of an `asm` statement's lists in a function's IR, and the entry of
/// the next of the same list, or [`NO_REG`] after the last. An operand's `value` is its
/// register — an output's object's address or an input's value — and its `constraint`
/// the string constant of its constraint; its `name` is the hash of its symbolic name,
/// or [`NO_NAME`] when it has none. A clobber's `constraint` is the string constant of
/// its spelling. A label's `value` is the label an `asm goto` goes to, and its `name`
/// the hash of the label's name as the template writes it. The fields a kind of entry
/// has not are [`NO_REG`] and [`NO_NAME`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrAsm {
    pub value: VReg,
    pub constraint: u32,
    pub name: u64,
    /// The type of the operand, which gives its register its width; [`NO_TYPE`] for a
    /// clobber or a label.
    pub ty: TypeId,
    pub next: u32,
}

impl IrAsm {
    /// An operand whose register is `value`, of the type `ty`, whose constraint is the
    /// string constant `constraint` and whose symbolic name's hash is `name`, [`NO_NAME`]
    /// for none.
    pub const fn operand(value: VReg, constraint: u32, name: u64, ty: TypeId) -> Self {
        IrAsm { value, constraint, name, ty, next: NO_REG }
    }

    /// A clobber whose spelling is the string constant `constraint`.
    pub const fn clobber(constraint: u32) -> Self {
        IrAsm { value: NO_REG, constraint, name: NO_NAME, ty: NO_TYPE, next: NO_REG }
    }

    /// A label an `asm goto` goes to: the label `label`, named `name` in the template,
    /// by the hash of the name.
    pub const fn label(label: Label, name: u64) -> Self {
        IrAsm { value: label, constraint: NO_REG, name, ty: NO_TYPE, next: NO_REG }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::{ASM_GOTO, ASM_VOLATILE};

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

    #[test]
    fn an_asm_statement_keeps_its_template_and_its_qualifiers_apart() {
        let asm = Ir::assembling(0xffff_ffff, ASM_VOLATILE | ASM_GOTO).into(1).over(2, 3);
        assert_eq!((asm.template(), asm.qualifiers()), (0xffff_ffff, ASM_VOLATILE | ASM_GOTO));
        assert_eq!((asm.ty, asm.a, asm.b, asm.c), (NO_TYPE, 1, 2, 3));
        assert_eq!(Ir::new(Op::Ret, NO_TYPE).template(), NO_REG);
        assert_eq!(Ir::new(Op::Ret, NO_TYPE).qualifiers(), 0);
        let operand = IrAsm::operand(7, 4, 9, 5);
        assert_eq!((operand.value, operand.constraint, operand.name, operand.ty, operand.next), (7, 4, 9, 5, NO_REG));
        assert_eq!(IrAsm::clobber(4).ty, NO_TYPE);
        assert_eq!(IrAsm::clobber(4).value, NO_REG);
        assert_eq!((IrAsm::label(3, 9).value, IrAsm::label(3, 9).constraint), (3, NO_REG));
    }

    #[test]
    fn every_machine_operation_round_trips_through_its_byte() {
        use super::{Machine, machine};
        for op in [
            Machine::Bswap,
            Machine::Clz,
            Machine::Ctz,
            Machine::Popcount,
            Machine::Ffs,
            Machine::Parity,
            Machine::Abs,
            Machine::Fabs,
            Machine::Trap,
            Machine::Fence,
        ] {
            assert_eq!(Machine::from_bits(machine(op)), Some(op), "{op:?}");
        }
        assert_eq!(Machine::from_bits(10), None);
    }
}
