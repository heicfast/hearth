//! The scalar instructions of SSE and SSE2: one `float` or one `double` in an SSE
//! register — the moves, the arithmetic, the comparisons and the conversions with the
//! integer registers that a C program's floating-point operations lower to.

use crate::operand::{Mem, Operand, Size, Xmm};
use crate::{Encoded, Encoder, Site, rex};

/// The precision of a scalar operation: a `float` of 32 bits or a `double` of 64.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    Single,
    Double,
}

impl Precision {
    /// The width of one value.
    fn size(self) -> Size {
        match self {
            Precision::Single => Size::Dword,
            Precision::Double => Size::Qword,
        }
    }

    /// The mandatory prefix of the moves and the conversions, `F3` for single and `F2`
    /// for double.
    fn move_prefix(self) -> u8 {
        match self {
            Precision::Single => 0xF3,
            Precision::Double => 0xF2,
        }
    }

    /// The mandatory prefix of the scalar arithmetic, `F3` for single and `F2` for
    /// double.
    fn arithmetic_prefix(self) -> u8 {
        match self {
            Precision::Single => 0xF3,
            Precision::Double => 0xF2,
        }
    }

    /// The mandatory prefix of the comparisons and the logical operations, none for
    /// single and `66` for double.
    fn logical_prefix(self) -> Option<u8> {
        match self {
            Precision::Single => None,
            Precision::Double => Some(0x66),
        }
    }
}

/// An instruction of a mandatory prefix, `0F` and an opcode: its reg field is the
/// destination register and its r/m the source, an SSE register or a memory operand of
/// `size`. A memory source of another width is no encoding.
fn scalar(prefix: Option<u8>, opcode: u8, dst: Xmm, src: &Operand, size: Size) -> Encoded {
    if let Some(mem) = src.mem()
        && mem.size != size
    {
        return Err(crate::Invalid("a memory operand of the operation's width"));
    }
    let mut e = Encoder::new();
    if let Some(prefix) = prefix {
        e.byte(prefix);
    }
    e.rex(rex(false, Some(dst.number()), Site::Operand(src), Size::Dword));
    e.byte(0x0F);
    e.byte(opcode);
    e.modrm(dst.number(), src)?;
    Ok(e.finish())
}

/// `MOVSS`/`MOVSD xmm, xmm/m`: a value into an SSE register.
pub fn load(precision: Precision, dst: Xmm, src: &Operand) -> Encoded {
    scalar(Some(precision.move_prefix()), 0x10, dst, src, precision.size())
}

/// `MOVSS`/`MOVSD m, xmm`: a value from an SSE register into memory.
pub fn store(precision: Precision, src: Xmm, dst: &Mem) -> Encoded {
    scalar(Some(precision.move_prefix()), 0x11, src, &Operand::Mem(*dst), precision.size())
}

/// The arithmetic of a precision, by the opcode of the operation: `ADD` `58`, `MUL`
/// `59`, `SUB` `5C`, `DIV` `5E`, `SQRT` `51`, `MIN` `5D`, `MAX` `5F`.
fn arithmetic(precision: Precision, opcode: u8, dst: Xmm, src: &Operand) -> Encoded {
    scalar(Some(precision.arithmetic_prefix()), opcode, dst, src, precision.size())
}

/// `ADDSS`/`ADDSD xmm, xmm/m`.
pub fn add(precision: Precision, dst: Xmm, src: &Operand) -> Encoded {
    arithmetic(precision, 0x58, dst, src)
}

/// `MULSS`/`MULSD xmm, xmm/m`.
pub fn mul(precision: Precision, dst: Xmm, src: &Operand) -> Encoded {
    arithmetic(precision, 0x59, dst, src)
}

/// `SUBSS`/`SUBSD xmm, xmm/m`.
pub fn sub(precision: Precision, dst: Xmm, src: &Operand) -> Encoded {
    arithmetic(precision, 0x5C, dst, src)
}

/// `DIVSS`/`DIVSD xmm, xmm/m`.
pub fn div(precision: Precision, dst: Xmm, src: &Operand) -> Encoded {
    arithmetic(precision, 0x5E, dst, src)
}

/// `SQRTSS`/`SQRTSD xmm, xmm/m`.
pub fn sqrt(precision: Precision, dst: Xmm, src: &Operand) -> Encoded {
    arithmetic(precision, 0x51, dst, src)
}

/// `MINSS`/`MINSD xmm, xmm/m`: the lesser of the two, the second when they are equal
/// or either is not a number.
pub fn min(precision: Precision, dst: Xmm, src: &Operand) -> Encoded {
    arithmetic(precision, 0x5D, dst, src)
}

/// `MAXSS`/`MAXSD xmm, xmm/m`: the greater of the two, the second when they are equal
/// or either is not a number.
pub fn max(precision: Precision, dst: Xmm, src: &Operand) -> Encoded {
    arithmetic(precision, 0x5F, dst, src)
}

/// The comparison that sets the flags: `UCOMISS`/`UCOMISD` (unordered: a not-a-number
/// operand sets ZF, PF and CF) or `COMISS`/`COMISD` (ordered: a not-a-number operand
/// also raises the invalid-operation exception). A C comparison compiles to the
/// unordered form.
pub fn compare(precision: Precision, ordered: bool, a: Xmm, b: &Operand) -> Encoded {
    scalar(precision.logical_prefix(), if ordered { 0x2F } else { 0x2E }, a, b, precision.size())
}

/// `XORPS`/`XORPD xmm, xmm`: a register with itself, the zero that clears its
/// dependencies; or with another register, the complement of the bits the other has.
pub fn xor(precision: Precision, dst: Xmm, src: &Operand) -> Encoded {
    scalar(precision.logical_prefix(), 0x57, dst, src, Size::Dword)
}

/// `ANDPS`/`ANDPD xmm, xmm/m128`: the bits both have.
pub fn and(precision: Precision, dst: Xmm, src: &Operand) -> Encoded {
    scalar(precision.logical_prefix(), 0x54, dst, src, Size::Dword)
}

/// `ORPS`/`ORPD xmm, xmm/m128`: the bits either has.
pub fn or(precision: Precision, dst: Xmm, src: &Operand) -> Encoded {
    scalar(precision.logical_prefix(), 0x56, dst, src, Size::Dword)
}

/// `CVTSI2SS`/`CVTSI2SD xmm, r/m`: an integer of `from` width, a 32-bit or a 64-bit,
/// into a floating-point value.
pub fn int_to_float(precision: Precision, dst: Xmm, src: &Operand, from: Size) -> Encoded {
    if !matches!(from, Size::Dword | Size::Qword) {
        return Err(crate::Invalid("a 32-bit or 64-bit integer"));
    }
    if let Some(mem) = src.mem()
        && mem.size != from
    {
        return Err(crate::Invalid("a memory operand of the integer's width"));
    }
    if src.gp().is_some_and(|(_, size)| size != from) {
        return Err(crate::Invalid("a register of the integer's width"));
    }
    let mut e = Encoder::new();
    e.byte(precision.move_prefix());
    e.rex(rex(from == Size::Qword, Some(dst.number()), Site::Operand(src), from));
    e.byte(0x0F);
    e.byte(0x2A);
    e.modrm(dst.number(), src)?;
    Ok(e.finish())
}

/// `CVTSS2SI`/`CVTSD2SI r, xmm/m` (`truncated` false: the rounding mode's rounding) and
/// `CVTTSS2SI`/`CVTTSD2SI` (true: toward zero, the conversion of a cast to an integer
/// type), the integer `into` width, a 32-bit or a 64-bit.
pub fn float_to_int(precision: Precision, truncated: bool, dst: &Operand, src: &Operand, into: Size) -> Encoded {
    if !matches!(into, Size::Dword | Size::Qword) {
        return Err(crate::Invalid("a 32-bit or 64-bit integer"));
    }
    if dst.gp().is_none_or(|(_, size)| size != into) {
        return Err(crate::Invalid("a general-purpose register destination of the integer's width"));
    }
    if let Some(mem) = src.mem()
        && mem.size != precision.size()
    {
        return Err(crate::Invalid("a memory operand of the value's width"));
    }
    let (reg, _) = dst.gp().ok_or(crate::Invalid("a general-purpose register destination"))?;
    let mut e = Encoder::new();
    e.byte(precision.move_prefix());
    e.rex(rex(into == Size::Qword, Some(reg.number()), Site::Operand(src), into));
    e.byte(0x0F);
    e.byte(if truncated { 0x2C } else { 0x2D });
    e.modrm(reg.number(), src)?;
    Ok(e.finish())
}

/// `CVTSS2SD xmm, xmm/m32` (`Precision::Double`) and `CVTSD2SS xmm, xmm/m64`
/// (`Precision::Single`): the conversion between the precisions, `precision` the
/// destination's.
pub fn convert(precision: Precision, dst: Xmm, src: &Operand) -> Encoded {
    let (prefix, from) = match precision {
        Precision::Single => (Some(0xF2), Size::Qword),
        Precision::Double => (Some(0xF3), Size::Dword),
    };
    scalar(prefix, 0x5A, dst, src, from)
}

/// An SSE2 instruction of the `66` prefix, `0F` and an opcode over a whole register:
/// the reg field is the destination, the r/m the source. The memory operand's width
/// is not the encoder's to check: the instruction reads sixteen bytes whatever the
/// operand says.
fn whole(opcode: u8, dst: Xmm, src: &Operand) -> Encoded {
    let mut e = Encoder::new();
    e.byte(0x66);
    e.rex(rex(false, Some(dst.number()), Site::Operand(src), Size::Dword));
    e.byte(0x0F);
    e.byte(opcode);
    e.modrm(dst.number(), src)?;
    Ok(e.finish())
}

/// `PCMPEQD xmm, xmm/m128` (`66 0F 76`): every thirty-two-bit word all ones where the
/// destination's and the source's words are equal, zero elsewhere.
pub fn all_ones(dst: Xmm, src: &Operand) -> Encoded {
    whole(0x76, dst, src)
}

/// `PSLLD xmm, imm8` (`66 0F 72 /6`): the destination's two thirty-two-bit words left
/// by the count, zeros in.
pub fn shift_left_d(dst: Xmm, count: u8) -> Encoded {
    shifted(0x72, 6, dst, count)
}

/// `PSLLQ xmm, imm8` (`66 0F 73 /6`): the destination's sixty-four-bit word left by
/// the count, zeros in.
pub fn shift_left_q(dst: Xmm, count: u8) -> Encoded {
    shifted(0x73, 6, dst, count)
}

/// `PSRLD xmm, imm8` (`66 0F 72 /2`): the destination's two thirty-two-bit words right
/// by the count, zeros in.
pub fn shift_right_d(dst: Xmm, count: u8) -> Encoded {
    shifted(0x72, 2, dst, count)
}

/// `PSRLQ xmm, imm8` (`66 0F 73 /2`): the destination's sixty-four-bit word right by
/// the count, zeros in.
pub fn shift_right_q(dst: Xmm, count: u8) -> Encoded {
    shifted(0x73, 2, dst, count)
}

/// An SSE2 shift of a whole register by an immediate: `0F`, the opcode, the extension
/// in the reg field, the register in the r/m, the count in a byte.
fn shifted(opcode: u8, extension: u8, dst: Xmm, count: u8) -> Encoded {
    let mut e = Encoder::new();
    e.byte(0x66);
    e.rex(rex(false, Some(extension), Site::Operand(&Operand::Xmm(dst)), Size::Dword));
    e.byte(0x0F);
    e.byte(opcode);
    e.modrm(extension, &Operand::Xmm(dst))?;
    e.immediate(i64::from(count), Size::Byte);
    Ok(e.finish())
}

/// `MOVAPS xmm, xmm/m128` (`0F 28`): a whole register from a register or from aligned
/// memory.
pub fn move_aligned(dst: Xmm, src: &Operand) -> Encoded {
    whole_without_prefix(0x28, dst, src)
}

/// `MOVAPS xmm/m128, xmm` (`0F 29`): a whole register into a register or into aligned
/// memory.
pub fn move_aligned_to(dst: &Operand, src: Xmm) -> Encoded {
    whole_without_prefix(0x29, src, dst)
}

/// `0F` and an opcode over a whole register without a prefix: the reg field `reg`,
/// the r/m `rm`.
fn whole_without_prefix(opcode: u8, reg: Xmm, rm: &Operand) -> Encoded {
    let mut e = Encoder::new();
    e.rex(rex(false, Some(reg.number()), Site::Operand(rm), Size::Dword));
    e.byte(0x0F);
    e.byte(opcode);
    e.modrm(reg.number(), rm)?;
    Ok(e.finish())
}

/// `MOVD xmm, r/m32` (`66 0F 6E`) and `MOVQ xmm, r/m64`: an integer's bits into the
/// low part of an SSE register, the rest cleared. From a register `MOVQ` is `MOVD` with
/// a REX prefix (`66 REX.W 0F 6E`); from memory it is its own opcode (`F3 0F 7E`).
pub fn int_to_xmm(dst: Xmm, src: &Operand, size: Size) -> Encoded {
    if !matches!(size, Size::Dword | Size::Qword) {
        return Err(crate::Invalid("a 32-bit or 64-bit integer"));
    }
    if src.gp().is_some_and(|(_, width)| width != size) || src.mem().is_some_and(|mem| mem.size != size) {
        return Err(crate::Invalid("an operand of the integer's width"));
    }
    let from_memory = src.mem().is_some();
    let mut e = Encoder::new();
    if size == Size::Qword && from_memory {
        e.byte(0xF3);
        e.rex(rex(false, Some(dst.number()), Site::Operand(src), size));
        e.byte(0x0F);
        e.byte(0x7E);
    } else {
        e.byte(0x66);
        e.rex(rex(size == Size::Qword, Some(dst.number()), Site::Operand(src), size));
        e.byte(0x0F);
        e.byte(0x6E);
    }
    e.modrm(dst.number(), src)?;
    Ok(e.finish())
}

/// `MOVD r/m32, xmm` (`66 0F 7E`) and `MOVQ r/m64, xmm`: the low part of an SSE
/// register into an integer. Into a register `MOVQ` is `MOVD` with a REX prefix
/// (`66 REX.W 0F 7E`); into memory it is its own opcode (`66 0F D6`).
pub fn xmm_to_int(dst: &Operand, src: Xmm, size: Size) -> Encoded {
    if !matches!(size, Size::Dword | Size::Qword) {
        return Err(crate::Invalid("a 32-bit or 64-bit integer"));
    }
    if dst.gp().is_some_and(|(_, width)| width != size) || dst.mem().is_some_and(|mem| mem.size != size) {
        return Err(crate::Invalid("an operand of the integer's width"));
    }
    let into_memory = dst.mem().is_some();
    let mut e = Encoder::new();
    e.byte(0x66);
    e.rex(rex(size == Size::Qword && !into_memory, Some(src.number()), Site::Operand(dst), size));
    e.byte(0x0F);
    e.byte(if size == Size::Qword && into_memory { 0xD6 } else { 0x7E });
    e.modrm(src.number(), dst)?;
    Ok(e.finish())
}
