//! The x86-64 instruction encoder of Hearth (decision record
//! `docs/adr/0008-x86-64-encoder.md`): the bytes of an instruction from its operands.
//!
//! The encoder knows the instruction set and nothing else. Registers, operand sizes,
//! memory operands and immediates go in ([`operand`]), the bytes of the instruction
//! come out ([`Instruction`]). Which instruction expresses an IR record, where the
//! register allocator placed a value and what a displacement refers to are the
//! emitter's decisions, in `hearth-frontend`.
//!
//! Where the architecture has two encodings of one instruction, the encoder writes the
//! one GNU `as` writes: the shortest, and of two as short the one with the destination
//! as the r/m. Every instruction is checked against `as` in `tests/oracle.rs`, byte
//! for byte, so that the emitter's output can be compared with GCC's disassembly
//! instruction by instruction.
//!
//! A field that names an address the emitter has not given — a branch to a label, a
//! call to a symbol, a rip-relative operand — is written as zero and its position is
//! returned in the instruction's [`Fixup`]s, for the emitter to patch or to record as
//! a relocation.

#![no_std]

extern crate alloc;

pub mod operand;
pub mod sse;

use alloc::vec::Vec;
use operand::{Address, Cond, Mem, Operand, Reg, Size};

/// A field of the bytes written that names an address the emitter has not given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fixup {
    /// The offset of the field in the bytes written.
    pub at: usize,
    pub kind: FixupKind,
}

/// What a [`Fixup`]'s field holds once the emitter knows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixupKind {
    /// A relative branch or call: the distance from the end of the instruction to
    /// its target, four bytes.
    Rel32,
    /// A rip-relative memory operand: the distance from the end of the instruction
    /// to the operand, four bytes.
    PcRel32,
    /// An absolute 32-bit address in an immediate.
    Abs32,
    /// An absolute 64-bit address in an immediate, eight bytes.
    Abs64,
}

/// The bytes of an instruction and the fields in them that name an address.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Instruction {
    pub bytes: Vec<u8>,
    pub fixups: Vec<Fixup>,
}

impl Instruction {
    /// The number of bytes the instruction takes.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether the instruction has no bytes, which no encoding of this crate produces.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// An instruction the encoder cannot write: an operand no form of it takes. The
/// emitter reports it as a typed error; it is a fault of the emitter, never of the
/// program compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Invalid(&'static str);

impl core::fmt::Display for Invalid {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "no encoding: {}", self.0)
    }
}

impl core::error::Error for Invalid {}

pub(crate) type Encoded = Result<Instruction, Invalid>;

/// The bytes of an instruction while they are written.
pub(crate) struct Encoder {
    bytes: Vec<u8>,
    fixups: Vec<Fixup>,
}

/// The r/m of an instruction, for its REX prefix: an operand, or the address of an
/// `LEA`, or none.
pub(crate) enum Site<'a> {
    None,
    Operand(&'a Operand),
    Address(&'a Address),
}

impl Encoder {
    pub(crate) fn new() -> Self {
        Self { bytes: Vec::with_capacity(15), fixups: Vec::new() }
    }

    pub(crate) fn byte(&mut self, byte: u8) {
        self.bytes.push(byte);
    }

    /// The operand-size prefix of a 16-bit operation.
    fn size_prefix(&mut self, size: Size) {
        if size == Size::Word {
            self.byte(0x66);
        }
    }

    /// The REX prefix [`rex`] wrote, if it wrote one.
    pub(crate) fn rex(&mut self, rex: Option<u8>) {
        if let Some(rex) = rex {
            self.byte(rex);
        }
    }

    /// The low `size` bytes of `value`, little-endian.
    fn immediate(&mut self, value: i64, size: Size) {
        self.bytes.extend_from_slice(&value.to_le_bytes()[..size.bytes()]);
    }

    /// A four-byte field, a [`Fixup`] when it names an address.
    fn field(&mut self, value: i32, kind: Option<FixupKind>) {
        if let Some(kind) = kind {
            self.fixups.push(Fixup { at: self.bytes.len(), kind });
        }
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    /// The ModRM byte of the register `reg` against the operand `rm`, with the SIB
    /// byte and the displacement a memory operand needs.
    pub(crate) fn modrm(&mut self, reg: u8, rm: &Operand) -> Result<(), Invalid> {
        match rm {
            Operand::Gp(register, _) => self.byte(0xC0 | (reg & 7) << 3 | register.number() & 7),
            Operand::Xmm(register) => self.byte(0xC0 | (reg & 7) << 3 | register.number() & 7),
            Operand::Mem(mem) => self.address(reg & 7, &mem.address)?,
            Operand::Imm(_) => return Err(Invalid("an immediate where a register or memory is needed")),
        }
        Ok(())
    }

    /// The ModRM byte, the SIB byte and the displacement of the memory operand at
    /// `address`.
    fn address(&mut self, reg: u8, address: &Address) -> Result<(), Invalid> {
        // The mod bits and the displacement: RBP and R13 (101) have no form without
        // a displacement; RSP and R12 (100) are the r/m that means a SIB byte follows.
        let (mode, rm, sib, displacement) = match address {
            Address::Rip(disp) => (0b00, 0b101, None, Displacement::Dword(*disp, Some(FixupKind::PcRel32))),
            Address::Absolute(disp) => (0b00, 0b100, Some(0b00_100_101), Displacement::Dword(*disp, None)),
            Address::Base(base, disp) => {
                let (mode, displacement) = placed(*disp, base.number() & 7 == 0b101);
                let sib = (base.number() & 7 == 0b100).then_some(0b00_100_100);
                (mode, base.number() & 7, sib, displacement)
            }
            Address::Scaled(base, index, scale, disp) => {
                let shift = scale_shift(*scale, *index)?;
                let (mode, displacement) = placed(*disp, base.number() & 7 == 0b101);
                let sib = shift << 6 | (index.number() & 7) << 3 | base.number() & 7;
                (mode, 0b100, Some(sib), displacement)
            }
            Address::Indexed(index, scale, disp) => {
                let shift = scale_shift(*scale, *index)?;
                (0b00, 0b100, Some(shift << 6 | (index.number() & 7) << 3 | 0b101), Displacement::Dword(*disp, None))
            }
        };
        self.byte(mode << 6 | reg << 3 | rm);
        if let Some(sib) = sib {
            self.byte(sib);
        }
        match displacement {
            Displacement::None => {}
            Displacement::Byte(disp) => self.byte(disp as u8),
            Displacement::Dword(disp, kind) => self.field(disp, kind),
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Instruction {
        Instruction { bytes: self.bytes, fixups: self.fixups }
    }

    /// The instruction of one opcode byte, with no operand.
    fn of(opcode: u8) -> Instruction {
        let mut e = Encoder::new();
        e.byte(opcode);
        e.finish()
    }
}

/// The displacement of a memory operand, as its mod bits ask for it.
enum Displacement {
    None,
    Byte(i8),
    Dword(i32, Option<FixupKind>),
}

/// The mod bits and the displacement of the address `disp` from a base whose low bits
/// are `101` when `no_zero_form`: a displacement in a byte is written in one, and
/// none is written when there is none and the base has a form without one.
fn placed(disp: i32, no_zero_form: bool) -> (u8, Displacement) {
    if let Ok(small) = i8::try_from(disp)
        && (small != 0 || no_zero_form)
    {
        return (0b01, Displacement::Byte(small));
    }
    if disp == 0 { (0b00, Displacement::None) } else { (0b10, Displacement::Dword(disp, None)) }
}

/// The two bits of the SIB byte for a scale, which is 1, 2, 4 or 8; RSP is no index,
/// as its number in the index field means none.
fn scale_shift(scale: u8, index: Reg) -> Result<u8, Invalid> {
    if index == Reg::Rsp {
        return Err(Invalid("RSP as an index"));
    }
    if !scale.is_power_of_two() || scale > 8 {
        return Err(Invalid("a scale of 1, 2, 4 or 8"));
    }
    Ok(scale.trailing_zeros() as u8)
}

/// The REX prefix of an instruction with a 64-bit operand size when `w`, whose reg
/// field holds `reg` and whose r/m is at `site`, its registers being byte registers
/// when `size` is [`Size::Byte`]: `None` when it needs none.
pub(crate) fn rex(w: bool, reg: Option<u8>, site: Site, size: Size) -> Option<u8> {
    let (rm, index, base) = match site {
        Site::None => (None, None, None),
        Site::Operand(Operand::Gp(register, _)) => (Some(register.number()), None, None),
        Site::Operand(Operand::Xmm(register)) => (Some(register.number()), None, None),
        Site::Operand(Operand::Mem(mem)) => (None, index_of(&mem.address), base_of(&mem.address)),
        Site::Operand(_) => (None, None, None),
        Site::Address(address) => (None, index_of(address), base_of(address)),
    };
    let r = reg.is_some_and(|number| number >= 8);
    let x = index.is_some_and(|number| number >= 8);
    let b = rm.or(base).is_some_and(|number| number >= 8);
    // SPL, BPL, SIL and DIL have the low registers' numbers: without a REX prefix a
    // byte register 4 to 7 means AH, CH, DH or BH.
    let byte_register = size == Size::Byte && [reg, rm].into_iter().flatten().any(|number| (4..=7).contains(&number));
    if !(w || r || x || b || byte_register) {
        return None;
    }
    Some(0x40 | u8::from(w) << 3 | u8::from(r) << 2 | u8::from(x) << 1 | u8::from(b))
}

fn index_of(address: &Address) -> Option<u8> {
    match address {
        Address::Scaled(_, index, _, _) | Address::Indexed(index, _, _) => Some(index.number()),
        Address::Rip(_) | Address::Base(_, _) | Address::Absolute(_) => None,
    }
}

fn base_of(address: &Address) -> Option<u8> {
    match address {
        Address::Base(base, _) | Address::Scaled(base, _, _, _) => Some(base.number()),
        Address::Rip(_) | Address::Indexed(_, _, _) | Address::Absolute(_) => None,
    }
}

/// The width of an operation over `dst` and `src`: a register's width, or the memory
/// operand's when there is no register; two widths must agree.
fn width(dst: &Operand, src: &Operand) -> Result<Size, Invalid> {
    let width = |operand: &Operand| match operand {
        Operand::Gp(_, size) | Operand::Mem(Mem { size, .. }) => Some(*size),
        Operand::Xmm(_) | Operand::Imm(_) => None,
    };
    match (width(dst), width(src)) {
        (Some(a), Some(b)) if a != b => Err(Invalid("operands of different widths")),
        (Some(size), _) | (_, Some(size)) => Ok(size),
        (None, None) => Err(Invalid("a register or memory operand")),
    }
}

/// The width of an operation over one operand.
fn own_width(operand: &Operand) -> Result<Size, Invalid> {
    match operand {
        Operand::Gp(_, size) | Operand::Mem(Mem { size, .. }) => Ok(*size),
        Operand::Xmm(_) | Operand::Imm(_) => Err(Invalid("a general-purpose register or memory operand")),
    }
}

/// Whether `value` is an immediate of `size`: the width's whole range, signed or
/// unsigned, except that a 64-bit operation's immediate is sign-extended from 32 bits
/// and holds the signed range only.
fn in_range(value: i64, size: Size) -> bool {
    match size {
        Size::Byte => (-0x80..=0xff).contains(&value),
        Size::Word => (-0x8000..=0xffff).contains(&value),
        Size::Dword => (-0x8000_0000..=0xffff_ffff).contains(&value),
        Size::Qword => (-0x8000_0000..=0x7fff_ffff).contains(&value),
    }
}

/// Whether the sign-extended byte form holds `value` for an operand of `size`: the
/// value's low byte, sign-extended, is the value itself once cut to the operand's
/// width — `65535` into a 16-bit operand is `-1`.
fn holds_in_a_byte(value: i64, size: Size) -> bool {
    let extended = value as i8 as i64;
    match size {
        Size::Byte => false,
        Size::Word => extended as u16 == value as u16,
        Size::Dword => extended as u32 == value as u32,
        Size::Qword => extended == value,
    }
}

/// The width of the immediate of an operation of `size`: the operand's own, except
/// that a 64-bit operation's immediate is 32 bits, sign-extended.
fn immediate_size(size: Size) -> Size {
    match size {
        Size::Byte => Size::Byte,
        Size::Word => Size::Word,
        Size::Dword | Size::Qword => Size::Dword,
    }
}

/// The arithmetic and logical operations of the classic opcode pattern: ADD, OR, ADC,
/// SBB, AND, SUB, XOR and CMP, whose byte forms are `00`, `08`, ..., `38`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Arith {
    Add = 0x00,
    Or = 0x08,
    Adc = 0x10,
    Sbb = 0x18,
    And = 0x20,
    Sub = 0x28,
    Xor = 0x30,
    Cmp = 0x38,
}

/// The immediate forms of a two-operand instruction: the byte opcode of its ModRM form,
/// whose wider form is the next byte; the extension in the reg field; whether the sign-
/// extended immediate form `0x83` exists; and the opcode of the accumulator's own byte
/// form, whose wider form is the next byte, where there is one.
struct Immediate {
    opcode: u8,
    digit: u8,
    short: bool,
    accumulator: Option<u8>,
}

/// The classic two-operand integer instructions, `base` the opcode of the byte form
/// `op r/m8, r8`: `op r/m, r` is `base` and `base + 1`, `op r, r/m` is `base + 2` and
/// `base + 3`; the immediate forms of `immediate` carry its digit in the reg field. An
/// instruction without an immediate form ([`Option::None`]) rejects an immediate.
///
/// Two registers are written with the destination as the r/m, as GNU `as` writes them.
fn two_operand(base: u8, immediate: Option<Immediate>, dst: &Operand, src: &Operand) -> Encoded {
    let size = width(dst, src)?;
    let mut e = Encoder::new();
    let wide = u8::from(size != Size::Byte);
    match (dst, src) {
        (Operand::Gp(..) | Operand::Mem(_), Operand::Gp(src, _)) => {
            e.size_prefix(size);
            e.rex(rex(size == Size::Qword, Some(src.number()), Site::Operand(dst), size));
            e.byte(base + wide);
            e.modrm(src.number(), dst)?;
        }
        (Operand::Gp(dst, _), Operand::Mem(_)) => {
            e.size_prefix(size);
            e.rex(rex(size == Size::Qword, Some(dst.number()), Site::Operand(src), size));
            e.byte(base + 2 + wide);
            e.modrm(dst.number(), src)?;
        }
        (Operand::Gp(..) | Operand::Mem(_), Operand::Imm(value)) => {
            let immediate = immediate.ok_or(Invalid("an immediate form of this instruction"))?;
            if !in_range(*value, size) {
                return Err(Invalid("an immediate within the operand's range"));
            }
            // The shortest of the forms, as GNU as chooses it: the sign-extended byte
            // where there is one, then the accumulator's own form, then the ModRM form.
            let short = immediate.short && size != Size::Byte && holds_in_a_byte(*value, size);
            let accumulator = immediate.accumulator.filter(|_| matches!(dst, Operand::Gp(Reg::Rax, _)));
            if short {
                e.size_prefix(size);
                e.rex(rex(size == Size::Qword, None, Site::Operand(dst), size));
                e.byte(0x83);
                e.modrm(immediate.digit, dst)?;
                e.immediate(*value, Size::Byte);
            } else if let Some(accumulator) = accumulator {
                e.size_prefix(size);
                e.rex(rex(size == Size::Qword, None, Site::None, size));
                e.byte(accumulator + wide);
                e.immediate(*value, immediate_size(size));
            } else {
                e.size_prefix(size);
                e.rex(rex(size == Size::Qword, None, Site::Operand(dst), size));
                e.byte(immediate.opcode + wide);
                e.modrm(immediate.digit, dst)?;
                e.immediate(*value, immediate_size(size));
            }
        }
        (Operand::Imm(_), _) => return Err(Invalid("an immediate destination")),
        (Operand::Mem(_), Operand::Mem(_)) => return Err(Invalid("two operands in memory")),
        (Operand::Xmm(_), _) | (_, Operand::Xmm(_)) => {
            return Err(Invalid("a general-purpose register or memory operand"));
        }
    }
    Ok(e.finish())
}

/// The eight arithmetic and logical operations with their immediate forms.
fn arithmetic(op: Arith, dst: &Operand, src: &Operand) -> Encoded {
    two_operand(
        op as u8,
        Some(Immediate { opcode: 0x80, digit: op as u8 >> 3, short: true, accumulator: Some(op as u8 + 4) }),
        dst,
        src,
    )
}

/// `ADD dst, src`.
pub fn add(dst: &Operand, src: &Operand) -> Encoded {
    arithmetic(Arith::Add, dst, src)
}

/// `OR dst, src`.
pub fn or(dst: &Operand, src: &Operand) -> Encoded {
    arithmetic(Arith::Or, dst, src)
}

/// `ADC dst, src`: with the carry.
pub fn adc(dst: &Operand, src: &Operand) -> Encoded {
    arithmetic(Arith::Adc, dst, src)
}

/// `SBB dst, src`: with the borrow.
pub fn sbb(dst: &Operand, src: &Operand) -> Encoded {
    arithmetic(Arith::Sbb, dst, src)
}

/// `AND dst, src`.
pub fn and(dst: &Operand, src: &Operand) -> Encoded {
    arithmetic(Arith::And, dst, src)
}

/// `SUB dst, src`.
pub fn sub(dst: &Operand, src: &Operand) -> Encoded {
    arithmetic(Arith::Sub, dst, src)
}

/// `XOR dst, src`.
pub fn xor(dst: &Operand, src: &Operand) -> Encoded {
    arithmetic(Arith::Xor, dst, src)
}

/// `CMP dst, src`: the flags of `dst - src`, the operands unchanged.
pub fn cmp(dst: &Operand, src: &Operand) -> Encoded {
    arithmetic(Arith::Cmp, dst, src)
}

/// `TEST dst, src`: the flags of `dst & src`, the operands unchanged.
pub fn test(dst: &Operand, src: &Operand) -> Encoded {
    two_operand(0x84, Some(Immediate { opcode: 0xF6, digit: 0, short: false, accumulator: Some(0xA8) }), dst, src)
}

/// `MOV dst, src` of an integer: register to register, memory to register, register to
/// memory, or an immediate into a register or memory. The immediate of a 64-bit
/// register is written sign-extended from 32 bits, as GNU `as` writes it; one wider
/// than that is [`mov_abs`]'s.
pub fn mov(dst: &Operand, src: &Operand) -> Encoded {
    if let Operand::Imm(value) = src {
        return mov_imm(dst, *value);
    }
    two_operand(0x88, None, dst, src)
}

fn mov_imm(dst: &Operand, value: i64) -> Encoded {
    let size = own_width(dst)?;
    if !in_range(value, size) {
        return Err(Invalid("an immediate within the operand's range"));
    }
    let mut e = Encoder::new();
    match dst {
        Operand::Gp(reg, Size::Byte) => {
            e.rex(rex(false, None, Site::Operand(dst), size));
            e.byte(0xB0 | reg.number() & 7);
            e.immediate(value, Size::Byte);
        }
        Operand::Gp(reg, Size::Word | Size::Dword) => {
            e.size_prefix(size);
            e.rex(rex(false, None, Site::Operand(dst), size));
            e.byte(0xB8 | reg.number() & 7);
            e.immediate(value, size);
        }
        Operand::Gp(..) | Operand::Mem(_) => {
            e.size_prefix(size);
            e.rex(rex(size == Size::Qword, None, Site::Operand(dst), size));
            e.byte(0xC6 | u8::from(size != Size::Byte));
            e.modrm(0, dst)?;
            e.immediate(value, immediate_size(size));
        }
        Operand::Xmm(_) => return Err(Invalid("a general-purpose register or memory operand")),
        Operand::Imm(_) => return Err(Invalid("an immediate destination")),
    }
    Ok(e.finish())
}

/// `MOV r64, imm64`: the ten-byte form of a 64-bit immediate, with the immediate left
/// for the emitter as a [`FixupKind::Abs64`] field.
pub fn mov_abs(dst: Reg) -> Encoded {
    let mut e = Encoder::new();
    e.rex(rex(true, None, Site::Operand(&Operand::qword(dst)), Size::Qword));
    e.byte(0xB8 | dst.number() & 7);
    let at = e.bytes.len();
    e.bytes.extend_from_slice(&0i64.to_le_bytes());
    e.fixups.push(Fixup { at, kind: FixupKind::Abs64 });
    Ok(e.finish())
}

/// `MOV r/m, imm32` with the immediate left for the emitter as a [`FixupKind::Abs32`]
/// field: the address of a symbol in a build that is not position-independent, into a
/// 64-bit register sign-extended, into a 32-bit register or into memory.
pub fn mov_address(dst: &Operand) -> Encoded {
    let size = own_width(dst)?;
    if size == Size::Byte || size == Size::Word {
        return Err(Invalid("a 32-bit or 64-bit operand"));
    }
    let mut e = Encoder::new();
    match dst {
        Operand::Gp(reg, Size::Dword) => {
            e.rex(rex(false, None, Site::Operand(dst), size));
            e.byte(0xB8 | reg.number() & 7);
        }
        Operand::Gp(..) | Operand::Mem(_) => {
            e.rex(rex(size == Size::Qword, None, Site::Operand(dst), size));
            e.byte(0xC7);
            e.modrm(0, dst)?;
        }
        Operand::Xmm(_) => return Err(Invalid("a general-purpose register or memory operand")),
        Operand::Imm(_) => return Err(Invalid("an immediate destination")),
    }
    e.field(0, Some(FixupKind::Abs32));
    Ok(e.finish())
}

/// `LEA r64, m`: the address of a memory operand into a register. A rip-relative
/// address leaves its displacement to the emitter as a [`FixupKind::PcRel32`] field.
pub fn lea(dst: Reg, address: &Address) -> Encoded {
    let mut e = Encoder::new();
    e.rex(rex(true, Some(dst.number()), Site::Address(address), Size::Qword));
    e.byte(0x8D);
    e.address(dst.number() & 7, address)?;
    Ok(e.finish())
}

/// An operation whose one operand is the r/m of a `F6`/`F7` ModRM byte (a `FE`/`FF`
/// one for `byte_opcode` `0xFE`: `INC` and `DEC`) and whose extension `digit` the reg
/// field holds.
fn unary(digit: u8, byte_opcode: u8, op: &Operand) -> Encoded {
    let size = own_width(op)?;
    let mut e = Encoder::new();
    e.size_prefix(size);
    e.rex(rex(size == Size::Qword, None, Site::Operand(op), size));
    e.byte(byte_opcode | u8::from(size != Size::Byte));
    e.modrm(digit, op)?;
    Ok(e.finish())
}

/// `NEG op`.
pub fn neg(op: &Operand) -> Encoded {
    unary(3, 0xF6, op)
}

/// `NOT op`: the bitwise complement.
pub fn not(op: &Operand) -> Encoded {
    unary(2, 0xF6, op)
}

/// `MUL op`: the unsigned product with the accumulator, the high half in RDX.
pub fn mul(op: &Operand) -> Encoded {
    unary(4, 0xF6, op)
}

/// `IMUL op`: the signed product with the accumulator, the high half in RDX.
pub fn imul_one(op: &Operand) -> Encoded {
    unary(5, 0xF6, op)
}

/// `DIV op`: the unsigned quotient of RDX:RAX, the remainder in RDX.
pub fn div(op: &Operand) -> Encoded {
    unary(6, 0xF6, op)
}

/// `IDIV op`: the signed quotient of RDX:RAX, the remainder in RDX.
pub fn idiv(op: &Operand) -> Encoded {
    unary(7, 0xF6, op)
}

/// `INC op`.
pub fn inc(op: &Operand) -> Encoded {
    unary(0, 0xFE, op)
}

/// `DEC op`.
pub fn dec(op: &Operand) -> Encoded {
    unary(1, 0xFE, op)
}

/// `IMUL dst, src`: the low half of the signed product.
pub fn imul(dst: &Operand, src: &Operand) -> Encoded {
    let (reg, size) = dst.gp().ok_or(Invalid("a general-purpose register destination"))?;
    width(dst, src)?;
    if size == Size::Byte {
        return Err(Invalid("a 16-bit or wider operation"));
    }
    let mut e = Encoder::new();
    e.size_prefix(size);
    e.rex(rex(size == Size::Qword, Some(reg.number()), Site::Operand(src), size));
    e.byte(0x0F);
    e.byte(0xAF);
    e.modrm(reg.number(), src)?;
    Ok(e.finish())
}

/// `BSWAP dst`: the bytes of the register reversed; 32 or 64 bits wide.
pub fn bswap(dst: &Operand) -> Encoded {
    let (reg, size) = dst.gp().ok_or(Invalid("a general-purpose register destination"))?;
    if size == Size::Byte || size == Size::Word {
        return Err(Invalid("a 32-bit or 64-bit register"));
    }
    let mut e = Encoder::new();
    // The register is the opcode's low three bits, extended by REX.B.
    e.rex(rex(size == Size::Qword, None, Site::Operand(dst), size));
    e.byte(0x0F);
    e.byte(0xC8 + (reg.number() & 7));
    Ok(e.finish())
}

/// `BSR dst, src`: the place of the highest set bit of `src` in `dst`; undefined when
/// `src` is zero (the flags say whether it is).
pub fn bsr(dst: &Operand, src: &Operand) -> Encoded {
    let (reg, size) = dst.gp().ok_or(Invalid("a general-purpose register destination"))?;
    width(dst, src)?;
    if size == Size::Byte {
        return Err(Invalid("a 16-bit or wider operation"));
    }
    let mut e = Encoder::new();
    e.size_prefix(size);
    e.rex(rex(size == Size::Qword, Some(reg.number()), Site::Operand(src), size));
    e.byte(0x0F);
    e.byte(0xBD);
    e.modrm(reg.number(), src)?;
    Ok(e.finish())
}

/// `BSF dst, src`: the place of the lowest set bit of `src` in `dst`; undefined when
/// `src` is zero (the flags say whether it is).
pub fn bsf(dst: &Operand, src: &Operand) -> Encoded {
    let (reg, size) = dst.gp().ok_or(Invalid("a general-purpose register destination"))?;
    width(dst, src)?;
    if size == Size::Byte {
        return Err(Invalid("a 16-bit or wider operation"));
    }
    let mut e = Encoder::new();
    e.size_prefix(size);
    e.rex(rex(size == Size::Qword, Some(reg.number()), Site::Operand(src), size));
    e.byte(0x0F);
    e.byte(0xBC);
    e.modrm(reg.number(), src)?;
    Ok(e.finish())
}

/// `IMUL dst, src, imm`: the low half of the signed product of `src` and the immediate.
pub fn imul_imm(dst: &Operand, src: &Operand, value: i64) -> Encoded {
    let (reg, size) = dst.gp().ok_or(Invalid("a general-purpose register destination"))?;
    width(dst, src)?;
    if size == Size::Byte {
        return Err(Invalid("a 16-bit or wider operation"));
    }
    if !in_range(value, size) {
        return Err(Invalid("an immediate within the operand's range"));
    }
    let short = i8::try_from(value).is_ok();
    let mut e = Encoder::new();
    e.size_prefix(size);
    e.rex(rex(size == Size::Qword, Some(reg.number()), Site::Operand(src), size));
    e.byte(if short { 0x6B } else { 0x69 });
    e.modrm(reg.number(), src)?;
    e.immediate(value, if short { Size::Byte } else { immediate_size(size) });
    Ok(e.finish())
}

/// The count of a shift or a rotate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Count {
    /// By one bit.
    One,
    /// By the low six bits of CL.
    Cl,
    /// By an immediate, which the instruction holds in a byte.
    Immediate(u8),
}

/// The shifts and rotates by their extension: `ROL` 0, `ROR` 1, `RCL` 2, `RCR` 3,
/// `SHL` 4, `SHR` 5, `SAL` 6, `SAR` 7.
pub fn shift(extension: u8, op: &Operand, count: Count) -> Encoded {
    let size = own_width(op)?;
    let mut e = Encoder::new();
    e.size_prefix(size);
    e.rex(rex(size == Size::Qword, None, Site::Operand(op), size));
    let wide = u8::from(size != Size::Byte);
    match count {
        Count::One => e.byte(0xD0 | wide),
        Count::Cl => e.byte(0xD2 | wide),
        Count::Immediate(count) => {
            e.byte(0xC0 | wide);
            e.modrm(extension, op)?;
            e.immediate(count as i64, Size::Byte);
            return Ok(e.finish());
        }
    }
    e.modrm(extension, op)?;
    Ok(e.finish())
}

/// `SHL op, count`: to the left, zeros in.
pub fn shl(op: &Operand, count: Count) -> Encoded {
    shift(4, op, count)
}

/// `SHR op, count`: to the right, zeros in.
pub fn shr(op: &Operand, count: Count) -> Encoded {
    shift(5, op, count)
}

/// `SAR op, count`: to the right, the sign in.
pub fn sar(op: &Operand, count: Count) -> Encoded {
    shift(7, op, count)
}

/// `ROL op, count`.
pub fn rol(op: &Operand, count: Count) -> Encoded {
    shift(0, op, count)
}

/// `ROR op, count`.
pub fn ror(op: &Operand, count: Count) -> Encoded {
    shift(1, op, count)
}

/// `PUSH src`: a 64-bit register, a 64-bit memory operand or an immediate, onto the
/// stack.
pub fn push(src: &Operand) -> Encoded {
    let mut e = Encoder::new();
    match src {
        Operand::Gp(reg, _) => {
            e.rex(rex(false, None, Site::Operand(src), Size::Qword));
            e.byte(0x50 | reg.number() & 7);
        }
        Operand::Mem(mem) => {
            if mem.size != Size::Qword {
                return Err(Invalid("a 64-bit memory operand"));
            }
            e.rex(rex(false, None, Site::Operand(src), Size::Qword));
            e.byte(0xFF);
            e.modrm(6, src)?;
        }
        Operand::Imm(value) if i8::try_from(*value).is_ok() => {
            e.byte(0x6A);
            e.immediate(*value, Size::Byte);
        }
        Operand::Imm(value) if in_range(*value, Size::Dword) => {
            e.byte(0x68);
            e.immediate(*value, Size::Dword);
        }
        Operand::Imm(_) => return Err(Invalid("an immediate within 32 bits, sign-extended")),
        Operand::Xmm(_) => return Err(Invalid("a general-purpose register, memory or an immediate")),
    }
    Ok(e.finish())
}

/// `POP dst`: from the stack into a 64-bit register or a 64-bit memory operand.
pub fn pop(dst: &Operand) -> Encoded {
    let mut e = Encoder::new();
    match dst {
        Operand::Gp(reg, _) => {
            e.rex(rex(false, None, Site::Operand(dst), Size::Qword));
            e.byte(0x58 | reg.number() & 7);
        }
        Operand::Mem(mem) => {
            if mem.size != Size::Qword {
                return Err(Invalid("a 64-bit memory operand"));
            }
            e.rex(rex(false, None, Site::Operand(dst), Size::Qword));
            e.byte(0x8F);
            e.modrm(0, dst)?;
        }
        Operand::Imm(_) => return Err(Invalid("an immediate destination")),
        Operand::Xmm(_) => return Err(Invalid("a general-purpose register or memory operand")),
    }
    Ok(e.finish())
}

/// `PUSHFQ`: the flags.
pub fn pushfq() -> Instruction {
    Encoder::of(0x9C)
}

/// `POPFQ`: the flags back.
pub fn popfq() -> Instruction {
    Encoder::of(0x9D)
}

/// `CALL rel32`, the distance to the callee left to the emitter as a
/// [`FixupKind::Rel32`] field.
pub fn call() -> Encoded {
    let mut e = Encoder::new();
    e.byte(0xE8);
    e.field(0, Some(FixupKind::Rel32));
    Ok(e.finish())
}

/// `CALL r/m`: an indirect call through a 64-bit register or memory operand.
pub fn call_indirect(target: &Operand) -> Encoded {
    let mut e = Encoder::new();
    e.rex(rex(false, None, Site::Operand(target), Size::Qword));
    e.byte(0xFF);
    e.modrm(2, target)?;
    Ok(e.finish())
}

/// `RET`.
pub fn ret() -> Instruction {
    Encoder::of(0xC3)
}

/// `RET imm16`: the return that also pops `bytes` from the stack.
pub fn ret_imm(bytes: u16) -> Instruction {
    let mut e = Encoder::new();
    e.byte(0xC2);
    e.immediate(bytes as i64, Size::Word);
    e.finish()
}

/// `LEAVE`: the frame pointer's `MOV RSP, RBP; POP RBP`.
pub fn leave() -> Instruction {
    Encoder::of(0xC9)
}

/// `ENTER imm16, imm8`: a frame of `bytes` with `level` nesting levels.
pub fn enter(bytes: u16, level: u8) -> Instruction {
    let mut e = Encoder::new();
    e.byte(0xC8);
    e.immediate(bytes as i64, Size::Word);
    e.immediate(level as i64, Size::Byte);
    e.finish()
}

/// `NOP`.
pub fn nop() -> Instruction {
    Encoder::of(0x90)
}

/// `UD2`: the undefined instruction, an invalid opcode when executed.
pub fn ud2() -> Instruction {
    let mut e = Encoder::new();
    e.byte(0x0F);
    e.byte(0x0B);
    e.finish()
}

/// `MFENCE`: a full memory barrier: no load nor store of the program passes it.
pub fn mfence() -> Instruction {
    let mut e = Encoder::new();
    e.byte(0x0F);
    e.byte(0xAE);
    e.byte(0xF0);
    e.finish()
}

/// `INT3`: the breakpoint trap.
pub fn int3() -> Instruction {
    Encoder::of(0xCC)
}

/// `CLD`: the direction flag cleared, string operations upward.
pub fn clear_direction() -> Instruction {
    Encoder::of(0xFC)
}

/// `STD`: the direction flag set, string operations downward.
pub fn set_direction() -> Instruction {
    Encoder::of(0xFD)
}

/// `CLC`: the carry flag cleared.
pub fn clear_carry() -> Instruction {
    Encoder::of(0xF8)
}

/// `STC`: the carry flag set.
pub fn set_carry() -> Instruction {
    Encoder::of(0xF9)
}

/// `CMC`: the carry flag complemented.
pub fn complement_carry() -> Instruction {
    Encoder::of(0xF5)
}

/// `JMP rel32`, the distance left to the emitter as a [`FixupKind::Rel32`] field.
pub fn jmp() -> Encoded {
    let mut e = Encoder::new();
    e.byte(0xE9);
    e.field(0, Some(FixupKind::Rel32));
    Ok(e.finish())
}

/// `JMP rel8`: a jump of `distance`, within 128 bytes.
pub fn jmp_short(distance: i8) -> Instruction {
    let mut e = Encoder::new();
    e.byte(0xEB);
    e.immediate(distance as i64, Size::Byte);
    e.finish()
}

/// `JMP r/m`: an indirect jump through a 64-bit register or memory operand.
pub fn jmp_indirect(target: &Operand) -> Encoded {
    let mut e = Encoder::new();
    e.rex(rex(false, None, Site::Operand(target), Size::Qword));
    e.byte(0xFF);
    e.modrm(4, target)?;
    Ok(e.finish())
}

/// `Jcc rel32`, the distance left to the emitter as a [`FixupKind::Rel32`] field.
pub fn jcc(cond: Cond) -> Encoded {
    let mut e = Encoder::new();
    e.byte(0x0F);
    e.byte(0x80 | cond as u8);
    e.field(0, Some(FixupKind::Rel32));
    Ok(e.finish())
}

/// `Jcc rel8`: a conditional jump of `distance`, within 128 bytes.
pub fn jcc_short(cond: Cond, distance: i8) -> Instruction {
    let mut e = Encoder::new();
    e.byte(0x70 | cond as u8);
    e.immediate(distance as i64, Size::Byte);
    e.finish()
}

/// `SETcc r/m8`.
pub fn setcc(cond: Cond, dst: &Operand) -> Encoded {
    if own_width(dst)? != Size::Byte {
        return Err(Invalid("a byte operand"));
    }
    let mut e = Encoder::new();
    e.rex(rex(false, None, Site::Operand(dst), Size::Byte));
    e.byte(0x0F);
    e.byte(0x90 | cond as u8);
    e.modrm(0, dst)?;
    Ok(e.finish())
}

/// `CMOVcc dst, src`: the move when the condition holds.
pub fn cmovcc(cond: Cond, dst: &Operand, src: &Operand) -> Encoded {
    let (reg, size) = dst.gp().ok_or(Invalid("a general-purpose register destination"))?;
    width(dst, src)?;
    if size == Size::Byte {
        return Err(Invalid("a 16-bit or wider operation"));
    }
    let mut e = Encoder::new();
    e.size_prefix(size);
    e.rex(rex(size == Size::Qword, Some(reg.number()), Site::Operand(src), size));
    e.byte(0x0F);
    e.byte(0x40 | cond as u8);
    e.modrm(reg.number(), src)?;
    Ok(e.finish())
}

/// `MOVZX dst, src`: the zero extension of the byte or word `src`.
pub fn movzx(dst: &Operand, src: &Operand, from: Size) -> Encoded {
    extend(dst, src, from, false)
}

/// `MOVSX dst, src`: the sign extension of the byte or word `src`.
pub fn movsx(dst: &Operand, src: &Operand, from: Size) -> Encoded {
    extend(dst, src, from, true)
}

/// `MOVSXD dst, src`: the sign extension of the 32-bit `src`.
pub fn movsxd(dst: &Operand, src: &Operand) -> Encoded {
    extend(dst, src, Size::Dword, true)
}

fn extend(dst: &Operand, src: &Operand, from: Size, sign: bool) -> Encoded {
    let (reg, to) = dst.gp().ok_or(Invalid("a general-purpose register destination"))?;
    if src.mem().is_some_and(|mem| mem.size != from) || src.gp().is_some_and(|(_, size)| size != from) {
        return Err(Invalid("a source of the width extended"));
    }
    if from >= to {
        return Err(Invalid("a source narrower than the destination"));
    }
    let mut e = Encoder::new();
    if from == Size::Dword {
        // The one 32-to-64 extension, with its own opcode; a 32-bit value is zero-
        // extended into a 64-bit register by a 32-bit move, which has no opcode here.
        if !sign {
            return Err(Invalid("a byte or word source of a zero extension"));
        }
        // The one 32-to-64 extension, with its own opcode.
        e.rex(rex(true, Some(reg.number()), Site::Operand(src), Size::Qword));
        e.byte(0x63);
    } else {
        let opcode = match (sign, from) {
            (false, Size::Byte) => 0xB6,
            (false, Size::Word) => 0xB7,
            (true, Size::Byte) => 0xBE,
            (true, Size::Word) => 0xBF,
            _ => return Err(Invalid("a byte, word or 32-bit source")),
        };
        e.size_prefix(to);
        // The source's width, not the destination's, says whether its register is a
        // byte register: without a REX prefix, a byte register four to seven is AH,
        // CH, DH or BH.
        e.rex(rex(to == Size::Qword, Some(reg.number()), Site::Operand(src), from));
        e.byte(0x0F);
        e.byte(opcode);
    }
    e.modrm(reg.number(), src)?;
    Ok(e.finish())
}

/// `CDQ`: RDX:RAX of the signed 32-bit RAX.
pub fn cdq() -> Instruction {
    Encoder::of(0x99)
}

/// `CLTQ`: RAX sign-extended from EAX.
pub fn cltq() -> Instruction {
    let mut e = Encoder::new();
    e.byte(0x48);
    e.byte(0x98);
    e.finish()
}

/// `CQO`: RDX:RAX of the signed 64-bit RAX.
pub fn cqo() -> Instruction {
    let mut e = Encoder::new();
    e.byte(0x48);
    e.byte(0x99);
    e.finish()
}

/// `CWDE`: RAX of the sign-extended AX.
pub fn cwde() -> Instruction {
    Encoder::of(0x98)
}

/// `CDQE`: RAX of the sign-extended EAX.
pub fn cdqe() -> Instruction {
    let mut e = Encoder::new();
    e.byte(0x48);
    e.byte(0x98);
    e.finish()
}

/// `XCHG a, b`: the two operands exchanged.
pub fn xchg(a: &Operand, b: &Operand) -> Encoded {
    // Two registers, one of them the accumulator and neither a byte register, have the
    // one-byte form with the other register, as GNU as writes them.
    if let (Operand::Gp(a_reg, size), Operand::Gp(b_reg, _)) = (a, b) {
        let (a_reg, b_reg, size) = (*a_reg, *b_reg, *size);
        let accumulator = matches!(a_reg, Reg::Rax) || matches!(b_reg, Reg::Rax);
        if size != Size::Byte && accumulator {
            let other = if a_reg == Reg::Rax { b_reg } else { a_reg };
            let mut e = Encoder::new();
            e.size_prefix(size);
            e.rex(rex(size == Size::Qword, None, Site::Operand(&Operand::Gp(other, size)), size));
            e.byte(0x90 | other.number() & 7);
            return Ok(e.finish());
        }
    }
    two_operand(0x86, None, a, b)
}

/// `MOV r64, imm64`: the ten-byte form of a 64-bit immediate, with the immediate written.
pub fn mov_imm64(dst: Reg, value: i64) -> Instruction {
    let mut e = Encoder::new();
    e.rex(rex(true, None, Site::Operand(&Operand::qword(dst)), Size::Qword));
    e.byte(0xB8 | dst.number() & 7);
    e.immediate(value, Size::Qword);
    e.finish()
}

/// `REP MOVSB`: the `RCX` bytes at `RSI` copied to `RDI`, upward (the direction flag is
/// clear by the ABI), both pointers and the count advanced.
pub fn repeat_move_byte() -> Instruction {
    let mut e = Encoder::new();
    e.byte(0xF3);
    e.byte(0xA4);
    e.finish()
}
