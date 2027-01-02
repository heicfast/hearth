//! Registers, operand sizes, memory operands and condition codes: what an instruction
//! takes, before any byte is written. The encoder in the crate root turns these into
//! bytes; the emitter in `hearth-frontend` decides which instruction and which operands.

/// The sixteen general-purpose registers, by their number in the encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Reg {
    Rax = 0,
    Rcx,
    Rdx,
    Rbx,
    Rsp,
    Rbp,
    Rsi,
    Rdi,
    R8,
    R9,
    R10,
    R11,
    R12,
    R13,
    R14,
    R15,
}

impl Reg {
    /// Every register, by its number.
    pub const ALL: [Reg; 16] = [
        Reg::Rax,
        Reg::Rcx,
        Reg::Rdx,
        Reg::Rbx,
        Reg::Rsp,
        Reg::Rbp,
        Reg::Rsi,
        Reg::Rdi,
        Reg::R8,
        Reg::R9,
        Reg::R10,
        Reg::R11,
        Reg::R12,
        Reg::R13,
        Reg::R14,
        Reg::R15,
    ];

    /// The register's number: its three low bits in the ModRM and SIB bytes, its high
    /// bit in the REX prefix.
    pub const fn number(self) -> u8 {
        self as u8
    }

    /// The register's name at `size`, as GNU as spells it: `al`, `ax`, `eax` and
    /// `rax` for [`Reg::Rax`], `r8b`, `r8w`, `r8d` and `r8` for [`Reg::R8`].
    pub const fn name(self, size: Size) -> &'static str {
        const LEGACY: [[&str; 4]; 8] = [
            ["al", "ax", "eax", "rax"],
            ["cl", "cx", "ecx", "rcx"],
            ["dl", "dx", "edx", "rdx"],
            ["bl", "bx", "ebx", "rbx"],
            ["spl", "sp", "esp", "rsp"],
            ["bpl", "bp", "ebp", "rbp"],
            ["sil", "si", "esi", "rsi"],
            ["dil", "di", "edi", "rdi"],
        ];
        const EXTENDED: [[&str; 4]; 8] = [
            ["r8b", "r8w", "r8d", "r8"],
            ["r9b", "r9w", "r9d", "r9"],
            ["r10b", "r10w", "r10d", "r10"],
            ["r11b", "r11w", "r11d", "r11"],
            ["r12b", "r12w", "r12d", "r12"],
            ["r13b", "r13w", "r13d", "r13"],
            ["r14b", "r14w", "r14d", "r14"],
            ["r15b", "r15w", "r15d", "r15"],
        ];
        let column = match size {
            Size::Byte => 0,
            Size::Word => 1,
            Size::Dword => 2,
            Size::Qword => 3,
        };
        if (self as u8) < 8 { LEGACY[self as usize][column] } else { EXTENDED[self as usize - 8][column] }
    }
}

/// The sixteen SSE registers, by their number in the encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Xmm {
    Xmm0 = 0,
    Xmm1,
    Xmm2,
    Xmm3,
    Xmm4,
    Xmm5,
    Xmm6,
    Xmm7,
    Xmm8,
    Xmm9,
    Xmm10,
    Xmm11,
    Xmm12,
    Xmm13,
    Xmm14,
    Xmm15,
}

impl Xmm {
    /// Every register, by its number.
    pub const ALL: [Xmm; 16] = [
        Xmm::Xmm0,
        Xmm::Xmm1,
        Xmm::Xmm2,
        Xmm::Xmm3,
        Xmm::Xmm4,
        Xmm::Xmm5,
        Xmm::Xmm6,
        Xmm::Xmm7,
        Xmm::Xmm8,
        Xmm::Xmm9,
        Xmm::Xmm10,
        Xmm::Xmm11,
        Xmm::Xmm12,
        Xmm::Xmm13,
        Xmm::Xmm14,
        Xmm::Xmm15,
    ];

    /// The register's number: its three low bits in the ModRM byte, its high bit in the
    /// REX prefix.
    pub const fn number(self) -> u8 {
        self as u8
    }

    /// The register's name, as GNU as spells it.
    pub const fn name(self) -> &'static str {
        const NAMES: [&str; 16] = [
            "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
            "xmm13", "xmm14", "xmm15",
        ];
        NAMES[self as usize]
    }
}

/// The width of an operand, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Size {
    Byte = 1,
    Word = 2,
    Dword = 4,
    Qword = 8,
}

impl Size {
    /// The width in bytes.
    pub const fn bytes(self) -> usize {
        self as usize
    }
}

/// The address of a memory operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Address {
    /// `[rip + disp]`: the displacement from the end of the instruction, a field the
    /// emitter patches or leaves for a relocation ([`crate::FixupKind::PcRel32`]).
    Rip(i32),
    /// `[base + disp]`.
    Base(Reg, i32),
    /// `[base + index * scale + disp]`, the scale one of 1, 2, 4 and 8; the index
    /// cannot be [`Reg::Rsp`].
    Scaled(Reg, Reg, u8, i32),
    /// `[index * scale + disp32]`, without a base.
    Indexed(Reg, u8, i32),
    /// `[disp32]`, sign-extended: an absolute address, of a build that is not
    /// position-independent.
    Absolute(i32),
}

/// A memory operand: an address and the width of the access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mem {
    pub address: Address,
    pub size: Size,
}

impl Mem {
    /// `[base + disp]` of `size`.
    pub const fn at(base: Reg, disp: i32, size: Size) -> Self {
        Mem { address: Address::Base(base, disp), size }
    }

    /// `[rip + disp]` of `size`: a static object's, relative to the instruction.
    pub const fn rip(disp: i32, size: Size) -> Self {
        Mem { address: Address::Rip(disp), size }
    }

    /// `[base + index * scale + disp]` of `size`.
    pub const fn indexed(base: Reg, index: Reg, scale: u8, disp: i32, size: Size) -> Self {
        Mem { address: Address::Scaled(base, index, scale, disp), size }
    }

    /// `[index * scale + disp]` of `size`, without a base.
    pub const fn scaled(index: Reg, scale: u8, disp: i32, size: Size) -> Self {
        Mem { address: Address::Indexed(index, scale, disp), size }
    }

    /// `[disp]` of `size`: an absolute address.
    pub const fn absolute(disp: i32, size: Size) -> Self {
        Mem { address: Address::Absolute(disp), size }
    }
}

/// The operand of an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operand {
    /// A general-purpose register of the given width.
    Gp(Reg, Size),
    Xmm(Xmm),
    Mem(Mem),
    Imm(i64),
}

impl Operand {
    /// The byte register `reg`.
    pub const fn byte(reg: Reg) -> Self {
        Operand::Gp(reg, Size::Byte)
    }

    /// The 16-bit register `reg`.
    pub const fn word(reg: Reg) -> Self {
        Operand::Gp(reg, Size::Word)
    }

    /// The 32-bit register `reg`.
    pub const fn dword(reg: Reg) -> Self {
        Operand::Gp(reg, Size::Dword)
    }

    /// The 64-bit register `reg`.
    pub const fn qword(reg: Reg) -> Self {
        Operand::Gp(reg, Size::Qword)
    }

    /// The register `reg` at `size`.
    pub const fn sized(reg: Reg, size: Size) -> Self {
        Operand::Gp(reg, size)
    }

    /// The SSE register `reg`.
    pub const fn xmm(reg: Xmm) -> Self {
        Operand::Xmm(reg)
    }

    /// The immediate `value`.
    pub const fn imm(value: i64) -> Self {
        Operand::Imm(value)
    }

    /// The general-purpose register, with its width.
    pub const fn gp(&self) -> Option<(Reg, Size)> {
        match self {
            Operand::Gp(reg, size) => Some((*reg, *size)),
            _ => None,
        }
    }

    /// The memory operand.
    pub const fn mem(&self) -> Option<&Mem> {
        match self {
            Operand::Mem(mem) => Some(mem),
            _ => None,
        }
    }

    /// The SSE register.
    pub const fn xmm_reg(&self) -> Option<Xmm> {
        match self {
            Operand::Xmm(reg) => Some(*reg),
            _ => None,
        }
    }

    /// The immediate.
    pub const fn value(&self) -> Option<i64> {
        match self {
            Operand::Imm(value) => Some(*value),
            _ => None,
        }
    }
}

impl From<Mem> for Operand {
    fn from(mem: Mem) -> Self {
        Operand::Mem(mem)
    }
}

/// A condition: the flags a conditional jump, move or set tests, by the condition
/// code the encoding carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Cond {
    /// OF: overflow.
    Overflow = 0,
    /// !OF.
    NoOverflow,
    /// CF: below (unsigned), not greater or equal.
    Carry,
    /// !CF: above or equal (unsigned).
    NoCarry,
    /// ZF: equal.
    Zero,
    /// !ZF: not equal.
    NotZero,
    /// CF or ZF: below or equal (unsigned).
    CarryOrZero,
    /// !CF and !ZF: above (unsigned).
    Above,
    /// SF: negative.
    Sign,
    /// !SF: not negative.
    NotSign,
    /// PF: parity even.
    ParityEven,
    /// !PF: parity odd.
    ParityOdd,
    /// SF != OF: less (signed).
    Less,
    /// SF == OF: greater or equal (signed).
    GreaterOrEqual,
    /// ZF or SF != OF: less or equal (signed).
    LessOrEqual,
    /// !ZF and SF == OF: greater (signed).
    Greater,
}

impl Cond {
    /// The condition's suffix as GNU as spells it: `o`, `no`, `b`, `ae`, `e`, `ne`,
    /// `be`, `a`, `s`, `ns`, `p`, `np`, `l`, `ge`, `le`, `g`.
    pub const fn name(self) -> &'static str {
        const NAMES: [&str; 16] =
            ["o", "no", "b", "ae", "e", "ne", "be", "a", "s", "ns", "p", "np", "l", "ge", "le", "g"];
        NAMES[self as usize]
    }
}
