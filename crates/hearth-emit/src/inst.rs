//! The instructions the selection chooses, before either writer: a record per
//! instruction — what it does, its operands in the order the encoder takes them (the
//! destination first), and the address a branch or a memory operand names. The text
//! writer renders the records as the assembly GNU `as` takes ([`text`]); the byte
//! writer encodes them through `hearth-x86`, whose every instruction is checked against
//! `as` byte for byte, so that the two writers of one selection can be compared by
//! the bytes `as` makes of the one and the encoder makes of the other.
//!
//! The operands are the encoder's own: a register with its width, an immediate, a
//! memory address. Two address more than the encoder knows, because they name what
//! only the function knows: a string constant of the function, relative to the
//! instruction, and a symbol of the unit read from the global offset table.

use hearth_x86::operand::Operand as Encoded;
use hearth_x86::operand::{Address, Cond, Reg, Size, Xmm};
use hearth_x86::sse::Precision;

/// How a symbol of the unit's table is spelled, by its index.
pub type Symbols<'a> = &'a dyn Fn(u32) -> &'a str;

/// A label of the function's code, where a branch goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Label {
    /// The label of a statement of the body, by the IR's number.
    Statement(u32),
    /// A label the emitter made, by its count.
    Mark(u32),
}

impl Label {
    /// The label's name in the name space of the function `function`.
    pub fn name(self, function: &str) -> String {
        match self {
            Label::Statement(at) => format!(".L{function}_{at}"),
            Label::Mark(at) => format!(".L{function}_v{at}"),
        }
    }
}

/// The width of `width` bytes, as the encoder takes it.
pub fn size(width: u64) -> Size {
    match width {
        8 => Size::Qword,
        4 => Size::Dword,
        2 => Size::Word,
        _ => Size::Byte,
    }
}

/// The integer register the allocator numbers `register`.
pub fn integer(register: u8) -> Reg {
    Reg::ALL[register as usize]
}

/// The floating register the allocator numbers `register`, which counts them from
/// [`crate::regalloc::reg::XMM0`].
pub fn floating(register: u8) -> Xmm {
    Xmm::ALL[(register - crate::regalloc::reg::XMM0) as usize]
}

/// The precision of a floating value of `width` bytes.
pub fn precision(width: u64) -> Precision {
    if width == 4 { Precision::Single } else { Precision::Double }
}

/// What an instruction operates on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operand {
    /// A register, an immediate or a memory address, as the encoder takes it.
    Direct(Encoded),
    /// The string constant `at` of the function, relative to the instruction.
    String(u32),
    /// The address of the symbol `at` of the unit's symbol table, read from the global
    /// offset table: eight bytes.
    Got(u32),
    /// The object `displacement` bytes past the symbol `at` of the unit's symbol
    /// table, `size` bytes wide, relative to the instruction: the unit defines the
    /// symbol, so its place is the linker's to know.
    Rip(u32, i64, Size),
}

impl Operand {
    /// The integer register `register`, `width` bytes wide.
    pub fn register(register: u8, width: u64) -> Self {
        Operand::Direct(Encoded::Gp(integer(register), size(width)))
    }

    /// The floating register `register`.
    pub fn float(register: u8) -> Self {
        Operand::Direct(Encoded::Xmm(floating(register)))
    }

    /// The immediate `value`.
    pub fn immediate(value: i64) -> Self {
        Operand::Direct(Encoded::Imm(value))
    }

    /// The `width` bytes at `displacement` from the register `base`.
    pub fn at(base: u8, displacement: i64, width: u64) -> Self {
        Operand::Direct(Encoded::Mem(hearth_x86::operand::Mem::at(integer(base), displacement as i32, size(width))))
    }

    /// The object of the symbol `at` of the unit's table, `width` bytes wide, relative
    /// to the instruction.
    pub fn rip_symbol(at: u32, width: u64) -> Self {
        Operand::Rip(at, 0, size(width))
    }

    /// The `width` bytes at `displacement` past the symbol `at` of the unit's symbol
    /// table, relative to the instruction.
    pub fn rip_symbol_at(at: u32, displacement: i64, width: u64) -> Self {
        Operand::Rip(at, displacement, size(width))
    }

    /// The `width` bytes at `displacement` from the instruction pointer: a label of the
    /// unit's data, which the caller names.
    pub fn rip(displacement: i64, width: u64) -> Self {
        Operand::Direct(Encoded::Mem(hearth_x86::operand::Mem::rip(displacement as i32, size(width))))
    }
}

/// The width an instruction's operands are read at, where one of them says it.
fn width(operand: &Operand) -> Size {
    match operand {
        Operand::Direct(Encoded::Gp(_, size)) => *size,
        Operand::Direct(Encoded::Mem(mem)) => mem.size,
        Operand::Rip(_, _, size) => *size,
        _ => Size::Qword,
    }
}

/// What an instruction does. The widths of its operands say which form of it is meant,
/// as the encoder's functions take them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Cmp,
    Test,
    /// A move of the operands' width.
    Mov,
    /// A move of a sixty-four-bit immediate that no thirty-two-bit move stands for.
    Movabs,
    Lea,
    Neg,
    Not,
    Imul,
    Idiv,
    Div,
    /// A shift by `%cl`, or by an immediate: left, right logical, right arithmetic.
    Shl,
    Shr,
    Sar,
    /// The sign extension of `%eax` into `%edx:%eax`, and of `%rax` into `%rdx:%rax`.
    Cdq,
    Cqo,
    /// RAX sign-extended from EAX: `movslq %eax, %rax`.
    Cltq,
    /// RSP from RBP and RBP popped: `movq %rbp, %rsp` and `popq %rbp`.
    Leave,
    /// A move of the narrower source into the wider destination, zero-extended or
    /// sign-extended.
    Movzx,
    Movsx,
    Push,
    Pop,
    /// A call to the target, or through the register that is the operand.
    Call,
    Jmp,
    Jcc(Cond),
    Setcc(Cond),
    Ret,
    /// `ud2`: the trap.
    Ud2,
    /// `MFENCE`: a full memory barrier, of no operand.
    Mfence,
    /// `MUL`: the unsigned multiplication of `%rax` by the operand, the high half in
    /// `%rdx`, the flags set when it is not zero.
    Mul,
    /// A scalar value of `precision` moved, added, subtracted, multiplied or divided.
    MoveF(Precision),
    AddF(Precision),
    SubF(Precision),
    MulF(Precision),
    DivF(Precision),
    /// An integer converted to floating of `precision`.
    IntToFloat(Precision),
    /// A floating value of `precision` converted to an integer, truncated.
    FloatToInt(Precision),
    /// A floating value converted from the other precision to `precision`.
    Convert(Precision),
    /// A floating comparison of `precision`: ordered, or unordered (which a NaN makes
    /// unordered too).
    CompareF {
        ordered: bool,
        precision: Precision,
    },
    /// The bitwise exclusive or of SSE values of `precision`.
    XorF(Precision),
    /// `pcmpeqd`: every thirty-two-bit word all ones.
    AllOnes,
    /// `pslld` by an immediate.
    ShiftLeftD,
    /// `psllq` by an immediate.
    ShiftLeftQ,
    /// `bswap` of a register of thirty-two or sixty-four bits.
    Bswap,
    /// `bsr`: the index of the highest bit set.
    Bsr,
    /// `bsf`: the index of the lowest bit set.
    Bsf,
    /// `rol` by an immediate.
    Rol,
    /// The bitwise and of SSE values of `precision`.
    AndF(Precision),
    /// `psrld` by an immediate.
    ShiftRightD,
    /// `psrlq` by an immediate.
    ShiftRightQ,
    /// `movaps`: a whole SSE register moved, aligned.
    MoveAligned,
    /// A general-purpose register moved into an SSE register: `movd` from thirty-two
    /// bits, `movq` from sixty-four.
    IntToXmm,
    /// `movd` or `movq`: an SSE register's bits into an integer register.
    XmmToInt,
}

/// An instruction: what it does, its operands in the encoder's order — the destination
/// first — and, for a branch or a call to a symbol, where it goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inst {
    pub op: Op,
    pub operands: Vec<Operand>,
    /// The label a branch goes to.
    pub label: Option<Label>,
    /// The symbol a call names, by its index in the unit's symbol table; the call goes
    /// through the procedure linkage table.
    pub symbol: Option<u32>,
}

impl Inst {
    /// An instruction without a target.
    pub fn new(op: Op, operands: impl IntoIterator<Item = Operand>) -> Self {
        Inst { op, operands: operands.into_iter().collect(), label: None, symbol: None }
    }

    /// A branch to `label`.
    pub fn to(op: Op, label: Label) -> Self {
        Inst { op, operands: Vec::new(), label: Some(label), symbol: None }
    }

    /// A call to the symbol `symbol`, through the procedure linkage table.
    pub fn call(symbol: u32) -> Self {
        Inst { op: Op::Call, operands: Vec::new(), label: None, symbol: Some(symbol) }
    }

    /// The width the instruction is written at: its destination's.
    fn width(&self) -> Size {
        self.operands.first().map(width).unwrap_or(Size::Qword)
    }
}

/// A piece of a function's code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    /// An instruction.
    Instruction(Inst),
    /// A label, where a branch goes.
    Label(Label),
    /// The text of an `asm` statement with its operands substituted. The assembler
    /// reads it; the byte writer refuses it, as nothing checks what it writes.
    Asm(String),
}

/// The suffix of an instruction with operands of `size` bytes.
fn suffix(size: Size) -> &'static str {
    match size {
        Size::Byte => "b",
        Size::Word => "w",
        Size::Dword => "l",
        Size::Qword => "q",
    }
}

/// The other precision: a `double` for a `float`, a `float` for a `double`.
fn other(precision: Precision) -> Precision {
    match precision {
        Precision::Single => Precision::Double,
        Precision::Double => Precision::Single,
    }
}

/// The letters a scalar instruction's name ends in: `ss` for a `float`, `sd` for a
/// `double`.
fn scalar(precision: Precision) -> &'static str {
    match precision {
        Precision::Single => "ss",
        Precision::Double => "sd",
    }
}

/// The letter of a source of eight or sixteen bits in a `movz` or a `movs`.
fn narrow(size: Size) -> &'static str {
    match size {
        Size::Byte => "b",
        _ => "w",
    }
}

/// The instruction's mnemonic as GNU as spells it.
fn mnemonic(inst: &Inst) -> String {
    let operands = &inst.operands;
    match inst.op {
        Op::Add => format!("add{}", suffix(inst.width())),
        Op::Sub => format!("sub{}", suffix(inst.width())),
        Op::And => format!("and{}", suffix(inst.width())),
        Op::Or => format!("or{}", suffix(inst.width())),
        Op::Xor => format!("xor{}", suffix(inst.width())),
        Op::Cmp => format!("cmp{}", suffix(inst.width())),
        Op::Test => format!("test{}", suffix(inst.width())),
        Op::Mov => format!("mov{}", suffix(inst.width())),
        Op::Movabs => "movabsq".to_string(),
        Op::Lea => "leaq".to_string(),
        Op::Neg => format!("neg{}", suffix(inst.width())),
        Op::Not => format!("not{}", suffix(inst.width())),
        Op::Imul => format!("imul{}", suffix(inst.width())),
        Op::Idiv => format!("idiv{}", suffix(inst.width())),
        Op::Div => format!("div{}", suffix(inst.width())),
        // By the count in `%cl`, which says the form; by an immediate, with the suffix.
        Op::Shl if count_in_cl(inst) => "sal".to_string(),
        Op::Shr if count_in_cl(inst) => "shr".to_string(),
        Op::Sar if count_in_cl(inst) => "sar".to_string(),
        Op::Shl => format!("sal{}", suffix(inst.width())),
        Op::Shr => format!("shr{}", suffix(inst.width())),
        Op::Sar => format!("sar{}", suffix(inst.width())),
        Op::Cdq => "cltd".to_string(),
        Op::Cqo => "cqto".to_string(),
        Op::Cltq => "cltq".to_string(),
        Op::Leave => "leave".to_string(),
        Op::Movzx => format!("movz{}{}", narrow(width(&operands[1])), suffix(width(&operands[0]))),
        Op::Movsx => match width(&operands[1]) {
            Size::Dword => "movslq".to_string(),
            from => format!("movs{}{}", narrow(from), suffix(width(&operands[0]))),
        },
        Op::Push => "pushq".to_string(),
        Op::Pop => "popq".to_string(),
        Op::Call => "call".to_string(),
        Op::Jmp => "jmp".to_string(),
        Op::Jcc(cond) => format!("j{}", cond.name()),
        Op::Setcc(cond) => format!("set{}", cond.name()),
        Op::Ret => "retq".to_string(),
        Op::Ud2 => "ud2".to_string(),
        Op::Mfence => "mfence".to_string(),
        Op::Mul => "mul".to_string(),
        Op::MoveF(precision) => format!("mov{}", scalar(precision)),
        Op::AddF(precision) => format!("add{}", scalar(precision)),
        Op::SubF(precision) => format!("sub{}", scalar(precision)),
        Op::MulF(precision) => format!("mul{}", scalar(precision)),
        Op::DivF(precision) => format!("div{}", scalar(precision)),
        Op::XorF(precision) => match precision {
            Precision::Single => "xorps".to_string(),
            Precision::Double => "xorpd".to_string(),
        },
        Op::AndF(precision) => match precision {
            Precision::Single => "andps".to_string(),
            Precision::Double => "andpd".to_string(),
        },
        Op::Bswap => format!("bswap{}", suffix(inst.width())),
        Op::Bsr => format!("bsr{}", suffix(inst.width())),
        Op::Bsf => format!("bsf{}", suffix(inst.width())),
        Op::Rol => format!("rol{}", suffix(inst.width())),
        Op::ShiftRightD => "psrld".to_string(),
        Op::ShiftRightQ => "psrlq".to_string(),
        Op::IntToFloat(precision) => format!("cvtsi2{}", scalar(precision)),
        Op::FloatToInt(precision) => {
            format!("cvtt{}2si{}", scalar(precision), if width(&operands[0]) == Size::Qword { "q" } else { "" })
        }
        Op::Convert(precision) => {
            format!("cvt{}2{}", scalar(other(precision)), scalar(precision))
        }
        Op::CompareF { ordered, precision } => match (ordered, precision) {
            (true, Precision::Single) => "comiss".to_string(),
            (true, Precision::Double) => "comisd".to_string(),
            (false, Precision::Single) => "ucomiss".to_string(),
            (false, Precision::Double) => "ucomisd".to_string(),
        },
        Op::AllOnes => "pcmpeqd".to_string(),
        Op::ShiftLeftD => "pslld".to_string(),
        Op::ShiftLeftQ => "psllq".to_string(),
        Op::MoveAligned => "movaps".to_string(),
        // By the integer operand's width, which says the move for both directions.
        Op::IntToXmm | Op::XmmToInt => {
            if width(&operands[1]) == Size::Dword {
                "movd".to_string()
            } else {
                "movq".to_string()
            }
        }
    }
}

/// Whether the instruction's count is in `%cl`.
fn count_in_cl(inst: &Inst) -> bool {
    inst.operands.get(1) == Some(&Operand::Direct(Encoded::Gp(Reg::Rcx, Size::Byte)))
}

/// A memory address as GNU as spells it.
fn address(mem: &hearth_x86::operand::Mem) -> String {
    let displacement = |value: i32| if value == 0 { String::new() } else { value.to_string() };
    let wide = |reg: Reg| format!("%{}", reg.name(Size::Qword));
    match mem.address {
        Address::Rip(value) => format!("{value}(%rip)"),
        Address::Base(base, value) => format!("{}({})", displacement(value), wide(base)),
        Address::Scaled(base, index, scale, value) => {
            format!("{}({},{},{scale})", displacement(value), wide(base), wide(index))
        }
        Address::Indexed(index, scale, value) => format!("{}(,{},{scale})", displacement(value), wide(index)),
        Address::Absolute(value) => value.to_string(),
    }
}

/// An operand as GNU as spells it. `function` names the function whose string
/// constants the operand may address; `symbol` spells a symbol of the unit's table.
pub fn spelled(operand: &Operand, function: &str, symbol: Symbols<'_>) -> String {
    match operand {
        Operand::Direct(Encoded::Gp(register, size)) => format!("%{}", register.name(*size)),
        Operand::Direct(Encoded::Xmm(register)) => format!("%{}", register.name()),
        Operand::Direct(Encoded::Imm(value)) => format!("${value}"),
        Operand::Direct(Encoded::Mem(mem)) => address(mem),
        Operand::String(at) => format!(".LC{function}_{at}(%rip)"),
        Operand::Got(at) => format!("{}@GOTPCREL(%rip)", symbol(*at)),
        Operand::Rip(at, displacement, _) => match displacement.cmp(&0) {
            std::cmp::Ordering::Greater => format!("{}+{displacement}(%rip)", symbol(*at)),
            std::cmp::Ordering::Less => format!("{}{displacement}(%rip)", symbol(*at)),
            std::cmp::Ordering::Equal => format!("{}(%rip)", symbol(*at)),
        },
    }
}

/// The instruction as the line GNU as reads.
pub fn line(inst: &Inst, function: &str, symbol: Symbols<'_>) -> String {
    let mut line = mnemonic(inst);
    if inst.op == Op::Call && inst.symbol.is_none() {
        // Through the register that is the operand.
        line.push_str(" *");
        line.push_str(&spelled(&inst.operands[0], function, symbol));
        return line;
    }
    let operands: Vec<String> =
        inst.operands.iter().rev().map(|operand| format!(" {}", spelled(operand, function, symbol))).collect();
    if !operands.is_empty() {
        line.push_str(&operands.join(","));
    }
    if let Some(label) = inst.label {
        line.push_str(&format!(" {}", label.name(function)));
    }
    if let Some(at) = inst.symbol {
        line.push_str(&format!(" {}@PLT", symbol(at)));
    }
    line
}

/// The function `function` as assembly: its string constants in `.rodata`, then `.text`
/// with its entry label — exported when `global` — and each instruction and label on
/// its own line, the `asm` statements as they were written.
pub fn text(pieces: &[Piece], function: &str, global: bool, symbol: Symbols<'_>, strings: &[Vec<u8>]) -> String {
    let mut out = String::new();
    let mut constants: Vec<u32> = pieces
        .iter()
        .filter_map(|piece| match piece {
            Piece::Instruction(inst) => inst.operands.iter().find_map(|o| match o {
                Operand::String(at) => Some(*at),
                _ => None,
            }),
            _ => None,
        })
        .collect();
    constants.sort_unstable();
    constants.dedup();
    for at in constants {
        let constant = &strings[at as usize];
        out.push_str(&format!("\t.section .rodata\n.LC{function}_{at}:\n\t.string \""));
        for &byte in constant.iter().take(constant.len().saturating_sub(1)) {
            match byte {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\t' => out.push_str("\\t"),
                0x20..=0x7e => out.push(byte as char),
                _ => out.push_str(&format!("\\{byte:03o}")),
            }
        }
        out.push_str("\"\n");
    }
    out.push_str("\t.text\n");
    if global {
        out.push_str(&format!("\t.globl {function}\n"));
    }
    out.push_str(&format!("\t.type {function}, @function\n"));
    out.push_str(&format!("{function}:\n"));
    for piece in pieces {
        match piece {
            Piece::Instruction(inst) => out.push_str(&format!("\t{}\n", line(inst, function, symbol))),
            Piece::Label(label) => out.push_str(&format!("{}:\n", label.name(function))),
            Piece::Asm(text) => {
                out.push('\t');
                out.push_str(&text.replace('\n', "\n\t"));
                out.push('\n');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbols(_: u32) -> &'static str {
        "printf"
    }

    #[test]
    fn operands_are_spelled_as_the_assembler_reads_them() {
        let spelled = |operand: &Operand| super::spelled(operand, "f", &(symbols as fn(u32) -> &'static str));
        assert_eq!(spelled(&Operand::register(0, 8)), "%rax");
        assert_eq!(spelled(&Operand::register(4, 1)), "%spl");
        assert_eq!(spelled(&Operand::register(9, 4)), "%r9d");
        assert_eq!(spelled(&Operand::register(7, 2)), "%di");
        assert_eq!(spelled(&Operand::float(18)), "%xmm2");
        assert_eq!(spelled(&Operand::immediate(-16)), "$-16");
        assert_eq!(spelled(&Operand::at(5, -8, 8)), "-8(%rbp)");
        assert_eq!(spelled(&Operand::at(4, 0, 8)), "(%rsp)");
        assert_eq!(spelled(&Operand::String(3)), ".LCf_3(%rip)");
        assert_eq!(spelled(&Operand::Got(0)), "printf@GOTPCREL(%rip)");
        let indexed = Operand::Direct(Encoded::Mem(hearth_x86::operand::Mem::indexed(
            integer(5),
            integer(0),
            8,
            16,
            Size::Qword,
        )));
        assert_eq!(spelled(&indexed), "16(%rbp,%rax,8)");
    }

    #[test]
    fn instructions_take_the_suffix_of_their_operands() {
        let line = |inst: &Inst| super::line(inst, "f", &(symbols as fn(u32) -> &'static str));
        assert_eq!(line(&Inst::new(Op::Add, [Operand::register(0, 4), Operand::at(5, -4, 4)])), "addl -4(%rbp), %eax");
        assert_eq!(line(&Inst::new(Op::Movzx, [Operand::register(0, 8), Operand::register(0, 1)])), "movzbq %al, %rax");
        assert_eq!(
            line(&Inst::new(Op::Movsx, [Operand::register(0, 4), Operand::at(5, -4, 2)])),
            "movswl -4(%rbp), %eax"
        );
        assert_eq!(
            line(&Inst::new(Op::Movsx, [Operand::register(0, 8), Operand::register(0, 4)])),
            "movslq %eax, %rax"
        );
        assert_eq!(line(&Inst::new(Op::Shl, [Operand::register(0, 4), Operand::register(1, 1)])), "sal %cl, %eax");
        assert_eq!(line(&Inst::new(Op::Shr, [Operand::register(1, 8), Operand::immediate(1)])), "shrq $1, %rcx");
        assert_eq!(
            line(&Inst::new(Op::MoveF(Precision::Single), [Operand::float(16), Operand::at(5, -8, 4)])),
            "movss -8(%rbp), %xmm0"
        );
        assert_eq!(
            line(&Inst::new(Op::IntToFloat(Precision::Double), [Operand::float(16), Operand::register(0, 8)])),
            "cvtsi2sd %rax, %xmm0"
        );
        assert_eq!(
            line(&Inst::new(Op::FloatToInt(Precision::Double), [Operand::register(0, 8), Operand::float(16)])),
            "cvttsd2siq %xmm0, %rax"
        );
        assert_eq!(
            line(&Inst::new(Op::Convert(Precision::Single), [Operand::float(16), Operand::float(16)])),
            "cvtsd2ss %xmm0, %xmm0"
        );
        assert_eq!(
            line(&Inst::new(Op::Convert(Precision::Double), [Operand::float(16), Operand::float(16)])),
            "cvtss2sd %xmm0, %xmm0"
        );
        assert_eq!(
            line(&Inst::new(
                Op::CompareF { ordered: false, precision: Precision::Single },
                [Operand::float(16), Operand::float(17)]
            )),
            "ucomiss %xmm1, %xmm0"
        );
        assert_eq!(
            line(&Inst::new(Op::XorF(Precision::Single), [Operand::float(16), Operand::float(16)])),
            "xorps %xmm0, %xmm0"
        );
        assert_eq!(line(&Inst::new(Op::IntToXmm, [Operand::float(16), Operand::register(0, 4)])), "movd %eax, %xmm0");
        assert_eq!(line(&Inst::new(Op::IntToXmm, [Operand::float(16), Operand::register(0, 8)])), "movq %rax, %xmm0");
    }

    #[test]
    fn branches_name_their_label_and_calls_their_symbol() {
        let line = |inst: &Inst| super::line(inst, "f", &(symbols as fn(u32) -> &'static str));
        assert_eq!(line(&Inst::to(Op::Jcc(Cond::Zero), Label::Statement(7))), "je .Lf_7");
        assert_eq!(line(&Inst::to(Op::Jmp, Label::Mark(2))), "jmp .Lf_v2");
        assert_eq!(line(&Inst::call(0)), "call printf@PLT");
        assert_eq!(line(&Inst::new(Op::Call, [Operand::register(10, 8)])), "call *%r10");
        assert_eq!(line(&Inst::new(Op::Ret, [])), "retq");
        assert_eq!(line(&Inst::new(Op::Setcc(Cond::NotZero), [Operand::register(0, 1)])), "setne %al");
    }
}
