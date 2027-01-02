//! The function's records encoded as the bytes of its instructions through `hearth-x86`,
//! with the addresses the bytes name left to the object writer: a call to a symbol, a
//! symbol read from the global offset table, a string constant of the function. The
//! branches are laid out in their shortest form, as GNU `as` lays them out, so that the
//! bytes of the text and the bytes of the records agree instruction by instruction.
//!
//! An `asm` statement is refused: its text is the assembler's to read, and nothing
//! here checks what it writes.

use std::collections::HashMap;

use hearth_x86::operand::{Cond, Mem, Operand as Encoded, Reg, Size, Xmm};
use hearth_x86::sse;
use hearth_x86::{Count, FixupKind, Instruction};

use crate::inst::{Inst, Label, Op, Operand, Piece};

/// Why a function's records have no bytes.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// An `asm` statement: the assembler reads its text; no encoder wrote it.
    #[error("an asm statement has no encoding through the encoder")]
    Asm,
    /// An instruction no form of the encoder takes.
    #[error("the encoder has no form of the instruction {instruction:?}: {reason}")]
    Invalid {
        instruction: Box<Inst>,
        #[source]
        reason: hearth_x86::Invalid,
    },
    /// A branch to a label the function does not place.
    #[error("a branch to the label {0:?} the function does not place")]
    Missing(Label),
    /// An operand no form of the instruction takes.
    #[error("{0}")]
    Operand(&'static str),
}

/// What a field of the bytes names once the object is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Relocation {
    /// `S + A - P`: the distance to the symbol's entry in the procedure linkage
    /// table, in a call.
    Plt32,
    /// `G + GOT + A - P`: the symbol's address read from the global offset table by a
    /// `mov r64, [rip + sym@GOTPCREL]`, which the linker may relax to the symbol's own
    /// address; the assembler's relocation for that instruction.
    GotPcRelX,
    /// `S + A - P`: the distance to a string constant of the function, or to an object
    /// the unit defines.
    Pc32,
}

/// What a field of the bytes names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// The symbol `at` of the unit's symbol table, as the records name it.
    Symbol(u32),
    /// The string constant `at` of the function.
    String(u32),
}

/// A field of the bytes that names an address: where it is, what it names, and the
/// addend the relocation's formula adds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fixup {
    /// The field's offset in the function's bytes.
    pub at: usize,
    pub relocation: Relocation,
    pub target: Target,
    pub addend: i64,
}

/// A function's code: its bytes and the fields in them that name addresses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Code {
    pub bytes: Vec<u8>,
    pub fixups: Vec<Fixup>,
}

/// The bytes of a conditional branch: two when its distance fits a byte, six else.
fn branch(cond: Option<Cond>, distance: i64) -> Instruction {
    match cond {
        Some(cond) if (-128..=127).contains(&distance) => hearth_x86::jcc_short(cond, distance as i8),
        Some(cond) => hearth_x86::jcc(cond).expect("a conditional branch encodes"),
        None if (-128..=127).contains(&distance) => hearth_x86::jmp_short(distance as i8),
        None => hearth_x86::jmp().expect("a jump encodes"),
    }
}

/// The length of a branch as it is laid out: two bytes when `short`, five or six else.
fn branch_len(op: Op, short: bool) -> usize {
    if short {
        2
    } else if op == Op::Jmp {
        5
    } else {
        6
    }
}

/// Where the pieces of a function's code stand for the sizes `short` of its branches:
/// each piece's offset, each label's, and the code's length.
struct Layout {
    pieces: Vec<usize>,
    labels: HashMap<Label, usize>,
    len: usize,
}

/// The layout of `pieces` with the branches `short` says in their short form.
fn layout(pieces: &[Piece], short: &[bool]) -> Layout {
    let mut found = Layout { pieces: Vec::with_capacity(pieces.len()), labels: HashMap::new(), len: 0 };
    for (index, piece) in pieces.iter().enumerate() {
        found.pieces.push(found.len);
        match piece {
            Piece::Label(label) => {
                found.labels.insert(*label, found.len);
            }
            Piece::Asm(_) => {}
            Piece::Instruction(inst) => {
                if inst.label.is_some() {
                    found.len += branch_len(inst.op, short[index]);
                } else {
                    found.len += encoded_len(inst);
                }
            }
        }
    }
    found
}

/// Encodes the function's records: every instruction through `hearth-x86`, the
/// branches in their shortest form, the addresses left as [`Fixup`]s.
pub fn encode(pieces: &[Piece]) -> Result<Code, Error> {
    // The layout: the branches start in their long form and take the short one while
    // the distance to a placed label fits a byte; a branch that fits keeps fitting as
    // others shrink, so the sizes settle.
    let mut short: Vec<bool> = vec![false; pieces.len()];
    let mut found = layout(pieces, &short);
    loop {
        let mut changed = false;
        for (at, piece) in pieces.iter().enumerate() {
            let Piece::Instruction(inst) = piece else { continue };
            let Some(label) = inst.label else { continue };
            if short[at] || !matches!(inst.op, Op::Jmp | Op::Jcc(_)) {
                continue;
            }
            let target = *found.labels.get(&label).ok_or(Error::Missing(label))?;
            let distance = target as i64 - (found.pieces[at] + 2) as i64;
            if (-128..=127).contains(&distance) {
                short[at] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        found = layout(pieces, &short);
    }
    let mut code = Code { bytes: Vec::with_capacity(found.len), fixups: Vec::new() };
    for (at, piece) in pieces.iter().enumerate() {
        match piece {
            Piece::Label(_) => {}
            Piece::Asm(_) => return Err(Error::Asm),
            Piece::Instruction(inst) => {
                let start = code.bytes.len();
                let mut instruction = if let Some(label) = inst.label {
                    let target = *found.labels.get(&label).ok_or(Error::Missing(label))?;
                    let distance = target as i64 - (start + branch_len(inst.op, short[at])) as i64;
                    branch(if inst.op == Op::Jmp { None } else { Some(cond_of(inst.op)) }, distance)
                } else {
                    encode_one(inst).map_err(|error| match error {
                        Error::Invalid { reason, .. } => Error::Invalid { instruction: Box::new(inst.clone()), reason },
                        found => found,
                    })?
                };
                if let Some(label) = inst.label {
                    // The long form leaves its distance to be written; the short one
                    // was given it.
                    if let Some(fixup) = instruction.fixups.first() {
                        let target = *found.labels.get(&label).ok_or(Error::Missing(label))?;
                        let distance = target as i64 - (start + instruction.len()) as i64;
                        instruction.bytes[fixup.at..fixup.at + 4].copy_from_slice(&(distance as i32).to_le_bytes());
                    }
                } else {
                    let len = instruction.len();
                    for fixup in instruction.fixups {
                        let (relocation, target, displacement) = match (fixup.kind, inst.symbol, operand_target(inst)) {
                            (FixupKind::Rel32, Some(symbol), _) => (Relocation::Plt32, Target::Symbol(symbol), 0),
                            (FixupKind::PcRel32, _, Some(named)) => named,
                            _ => return Err(Error::Operand("a field naming an address the records do not name")),
                        };
                        // The field is read from the instruction's end: past its four bytes,
                        // and past the immediate some instructions end with.
                        let after = len - fixup.at;
                        code.fixups.push(Fixup {
                            at: start + fixup.at,
                            relocation,
                            target,
                            addend: displacement - after as i64,
                        });
                    }
                }
                code.bytes.extend_from_slice(&instruction.bytes);
            }
        }
    }
    Ok(code)
}

/// The condition of a conditional branch.
fn cond_of(op: Op) -> Cond {
    match op {
        Op::Jcc(cond) => cond,
        _ => unreachable!("a conditional branch"),
    }
}

/// The length of an instruction that is no branch: its encoded bytes'.
fn encoded_len(inst: &Inst) -> usize {
    encode_one(inst).map(|found| found.len()).unwrap_or(0)
}

/// The relocation and the target an operand of `inst` names, when one does.
fn operand_target(inst: &Inst) -> Option<(Relocation, Target, i64)> {
    inst.operands.iter().find_map(|operand| match operand {
        Operand::Got(at) => Some((Relocation::GotPcRelX, Target::Symbol(*at), 0)),
        Operand::Rip(at, displacement, _) => Some((Relocation::Pc32, Target::Symbol(*at), *displacement)),
        Operand::String(at) => Some((Relocation::Pc32, Target::String(*at), 0)),
        Operand::Direct(_) => None,
    })
}

/// The record's operand as the encoder takes it: a string constant and a symbol of the
/// offset table are addresses relative to the instruction, their fields left to the
/// object.
fn encoded(operand: &Operand) -> Encoded {
    match operand {
        Operand::Direct(found) => *found,
        Operand::Rip(_, _, size) => Encoded::Mem(Mem::rip(0, *size)),
        Operand::String(_) | Operand::Got(_) => Encoded::Mem(Mem::rip(0, Size::Qword)),
    }
}

fn gp(operand: &Operand) -> Result<(Reg, Size), Error> {
    encoded(operand).gp().ok_or(Error::Operand("a general-purpose register"))
}

fn xmm(operand: &Operand) -> Result<Xmm, Error> {
    encoded(operand).xmm_reg().ok_or(Error::Operand("an SSE register"))
}

fn memory(operand: &Operand) -> Result<Mem, Error> {
    encoded(operand).mem().copied().ok_or(Error::Operand("a memory operand"))
}

fn width_of(operand: &Operand) -> Result<Size, Error> {
    match encoded(operand) {
        Encoded::Gp(_, size) => Ok(size),
        Encoded::Mem(mem) => Ok(mem.size),
        _ => Err(Error::Operand("an operand with a width")),
    }
}

/// One instruction, its branches and its addresses left as fields.
fn encode_one(inst: &Inst) -> Result<Instruction, Error> {
    use hearth_x86 as x86;
    let operands = &inst.operands;
    let a = || encoded(&operands[0]);
    let b = || encoded(&operands[1]);
    let instruction = match inst.op {
        Op::Add => x86::add(&a(), &b()),
        Op::Sub => x86::sub(&a(), &b()),
        Op::And => x86::and(&a(), &b()),
        Op::Or => x86::or(&a(), &b()),
        Op::Xor => x86::xor(&a(), &b()),
        Op::Cmp => x86::cmp(&a(), &b()),
        Op::Test => x86::test(&a(), &b()),
        Op::Mov => x86::mov(&a(), &b()),
        Op::Movabs => {
            let mut found = x86::mov_abs(gp(&operands[0])?.0).map_err(|reason| invalid(inst, reason))?;
            let Encoded::Imm(value) = b() else { return Err(Error::Operand("a sixty-four-bit immediate")) };
            let fixup = found.fixups.first().ok_or(Error::Operand("a move without its field"))?;
            found.bytes[fixup.at..fixup.at + 8].copy_from_slice(&value.to_le_bytes());
            // The immediate is the instruction's own now; nothing in it names an address.
            found.fixups.clear();
            Ok(found)
        }
        Op::Lea => x86::lea(gp(&operands[0])?.0, &memory(&operands[1])?.address),
        Op::Neg => x86::neg(&a()),
        Op::Not => x86::not(&a()),
        // The immediate form multiplies the destination itself: `imull $2, %edx`.
        Op::Imul => match b() {
            Encoded::Imm(value) => x86::imul_imm(&a(), &a(), value),
            _ => x86::imul(&a(), &b()),
        },
        Op::Idiv => x86::idiv(&a()),
        Op::Div => x86::div(&a()),
        Op::Shl | Op::Shr | Op::Sar => {
            let count = match b() {
                Encoded::Imm(1) => Count::One,
                Encoded::Imm(count) => Count::Immediate(count as u8),
                Encoded::Gp(Reg::Rcx, Size::Byte) => Count::Cl,
                _ => return Err(Error::Operand("a shift's count")),
            };
            let op = &a();
            match inst.op {
                Op::Shl => x86::shl(op, count),
                Op::Shr => x86::shr(op, count),
                _ => x86::sar(op, count),
            }
        }
        Op::Cdq => Ok(x86::cdq()),
        Op::Cqo => Ok(x86::cqo()),
        Op::Cltq => Ok(x86::cltq()),
        Op::Leave => Ok(x86::leave()),
        Op::Movzx => x86::movzx(&a(), &b(), width_of(&operands[1])?),
        Op::Movsx => {
            if width_of(&operands[1])? == Size::Dword {
                x86::movsxd(&a(), &b())
            } else {
                x86::movsx(&a(), &b(), width_of(&operands[1])?)
            }
        }
        Op::Push => x86::push(&a()),
        Op::Pop => x86::pop(&a()),
        Op::Call => match inst.symbol {
            Some(_) => x86::call(),
            None => x86::call_indirect(&a()),
        },
        // A branch's form is the layout's to choose.
        Op::Jmp | Op::Jcc(_) => return Err(Error::Operand("a branch without its label")),
        Op::Setcc(cond) => x86::setcc(cond, &a()),
        Op::Ret => Ok(x86::ret()),
        Op::Ud2 => Ok(x86::ud2()),
        Op::Mfence => Ok(x86::mfence()),
        Op::Mul => x86::mul(&a()),
        Op::MoveF(precision) => match encoded(&operands[0]) {
            Encoded::Xmm(dst) => sse::load(precision, dst, &b()),
            Encoded::Mem(mem) => sse::store(precision, xmm(&operands[1])?, &mem),
            _ => return Err(Error::Operand("an SSE register or a memory operand")),
        },
        Op::AddF(precision) => sse::add(precision, xmm(&operands[0])?, &b()),
        Op::SubF(precision) => sse::sub(precision, xmm(&operands[0])?, &b()),
        Op::MulF(precision) => sse::mul(precision, xmm(&operands[0])?, &b()),
        Op::DivF(precision) => sse::div(precision, xmm(&operands[0])?, &b()),
        Op::IntToFloat(precision) => sse::int_to_float(precision, xmm(&operands[0])?, &b(), width_of(&operands[1])?),
        Op::FloatToInt(precision) => sse::float_to_int(precision, true, &a(), &b(), width_of(&operands[0])?),
        Op::Convert(precision) => sse::convert(precision, xmm(&operands[0])?, &b()),
        Op::CompareF { ordered, precision } => sse::compare(precision, ordered, xmm(&operands[0])?, &b()),
        Op::XorF(precision) => sse::xor(precision, xmm(&operands[0])?, &b()),
        Op::AndF(precision) => sse::and(precision, xmm(&operands[0])?, &b()),
        Op::Bswap => x86::bswap(&a()),
        Op::Bsr => x86::bsr(&a(), &b()),
        Op::Bsf => x86::bsf(&a(), &b()),
        Op::Rol => x86::rol(&a(), Count::Immediate(immediate(&operands[1])?)),
        Op::ShiftRightD => sse::shift_right_d(xmm(&operands[0])?, immediate(&operands[1])?),
        Op::ShiftRightQ => sse::shift_right_q(xmm(&operands[0])?, immediate(&operands[1])?),
        Op::AllOnes => sse::all_ones(xmm(&operands[0])?, &b()),
        Op::ShiftLeftD => sse::shift_left_d(xmm(&operands[0])?, immediate(&operands[1])?),
        Op::ShiftLeftQ => sse::shift_left_q(xmm(&operands[0])?, immediate(&operands[1])?),
        Op::MoveAligned => match encoded(&operands[0]) {
            Encoded::Xmm(dst) => sse::move_aligned(dst, &b()),
            Encoded::Mem(mem) => sse::move_aligned_to(&Encoded::Mem(mem), xmm(&operands[1])?),
            _ => return Err(Error::Operand("an SSE register or a memory operand")),
        },
        Op::IntToXmm => sse::int_to_xmm(xmm(&operands[0])?, &b(), width_of(&operands[1])?),
        Op::XmmToInt => sse::xmm_to_int(&a(), xmm(&operands[1])?, width_of(&operands[0])?),
    };
    instruction.map_err(|reason| invalid(inst, reason))
}

/// The encoder's refusal of an instruction, naming the instruction.
fn invalid(inst: &Inst, reason: hearth_x86::Invalid) -> Error {
    Error::Invalid { instruction: Box::new(inst.clone()), reason }
}

/// The immediate of the operand, as a byte.
fn immediate(operand: &Operand) -> Result<u8, Error> {
    match operand {
        Operand::Direct(Encoded::Imm(value)) if (0..=255).contains(value) => Ok(*value as u8),
        _ => Err(Error::Operand("an immediate byte")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rax() -> Operand {
        Operand::register(0, 8)
    }

    #[test]
    fn a_branch_takes_its_short_form_when_its_distance_fits_a_byte() {
        let pieces = vec![
            Piece::Instruction(Inst::to(Op::Jcc(Cond::Zero), Label::Statement(1))),
            Piece::Instruction(Inst::new(Op::Mov, [rax(), Operand::immediate(7)])),
            Piece::Label(Label::Statement(1)),
            Piece::Instruction(Inst::new(Op::Ret, [])),
        ];
        let code = encode(&pieces).unwrap();
        // `je` past the seven bytes of `mov`, then `mov`, then `ret`.
        assert_eq!(code.bytes, [0x74, 0x07, 0x48, 0xc7, 0xc0, 0x07, 0x00, 0x00, 0x00, 0xc3]);
        assert!(code.fixups.is_empty());
    }

    #[test]
    fn a_branch_further_than_a_byte_keeps_its_long_form() {
        let mut pieces = vec![Piece::Instruction(Inst::to(Op::Jcc(Cond::Zero), Label::Statement(1)))];
        for _ in 0..200 {
            pieces.push(Piece::Instruction(Inst::new(Op::Ret, [])));
        }
        pieces.push(Piece::Label(Label::Statement(1)));
        let code = encode(&pieces).unwrap();
        // The distance past the six bytes of the long form: two hundred.
        assert_eq!(&code.bytes[..6], &[0x0f, 0x84, 0xc8, 0x00, 0x00, 0x00]);
        assert_eq!(code.bytes.len(), 6 + 200);
    }

    #[test]
    fn a_call_to_a_symbol_and_a_symbol_of_the_offset_table_leave_their_fields() {
        let pieces =
            vec![Piece::Instruction(Inst::new(Op::Mov, [rax(), Operand::Got(3)])), Piece::Instruction(Inst::call(5))];
        let code = encode(&pieces).unwrap();
        assert_eq!(code.bytes.len(), 7 + 5);
        assert_eq!(
            code.fixups,
            vec![
                Fixup { at: 3, relocation: Relocation::GotPcRelX, target: Target::Symbol(3), addend: -4 },
                Fixup { at: 8, relocation: Relocation::Plt32, target: Target::Symbol(5), addend: -4 }
            ]
        );
    }

    #[test]
    fn an_asm_statement_is_refused() {
        let pieces = vec![Piece::Asm("nop".to_string())];
        assert_eq!(encode(&pieces), Err(Error::Asm));
    }
}
