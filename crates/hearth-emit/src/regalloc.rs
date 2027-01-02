//! Register allocation by a linear scan over a function's IR.
//!
//! A register is live into the instructions that read it and into those a path from a
//! read reaches without a definition, found by a backward flow over the body's graph
//! of branches — a loop's back edge keeps a register live from its read in the body
//! round to the body's end. The scan takes the registers from the first instruction
//! each is live at to the last, a range that holds every path the register is live
//! along; each physical register holds one live register at a time, and a register
//! live across a call takes one the callee preserves, or a slot in the frame when
//! none is free. Values are in integer registers or in floating ones by their type,
//! as the ABI passes them.

use std::collections::HashMap;

use hearth_abi::expr::Binary;
use hearth_abi::ir::{Ir, IrArg, IrAsm, Label, NO_REG, Op, VReg};
use hearth_abi::types::{Type, TypeId, TypeKind, VARIABLE_SIZE};

/// The x86-64 registers as the allocator and the emitter number them: the integer ones
/// in the encoding order of their bytes, then the floating ones.
pub mod reg {
    pub const RAX: u8 = 0;
    pub const RCX: u8 = 1;
    pub const RDX: u8 = 2;
    pub const RBX: u8 = 3;
    pub const RSP: u8 = 4;
    pub const RBP: u8 = 5;
    pub const RSI: u8 = 6;
    pub const RDI: u8 = 7;
    pub const R8: u8 = 8;
    pub const R9: u8 = 9;
    pub const R10: u8 = 10;
    pub const R11: u8 = 11;
    pub const R12: u8 = 12;
    pub const R13: u8 = 13;
    pub const R14: u8 = 14;
    pub const R15: u8 = 15;
    pub const XMM0: u8 = 16;
    pub const XMM15: u8 = 31;

    /// The names of the integer registers as the assembler takes them for a 64-bit
    /// operand.
    pub const NAMES: [&str; 16] =
        ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];

    /// The names of the floating registers as the assembler takes them.
    pub const FLOAT_NAMES: [&str; 16] = [
        "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
        "xmm13", "xmm14", "xmm15",
    ];

    /// Whether the register is a floating one.
    pub fn is_floating(register: u8) -> bool {
        register >= XMM0
    }
}

/// The integer registers a call may change, in the order the scan fills them: a value
/// that lives no longer than to the next call takes one of these first, so that the
/// callee's registers stay for the values that live across calls.
const CALLER_SAVED: [u8; 7] = [reg::RAX, reg::RCX, reg::RDX, reg::RSI, reg::RDI, reg::R8, reg::R9];
/// The integer registers a call leaves as it found them, the frame pointer and the
/// stack pointer apart.
const CALLEE_SAVED: [u8; 5] = [reg::RBX, reg::R12, reg::R13, reg::R14, reg::R15];
/// The floating registers the scan gives out, the last apart; every one is changed by
/// a call.
const FLOATING: [u8; 15] = [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30];
/// The registers the scan never gives out: the emitter's, for the operands it must
/// move into place — a spilled value it reads, a value it computes for a slot.
pub const SCRATCH: [u8; 2] = [reg::R10, reg::R11];
pub const FLOAT_SCRATCH: u8 = reg::XMM15;

/// A place that is no slot.
pub const NO_SLOT: u32 = u32::MAX;

/// The register of a value kept in the frame.
pub const SPILLED: u8 = u8::MAX;

/// Where a virtual register's value is: in a physical register, or in a slot of the
/// frame, which [`frame`](crate::frame) lays out by the spilled register's number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    /// The register, or [`SPILLED`].
    pub register: u8,
    /// The spilled register's slot, or [`NO_SLOT`].
    pub slot: u32,
}

/// The registers of a function's IR: each virtual register's place, and the spilled
/// registers in the order of their slots, each with the size and the alignment its
/// type gives its slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Allocation {
    pub places: Vec<Place>,
    /// Each spilled register: its number, the bytes its slot takes and its alignment.
    pub spills: Vec<(VReg, u64, u32)>,
}

/// What the allocation refuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A value of a type the backend does not pass in one register yet.
    Unsupported(&'static str),
    /// A register read and never defined.
    Undefined(VReg),
}

/// The class of a value: the registers a value of its type is held in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Integer,
    Floating,
}

/// The class of a value of the type `ty`, and the bytes and the alignment its slot
/// takes when it is spilled.
fn class_of(ty: Type) -> Result<(Class, u64, u32), Error> {
    // A structure's, a union's, an array's or a function's register holds an address.
    let address = matches!(ty.kind, TypeKind::Struct | TypeKind::Union | TypeKind::Array | TypeKind::Function);
    Ok(match ty.kind {
        TypeKind::Float | TypeKind::Double => (
            Class::Floating,
            4 + 4 * u64::from(ty.kind == TypeKind::Double),
            4 + 4 * u32::from(ty.kind == TypeKind::Double),
        ),
        TypeKind::LongDouble | TypeKind::Float128 | TypeKind::Float32x | TypeKind::Float64x => {
            return Err(Error::Unsupported("a floating value wider than the registers"));
        }
        TypeKind::Int128 | TypeKind::UInt128 => return Err(Error::Unsupported("a 128-bit integer value")),
        _ if address => (Class::Integer, 8, 8),
        _ => (Class::Integer, ty.size.max(1), ty.align.max(1)),
    })
}

/// Allocates the registers of the IR `ir`, whose call arguments are the entries `args`
/// and whose `asm` operands the entries `asm`, with the types read by `type_of`.
pub fn allocate(
    ir: &[Ir],
    args: &[IrArg],
    asm: &[IrAsm],
    type_of: &dyn Fn(TypeId) -> Type,
) -> Result<Allocation, Error> {
    let count = ir.iter().filter(|ir| ir.a != NO_REG).map(|ir| ir.a as usize + 1).max().unwrap_or(0);
    let live = live_in(ir, args, asm, type_of)?;
    let mut first = vec![usize::MAX; count];
    let mut last = vec![0usize; count];
    let mut classes = vec![Class::Integer; count];
    let mut slots = vec![(8u64, 8u32); count];
    let mut calls = Vec::new();
    let (mut divisions, mut shifts, mut lists) = (Vec::new(), Vec::new(), Vec::new());
    for at in 0..ir.len() {
        for register in &live[at] {
            let Some(seen) = last.get_mut(*register as usize) else {
                return Err(Error::Undefined(*register));
            };
            *seen = (*seen).max(at);
        }
        // The instructions that change registers besides their operands': a call, an
        // `asm` statement and a copy by the library's `memcpy` take every register the
        // caller preserves; a division takes `%rax` and `%rdx`, a shift its count's
        // `%rcx`, and a `va_arg` its scratch `%rax`.
        match ir[at].op {
            Op::Call | Op::Asm | Op::Memcpy => calls.push(at),
            Op::VaArg => lists.push(at),
            Op::Bin => match ir[at].operation() {
                Some(Binary::Div | Binary::Rem) => divisions.push(at),
                Some(Binary::Shl | Binary::Shr) => shifts.push(at),
                _ => {}
            },
            // The unsigned multiplication of eight bytes takes `%rax` and `%rdx`, as
            // a division does.
            Op::Checked => {
                let ty = type_of(ir[at].ty);
                if ir[at].operation() == Some(Binary::Mul) && !ty.is_signed() && ty.size == 8 {
                    divisions.push(at);
                }
            }
            _ => {}
        }
        if let Some(defined) = defines(ir[at]) {
            // The address of an object is an integer whatever the object's type.
            let (class, size, align) = if addresses(ir[at].op) {
                (Class::Integer, 8, 8)
            } else {
                // A qualified type is classified as the type it qualifies.
                let mut ty = type_of(ir[at].ty);
                while ty.kind == TypeKind::Qualified {
                    ty = type_of(ty.target);
                }
                class_of(ty)?
            };
            (classes[defined as usize], slots[defined as usize]) = (class, (size, align));
            first[defined as usize] = (first[defined as usize]).min(at);
        }
    }
    // An instruction extends its operand's range to its own result's end when the
    // operand's last read is that instruction and the result takes the operand's
    // register: the operand then takes a register that suits the result too, and the
    // result takes the operand's — an array's address, copied as the pointer it decays
    // to and converted to the qualified pointer, lives in one register as long as
    // the pointer.
    let read_until = last.clone();
    loop {
        let mut extended = false;
        for &record in ir {
            let (to, from) = (record.a as usize, record.b as usize);
            if matches!(record.op, Op::Copy | Op::Bin | Op::Fbin | Op::Un | Op::Convert | Op::Machine | Op::Reinterpret)
                && record.b != NO_REG
                && record.a != NO_REG
                && classes[from] == classes[to]
                && read_until[from] == first[to]
                && last[from] < last[to]
            {
                last[from] = last[to];
                extended = true;
            }
        }
        if !extended {
            break;
        }
    }
    // The operand whose last read is the instruction defining a value, when that
    // instruction computes the value from one operand: the value takes the operand's
    // register where the register suits its range, so that a copy is no instruction
    // and an operation computes in its operand's place.
    let mut dies_with = vec![NO_REG; count];
    for &record in ir {
        if matches!(record.op, Op::Copy | Op::Bin | Op::Fbin | Op::Un | Op::Convert | Op::Machine | Op::Reinterpret)
            && record.a != NO_REG
            && record.b != NO_REG
        {
            dies_with[record.a as usize] = record.b;
        }
    }
    // The register the ABI returns a call's value in: the value takes it when its range
    // allows, and no move follows the call.
    let mut returned = vec![None::<u8>; count];
    for &record in ir {
        if record.op == Op::Call && record.a != NO_REG {
            returned[record.a as usize] =
                Some(if classes[record.a as usize] == Class::Floating { reg::XMM0 } else { reg::RAX });
        }
    }
    let mut order: Vec<VReg> = (0..count as VReg).filter(|v| first[*v as usize] != usize::MAX).collect();
    order.sort_by_key(|v| first[*v as usize]);
    let mut places = vec![Place { register: SPILLED, slot: NO_SLOT }; count];
    let mut spills: Vec<(VReg, u64, u32)> = Vec::new();
    let (mut caller, mut callee, mut floating) = (CALLER_SAVED.to_vec(), CALLEE_SAVED.to_vec(), FLOATING.to_vec());
    let mut active: Vec<(VReg, usize)> = Vec::new();
    for v in order {
        let (start, end) = (first[v as usize], last[v as usize].max(first[v as usize]));
        // The registers whose values were last read before this one is defined are free.
        let mut kept = Vec::with_capacity(active.len());
        for (u, until) in active {
            if until < start {
                let register = places[u as usize].register;
                if reg::is_floating(register) {
                    floating.push(register);
                } else if CALLEE_SAVED.contains(&register) {
                    callee.push(register);
                } else {
                    caller.push(register);
                }
            } else {
                kept.push((u, until));
            }
        }
        active = kept;
        // The registers the instructions the value lives through change: a value live
        // from before one to after it must be in another.
        // The instruction defining the value is not within its range: it leaves the
        // value in the register it defines, whatever it changes besides.
        let within = |positions: &[usize]| {
            let first = positions.partition_point(|&at| at <= start);
            positions.get(first).is_some_and(|&at| at < end)
        };
        let across_call = within(&calls);
        let mut forbidden: Vec<u8> = Vec::new();
        for (positions, registers) in [
            (&calls, CALLER_SAVED.as_slice()),
            (&divisions, [reg::RAX, reg::RDX].as_slice()),
            (&shifts, [reg::RCX].as_slice()),
            (&lists, [reg::RAX].as_slice()),
        ] {
            if within(positions) {
                forbidden.extend_from_slice(registers);
            }
        }
        let allowed = |register: u8| !forbidden.contains(&register);
        let class = classes[v as usize];
        // The operand dying here gives its register to the value, when both are of one
        // class and the register suits the value's range.
        let dying = dies_with[v as usize];
        let inherited = (dying != NO_REG)
            .then_some(dying)
            .filter(|&from| read_until[from as usize] <= start && classes[from as usize] == class)
            .map(|from| places[from as usize].register)
            .filter(|&register| register != SPILLED && allowed(register))
            .filter(|_| !(class == Class::Floating && across_call));
        // The ABI's return register first, then the dying operand's, then a free one.
        let taken = if let Some(register) = returned[v as usize]
            .filter(|&register| allowed(register))
            .filter(|_| !(class == Class::Floating && across_call))
        {
            if reg::is_floating(register) {
                floating.retain(|free| *free != register);
            } else if CALLEE_SAVED.contains(&register) {
                callee.retain(|free| *free != register);
            } else {
                caller.retain(|free| *free != register);
            }
            Some(register)
        } else if let Some(register) = inherited {
            active.retain(|(w, _)| *w != dying);
            Some(register)
        } else {
            match class {
                Class::Floating if across_call => None,
                Class::Floating => floating.pop(),
                // The caller's registers first, from the last, then the callee's.
                Class::Integer => caller
                    .iter()
                    .rposition(|register| allowed(*register))
                    .map(|at| caller.remove(at))
                    .or_else(|| callee.pop()),
            }
        };
        let register = match taken {
            Some(register) => {
                // A value whose register this is ends here — the callee of the call,
                // in `%rax`, which the result takes — and gives its register up, so
                // that retiring it later does not offer the register a second time.
                active.retain(|&(u, until)| !(places[u as usize].register == register && until <= start));
                debug_assert!(
                    !active.iter().any(|&(u, until)| places[u as usize].register == register && until > start),
                    "the register {register} is live through the definition of {v}"
                );
                Some(register)
            }
            None => {
                // The live value read furthest after this one gives up its register, when
                // that is further than this one's last read; else this one is spilled.
                let victim = active
                    .iter()
                    .filter(|(u, until)| {
                        let register = places[*u as usize].register;
                        *until > end
                            && match class {
                                Class::Floating => reg::is_floating(register),
                                Class::Integer => allowed(register),
                            }
                    })
                    .max_by_key(|(_, until)| *until)
                    .map(|(u, _)| *u);
                victim.map(|u| {
                    let register = places[u as usize].register;
                    spills.push((u, slots[u as usize].0, slots[u as usize].1));
                    places[u as usize] = Place { register: SPILLED, slot: spills.len() as u32 - 1 };
                    let at = active.iter().position(|(w, _)| *w == u).expect("a register still active");
                    active[at] = (v, end);
                    register
                })
            }
        };
        match register {
            Some(register) => places[v as usize] = Place { register, slot: NO_SLOT },
            None => {
                spills.push((v, slots[v as usize].0, slots[v as usize].1));
                places[v as usize] = Place { register: SPILLED, slot: spills.len() as u32 - 1 };
            }
        }
        if register.is_some() && !active.iter().any(|(w, _)| *w == v) {
            active.push((v, end));
        }
    }
    Ok(Allocation { places, spills })
}

/// Reads the registers the instruction `record` of the IR `ir` reads to `read`, in the
/// order the instruction names them: its operands, and the values in the list its `c`
/// (for a call) or its `a` (for an `asm` statement) names.
fn reads<M: FnMut(VReg) -> Result<(), Error>>(
    record: Ir,
    ir: &[Ir],
    args: &[IrArg],
    asm: &[IrAsm],
    type_of: &dyn Fn(TypeId) -> Type,
    read: &mut M,
) -> Result<(), Error> {
    // An operand the instruction has not is not read.
    let mut read = |register: VReg| if register == NO_REG { Ok(()) } else { read(register) };
    match record.op {
        Op::Load
        | Op::Un
        | Op::Convert
        | Op::Reinterpret
        | Op::Copy
        | Op::Object
        | Op::VaArg
        | Op::Alloca
        | Op::Machine => read(record.b)?,
        Op::Bin | Op::Fbin | Op::Cmp | Op::Checked => {
            read(record.b)?;
            read(record.c)?;
        }
        Op::Store => {
            read(record.a)?;
            read(record.b)?;
        }
        Op::Ret | Op::Br => read(record.a)?,
        Op::Memcpy => {
            read(record.a)?;
            read(record.b)?;
        }
        Op::Call => {
            read(record.b)?;
            let mut entry = record.c;
            while entry != NO_REG {
                let arg = args[entry as usize];
                read(arg.value)?;
                entry = arg.next;
            }
        }
        Op::Asm => {
            let mut entry = record.a;
            while entry != NO_REG {
                let operand = asm[entry as usize];
                // An operand names a register; a clobber names a constant, a label a statement.
                if operand.value != NO_REG && operand.constraint != NO_REG {
                    read(operand.value)?;
                }
                entry = operand.next;
            }
        }
        // An object of a variably modified type is the storage its alloca took, whose
        // address that instruction's register holds.
        Op::Local if type_of(record.ty).size == VARIABLE_SIZE => {
            if let Some(taken) = ir.iter().find(|ir| ir.op == Op::Alloca && ir.c == record.bits as u32) {
                read(taken.a)?;
            }
        }
        Op::Const | Op::Local | Op::Symbol | Op::String | Op::Jmp | Op::Label | Op::Free | Op::Temp => {}
    }
    Ok(())
}

/// The registers live into each instruction of the IR `ir`: those the instruction
/// reads, and those live into an instruction of its own — the one after it, the ones
/// its branch names, the labels an `asm goto` may reach — unless it defines the
/// register itself. The flow runs backward until no instruction gains a register.
pub fn live_in(
    ir: &[Ir],
    args: &[IrArg],
    asm: &[IrAsm],
    type_of: &dyn Fn(TypeId) -> Type,
) -> Result<Vec<Vec<VReg>>, Error> {
    let labels: HashMap<Label, usize> = ir
        .iter()
        .enumerate()
        .filter(|(_, record)| record.op == Op::Label)
        .map(|(at, record)| (record.label(), at))
        .collect();
    let mut live: Vec<Vec<VReg>> = vec![Vec::new(); ir.len()];
    // Each pass flows the liveness one branch further; the last changes nothing.
    loop {
        let mut changed = false;
        for at in (0..ir.len()).rev() {
            let record = ir[at];
            let (reads, defined) = operands(record, ir, args, asm, type_of)?;
            let mut now = reads;
            // The instructions after it: the next, the ones its branch names, and the
            // labels an `asm goto` may reach.
            let mut after: Vec<usize> = Vec::new();
            match record.op {
                Op::Jmp => after.push(labels[&record.label()]),
                Op::Br => {
                    after.push(labels[&record.label()]);
                    after.push(labels[&record.otherwise()]);
                }
                Op::Ret => {}
                _ => {
                    after.push(at + 1);
                    if record.op == Op::Asm {
                        let mut entry = record.c;
                        while entry != NO_REG {
                            after.push(labels[&asm[entry as usize].value]);
                            entry = asm[entry as usize].next;
                        }
                    }
                }
            }
            for to in after {
                if let Some(found) = live.get(to) {
                    for register in found {
                        if Some(*register) != defined && !now.contains(register) {
                            now.push(*register);
                        }
                    }
                }
            }
            if now.len() != live[at].len() {
                live[at] = now;
                changed = true;
            }
        }
        if !changed {
            return Ok(live);
        }
    }
}

/// The registers the instruction `record` of the IR `ir` reads and the one it defines,
/// for the tests and the emitter: the reads in the order the instruction names them.
pub fn operands(
    record: Ir,
    ir: &[Ir],
    args: &[IrArg],
    asm: &[IrAsm],
    type_of: &dyn Fn(TypeId) -> Type,
) -> Result<(Vec<VReg>, Option<VReg>), Error> {
    let mut read = Vec::new();
    reads(record, ir, args, asm, type_of, &mut |register| {
        read.push(register);
        Ok(())
    })?;
    Ok((read, defines(record)))
}

/// Whether the instruction's result is an address: an object's, a temporary's, a
/// symbol's, a string constant's, or the storage an alloca took — whatever the type the
/// instruction gives it.
pub fn addresses(op: Op) -> bool {
    matches!(op, Op::Local | Op::Temp | Op::Symbol | Op::String | Op::Alloca | Op::Object)
}

/// The register the instruction defines, when it defines one: its `a`, unless `a`
/// names something else — the value a store or a return writes, a branch's condition,
/// the address a copy fills, an `asm` statement's first operand.
pub fn defines(record: Ir) -> Option<VReg> {
    (record.a != NO_REG && !matches!(record.op, Op::Store | Op::Ret | Op::Br | Op::Memcpy | Op::Asm))
        .then_some(record.a)
}

/// The places of the registers by their number, for a test to look one up.
pub fn by_register(allocation: &Allocation) -> HashMap<VReg, Place> {
    allocation.places.iter().enumerate().map(|(at, place)| (at as VReg, *place)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use hearth_abi::types::NO_TYPE;

    fn ty(kind: TypeKind) -> Type {
        Type { kind, qualifiers: 0, target: 0, count: 0, record: 0, record_len: 0, size: 4, align: 4 }
    }

    /// `if (c) { p = f(); } else { p = g(); } to->a = p->a;`: the callee of each call
    /// is in `%rax` when the call's result takes `%rax` by the ABI, and a register
    /// retired once is offered once: the values read together hold distinct registers.
    #[test]
    fn the_register_a_call_s_result_takes_is_retired_once() {
        let pointer = |ty: &Type| Type { kind: TypeKind::Pointer, size: 8, align: 8, ..*ty };
        let int = ty(TypeKind::Int);
        let mut ir: Vec<Ir> = Vec::new();
        let arm = |ir: &mut Vec<Ir>, callee: u64, callee_at: VReg| {
            // The local `p`, the callee's address, the call, the converted result
            // stored into `p`.
            let local = callee_at - 3;
            ir.push(Ir::new(Op::Local, 109).into(local).with(5));
            ir.push(Ir::new(Op::Symbol, 110).into(callee_at - 2).with(callee));
            ir.push(Ir::new(Op::Copy, 114).into(callee_at - 1).over(callee_at - 2, NO_REG));
            ir.push(Ir::new(Op::Call, 109).into(callee_at).over(callee_at - 1, NO_REG));
            ir.push(Ir::new(Op::Convert, 113).into(callee_at + 1).over(callee_at, NO_REG).with(1));
            ir.push(Ir::new(Op::Store, 113).into(callee_at + 1).over(local, NO_REG));
        };
        // `if (c) { p = f(); } else { p = g(); }`: the first arm's registers 3..7, the
        // second's 10..14.
        ir.push(Ir::new(Op::Local, 7).into(0).with(5));
        ir.push(Ir::new(Op::Load, 7).into(1).over(0, NO_REG));
        ir.push(Ir::new(Op::Br, 7).into(1).over(NO_REG, 2).with(1));
        ir.push(Ir::new(Op::Label, NO_TYPE).with(1));
        arm(&mut ir, 11, 6);
        ir.push(Ir::new(Op::Jmp, NO_TYPE).with(3));
        ir.push(Ir::new(Op::Label, NO_TYPE).with(2));
        arm(&mut ir, 12, 13);
        ir.push(Ir::new(Op::Jmp, NO_TYPE).with(3));
        ir.push(Ir::new(Op::Label, NO_TYPE).with(3));
        // `to->a = p->a;`: the two pointers loaded, the member read, the store.
        ir.push(Ir::new(Op::Local, 109).into(15).with(6));
        ir.push(Ir::new(Op::Load, 109).into(16).over(15, NO_REG));
        ir.push(Ir::new(Op::Local, 113).into(17).with(5));
        ir.push(Ir::new(Op::Load, 113).into(18).over(17, NO_REG));
        ir.push(Ir::new(Op::Load, 21).into(19).over(18, NO_REG));
        ir.push(Ir::new(Op::Store, 21).into(19).over(16, NO_REG));
        ir.push(Ir::new(Op::Ret, 7).into(20));
        let type_of = |ty: TypeId| if (self::addresses(Op::Load) && ty == 7) || ty == 7 { int } else { pointer(&int) };
        let allocation = allocate(&ir, &[], &[], &type_of).expect("the registers are allocated");
        let places = &allocation.places;
        let live = live_in(&ir, &[], &[], &type_of).expect("the live registers");
        assert!(live.iter().any(|live| live.contains(&16) && live.contains(&19)), "the store reads both");
        for (at, live) in live.iter().enumerate() {
            for (index, one) in live.iter().enumerate() {
                for other in &live[index + 1..] {
                    assert_ne!(
                        places[*one as usize].register, places[*other as usize].register,
                        "at {at}: {one} and {other}"
                    );
                }
            }
        }
    }

    #[test]
    fn an_instruction_names_the_registers_it_reads_and_the_one_it_defines() {
        let int = TypeKind::Int as TypeId;
        let none = |_: TypeId| ty(TypeKind::Int);
        let args = [IrArg { value: 2, next: 1 }, IrArg { value: 3, next: NO_REG }];
        let call = Ir::new(Op::Call, int).over(1, 0).into(4);
        assert_eq!(operands(call, &[], &args, &[], &none), Ok((vec![1, 2, 3], Some(4))));
        let store = Ir::new(Op::Store, int).into(7).over(8, NO_REG);
        assert_eq!(operands(store, &[], &[], &[], &none), Ok((vec![7, 8], None)));
        let mut asm = [IrAsm::operand(9, 0, 0, 0), IrAsm::clobber(0), IrAsm::label(3, 0)];
        asm[0].next = 1;
        asm[1].next = 2;
        let statement = Ir::new(Op::Asm, 0).into(0);
        assert_eq!(operands(statement, &[], &[], &asm, &none), Ok((vec![9], None)));
        assert_eq!(operands(Ir::new(Op::Bin, int).over(2, 3).into(1), &[], &[], &[], &none), Ok((vec![2, 3], Some(1))));
        assert_eq!(operands(Ir::new(Op::Ret, int).into(5), &[], &[], &[], &none), Ok((vec![5], None)));
        assert_eq!(operands(Ir::new(Op::Label, 0), &[], &[], &[], &none), Ok((vec![], None)));
        // An object of a variably modified type reads the alloca that took its storage.
        let taken = [Ir::new(Op::Alloca, 0).over(3, 7).into(2), Ir::new(Op::Local, 0).with(7).into(4)];
        let variable = |_: TypeId| Type { kind: TypeKind::Array, size: VARIABLE_SIZE, align: 4, ..ty(TypeKind::Int) };
        assert_eq!(operands(taken[1], &taken, &[], &[], &variable), Ok((vec![2], Some(4))));
    }
}
