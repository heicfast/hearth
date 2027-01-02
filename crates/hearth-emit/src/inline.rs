//! A call to a small function of the unit takes the place of that function's records:
//! the parameters are read as the values of the arguments, and every `return` is a
//! copy to the call's result. A function qualifies when its body is straight-line —
//! the operations a value is computed, stored and moved by, among them a structure's
//! copy and a temporary's storage — with no label, no call and no `asm`, and no longer
//! than [`LIMIT`] records. A parameter the body stores into, or whose address it
//! takes, is not replaced: the call stays.

use std::collections::{HashMap, HashSet};

use hearth_abi::ir::{Ir, IrArg, NO_REG, Op, VReg};
use hearth_abi::types::{Param, Type, TypeId};

/// The most records a function may have to take the place of a call to it.
pub const LIMIT: usize = 32;

/// A function of the unit whose body may take the place of calls to it.
#[derive(Debug, Clone, Copy)]
pub struct Inlinee<'a> {
    /// The hash of the function's name, as a `Symbol` record names it.
    pub name: u64,
    /// The function's type: its parameters' records in the unit's table.
    pub ty: TypeId,
    /// The unit's table of parameters, which the function's type indexes.
    pub params: &'a [Param],
    pub ir: &'a [Ir],
}

/// The operations a body in place of a call may hold.
const IN_PLACE: &[Op] = &[
    Op::Const,
    Op::Local,
    Op::Load,
    Op::Store,
    Op::Bin,
    Op::Fbin,
    Op::Cmp,
    Op::Un,
    Op::Convert,
    Op::Copy,
    Op::Ret,
    Op::Symbol,
    Op::String,
    Op::Machine,
    Op::Reinterpret,
    Op::Temp,
    Op::Memcpy,
];

/// The register `record.b` of the call `record` names: the function's address
/// through the `Symbol` record, over the copies between. None for any other callee.
fn callee_of(caller: &[Ir], record: Ir) -> Option<Ir> {
    let mut found = record.b;
    loop {
        let definition = caller.iter().copied().find(|ir| ir.a == found && ir.op != Op::Label)?;
        match definition.op {
            Op::Symbol => return Some(definition),
            Op::Copy => found = definition.b,
            _ => return None,
        }
    }
}

/// Whether a value of the type is held in memory: a structure, a union or an array,
/// which an argument passes as its object's address.
fn held_in_memory(ty: Type) -> bool {
    matches!(
        ty.kind,
        hearth_abi::types::TypeKind::Struct | hearth_abi::types::TypeKind::Union | hearth_abi::types::TypeKind::Array
    )
}

/// Whether the body may take the place of a call to it.
pub fn eligible(ir: &[Ir]) -> bool {
    ir.len() <= LIMIT && ir.iter().all(|record| IN_PLACE.contains(&record.op))
}

/// The records of a body in place of a call: the records, and — when the body
/// returns a value in memory — the call's result register and the register the
/// return names, which every reader after the body reads instead.
struct Taken {
    records: Vec<Ir>,
    returned: Option<(VReg, VReg)>,
}

/// The arguments of the call `record`, in their order.
fn arguments(args: &[IrArg], record: Ir) -> Vec<VReg> {
    let mut found = Vec::new();
    let mut entry = record.c;
    while entry != NO_REG {
        let arg = args[entry as usize];
        found.push(arg.value);
        entry = arg.next;
    }
    found
}

/// Takes the place of the calls in `caller` that a function in `callees` qualifies
/// for, and returns how many did. The arguments of the calls are `args`.
pub fn inline(
    caller: &mut Vec<Ir>,
    args: &[IrArg],
    callees: &[Inlinee<'_>],
    type_of: &dyn Fn(TypeId) -> Type,
) -> usize {
    let callees: HashMap<u64, Inlinee<'_>> =
        callees.iter().copied().filter(|callee| eligible(callee.ir)).map(|callee| (callee.name, callee)).collect();
    let mut next = caller
        .iter()
        .flat_map(|record| [record.a, record.b, record.c])
        .filter(|reg| *reg != NO_REG)
        .max()
        .map_or(0, |reg| reg + 1);
    let mut inlined = 0;
    let mut at = 0;
    while at < caller.len() {
        let record = caller[at];
        let Some(symbol) = (record.op == Op::Call).then(|| callee_of(caller, record)).flatten() else {
            at += 1;
            continue;
        };
        let Some(callee) = callees.get(&symbol.bits) else {
            at += 1;
            continue;
        };
        // The records of the body in place of the call, or none when a parameter is
        // stored into or addressed.
        let Some(Taken { records, returned }) = body_in_place(args, record, callee, next, type_of) else {
            at += 1;
            continue;
        };
        // The registers the body took: its own, from `next` on.
        let span = callee
            .ir
            .iter()
            .flat_map(|record| [record.a, record.b, record.c])
            .filter(|reg| *reg != NO_REG)
            .max()
            .map_or(0, |reg| reg + 1);
        let count = records.len();
        caller.splice(at..at + 1, records);
        if let Some((result, object)) = returned {
            for record in &mut caller[at + count..] {
                for register in [&mut record.a, &mut record.b, &mut record.c] {
                    if *register == result {
                        *register = object;
                    }
                }
            }
        }
        next += span;
        inlined += 1;
        at += count;
    }
    inlined
}

/// The records of `callee` in place of the call at `at`, their registers from `next`;
/// none when the call's arguments do not match the parameters one to one, or a
/// parameter is stored into or addressed.
fn body_in_place(
    args: &[IrArg],
    call: Ir,
    callee: &Inlinee<'_>,
    next: VReg,
    type_of: &dyn Fn(TypeId) -> Type,
) -> Option<Taken> {
    let function = type_of(callee.ty);
    let (first, count) = (function.record, function.record_len);
    let values = arguments(args, call);
    if call.bits != 0 || values.len() != count as usize {
        return None;
    }
    // The registers holding the parameters' addresses — a parameter's record comes
    // once for each use of the parameter, its `bits` the parameter's number in the
    // unit's table with `PARAMETER` set. A parameter held in memory is passed as its
    // object's address, so the argument's register holds what the parameter's records
    // hold: every read of one is the argument's. A parameter in a register is passed
    // by its value: the loads from its record are the argument, and its address is
    // the callee's own, which nothing else may read.
    let mut parameter: HashMap<VReg, VReg> = HashMap::new();
    let mut in_memory: HashSet<VReg> = HashSet::new();
    let mut substituted: HashMap<VReg, VReg> = HashMap::new();
    for record in callee.ir {
        if record.op == Op::Local && record.bits as u32 & hearth_abi::sema::PARAMETER != 0 {
            let index = record.bits as u32 & !hearth_abi::sema::BINDING_FLAGS;
            if !(first..first + count).contains(&index) {
                return None;
            }
            let argument = values[index as usize - first as usize];
            parameter.insert(record.a, argument);
            // The parameter's record is in the unit's table at its number; a function
            // type that names a record beyond the table is the unit's error.
            let param = callee.params.get(index as usize)?;
            if held_in_memory(type_of(param.ty)) {
                in_memory.insert(record.a);
                substituted.insert(record.a, argument);
            }
        }
    }
    for record in callee.ir {
        // A parameter in a register, read as a value: the load's result is the argument.
        if record.op == Op::Load
            && let Some(argument) = parameter.get(&record.b)
            && !in_memory.contains(&record.b)
        {
            substituted.insert(record.a, *argument);
            continue;
        }
        // Anything else that reads a parameter in a register stores into it or takes
        // its address: the call stays.
        let names = record.op == Op::Local && parameter.contains_key(&record.a);
        if !names
            && [record.a, record.b, record.c]
                .iter()
                .any(|register| parameter.contains_key(register) && !in_memory.contains(register))
        {
            return None;
        }
    }
    let rename = |register: VReg| match substituted.get(&register) {
        Some(value) => *value,
        None if register == NO_REG => register,
        None => register + next,
    };
    let mut records = Vec::with_capacity(callee.ir.len());
    // A value returned in memory is its object: the call's result, the address of the
    // object the caller gave, is the address the return names, for every reader after.
    let memory = held_in_memory(type_of(call.ty));
    let mut returned = None;
    for record in callee.ir {
        match record.op {
            Op::Local if parameter.contains_key(&record.a) => {}
            Op::Load if substituted.contains_key(&record.a) => {}
            // The return. What follows a return in the body is unreachable there, and
            // is not taken: in place it would run.
            Op::Ret => {
                if record.a != NO_REG {
                    if memory {
                        returned = Some((call.a, rename(record.a)));
                    } else {
                        records.push(Ir::new(Op::Copy, call.ty).into(call.a).over(rename(record.a), NO_REG));
                    }
                }
                break;
            }
            // A symbol's record names its body's static object by the declarator in
            // `c`, which is no register and keeps its number.
            Op::Symbol => records.push(Ir { a: rename(record.a), ..*record }),
            _ => records.push(Ir { a: rename(record.a), b: rename(record.b), c: rename(record.c), ..*record }),
        }
    }
    Some(Taken { records, returned })
}

#[cfg(test)]
mod tests {
    use hearth_abi::expr::Binary;
    use hearth_abi::ir::binary;
    use hearth_abi::types::Type;

    use super::*;

    fn int() -> Type {
        Type::BASICS[hearth_abi::types::TypeKind::Int as usize]
    }

    /// `int twice(int x) { return x * 2; }`: the parameter's local, its load, the
    /// constant, the product, the return. The parameter's local carries its number with
    /// `PARAMETER` set, as the lowering writes it.
    fn twice() -> Vec<Ir> {
        vec![
            Ir::new(Op::Local, 7).into(0).with(u64::from(hearth_abi::sema::PARAMETER)),
            Ir::new(Op::Load, 7).into(1).over(0, NO_REG),
            Ir::new(Op::Const, 7).into(2).with(2),
            Ir::new(Op::Bin, 7).into(3).over(1, 2).with(binary(Binary::Mul)),
            Ir::new(Op::Ret, 7).into(3),
        ]
    }

    const PARAMS: &[Param] = &[Param { ty: 7, name: 0 }];

    fn function_type() -> Type {
        Type { kind: hearth_abi::types::TypeKind::Pointer, record: 0, record_len: 1, ..Type::BASICS[0] }
    }

    #[test]
    fn a_call_to_a_small_function_becomes_its_records() {
        // `int f(int a) { return twice(a) + 1; }`.
        let mut caller = vec![
            Ir::new(Op::Local, 7).into(0).with(41),
            Ir::new(Op::Load, 7).into(1).over(0, NO_REG),
            Ir::new(Op::Symbol, 8).into(2).with(99),
            Ir::new(Op::Call, 7).into(3).over(2, 0),
            Ir::new(Op::Const, 7).into(4).with(1),
            Ir::new(Op::Bin, 7).into(5).over(3, 4).with(binary(Binary::Add)),
            Ir::new(Op::Ret, 7).into(5),
        ];
        let args = vec![IrArg { value: 1, next: NO_REG }];
        let callees = [Inlinee { name: 99, ty: 9, params: PARAMS, ir: &twice() }];
        let type_of = |ty: TypeId| if ty == 9 { function_type() } else { int() };
        assert_eq!(inline(&mut caller, &args, &callees, &type_of), 1);
        let lines: Vec<String> =
            caller.iter().map(|ir| format!("{:?} {} {} {} {}", ir.op, ir.a, ir.b, ir.c, ir.bits)).collect();
        assert_eq!(
            lines,
            [
                "Local 0 4294967295 4294967295 41",
                "Load 1 0 4294967295 0",
                "Symbol 2 4294967295 4294967295 99",
                // The constant and the product: the body's registers from the caller's next.
                "Const 8 4294967295 4294967295 2",
                "Bin 9 1 8 0",
                // The return: a copy to the call's result.
                "Copy 3 9 4294967295 0",
                "Const 4 4294967295 4294967295 1",
                "Bin 5 3 4 3",
                "Ret 5 4294967295 4294967295 0",
            ]
        );
    }

    #[test]
    fn a_second_call_takes_registers_after_the_first_body_s() {
        // `int f(int a) { return twice(a) + twice(a); }`.
        let mut caller = vec![
            Ir::new(Op::Local, 7).into(0).with(41),
            Ir::new(Op::Load, 7).into(1).over(0, NO_REG),
            Ir::new(Op::Symbol, 8).into(2).with(99),
            Ir::new(Op::Call, 7).into(3).over(2, 0),
            Ir::new(Op::Call, 7).into(4).over(2, 1),
            Ir::new(Op::Bin, 7).into(5).over(3, 4).with(binary(Binary::Add)),
            Ir::new(Op::Ret, 7).into(5),
        ];
        let args = vec![IrArg { value: 1, next: NO_REG }, IrArg { value: 1, next: NO_REG }];
        let callees = [Inlinee { name: 99, ty: 9, params: PARAMS, ir: &twice() }];
        let type_of = |ty: TypeId| if ty == 9 { function_type() } else { int() };
        assert_eq!(inline(&mut caller, &args, &callees, &type_of), 2);
        let defined: Vec<VReg> =
            caller.iter().filter(|ir| matches!(ir.op, Op::Const | Op::Bin) && ir.a >= 8).map(|ir| ir.a).collect();
        // The first body's registers 8 and 9; the second's 12 and 13, after the first
        // body's span of four.
        assert_eq!(defined, [8, 9, 12, 13]);
    }

    #[test]
    fn what_does_not_qualify_keeps_its_call() {
        let call = Ir::new(Op::Call, 7).into(3).over(2, 0);
        let args = vec![IrArg { value: 1, next: NO_REG }];
        let type_of = |ty: TypeId| if ty == 9 { function_type() } else { int() };
        // A parameter stored into.
        let mut caller = vec![Ir::new(Op::Symbol, 8).into(2).with(99), call];
        let mut stored = twice();
        stored.insert(1, Ir::new(Op::Store, 7).into(9).over(0, NO_REG));
        assert_eq!(
            inline(&mut caller, &args, &[Inlinee { name: 99, ty: 9, params: PARAMS, ir: &stored }], &type_of),
            0
        );
        assert_eq!(caller.len(), 2);
        // A parameter's address taken.
        let mut addressed = twice();
        addressed.push(Ir::new(Op::Store, 7).into(9).over(0, NO_REG));
        let mut caller = vec![Ir::new(Op::Symbol, 8).into(2).with(99), call];
        assert_eq!(
            inline(&mut caller, &args, &[Inlinee { name: 99, ty: 9, params: PARAMS, ir: &addressed }], &type_of),
            0
        );
        // A body that calls, labels or runs `asm`.
        let mut caller = vec![Ir::new(Op::Symbol, 8).into(2).with(99), call];
        let mut labelled = twice();
        labelled.push(Ir::new(Op::Jmp, hearth_abi::types::NO_TYPE).with(3));
        assert!(!eligible(&labelled));
        assert_eq!(
            inline(&mut caller, &args, &[Inlinee { name: 99, ty: 9, params: PARAMS, ir: &labelled }], &type_of),
            0
        );
        // A variadic call.
        let mut caller = vec![Ir::new(Op::Symbol, 8).into(2).with(99), Ir::new(Op::Call, 7).into(3).over(2, 0).with(1)];
        assert_eq!(
            inline(&mut caller, &args, &[Inlinee { name: 99, ty: 9, params: PARAMS, ir: &twice() }], &type_of),
            0
        );
        // A call through a pointer.
        let mut caller = vec![Ir::new(Op::Load, 8).into(2).over(0, NO_REG), Ir::new(Op::Call, 7).into(3).over(2, 0)];
        assert_eq!(
            inline(&mut caller, &args, &[Inlinee { name: 99, ty: 9, params: PARAMS, ir: &twice() }], &type_of),
            0
        );
    }
}
