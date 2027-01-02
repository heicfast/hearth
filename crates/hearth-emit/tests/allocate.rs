//! The registers of lowered programs are allocated by the rules: two registers live at
//! one instruction hold different physical registers, a register live across a call
//! holds one the callee preserves or is spilled, and no scratch register is given out.

use std::collections::HashMap;

use hearth_abi::bind::Tables;
use hearth_abi::ir::{Ir, IrArg, IrAsm, Op};
use hearth_abi::pp::expand::PpToken;
use hearth_abi::types::TypeId;
use hearth_emit::regalloc::{self, Allocation, SPILLED, by_register, reg};
use hearth_frontend::bind::bind;
use hearth_frontend::declare::{Unit, read};
use hearth_frontend::pp::{self, MemoryHeaders};

fn lowered(source: &'static str) -> (Unit<'static>, Vec<Ir>, Vec<IrArg>, Vec<IrAsm>, TypeId) {
    let mut files = HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    let (expansion, walk) = pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .expect("the unit preprocesses");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [PpToken] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let index = hearth_frontend::index::model(tokens);
    let mut unit = read(tokens, &index, sources, arena);
    let bound = bind(&mut unit);
    assert!(bound.errors.is_empty(), "{source}: {:?}", bound.errors);
    let which = (0..index.declarations.len())
        .find(|at| index.declarations[*at].body != hearth_abi::index::NO_TOKEN)
        .expect("a function");
    let open = index.declarations[which].body;
    let close = index.partner[open as usize];
    let record = unit.records.declarations[which];
    let init = unit.records.init_declarators[record.declarators.start as usize];
    let name = unit.records.declarators[init.declarator as usize].name;
    let function = unit.symbol(name).map(|symbol| symbol.ty).expect("the function's type");
    let body = unit.read_body(open, close).expect("the body reads");
    unit.type_body(function, body).unwrap_or_else(|error| panic!("{source}: {error:?}"));
    unit.ir.clear();
    unit.ir_args.clear();
    unit.asm.clear();
    hearth_abi::lower::lower(&mut unit, body).unwrap_or_else(|error| panic!("{source}: {error:?}"));
    let ir = unit.ir.clone();
    let (args, asm) = (unit.ir_args.clone(), unit.asm.clone());
    (unit, ir, args, asm, function)
}

/// A register the callee preserves.
fn callee_saved(register: u8) -> bool {
    [reg::RBX, reg::R12, reg::R13, reg::R14, reg::R15].contains(&register)
}

/// The rules hold over the whole IR.
fn check(
    source: &str,
    ir: &[Ir],
    args: &[IrArg],
    asm: &[IrAsm],
    allocation: &Allocation,
    types: &[hearth_abi::types::Type],
) {
    let places = by_register(allocation);
    let live = regalloc::live_in(ir, args, asm, &|ty| types[ty as usize]).expect("defined registers");
    for at in 0..ir.len() {
        let mut held: HashMap<u8, u32> = HashMap::new();
        for v in &live[at] {
            let place = places[v];
            assert!(
                place.register != SPILLED || place.slot != regalloc::NO_SLOT,
                "{source}: a place is one or the other"
            );
            if place.register == SPILLED {
                continue;
            }
            assert!(
                !regalloc::SCRATCH.contains(&place.register) && place.register != regalloc::FLOAT_SCRATCH,
                "{source}: a scratch register given out"
            );
            let other = held.insert(place.register, *v);
            assert!(other.is_none(), "{source}: at {at}, registers {v} and {:?} both hold {}", other, place.register);
        }
        if matches!(ir[at].op, Op::Call | Op::Asm | Op::Memcpy) {
            for v in &live[at] {
                let place = places[v];
                if live[at + 1].contains(v) && place.register != SPILLED {
                    assert!(
                        callee_saved(place.register),
                        "{source}: register {v} live across a call in {}",
                        place.register
                    );
                }
            }
        }
    }
}

const PROGRAMS: &[&str] = &[
    "int f(int a, int b) { int c = a + b * 2; return c - a; }",
    "int g(int, int); int f(int a, int b) { int c = g(a, g(b, a)) + g(b, a); return c; }",
    "int f(int n) { int s = 0; for (int i = 0; i < n; i++) { if (i == 3) continue; s += i; } return s; }",
    "double f(double a, double b) { double c = a * b + a / b; return c - 1.5; }",
    "double g(double); int f(void) { double x = g(2.5) * g(3.5); return x > g(x); }",
    "int f(int n) { int a[n]; int s = 0; for (int i = 0; i < n; i++) a[i] = i; for (int i = 0; i < n; i++) s += a[i]; return s; }",
    "struct S { int a, b; }; struct S g(struct S); int f(void) { struct S s = { 1, 2 }; s = g(s); return s.a; }",
    "int f(int x) { asm volatile (\"\" : \"+r\"(x) : \"r\"(x) : \"cc\"); return x; }",
    "int f(int a, int b, int c, int d, int e, int g, int h, int i, int j, int k) { return a + b + c + d + e + g + h + i + j + k; }",
    "int g(int, int); int f(int a, int b) { return g(a, g(b, a)) + g(b, a); }",
    "int g(int); int f(int n) { int a = 1, b = 2, c = 3, d = 4, e = 5, u = 6, h = 7, i = 8, j = 9, k = 10, l = 11, m = 12, o = 13, p = 14; int s = 0; while (n--) { s += g(n); s = a + b + c + d + e + u + h + i + j + k + l + m + o + p - s; } return s; }",
];

#[test]
fn live_registers_hold_different_registers() {
    for source in PROGRAMS {
        let (unit, ir, args, asm, function) = lowered(source);
        let types = unit.types.clone();
        let allocation = regalloc::allocate(&ir, &args, &asm, &|ty| types[ty as usize])
            .unwrap_or_else(|error| panic!("{source}: {error:?}"));
        check(source, &ir, &args, &asm, &allocation, &types);
        let frame = hearth_emit::frame::layout(&ir, function, &allocation, &|ty| types[ty as usize], &args);
        assert_eq!(frame.size % 16, 0, "{source}");
        for slot in &frame.slots {
            assert!(slot.offset < 0 && (slot.offset + slot.size as i64) >= -(frame.size as i64), "{source}: {slot:?}");
        }
        for (at, a) in frame.slots.iter().enumerate() {
            for b in &frame.slots[at + 1..] {
                let (a_start, a_end) = (a.offset, a.offset + a.size as i64);
                let (b_start, b_end) = (b.offset, b.offset + b.size as i64);
                assert!(a_end <= b_start || b_end <= a_start, "{source}: {a:?} overlaps {b:?}");
            }
        }
    }
}

#[test]
fn a_value_live_across_a_call_takes_a_callee_saved_register() {
    // The outer call's callee and first argument are read before the inner call runs
    // and after it returns.
    let source = "int g(int, int); int f(int a, int b) { return g(a, g(b, a)); }";
    let (unit, ir, args, asm, _) = lowered(source);
    let types = unit.types.clone();
    let allocation = regalloc::allocate(&ir, &args, &asm, &|ty| types[ty as usize]).unwrap();
    let calls: Vec<usize> = ir.iter().enumerate().filter(|(_, ir)| ir.op == Op::Call).map(|(at, _)| at).collect();
    assert_eq!(calls.len(), 2, "{source}");
    let (inner, outer) = (calls[0], calls[1]);
    let places = by_register(&allocation);
    let (reads, _) = regalloc::operands(ir[outer], &ir, &args, &asm, &|ty| types[ty as usize]).unwrap();
    let across: Vec<u32> = reads.into_iter().filter(|r| ir[..inner].iter().any(|ir| ir.a == *r)).collect();
    assert!(!across.is_empty(), "the outer call reads registers defined before the inner call");
    for r in across {
        let place = places[&r];
        assert!(place.register == SPILLED || callee_saved(place.register), "register {r} in {}", place.register);
    }
}
