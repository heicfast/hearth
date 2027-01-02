//! The IR a body's typed tree lowers to, read from the records: every value in a
//! register of its type, every object in its place, every conversion an instruction.

use std::collections::HashMap;

use hearth_abi::bind::Tables;
use hearth_abi::ir::Ir;
use hearth_abi::pp::expand::PpToken;
use hearth_frontend::bind::bind;
use hearth_frontend::declare::{Unit, read};
use hearth_frontend::pp::{self, MemoryHeaders};

/// The unit of `source`, read, bound and with the body of its function `which` typed
/// and lowered.
fn lowered(source: &'static str, which: usize) -> (Unit<'static>, Vec<Ir>) {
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
    assert_eq!(index.status, 0, "{}", source);
    let mut unit = read(tokens, &index, sources, arena);
    let bound = bind(&mut unit);
    assert!(bound.errors.is_empty(), "{source}: {:?}", bound.errors);
    let open = index.declarations[which].body;
    assert_ne!(open, hearth_abi::index::NO_TOKEN, "declaration {which} defines no function");
    let close = index.partner[open as usize];
    let record = unit.records.declarations[which];
    let init = unit.records.init_declarators[record.declarators.start as usize];
    let name = unit.records.declarators[init.declarator as usize].name;
    let function = unit.symbol(name).map(|symbol| symbol.ty).unwrap_or(hearth_abi::types::NO_TYPE);
    let body = unit.read_body(open, close).expect("the body reads");
    unit.type_body(function, body).unwrap_or_else(|error| panic!("{source}: {error:?}"));
    unit.ir.clear();
    unit.ir_args.clear();
    hearth_abi::lower::lower(&mut unit, body).unwrap_or_else(|error| panic!("{source}: {error:?}"));
    let ir = unit.ir.clone();
    (unit, ir)
}

/// The instructions as text, one a line, for the tests to compare and the failures to
/// show.
fn show(unit: &Unit<'_>, ir: &[Ir]) -> Vec<String> {
    ir.iter()
        .map(|ir| {
            let ty = if ir.ty == hearth_abi::types::NO_TYPE {
                String::from("-")
            } else {
                format!("{:?}", unit.ty(hearth_abi::bind::unqualified(unit, ir.ty)).kind)
            };
            let operands = format!("{:?} {:?} {:?}", ir.a, ir.b, ir.c);
            format!("{:?} {} {} {}", ir.op, ty, operands, ir.bits)
        })
        .collect()
}

#[test]
fn arithmetic_and_a_call_lower_to_registers_and_instructions() {
    let (unit, ir) = lowered("int g(int, int); int f(int a, int b) { int c = a + b * 2; return g(c, a - 1); }\n", 1);
    let lines = show(&unit, &ir);
    for line in &lines {
        eprintln!("{line}");
    }
    assert_eq!(lines.len(), 18, "{lines:#?}");
    let expected = [
        "Local Int 0 4294967295 4294967295 2",
        "Local Int 1 4294967295 4294967295 33",
        "Load Int 2 1 4294967295 0",
        "Local Int 3 4294967295 4294967295 34",
        "Load Int 4 3 4294967295 0",
        "Const Int 5 4294967295 4294967295 2",
        "Bin Int 6 4 5 0",
        "Bin Int 7 2 6 3",
        "Store Int 7 0 4294967295 0",
        "Symbol Function 8 4294967295 4294967295 4694113796804657358",
        "Local Int 9 4294967295 4294967295 2",
        "Load Int 10 9 4294967295 0",
        "Local Int 11 4294967295 4294967295 33",
        "Load Int 12 11 4294967295 0",
        "Const Int 13 4294967295 4294967295 1",
        "Bin Int 14 12 13 4",
        "Call Int 15 8 0 0",
        "Ret Int 15 4294967295 4294967295 0",
    ];
    assert_eq!(lines, expected);
    // The call's arguments, linked in order: c and a - 1.
    let first = unit.ir_args[ir[16].c as usize];
    let second = unit.ir_args[first.next as usize];
    assert_eq!((first.value, second.value, second.next), (10, 14, u32::MAX));
}

/// Every statement of the grammar's control flow lowers to the branches and labels that
/// give it its meaning: the labels are the statements' indices, and the places the
/// lowering needs its own numbers above them.
#[test]
fn control_flow_lowers_to_branches_and_labels() {
    let source = "int f(int n) {\n\
                  int s = 0;\n\
                  for (int i = 0; i < n; i++) { if (i == 3) continue; s += i; }\n\
                  while (s > 100) { s -= 7; if (s == 50) break; }\n\
                  do { s++; } while (s < 10);\n\
                  switch (s) { case 1: s = 2; break; default: s = 3; }\n\
                  goto end; s = 99; end: return s;\n\
                 }\n";
    let (unit, ir) = lowered(source, 0);
    let lines = show(&unit, &ir);
    for line in &lines {
        eprintln!("{line}");
    }
    let jumps = |op: &str| lines.iter().filter(|line| line.starts_with(op)).count();
    assert!(jumps("Jmp") >= 5, "{lines:#?}");
    assert!(jumps("Br") >= 5, "{lines:#?}");
    assert!(jumps("Label") >= 7, "{lines:#?}");
    assert!(lines.iter().any(|line| line.starts_with("Ret")), "{lines:#?}");
}
