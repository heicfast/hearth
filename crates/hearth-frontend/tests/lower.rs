//! The IR a body's typed tree lowers to, read from the records: every value in a
//! register of its type, every object in its place, every conversion an instruction.

use std::collections::HashMap;

use hearth_abi::bind::Tables;
use hearth_abi::body::{ASM_GOTO, ASM_VOLATILE, Stmt};
use hearth_abi::ir::{Ir, IrAsm, NO_REG, Op};
use hearth_abi::lower::Context as _;
use hearth_abi::pp::expand::PpToken;
use hearth_abi::pp::expand::name_hash;
use hearth_abi::sema::Context as _;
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
    // The function defined, from the declaration `which` on: the declarations before
    // it may be the types it names.
    let which = (which..index.declarations.len())
        .find(|at| index.declarations[*at].body != hearth_abi::index::NO_TOKEN)
        .expect("a function");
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
    unit.asm.clear();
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
    assert_eq!(lines.len(), 19, "{lines:#?}");
    // A parameter's binding is its record in the parameter table, flagged: a body's
    // init-declarator indices are counted separately and may equal it.
    let b = binding_of(&unit, b"f", 1);
    let a = binding_of(&unit, b"f", 0);
    assert!(a < b, "{a} {b}");
    let expected = [
        "Local Int 0 4294967295 4294967295 2",
        &format!("Local Int 1 4294967295 4294967295 {a}"),
        "Load Int 2 1 4294967295 0",
        &format!("Local Int 3 4294967295 4294967295 {b}"),
        "Load Int 4 3 4294967295 0",
        "Const Int 5 4294967295 4294967295 2",
        "Bin Int 6 4 5 0",
        "Bin Int 7 2 6 3",
        "Store Int 7 0 4294967295 0",
        "Symbol Function 8 4294967295 4294967295 4694113796804657358",
        // The designator decays to a pointer to the function: a copy of the pointer
        // type, whose register the call names.
        "Copy Pointer 9 8 4294967295 0",
        "Local Int 10 4294967295 4294967295 2",
        "Load Int 11 10 4294967295 0",
        &format!("Local Int 12 4294967295 4294967295 {a}"),
        "Load Int 13 12 4294967295 0",
        "Const Int 14 4294967295 4294967295 1",
        "Bin Int 15 13 14 4",
        "Call Int 16 9 0 0",
        "Ret Int 16 4294967295 4294967295 0",
    ];
    assert_eq!(lines, expected);
    // The call's arguments, linked in order: c and a - 1.
    let first = unit.ir_args[ir[17].c as usize];
    let second = unit.ir_args[first.next as usize];
    assert_eq!((first.value, second.value, second.next), (11, 15, u32::MAX));
}

/// The binding of the parameter `index` of the function `f`: its place in the unit's
/// parameter table, after the builtins the unit binds before its own declarations.
fn binding_of(unit: &Unit<'_>, function: &[u8], index: u32) -> u32 {
    let ty = unit.symbol(name_hash(function)).expect("the function").ty;
    hearth_abi::sema::PARAMETER | (unit.ty(hearth_abi::bind::unqualified(unit, ty)).record + index)
}

/// Every statement of the grammar's control flow lowers to the branches and labels that
/// give it its meaning: the labels are the statements' indices, and the places the
/// lowering needs its own numbers above them.
#[test]
fn a_static_object_of_a_body_is_a_symbol_of_the_unit_and_an_automatic_one_a_frame_slot() {
    let (unit, ir) = lowered("int f(int x) { static int n = 10; int a = 0; n += x; a += x; return n + a; }\n", 0);
    let lines = show(&unit, &ir);
    for line in &lines {
        eprintln!("{line}");
    }
    // The static object is named by its identifier, as a symbol of the unit is; the
    // automatic one by its declarator, as a frame slot is.
    let n = name_hash(b"n");
    assert!(ir.iter().any(|ir| ir.op == Op::Symbol && ir.bits == n), "{lines:#?}");
    let statics = &unit.block_statics;
    assert_eq!(statics.len(), 1, "{lines:#?}");
    assert!(
        !ir.iter().any(|ir| ir.op == Op::Local && ir.bits == u64::from(statics[0].declarator)),
        "the static object has a frame slot: {lines:#?}"
    );
    assert_eq!(unit.block_objects[0].image, [10, 0, 0, 0], "the static object's image");
}

#[test]
fn a_member_through_a_pointer_to_a_qualified_type_lowers() {
    // `p->a` of a `const S *`: the pointer's target is qualified, and its members
    // are the type's own. zlib's `desc->stat_desc->static_tree` is this shape.
    let (unit, ir) =
        lowered("typedef struct S { int a; struct S *next; } S;\nint f(const S *p) { return p->a + p->next->a; }\n", 1);
    let lines = show(&unit, &ir);
    for line in &lines {
        eprintln!("{line}");
    }
    // The two members are read as `int`s: the pointer's qualifiers did not hide them.
    assert_eq!(lines.iter().filter(|line| line.starts_with("Load Int")).count(), 2, "{lines:#?}");
}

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

/// An `asm` statement keeps what the emitter runs its template with: the template and
/// the qualifiers; the operands' registers, an output's its object's address and an
/// input's its value or, its constraint taking memory alone, its object's address, each
/// with its constraint and its name; the clobbers; and the labels a `goto` reaches, by
/// the statements that mark them.
#[test]
fn an_asm_statement_lowers_to_its_template_operands_clobbers_and_labels() {
    let source = "int f(int n, int *p) {\n\
                  int x;\n\
                  asm volatile (\"addl %[in], %[out]\" : [out]\"=r\"(x) : [in]\"r\"(n), \"m\"(*p) : \"cc\", \"memory\");\n\
                  asm goto (\"jmp %l[done]\" : : : : done);\n\
                  return x;\n\
                  done: return 1;\n\
                 }\n";
    let (unit, ir) = lowered(source, 0);
    for line in show(&unit, &ir) {
        eprintln!("{line}");
    }
    let asm: Vec<Ir> = ir.iter().copied().filter(|ir| ir.op == Op::Asm).collect();
    assert_eq!(asm.len(), 2, "{ir:#?}");
    let (first, second) = (asm[0], asm[1]);
    assert_eq!(unit.strings[first.template() as usize], b"addl %[in], %[out]\0");
    assert_eq!(unit.strings[second.template() as usize], b"jmp %l[done]\0");
    assert_eq!((first.qualifiers(), second.qualifiers()), (ASM_VOLATILE, ASM_GOTO));

    // The operands: x's address, n's value, and the address of *p.
    let chain = |first: u32| {
        let mut entries = Vec::new();
        let mut at = first;
        while at != NO_REG {
            let entry = unit.asm[at as usize];
            at = entry.next;
            entries.push(entry);
        }
        entries
    };
    let operands = chain(first.a);
    assert_eq!(operands.len(), 3, "{operands:?}");
    let constraints: Vec<Vec<u8>> = operands.iter().map(|o| unit.strings[o.constraint as usize].clone()).collect();
    let expected: Vec<Vec<u8>> = ["=r", "r", "m"].iter().map(|c| format!("{c}\0").into_bytes()).collect();
    assert_eq!(constraints, expected);
    assert_eq!(
        (operands[0].name, operands[1].name, operands[2].name),
        (name_hash(b"out"), name_hash(b"in"), hearth_abi::types::NO_NAME)
    );
    let defines = |entry: IrAsm| ir[entry.value as usize].op;
    assert_eq!(operands.iter().map(|o| defines(*o)).collect::<Vec<_>>(), [Op::Local, Op::Load, Op::Load]);
    assert_eq!(
        chain(first.b).iter().map(|c| unit.strings[c.constraint as usize].clone()).collect::<Vec<_>>(),
        [b"cc\0".to_vec(), b"memory\0".to_vec()]
    );
    assert_eq!(first.c, NO_REG);

    // The `goto`'s one label is the statement `done:`, whose index is its label.
    assert_eq!((second.a, second.b), (NO_REG, NO_REG));
    let labels = chain(second.c);
    assert_eq!(labels.len(), 1, "{labels:?}");
    assert_eq!(labels[0].name, name_hash(b"done"));
    let done = (0..unit.stmt_count())
        .find(|at| matches!(unit.stmt(*at), Stmt::Label(name, ..) if name == labels[0].name))
        .expect("the label's statement");
    assert_eq!(labels[0].value, done);
    assert!(ir.iter().any(|ir| ir.op == Op::Label && ir.label() == labels[0].value), "the label is placed");
}

/// The constructs a caller runs: a call's callee and its arguments in their order, a
/// structure argument as the address of its object, a structure's return through a
/// temporary, a call through a pointer, and `va_arg` over its list.
#[test]
fn calls_and_va_arg_lower_to_their_operands() {
    let (unit, ir) = lowered(
        "struct S { int a, b; };\n\
         struct S g(struct S, int);\n\
         int f(int n) { struct S s = { 1, 2 }; struct S t = g(s, n); return t.a + t.b; }\n",
        2,
    );
    // The instruction that defines a register: the registers are not the positions.
    let defining =
        |ir: &[Ir], register: u32| ir.iter().find(|ir| ir.a == register).copied().expect("a defined register");
    let call = ir.iter().position(|ir| ir.op == Op::Call).expect("the call");
    // The callee is the pointer the designator decays to, copied from the symbol's record.
    let callee = defining(&ir, ir[call].b);
    assert_eq!(callee.op, Op::Copy);
    let symbol = defining(&ir, callee.b);
    assert_eq!((symbol.op, symbol.bits), (Op::Symbol, name_hash(b"g")));
    let first = unit.ir_args[ir[call].c as usize];
    let second = unit.ir_args[first.next as usize];
    assert_eq!((defining(&ir, first.value).op, defining(&ir, second.value).op), (Op::Local, Op::Load));
    assert_eq!(defining(&ir, ir[call].a).op, Op::Temp);

    let (unit, ir) = lowered("int g(int); int f(void) { int (*p)(int) = g; return p(2); }\n", 1);
    let call = ir.iter().position(|ir| ir.op == Op::Call).expect("the call");
    assert_eq!(defining(&ir, ir[call].b).op, Op::Load);
    assert_eq!(unit.ir_args.len(), 1);

    let (_unit, ir) = lowered(
        "int f(int n, ...) { __builtin_va_list ap; __builtin_va_start(ap, n); int x = __builtin_va_arg(ap, int); __builtin_va_end(ap); return x; }\n",
        0,
    );
    let arg = ir.iter().position(|ir| ir.op == Op::VaArg).expect("the va_arg");
    // The list decays to a pointer to its first element: a value of the pointer type,
    // copied from the array's own register.
    let list = defining(&ir, ir[arg].b);
    assert_eq!(list.op, Op::Copy);
    assert_eq!(defining(&ir, list.b).op, Op::Local);
    assert_eq!(ir.iter().filter(|ir| ir.op == Op::Call).count(), 2);
}
