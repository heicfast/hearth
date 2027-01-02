//! The `asm` statements GCC accepts are the ones Hearth types, and the ones GCC
//! rejects are the ones Hearth reports: each unit is compiled by GCC and typed by
//! Hearth, and the two verdicts must agree. GCC's rules for the operands, as these
//! units measure them: an output is an lvalue that is not read-only and its constraint
//! begins with `=` or `+`; an input is a value, or an lvalue when every alternative of
//! its constraint is memory; the symbolic names are the operands' once each and the
//! template's references among them; the labels are the function's.

use std::collections::HashMap;
use std::process::Command;

use hearth_abi::bind::Tables;
use hearth_abi::pp::expand::PpToken;
use hearth_frontend::bind::bind;
use hearth_frontend::declare::read;
use hearth_frontend::pp::{self, MemoryHeaders};

/// The units, each a function definition. A unit GCC rejects is one with a fault in its
/// `asm` statement, or one GCC names a fault in that Hearth reports too.
const UNITS: [&str; 46] = [
    "int f(void) { asm(\"\"); return 0; }",
    "int f(void) { asm(\"nop\"); __asm__ __volatile__ (\"nop\"); __asm volatile (\"nop\"); return 0; }",
    "int f(void) { asm volatile(\"\"); asm inline(\"\"); asm __inline__ (\"\"); return 0; }",
    "int f(void) { asm volatile volatile (\"\"); return 0; }",
    "int f(void) { asm(\"\") : \"=r\"(1)); return 0; }",
    "int f(void) { int x; asm(\"\" : \"=r\"(x)); return x; }",
    "int f(void) { const int x = 1; asm(\"\" : \"=r\"(x)); return x; }",
    "int f(void) { int a[2]; asm(\"\" : \"=r\"(a)); return a[0]; }",
    "int f(void) { const int a[2] = { 0, 1 }; asm(\"\" : \"=r\"(a)); return a[0]; }",
    "struct S { int a, b; }; int f(void) { struct S s; asm(\"\" : \"=r\"(s)); return s.a; }",
    "struct S { int a, b; }; int f(void) { struct S s; asm(\"\" : \"=m\"(s)); return s.a; }",
    "int f(void) { int x = 1; asm(\"\" : \"+r\"(x)); return x; }",
    "int f(void) { int x; asm(\"\" : \"r\"(x)); return x; }",
    "int f(void) { int x; asm(\"\" : \"+m\"(x)); return x; }",
    "int f(void) { int x; asm(\"\" : \"=rm\"(x)); return x; }",
    "int f(int n) { asm(\"\" :: \"r\"(n + 1)); return n; }",
    "int f(int n) { asm(\"\" :: \"r\"(n)); return n; }",
    "int f(int n) { asm(\"\" :: \"=r\"(n)); return n; }",
    "int f(int n) { asm(\"\" :: \"+r\"(n)); return n; }",
    "int f(void) { int a[2]; asm(\"\" :: \"r\"(a)); return a[0]; }",
    "int f(void) { asm(\"\" :: \"m\"(1 + 1)); return 0; }",
    "int f(int n) { asm(\"\" :: \"m\"(n)); return n; }",
    "int f(int n) { asm(\"\" :: \"rm\"(1 + 1)); return n; }",
    "int f(int n) { asm(\"\" :: \"m,g\"(1 + 1)); return n; }",
    "int f(int n) { asm(\"\" :: \"g\"(1 + 1)); return n; }",
    "int f(int n) { asm(\"\" :: \"m,V\"(n + 1)); return n; }",
    "struct S { int a, b; }; int f(struct S s) { asm(\"\" :: \"r\"(s)); return s.a; }",
    "int g(int); int f(void) { asm(\"\" :: \"r\"(g)); return 0; }",
    "int f(void) { asm(\"\" :: \"r\"((void)0)); return 0; }",
    "int f(void) { asm(\"\" :: \"i\"(5)); return 0; }",
    "int f(void) { asm(\"\" :: \"i\"(sizeof(int))); return 0; }",
    "int f(int a, int b) { asm(\"\" : [a]\"+r\"(a) : [a]\"r\"(b)); return a; }",
    "int f(int a, int b) { asm(\"mov %[b], %[a]\" : [a]\"+r\"(a) : [b]\"r\"(b)); return a; }",
    "int f(int a) { asm(\"mov %[c], %[a]\" : [a]\"+r\"(a)); return a; }",
    "int f(int a) { asm(\"x%[a]y %[b]\" : [a]\"+r\"(a)); return a; }",
    "int f(int a) { asm(\"%[a\" : [a]\"+r\"(a)); return a; }",
    "int f(int a) { asm(\"100%% %[a]\" : [a]\"+r\"(a)); return a; }",
    "int f(int a, int b) { asm(\"mov %1, %0\" : \"=r\"(a) : \"r\"(b)); return a; }",
    "int f(int a, int b) { asm(\"mov %b1, %b0\" : \"=r\"(a) : \"r\"(b)); return a; }",
    "int f(int *p) { asm(\"\" :: \"r\"(p) : \"memory\"); return *p; }",
    "int f(int a) { asm(\"\" :: \"r\"(a) : \"cc\", \"rax\"); return a; }",
    "int f(int a) { int x; asm(\"\" : \"=r\"(x) : \"r\"(a) : \"rax\"); return x; }",
    "int f(int a) { asm goto(\"\" :::: lab); return 1; lab: return 2; }",
    "int f(int a) { asm(\"\" :::: lab); return 1; lab: return 2; }",
    "int f(int a) { asm goto(\"jmp %l0\" :::: nowhere); return 1; }",
    "int f(void) { asm(\"\" :: \"r\"(a) : \"r\", 5); return 0; }",
];

/// A unit read, bound and typed body by body, as the GCC type oracle does.
fn types(source: &str) -> Result<(), String> {
    let mut files = HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    let (expansion, walk) = pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .map_err(|error| format!("{error:?}"))?;
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [PpToken] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let index = hearth_frontend::index::model(tokens);
    if index.status != 0 {
        return Err("the index pass found a fault".into());
    }
    let mut unit = read(tokens, &index, sources, arena);
    let bound = bind(&mut unit);
    if !bound.errors.is_empty() {
        return Err(format!("{:?}", bound.errors));
    }
    for which in 0..index.declarations.len() {
        let open = index.declarations[which].body;
        if open == hearth_abi::index::NO_TOKEN {
            continue;
        }
        let close = index.partner[open as usize];
        let record = unit.records.declarations[which];
        let init = unit.records.init_declarators[record.declarators.start as usize];
        let name = unit.records.declarators[init.declarator as usize].name;
        let function = unit.symbol(name).map(|symbol| symbol.ty).unwrap_or(hearth_abi::types::NO_TYPE);
        let body = unit.read_body(open, close).map_err(|error| format!("{error:?}"))?;
        unit.type_body(function, body).map_err(|error| format!("{error:?}"))?;
    }
    Ok(())
}

/// Whether GCC compiles the unit to assembly, which judges its rules alone, not the
/// assembler's on the template: its errors, none when it does.
fn gcc(source: &str) -> Result<(), String> {
    let output = Command::new("gcc")
        .args(["-std=gnu99", "-S", "-Wall", "-o", "/dev/null", "-x", "c", "-"])
        .stdin(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut child| {
            use std::io::Write;
            child.stdin.take().expect("gcc's stdin").write_all(format!("{source}\n").as_bytes())?;
            child.wait_with_output()
        })
        .expect("gcc runs");
    let text = String::from_utf8_lossy(&output.stderr);
    let errors: Vec<&str> = text.lines().filter(|line| line.contains("error:")).collect();
    if output.status.success() && errors.is_empty() {
        return Ok(());
    }
    Err(errors
        .iter()
        .map(|line| line.split_whitespace().skip(3).collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join("; "))
}

#[test]
fn gcc_and_hearth_agree_on_asm_statements() {
    let mut disagreements = Vec::new();
    for source in UNITS {
        let gcc = gcc(source);
        let hearth = types(source);
        match (&gcc, &hearth) {
            (Ok(()), Ok(())) => {}
            (Err(compiler), Err(found)) => eprintln!("both reject {source}\n  gcc: {compiler}\n  hearth: {found}"),
            _ => disagreements.push(format!("{source}\n  gcc: {gcc:?}\n  hearth: {hearth:?}")),
        }
    }
    assert!(disagreements.is_empty(), "{}", disagreements.join("\n"));
}
