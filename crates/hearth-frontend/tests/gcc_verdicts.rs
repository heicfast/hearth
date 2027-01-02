//! The constructs GCC accepts are the ones Hearth types, and the ones GCC rejects are
//! the ones Hearth reports: each unit is compiled by GCC and typed by Hearth, and the
//! two verdicts must agree. GCC compiles to assembly, which judges its own rules and
//! not the assembler's on a template.
//!
//! For `asm` statements, the rules as these units measure them: an output is an lvalue
//! that is not read-only and its constraint begins with `=` or `+` and has it once; an
//! input is a value, or an lvalue when every alternative of its constraint is memory,
//! and its constraint has neither marker; the
//! symbolic names are the operands' once each and the template's references among them;
//! the labels are the function's, once each; a `goto` has its four colons, and GCC 14
//! lets it have outputs. The constraints' classes and the clobbers' names are the
//! emitter's to judge, as they are GCC's backend's, which compiles to assembly. For
//! `va_arg`: the list is of the type `__builtin_va_list` names or a pointer to its
//! element, and the type is complete. For variably modified types, the units are the
//! constructs of C11 6.7.6.2 that GCC judges one way or another.

use std::collections::HashMap;
use std::process::Command;

use hearth_abi::bind::Tables;
use hearth_abi::pp::expand::PpToken;
use hearth_frontend::bind::bind;
use hearth_frontend::declare::read;
use hearth_frontend::pp::{self, MemoryHeaders};

/// The units, each a function definition. A unit GCC rejects is one with a fault in its
/// `asm` statement, or one GCC names a fault in that Hearth reports too.
const UNITS: [&str; 63] = [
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
    "int f(void) { asm goto(\"\"); return 0; }",
    "int f(void) { asm goto(\"\" : : : : ); return 0; }",
    "int f(void) { int x; asm(\"\" : \"=r,=m\"(x)); return x; }",
    "int f(void) { int x; asm(\"\" : \"=+r\"(x)); return x; }",
    "int f(void) { int x; asm(\"\" : \"+r,+r\"(x)); return x; }",
    "int f(void) { int x; asm(\"\" : \"=r\"(x) : \"r=,r\"(x)); return x; }",
    "int f(void) { int x; asm goto(\"\" : \"=r\"(x) : [lab]\"r\"(x) : : lab); lab: return x; }",
    "int f(void) { int x; asm goto(\"\" : : : : lab, lab); lab: return x; }",
    "int f(void) { int x; asm goto(\"\" : \"=r\"(x) : \"r\"(x) : \"cc\" : lab); lab: return x; }",
    "int f(void) { int x; asm(\"\" : \"+r,=r\"(x)); return x; }",
    "int f(void) { int x; asm goto(\"\" : [lab]\"+r\"(x) : : : lab); lab: return x; }",
    "int f(void) { int x; asm goto(\"\" : : : : lab); { { lab: return x; } } }",
    "int f(void) { int x; asm(\"\" : \"=r\"(x) : \"0\"(x)); return x; }",
    "int f(void) { int x; asm(\"\" : \"=r\"(x) : : \"rsp\", \"esp\"); return x; }",
    "int f(void) { int x; asm(\"\" : \"=r\"(x) : : \"rax\", \"rbx\", \"xmm0\", \"mm0\", \"r8\", \"r15\", \"flags\"); return x; }",
    "int f(void) { int x; asm(\"\" : \"=r\"(x) : : \"cc\", \"cc\", \"memory\", \"memory\"); return x; }",
    "int f(void) { int x; asm(\"\" : \"=r,m\"(x) : \"r,m\"(x)); return x; }",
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
/// A warning is not a verdict: a version of GCC may make an error of what another
/// warns about.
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

/// The units with variably modified types. A variably modified member of a structure,
/// which GCC accepts as an extension, is not among them: Hearth lays a structure's
/// members out where the structure is defined, and reports the bound as not constant.
const VLA_UNITS: [&str; 22] = [
    "int f(int n) { int a[n]; return a[0]; }",
    "int f(int n) { int a[n] = { 1 }; return a[0]; }",
    "int f(int n) { int a[n] = {}; return a[0]; }",
    "int f(int n) { static int a[n]; return 0; }",
    "int f(int n) { extern int a[n]; return 0; }",
    "int f(int n) { static int (*p)[n]; return p != 0; }",
    "int f(int n) { int a[n]; return (int)sizeof a; }",
    "int f(int n) { return (int)sizeof(int[n]); }",
    "int f(int n) { return (int)_Alignof(int[n]); }",
    "int f(int n) { int a[n]; int b[sizeof a]; return b[0] + a[0]; }",
    "int f(int n) { int a[void]; return 0; }",
    "int f(int n) { int a[1.5]; return 0; }",
    "int f(int n) { int a[n++]; return (int)sizeof a; }",
    "int f(int n) { int a[n][m]; return 0; }",
    "int f(int n) { int a[-1]; return 0; }",
    "int f(int n) { int a[n]; a = 0; return 0; }",
    "int f(int n) { int a[n]; int (*p)[n] = &a; return (*p)[0]; }",
    "int f(int n) { int a[n]; typedef int T[n]; return (int)sizeof(T); }",
    "typedef int T[n]; int f(int n) { return 0; }",
    "int f(int n) { int a[n]; switch (n) { case (int)sizeof a: return 1; } return 0; }",
    "void f(int n, int a[n]);",
    "void f(int n, int (*p)[n]) { p = 0; }",
];

#[test]
fn gcc_and_hearth_agree_on_variably_modified_types() {
    let mut disagreements = Vec::new();
    for source in VLA_UNITS {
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

/// The units with `__builtin_va_arg`. The type a `va_arg` is given may be one that the
/// default argument promotions change, as `char` or `float` are: GCC warns, and a
/// warning is not a verdict.
const VA_ARG_UNITS: [&str; 12] = [
    "typedef __builtin_va_list va_list; int f(void) { va_list ap; return __builtin_va_arg(ap, int); }",
    "typedef __builtin_va_list va_list; int f(void) { va_list ap; return __builtin_va_arg(ap, char); }",
    "typedef __builtin_va_list va_list; int f(void) { va_list ap; return __builtin_va_arg(ap, float); }",
    "typedef __builtin_va_list va_list; struct S { int a; }; int f(void) { va_list ap; struct S s = __builtin_va_arg(ap, struct S); return s.a; }",
    "typedef __builtin_va_list va_list; int f(void) { va_list ap; return __builtin_va_arg(ap + 0, int); }",
    "typedef __builtin_va_list va_list; int f(void) { va_list ap; int *p = __builtin_va_arg(ap, int *); return *p; }",
    "typedef __builtin_va_list va_list; int f(void) { va_list ap; return __builtin_va_arg(ap, const int); }",
    "typedef __builtin_va_list va_list; int f(void) { int x; return __builtin_va_arg(x, int); }",
    "typedef __builtin_va_list va_list; int f(void) { va_list ap; void *v = ap; return __builtin_va_arg(v, int); }",
    "typedef __builtin_va_list va_list; struct S; int f(void) { va_list ap; return __builtin_va_arg(ap, struct S); }",
    "typedef __builtin_va_list va_list; int f(void) { va_list ap; return __builtin_va_arg(ap, void); }",
    "typedef __builtin_va_list va_list; int f(void) { va_list ap; char *c = __builtin_va_arg(ap, char *); return c != 0; }",
];

#[test]
fn gcc_and_hearth_agree_on_va_arg() {
    let mut disagreements = Vec::new();
    for source in VA_ARG_UNITS {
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
