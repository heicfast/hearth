//! A second reading of the binding pass: the cases an independent implementation of
//! the pass got wrong before GCC corrected it, each stated here against this one. The
//! values are GCC's, taken the way `bind.rs` takes them; the rejections are GCC 14.2's
//! errors, taken with `-std=gnu99 -fsyntax-only`.

use std::process::Command;

use hearth_abi::bind::SymbolKind;
use hearth_abi::pp::expand::name_hash;
use hearth_abi::types::{Member, Type, TypeKind};
use hearth_frontend::bind::Bound;
use hearth_frontend::declare::{Unit, read};
use hearth_frontend::index;
use hearth_frontend::pp::{self, MemoryHeaders};

fn bind(source: &'static str) -> (Unit<'static>, Bound) {
    let mut files = std::collections::HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    let (expansion, walk) = pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .expect("the unit preprocesses");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [_] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let found = index::model(tokens);
    assert_eq!(found.status, 0, "{source}");
    let mut unit = read(tokens, &found, sources, arena);
    assert!(unit.records.errors.is_empty(), "{source}: {:?}", unit.records.errors);
    let bound = hearth_frontend::bind::bind(&mut unit);
    (unit, bound)
}

fn clean(source: &'static str) -> Unit<'static> {
    let (unit, bound) = bind(source);
    assert!(bound.errors.is_empty(), "{source}: {:?}", bound.errors);
    unit
}

/// A directory of this run's own, for a program written for GCC.
fn scratch() -> std::path::PathBuf {
    static CHECKS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let check = CHECKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("hearth-review-{}-{check}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the check directory");
    dir
}

fn rejected(source: &'static str) -> Vec<String> {
    let dir = scratch();
    std::fs::create_dir_all(&dir).expect("the check directory");
    let file = dir.join("unit.c");
    std::fs::write(&file, source).expect("the check file");
    let gcc = Command::new("gcc").args(["-std=gnu99", "-fsyntax-only"]).arg(&file).output().expect("gcc runs");
    let _ = std::fs::remove_dir_all(&dir);
    String::from_utf8_lossy(&gcc.stderr)
        .lines()
        .filter(|line| line.contains("error:"))
        .map(|line| line.trim().to_owned())
        .collect()
}

/// The type `ty` with its qualifiers taken off, and those qualifiers.
fn bare<'a>(unit: &'a Unit<'_>, mut ty: u32) -> (u8, &'a Type) {
    let mut qualifiers = 0;
    while unit.types[ty as usize].kind == TypeKind::Qualified {
        qualifiers |= unit.types[ty as usize].qualifiers;
        ty = unit.types[ty as usize].target;
    }
    (qualifiers, &unit.types[ty as usize])
}

fn symbol<'a>(unit: &'a Unit<'_>, spelled: &str) -> &'a hearth_abi::bind::Symbol {
    let at = *unit.symbol_at.get(&name_hash(spelled.as_bytes())).unwrap_or_else(|| panic!("{spelled} is bound"));
    &unit.symbols[at as usize]
}

fn members<'a>(unit: &'a Unit<'_>, ty: u32) -> &'a [Member] {
    let record = unit.types[ty as usize];
    &unit.members[record.record as usize..(record.record + record.record_len) as usize]
}

#[test]
fn a_pointers_qualifiers_qualify_the_pointer() {
    // `int * const p`: a constant pointer to `int`, not a pointer to constant `int`.
    let unit = clean("int * const p; const char * const cp; volatile int * volatile vp;\n");
    let (qualifiers, pointer) = bare(&unit, symbol(&unit, "p").ty);
    assert_eq!((qualifiers, pointer.kind), (hearth_abi::types::QUAL_CONST, TypeKind::Pointer));
    let (_, pointee) = bare(&unit, pointer.target);
    assert_eq!((pointee.kind, pointee.qualifiers), (TypeKind::Int, 0));
    let (qualifiers, pointer) = bare(&unit, symbol(&unit, "cp").ty);
    assert_eq!(qualifiers, hearth_abi::types::QUAL_CONST);
    let (pointee_qualifiers, pointee) = bare(&unit, pointer.target);
    assert_eq!((pointee_qualifiers, pointee.kind), (hearth_abi::types::QUAL_CONST, TypeKind::Char));
    let (qualifiers, pointer) = bare(&unit, symbol(&unit, "vp").ty);
    assert_eq!((qualifiers, pointer.kind), (hearth_abi::types::QUAL_VOLATILE, TypeKind::Pointer));
    let (_, pointee) = bare(&unit, pointer.target);
    assert_eq!((pointee.kind, pointee.qualifiers), (TypeKind::Int, 0));
    // A typedef of a pointer, qualified: the qualifier is the pointer's.
    let unit = clean("typedef char *String; const String s; typedef const char *CStr; volatile CStr q;\n");
    let (qualifiers, pointer) = bare(&unit, symbol(&unit, "s").ty);
    assert_eq!((qualifiers, pointer.kind), (hearth_abi::types::QUAL_CONST, TypeKind::Pointer));
    let (_, pointee) = bare(&unit, pointer.target);
    assert_eq!((pointee.kind, pointee.qualifiers), (TypeKind::Char, 0));
    let (qualifiers, pointer) = bare(&unit, symbol(&unit, "q").ty);
    assert_eq!((qualifiers, pointer.kind), (hearth_abi::types::QUAL_VOLATILE, TypeKind::Pointer));
    let (pointee_qualifiers, _) = bare(&unit, pointer.target);
    assert_eq!(pointee_qualifiers, hearth_abi::types::QUAL_CONST);
}

#[test]
fn a_qualified_type_takes_its_size_through_its_target() {
    // A qualified record made while its structure was incomplete has the structure's
    // size once the structure is defined.
    let unit = clean("struct S; const struct S *before; struct S { char a; double b; }; const struct S after;\n");
    let pointer = unit.types[symbol(&unit, "before").ty as usize];
    let (_, pointee) = bare(&unit, pointer.target);
    assert_eq!(pointee.size, 16);
    let after = unit.types[symbol(&unit, "after").ty as usize];
    assert_eq!(after.size, 16);
}

#[test]
fn repeated_declarations_follow_gcc() {
    // GCC accepts each of these.
    for source in [
        "int f(); int f(int a);\n",
        "static int s; extern int s;\n",
        "extern int a[]; int a[3];\n",
        "typedef int T; typedef int T;\n",
        "int g(void); int g();\n",
        "int x = 1; extern int x;\n",
        "int y; extern int y;\n",
        "extern int z; int z = 1;\n",
    ] {
        assert!(rejected(source).is_empty(), "GCC rejects {source:?}; this review's premise is wrong");
        clean(source);
    }
    // GCC rejects each of these, and the pass reports the declaration.
    for (source, expected) in [
        ("extern int e; static int e;\n", "static declaration"),
        ("int x = 1; int x = 2;\n", "redefinition"),
        ("typedef int T; typedef long T;\n", "conflicting types"),
        ("int x; long x;\n", "conflicting types"),
        ("const int x; int x;\n", "conflicting type qualifiers"),
        ("int *p; const int *p;\n", "conflicting types"),
        ("int x; void x(void);\n", "redeclared as different kind of symbol"),
        ("enum E { A }; int A;\n", "redeclared as different kind of symbol"),
        ("int f(void, int);\n", "must be the only parameter"),
        ("int f(void) { return 1; } int f(void) { return 2; }\n", "redefinition"),
    ] {
        let gcc = rejected(source);
        assert!(
            gcc.iter().any(|line| line.contains(expected)),
            "GCC does not reject {source:?} as {expected:?}: {gcc:?}"
        );
        let (_, bound) = bind(source);
        assert!(!bound.errors.is_empty(), "{source:?}: the pass accepted what GCC rejects");
    }
}

#[test]
fn anonymous_members_and_flexible_arrays_lay_out_as_gcc_lays_them() {
    let unit = clean(
        "struct Anon { int a; struct { int b; int c; }; union { int d; float f; }; };\nstruct Arrays { char a[3]; int b[2][3]; short c[]; };\nstruct F { char a; long long b[]; };\n",
    );
    let anon = unit.tags[&name_hash(b"Anon")];
    assert_eq!((unit.types[anon as usize].size, unit.types[anon as usize].align), (16, 4));
    assert_eq!(members(&unit, anon).len(), 3);
    let arrays = unit.tags[&name_hash(b"Arrays")];
    assert_eq!((unit.types[arrays as usize].size, unit.types[arrays as usize].align), (28, 4));
    assert_eq!(members(&unit, arrays)[2].offset, 28);
    let f = unit.tags[&name_hash(b"F")];
    assert_eq!((unit.types[f as usize].size, unit.types[f as usize].align), (8, 8));
    // Not last, or the only member: errors.
    assert!(!bind("struct G { int a[]; int b; };\n").1.errors.is_empty());
    assert!(!bind("struct E { int a[]; };\n").1.errors.is_empty());
}

#[test]
fn a_parameter_who_is_a_function_pointer_keeps_its_parameters_to_itself() {
    let unit = clean("int f(int (*cb)(void *, int), char **argv, int (*g)(void));\n");
    let f = unit.types[symbol(&unit, "f").ty as usize];
    assert_eq!(f.kind, TypeKind::Function);
    assert_eq!(f.record_len, 3);
    let params: Vec<Type> = unit.params[f.record as usize..(f.record + f.record_len) as usize]
        .iter()
        .map(|p| unit.types[p.ty as usize])
        .collect();
    assert!(params.iter().all(|p| p.kind == TypeKind::Pointer));
    // The callback's function type takes two parameters, `g`'s none.
    let cb = unit.types[params[0].target as usize];
    assert_eq!((cb.kind, cb.record_len), (TypeKind::Function, 2));
    let g = unit.types[params[2].target as usize];
    assert_eq!(
        (g.kind, g.record_len, g.count & hearth_abi::types::PROTOTYPED),
        (TypeKind::Function, 0, hearth_abi::types::PROTOTYPED)
    );
    // A parameter's array of unknown bound is a pointer.
    let unit = clean("int h(double loadavg[], int n);\n");
    let h = unit.types[symbol(&unit, "h").ty as usize];
    let first = unit.types[unit.params[h.record as usize].ty as usize];
    assert_eq!((first.kind, unit.types[first.target as usize].kind), (TypeKind::Pointer, TypeKind::Double));
}

#[test]
fn bit_fields_occupy_the_bits_gcc_gives_them() {
    // GCC: the structure zeroed, each field set to all ones, the set bits scanned.
    let unit =
        clean("struct Bit { unsigned a : 3; unsigned : 0; unsigned b : 5; int c : 20; char d; unsigned e : 9; };\n");
    let bit = unit.tags[&name_hash(b"Bit")];
    let mut program = std::string::String::from(
        "#include <stdio.h>\n#include <string.h>\nstruct Bit { unsigned a : 3; unsigned : 0; unsigned b : 5; int c : 20; char d; unsigned e : 9; };\nint main(void) {\n",
    );
    for name in ["a", "b", "c", "e"] {
        program.push_str(&format!("{{ struct Bit probe; memset(&probe, 0, sizeof probe); probe.{name} = ~0; for (size_t i = 0; i < sizeof probe; i++) for (int j = 0; j < 8; j++) if (((unsigned char *)&probe)[i] >> j & 1) printf(\"%zu.%d \", i, j); printf(\"\\n\"); }}\n"));
    }
    program.push_str("printf(\"%zu %zu\\n\", sizeof(struct Bit), _Alignof(struct Bit)); return 0; }\n");
    let dir = scratch();
    let source = dir.join("bits.c");
    let binary = dir.join("bits");
    std::fs::write(&source, program).expect("the probe");
    let gcc = Command::new("gcc").arg("-std=gnu99").arg(&source).arg("-o").arg(&binary).output().expect("gcc runs");
    assert!(gcc.status.success(), "{}", String::from_utf8_lossy(&gcc.stderr));
    let ran = Command::new(&binary).output().expect("the probe runs");
    let _ = std::fs::remove_dir_all(&dir);
    let lines: Vec<Vec<String>> = String::from_utf8_lossy(&ran.stdout)
        .lines()
        .map(|line| line.split_whitespace().map(str::to_owned).collect())
        .collect();
    let fields: Vec<&Member> = members(&unit, bit).iter().filter(|m| m.bit_width != 0).collect();
    assert_eq!(fields.len(), 4);
    for (field, placed) in fields.iter().zip(&lines[..4]) {
        let first = placed[0]
            .split_once('.')
            .map(|(byte, bit)| (byte.parse::<u32>().unwrap(), bit.parse::<u32>().unwrap()))
            .unwrap();
        assert_eq!((field.offset, u32::from(field.bit_offset)), first, "a field begins where GCC's does");
        assert_eq!(placed.len(), field.bit_width as usize, "a field is as wide as declared");
    }
    let size: Vec<&str> = lines[4].iter().map(String::as_str).collect();
    assert_eq!(
        (unit.types[bit as usize].size, unit.types[bit as usize].align),
        (size[0].parse().unwrap(), size[1].parse().unwrap())
    );
}

#[test]
fn an_empty_parameter_list_is_no_prototype() {
    // `int f()` declares a function whose parameters are not declared: compatible with
    // a prototype, and itself not one.
    let unit = clean("int f(); int g(void);\n");
    let f = unit.types[symbol(&unit, "f").ty as usize];
    assert_eq!(f.count & hearth_abi::types::PROTOTYPED, 0);
    let g = unit.types[symbol(&unit, "g").ty as usize];
    assert_eq!(g.count & hearth_abi::types::PROTOTYPED, hearth_abi::types::PROTOTYPED);
}

#[test]
fn an_enumerations_width_follows_its_values() {
    let unit =
        clean("enum Color { RED, GREEN = 5 }; enum Wide { BIG = 4000000000u }; enum Long { HUGE = 1ULL << 40 };\n");
    for (tag, size) in [("Color", 4), ("Wide", 4), ("Long", 8)] {
        let ty = unit.tags[&name_hash(tag.as_bytes())];
        assert_eq!(unit.types[ty as usize].size, size, "{tag}");
    }
    assert_eq!(symbol(&unit, "GREEN").kind, SymbolKind::Enumerator);
    assert_eq!(symbol(&unit, "GREEN").value, 5);
    assert_eq!(symbol(&unit, "HUGE").value, 1 << 40);
}
