//! The binding pass on the host: what the types, layouts and names of small units come
//! to, each checked against GCC by generated static assertions; and, when
//! `HEARTH_SQLITE` names the SQLite amalgamation, every size, offset and enumerator
//! value of the unit against GCC's.

use std::process::Command;

use hearth_abi::bind::{BindErrorKind, NO_BODY, SymbolKind, Tables};
use hearth_abi::pp::expand::name_hash;
use hearth_abi::types::{
    INCOMPLETE, Member, NO_NAME, NO_TYPE, PROTOTYPED, QUAL_ATOMIC, QUAL_CONST, QUAL_RESTRICT, QUAL_VOLATILE, Type,
    TypeKind, VARIADIC,
};
use hearth_frontend::bind::Bound;
use hearth_frontend::declare::{Unit, read};
use hearth_frontend::index;
use hearth_frontend::pp::{self, MemoryHeaders};

/// The unit of `source`, read and bound; every declaration must read.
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
    assert_eq!(found.status, 0, "{}", source);
    let mut unit = read(tokens, &found, sources, arena);
    assert!(unit.records.errors.is_empty(), "{source}: {:?}", unit.records.errors);
    let bound = hearth_frontend::bind::bind(&mut unit);
    (unit, bound)
}

/// The unit of `source`, read and bound without an error, and the types of its
/// declarators.
fn clean(source: &'static str) -> (Unit<'static>, Vec<Type>) {
    let (unit, bound) = bind(source);
    assert!(bound.errors.is_empty(), "{source}: {:?}", bound.errors);
    let types = bound.declared.iter().map(|&ty| unit.ty(ty)).collect();
    (unit, types)
}

/// A name of the unit as first written, or [`None`] for one GCC defined before the
/// unit's first token.
fn text(unit: &Unit<'_>, name: u64) -> Option<String> {
    unit.spellings.get(&name).map(|spelled| String::from_utf8_lossy(spelled).into_owned())
}

/// The type bound for the name `spelled`.
fn named<'a>(unit: &'a Unit<'_>, spelled: &str) -> &'a Type {
    let symbol = unit.symbol(name_hash(spelled.as_bytes())).unwrap_or_else(|| panic!("{spelled} is bound"));
    &unit.types[symbol.ty as usize]
}

/// The structure, union or enumeration type the tag `spelled` names.
fn record_of(unit: &Unit<'_>, spelled: &str) -> Type {
    unit.types[unit.tags[&name_hash(spelled.as_bytes())] as usize]
}

/// The members of the structure, union or enumeration type `ty`.
fn members<'a>(unit: &'a Unit<'_>, ty: &Type) -> &'a [Member] {
    &unit.members[ty.record as usize..(ty.record + ty.record_len) as usize]
}

/// Declarations of every size, offset and enumerator's value the unit bound, as GCC
/// checks them with static assertions.
fn assertions(unit: &Unit<'_>) -> String {
    let mut out = String::new();
    // A tag declared and never defined names an incomplete type, of no size to check.
    let record = |out: &mut String, spelled: &str, ty: &Type| {
        if ty.record_len == 0 {
            return;
        }
        out.push_str(&format!("_Static_assert(sizeof({spelled}) == {}, \"size of {spelled}\");\n", ty.size));
        for member in members(unit, ty) {
            // A bit-field has no address, and an anonymous member no name.
            if member.name == NO_NAME || member.bit_width != 0 || member.bit_offset == hearth_abi::types::BIT_FIELD {
                continue;
            }
            if let Some(name) = text(unit, member.name) {
                out.push_str(&format!(
                    "_Static_assert(offsetof({spelled}, {name}) == {}, \"offset of {name} in {spelled}\");\n",
                    member.offset
                ));
            }
        }
    };
    for (&tag, &ty) in &unit.tags {
        let ty = &unit.types[ty as usize];
        let spelled = text(unit, tag).expect("a tag is written in the unit");
        match ty.kind {
            TypeKind::Struct => record(&mut out, &format!("struct {spelled}"), ty),
            TypeKind::Union => record(&mut out, &format!("union {spelled}"), ty),
            TypeKind::Enum if ty.record_len != 0 => out.push_str(&format!(
                "_Static_assert(sizeof(enum {spelled}) == {}, \"size of enum {spelled}\");\n",
                ty.size
            )),
            _ => {}
        }
    }
    for (&name, &ty) in &unit.typedef_types {
        let mut ty = ty;
        while unit.types[ty as usize].kind == TypeKind::Qualified {
            ty = unit.types[ty as usize].target;
        }
        let ty = &unit.types[ty as usize];
        // A type GCC defined before the unit is checked by its own test.
        if let Some(spelled) = text(unit, name) {
            if matches!(ty.kind, TypeKind::Struct | TypeKind::Union) {
                record(&mut out, &spelled, ty);
            } else if ty.size != 0 {
                out.push_str(&format!("_Static_assert(sizeof({spelled}) == {}, \"size of {spelled}\");\n", ty.size));
            }
        }
    }
    for symbol in &unit.symbols {
        let ty = &unit.types[symbol.ty as usize];
        if let Some(spelled) = text(unit, symbol.name) {
            match symbol.kind {
                SymbolKind::Enumerator => out.push_str(&format!(
                    "_Static_assert((unsigned long long){spelled} == {}ull, \"value of {spelled}\");\n",
                    symbol.value
                )),
                SymbolKind::Object if ty.size != 0 => {
                    out.push_str(&format!("_Static_assert(sizeof({spelled}) == {}, \"size of {spelled}\");\n", ty.size))
                }
                _ => {}
            }
        }
    }
    out
}

/// Whether GCC accepts `source` followed by the assertions the unit's bindings give.
fn gcc_agrees(source: &'static str) {
    let (unit, bound) = bind(source);
    assert!(bound.errors.is_empty(), "{source}: {:?}", bound.errors);
    let assertions = assertions(&unit);
    static CHECKS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let check = CHECKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("hearth-check-{}-{check}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the check directory");
    let file = dir.join("unit.c");
    std::fs::write(&file, format!("{source}\n#include <stddef.h>\n{assertions}")).expect("the check file");
    let gcc = Command::new("gcc").args(["-std=gnu99", "-fsyntax-only"]).arg(&file).output().expect("gcc runs");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        gcc.status.success(),
        "{source}\nGCC rejects Hearth's sizes, offsets and values:\n{assertions}\n{}",
        String::from_utf8_lossy(&gcc.stderr)
    );
}

#[test]
fn the_basic_types_and_their_derived_types_size_as_gcc_sizes_them() {
    let source = "char c; signed char sc; unsigned char uc; short s; unsigned short us; int i; unsigned u; long l;\n\
                  unsigned long ul; long long ll; unsigned long long ull; float f; double d; long double ld; _Bool b;\n\
                  __int128 i128; unsigned __int128 u128;\n\
                  int *p; int **pp; const char *cp; char *const * const volatile restrict rpc;\n\
                  int a[7]; int m[3][5]; char s4[4]; extern char x[]; char e[0];\n\
                  int (*pa)[5]; int (*pf)(int, char *); int (*pfv)(void); void (*pv)(...);\n";
    let (unit, types) = clean(source);
    let sizes: Vec<(u64, u32)> = types.iter().map(|ty| (ty.size, ty.align)).collect();
    assert_eq!(
        sizes,
        [
            (1, 1),
            (1, 1),
            (1, 1),
            (2, 2),
            (2, 2),
            (4, 4),
            (4, 4),
            (8, 8),
            (8, 8),
            (8, 8),
            (8, 8),
            (4, 4),
            (8, 8),
            (16, 16),
            (1, 1),
            (16, 16),
            (16, 16),
            (8, 8),
            (8, 8),
            (8, 8),
            (8, 8),
            (28, 4),
            (60, 4),
            (4, 1),
            (0, 1),
            (0, 1),
            (8, 8),
            (8, 8),
            (8, 8),
            (8, 8),
        ]
    );
    assert_eq!(types[15], Type::BASICS[TypeKind::Int128 as usize]);
    // `const char *`: the pointer points at a const-qualified `char`.
    let pointee = &unit.types[types[19].target as usize];
    assert_eq!(
        (pointee.kind, pointee.qualifiers, unit.types[pointee.target as usize].kind),
        (TypeKind::Qualified, QUAL_CONST, TypeKind::Char)
    );
    // `char *const * const volatile restrict`: a qualified pointer to a const pointer
    // to `char`. A qualifier on a pointer qualifies the pointer type.
    let (outer, inner) = (&types[20], &unit.types[types[20].target as usize]);
    assert_eq!(
        (outer.kind, outer.qualifiers, inner.kind),
        (TypeKind::Qualified, QUAL_CONST | QUAL_VOLATILE | QUAL_RESTRICT, TypeKind::Pointer)
    );
    let constant = &unit.types[inner.target as usize];
    assert_eq!((constant.kind, constant.qualifiers), (TypeKind::Qualified, QUAL_CONST));
    assert_eq!(unit.types[constant.target as usize].kind, TypeKind::Pointer);
    // `extern char x[]` is an array of unknown size; `char e[0]` one of no size.
    assert_eq!((types[24].count, types[25].count, types[25].size), (INCOMPLETE, 0, 0));
    // The pointer to the array points at `int[5]`.
    let element = &unit.types[types[26].target as usize];
    assert_eq!((element.kind, element.count, element.size), (TypeKind::Array, 5, 20));
    // The function types: prototyped, with two parameters; with none; and variadic.
    let functions: Vec<Type> = types[27..].iter().map(|ty| unit.types[ty.target as usize]).collect();
    let flags: Vec<(u32, u32)> = functions.iter().map(|ty| (ty.count, ty.record_len)).collect();
    assert_eq!(flags, [(PROTOTYPED, 2), (PROTOTYPED, 0), (VARIADIC, 0)]);
    let parameters: Vec<TypeKind> = unit.params
        [functions[0].record as usize..(functions[0].record + functions[0].record_len) as usize]
        .iter()
        .map(|param| unit.types[param.ty as usize].kind)
        .collect();
    assert_eq!(parameters, [TypeKind::Int, TypeKind::Pointer]);
    gcc_agrees("extern char x[];\nchar e[0];\nint a[7]; int m[3][5];\nint (*pf)(int, char *);\n");
}

#[test]
fn structures_and_unions_lay_out_as_gcc_lays_them_out() {
    let source = "struct S { char a; int b; short c; long d; char e; };\n\
                  struct T { char a; int b : 3; unsigned : 0; int c : 5; };\n\
                  union U { char a[5]; int b; double c; };\n\
                  struct V { struct S s; union U u; char t; };\n\
                  struct W { char a; int : 3; char b; };\n\
                  struct X { long long a : 33; int b; };\n\
                  struct Y { char a; struct { int b; char c; }; char d; };\n\
                  struct Z { char a; union { int b; char c[4]; } u; };\n\
                  struct F { int n; char data[]; };\n\
                  struct G { int n; char data[0]; };\n\
                  struct H { char a; long long b; } __attribute__((packed));\n\
                  struct I { char a; } __attribute__((aligned(32)));\n\
                  struct __attribute__((packed)) J { char a; int b; };\n\
                  struct K { char a; int b __attribute__((aligned(16))); };\n\
                  struct L { char a; int b __attribute__((packed)); short c; };\n\
                  struct M { char a; _Alignas(8) int b; };\n\
                  struct N { _Alignas(16) char a; char b; };\n\
                  typedef struct { char a; short b; } TD, *PTD;\n\
                  typedef int IA[4];\n";
    let (unit, _) = clean(source);
    let size = |spelled: &str| record_of(&unit, spelled).size;
    let offsets = |spelled: &str| -> Vec<u32> {
        members(&unit, &record_of(&unit, spelled)).iter().map(|member| member.offset).collect()
    };
    assert_eq!((size("S"), size("T"), size("U"), size("V"), size("W")), (32, 8, 8, 48, 3));
    assert_eq!((size("X"), size("Y"), size("Z"), size("F"), size("G")), (16, 16, 8, 4, 4));
    assert_eq!((size("H"), size("I"), size("J")), (9, 32, 5));
    assert_eq!(record_of(&unit, "I").align, 32);
    // A member's own attributes: `aligned` raises its place and the structure's
    // alignment; `packed` on one member leaves the others aligned; `_Alignas` as
    // `aligned`.
    assert_eq!((size("K"), offsets("K")[1], record_of(&unit, "K").align), (32, 16, 16));
    assert_eq!((size("L"), offsets("L")[1], offsets("L")[2], record_of(&unit, "L").align), (8, 1, 6, 2));
    assert_eq!((size("M"), offsets("M")[1]), (16, 8));
    assert_eq!(size("N"), 16);
    assert_eq!((named(&unit, "TD").size, named(&unit, "IA").size), (4, 16));
    assert_eq!(offsets("S"), [0, 4, 8, 16, 24]);
    assert_eq!(offsets("V"), [0, 32, 40]);
    assert_eq!(offsets("H"), [0, 1]);
    // The bit-fields of T: `b` follows `a` in the first unit; the unnamed field of
    // width zero ends it; `c` starts the second.
    assert_eq!(offsets("T"), [0, 1, 0, 4]);
    let fields: Vec<(u32, u8, u8)> = members(&unit, &record_of(&unit, "T"))
        .iter()
        .map(|member| (member.offset, member.bit_offset, member.bit_width))
        .collect();
    assert_eq!(fields, [(0, 0, 0), (1, 0, 3), (0, 0, 0), (4, 0, 5)]);
    // The anonymous structure of Y is a member of no name, laid out at its offset.
    let anonymous = &members(&unit, &record_of(&unit, "Y"))[1];
    assert_eq!((anonymous.name, anonymous.offset, unit.types[anonymous.ty as usize].size), (NO_NAME, 4, 8));
    // `PTD` points at the typedef'd structure.
    let ptd = named(&unit, "PTD");
    assert_eq!(unit.types[ptd.target as usize].size, 4);
    gcc_agrees(source);
}

#[test]
fn the_mode_attribute_gives_a_type_its_width() {
    let source = "typedef int word __attribute__((mode(__word__)));\n\
                  typedef unsigned int uword __attribute__((mode(DI)));\n\
                  typedef int qi __attribute__((mode(QI)));\n\
                  typedef char cs __attribute__((mode(SI)));\n\
                  short sh __attribute__((mode(DI)));\n\
                  unsigned long long ti __attribute__((__mode__(__TI__)));\n\
                  _Alignas(32) char buffer[4];\n\
                  char c2 __attribute__((aligned(64)));\n\
                  int plain;\n";
    let (unit, types) = clean(source);
    let kinds: Vec<(TypeKind, u64)> = types.iter().map(|ty| (ty.kind, ty.size)).collect();
    assert_eq!(
        kinds,
        [
            (TypeKind::Long, 8),
            (TypeKind::ULong, 8),
            (TypeKind::SChar, 1),
            (TypeKind::Int, 4),
            (TypeKind::Long, 8),
            (TypeKind::UInt128, 16),
            (TypeKind::Array, 4),
            (TypeKind::Char, 1),
            (TypeKind::Int, 4),
        ]
    );
    // An object's alignment is its type's, raised by `_Alignas` or `aligned`.
    let align = |spelled: &str| unit.symbol(name_hash(spelled.as_bytes())).expect("the object").align;
    assert_eq!((align("buffer"), align("c2"), align("plain")), (32, 64, 4));
    let (_, bound) = bind("int v __attribute__((vector_size(16)));\n");
    assert_eq!(bound.errors[0].kind, BindErrorKind::Unsupported("vector_size"));
    let (_, bound) = bind("double d __attribute__((mode(DI)));\n");
    assert_eq!(bound.errors[0].kind, BindErrorKind::Unsupported("mode on a type that is no integer"));
    let (_, bound) = bind("_Alignas(3) char c;\n");
    assert_eq!(bound.errors[0].kind, BindErrorKind::InvalidAlignment);
    gcc_agrees(
        "typedef int word __attribute__((mode(__word__)));\ntypedef unsigned int uword __attribute__((mode(DI)));\ntypedef int qi __attribute__((mode(QI)));\ntypedef char cs __attribute__((mode(SI)));\nshort sh __attribute__((mode(DI)));\nunsigned long long ti __attribute__((__mode__(__TI__)));\n",
    );
}

#[test]
fn enumerations_value_as_gcc_values_them() {
    let source = "enum E { A, B, C = 10, D, E2 = -3, F, G = D * 2 + 1 };\n\
                  enum Big { H = 2147483647, I = 2147483648, J };\n\
                  enum Neg { K = -2147483649, L };\n\
                  enum Small { M, N };\n";
    let (unit, _) = clean(source);
    let symbol = |spelled: &str| unit.symbol(name_hash(spelled.as_bytes())).expect("the enumerator");
    // The values as the type of each holds them.
    let value = |spelled: &str| match unit.types[symbol(spelled).ty as usize].kind {
        TypeKind::UInt => symbol(spelled).value,
        TypeKind::ULong => symbol(spelled).value,
        _ => symbol(spelled).value as i64 as u64,
    };
    assert_eq!(
        (value("A"), value("B"), value("C"), value("D"), value("E2"), value("F"), value("G")),
        (0, 1, 10, 11, (-3i64) as u64, (-2i64) as u64, 23)
    );
    assert_eq!(
        (value("H"), value("I"), value("J"), value("K"), value("L")),
        (2147483647, 2147483648, 2147483649, (-2147483649i64) as u64, (-2147483648i64) as u64)
    );
    // The type of each enumerator's value follows GCC: `int` when it holds the value.
    let kind = |spelled: &str| unit.types[symbol(spelled).ty as usize].kind;
    assert_eq!(
        (kind("A"), kind("I"), kind("K"), kind("L")),
        (TypeKind::Int, TypeKind::UInt, TypeKind::Long, TypeKind::Int)
    );
    // An enumeration's representation widens when its values need more than 32 bits.
    let size = |tag: &str| record_of(&unit, tag).size;
    assert_eq!((size("E"), size("Big"), size("Neg"), size("Small")), (4, 4, 8, 4));
    // The enumeration's record holds its enumerators in order.
    let e = record_of(&unit, "E");
    let enumerators: Vec<i64> = unit.enumerators[e.record as usize..(e.record + e.record_len) as usize]
        .iter()
        .map(|enumerator| enumerator.value)
        .collect();
    assert_eq!(enumerators, [0, 1, 10, 11, -3, -2, 23]);
    gcc_agrees(source);
}

#[test]
fn typedefs_and_qualifiers_follow_the_declarations() {
    let source = "typedef int myint, *pint, arr[4], (*fp)(int);\n\
                  typedef struct Pt { int x, y; } Point, *PPoint;\n\
                  typedef Point *PP;\n\
                  typedef const char *ccp;\n\
                  typedef char *const cp;\n\
                  myint m; pint p; arr a; Point pt; PPoint pp; PP pp2; ccp s; cp q;\n\
                  const myint cm; volatile Point vp;\n";
    let (unit, types) = clean(source);
    // The typedefs' types.
    assert_eq!(types[0], Type::BASICS[TypeKind::Int as usize]);
    assert_eq!(unit.types[types[1].target as usize], Type::BASICS[TypeKind::Int as usize]);
    assert_eq!((types[2].kind, types[2].count, types[2].size), (TypeKind::Array, 4, 16));
    assert_eq!(types[4], record_of(&unit, "Pt"));
    assert_eq!((types[5].kind, types[5].target), (TypeKind::Pointer, unit.tags[&name_hash(b"Pt")]));
    // `ccp` is a pointer to const char: the qualifier is the pointee's.
    assert_eq!(unit.types[types[7].target as usize].qualifiers, QUAL_CONST);
    // `cp` is a const pointer to char: the qualifier is the pointer type's.
    let (cp, target) = (&types[8], &unit.types[types[8].target as usize]);
    assert_eq!(
        (cp.kind, cp.qualifiers, target.kind, unit.types[target.target as usize].kind),
        (TypeKind::Qualified, QUAL_CONST, TypeKind::Pointer, TypeKind::Char)
    );
    // The objects declared, in order.
    let sizes: Vec<u64> = types[9..].iter().map(|ty| ty.size).collect();
    assert_eq!(sizes, [4, 8, 16, 8, 8, 8, 8, 8, 4, 8]);
    // A qualifier on a typedef's name qualifies the typedef's type as a whole.
    assert_eq!(
        (types[17].kind, types[17].qualifiers, unit.types[types[17].target as usize]),
        (TypeKind::Qualified, QUAL_CONST, Type::BASICS[TypeKind::Int as usize])
    );
    assert_eq!(
        (unit.types[types[18].target as usize], types[18].qualifiers, types[18].size),
        (record_of(&unit, "Pt"), QUAL_VOLATILE, 8)
    );
    gcc_agrees(source);
}

#[test]
fn functions_bind_their_parameters_and_prototypes() {
    let source = "int f();\nint g(void);\nint h(int a, char *b, ...);\nint (*fp)(int, ...);\n\
                  int k(int a[3], void (*cb)(void), int (*cb2)(int, int), char (*f2)(char **));\n\
                  typedef int CB(int);\nint with(CB *c);\n\
                  int later();\nint later(int x);\nstatic int defined(int x) { return x; }\n";
    let (unit, _) = clean(source);
    let function = |spelled: &str| *named(&unit, spelled);
    let (f, g, h) = (function("f"), function("g"), function("h"));
    assert_eq!((f.count, f.record_len), (0, 0));
    assert_eq!((g.count, g.record_len), (PROTOTYPED, 0));
    assert_eq!((h.count, h.record_len), (PROTOTYPED | VARIADIC, 2));
    let k = function("k");
    assert_eq!((k.count, k.record_len), (PROTOTYPED, 4));
    let parameters: Vec<Type> = unit.params[k.record as usize..(k.record + k.record_len) as usize]
        .iter()
        .map(|param| unit.types[param.ty as usize])
        .collect();
    // A parameter of array type is a pointer to its element; of function type, a pointer
    // to the function, whose own parameters stand after the outer function's.
    assert_eq!(
        (parameters[0].kind, unit.types[parameters[0].target as usize].kind),
        (TypeKind::Pointer, TypeKind::Int)
    );
    let callback = &unit.types[parameters[1].target as usize];
    assert_eq!((callback.kind, callback.record_len), (TypeKind::Function, 0));
    let callback2 = &unit.types[parameters[2].target as usize];
    assert_eq!((callback2.kind, callback2.record_len), (TypeKind::Function, 2));
    let f2 = &unit.types[parameters[3].target as usize];
    assert_eq!((unit.types[f2.target as usize].kind, f2.record_len), (TypeKind::Char, 1));
    let with = function("with");
    let passed = &unit.types[unit.params[with.record as usize].ty as usize];
    assert_eq!((passed.kind, unit.types[passed.target as usize].kind), (TypeKind::Pointer, TypeKind::Function));
    // A later prototype completes a declaration made without one; the name keeps its
    // first declaration and gains the definition.
    let later = unit.symbol(name_hash(b"later")).expect("later");
    let defined = unit.symbol(name_hash(b"defined")).expect("defined");
    assert_eq!((later.declaration, unit.types[later.ty as usize].record_len), (7, 1));
    assert_eq!(
        (defined.definition, defined.body != NO_BODY, defined.storage),
        (true, true, hearth_abi::declare::STATIC)
    );
    assert_eq!(unit.symbol(name_hash(b"fp")).expect("fp").kind, SymbolKind::Object);
    gcc_agrees(
        "int f();\nint g(void);\nint h(int a, char *b, ...);\nint (*fp)(int, ...);\ntypedef int CB(int);\nint with(CB *c);\n",
    );
}

#[test]
fn static_assertions_evaluate_with_the_names_bound_before() {
    let source = "_Static_assert(1 + 1 == 2, \"\");\n\
                  enum E { N = 4 };\n\
                  _Static_assert(N * 2 == 8, \"twice\");\n\
                  _Static_assert(sizeof(int [N]) == 16, \"an array of N\");\n\
                  _Static_assert(sizeof(struct S { char c; int a[N]; }) == 20, \"a structure in an assertion\");\n\
                  _Static_assert(sizeof(struct S) == 20, \"the structure is bound\");\n\
                  _Static_assert((1, 2) == 2, \"a parenthesized comma expression\");\n";
    let (_, bound) = bind(source);
    assert!(bound.errors.is_empty(), "{:?}", bound.errors);
    let (_, bound) = bind("_Static_assert(sizeof(int) == 3, \"three\");\n");
    assert_eq!(bound.errors.len(), 1);
    assert_eq!(bound.errors[0].kind, BindErrorKind::AssertionFailed);
    // An assertion whose condition names an enumerator bound later does not evaluate.
    let (_, bound) = bind("_Static_assert(LATER == 1, \"\");\nenum F { LATER = 1 };\n");
    assert!(matches!(bound.errors[0].kind, BindErrorKind::NotConstant(_)), "{:?}", bound.errors);
}

#[test]
fn declarations_that_disagree_are_reported() {
    let source = "int x; long x;\n\
                  int y(); int y(int);\n\
                  int z(void); char z(void);\n\
                  struct S { int a; }; struct S { int b; };\n\
                  enum E { A }; enum F { A };\n\
                  int w; void w(void);\n\
                  typedef int T; typedef long T;\n\
                  typedef int U; typedef int U;\n\
                  int arr[];\n\
                  extern int ext[];\n\
                  struct Fwd;\n\
                  struct Fwd fwd;\n\
                  struct Fwd { int a; };\n";
    let (unit, bound) = bind(source);
    let name = |spelled: &str| name_hash(spelled.as_bytes());
    let kinds: Vec<BindErrorKind> = bound.errors.iter().map(|error| error.kind).collect();
    assert_eq!(
        kinds,
        [
            BindErrorKind::ConflictingDeclaration(name("x")),
            BindErrorKind::ConflictingDeclaration(name("z")),
            BindErrorKind::Redefinition(name("S")),
            BindErrorKind::Redefinition(name("A")),
            BindErrorKind::ConflictingDeclaration(name("w")),
            BindErrorKind::Redefinition(name("T")),
            BindErrorKind::IncompleteObject,
        ]
    );
    // The failed declarations' declarators have no type; the four that declare none,
    // the redefined tags and enumerators, have no place in `declared`.
    let declarators =
        |error: &hearth_abi::bind::BindError| unit.records.declarations[error.declaration as usize].declarators;
    let failed: Vec<u32> = bound
        .errors
        .iter()
        .filter(|error| !declarators(error).is_empty())
        .map(|error| bound.declared[declarators(error).start as usize])
        .collect();
    // The one whose type cannot resolve, the object of an incomplete structure, has
    // none; the four that conflict keep theirs.
    assert_eq!((failed.len(), failed.iter().filter(|&&ty| ty == NO_TYPE).count()), (5, 1));
    // `y` takes the prototype of its later declaration; `ext` is no definition; the
    // typedef `U` bound once; the forward-declared structure completes later; the
    // array without a bound or an initializer is a tentative definition of one element.
    let y = unit.symbol(name("y")).expect("y");
    assert_eq!((y.kind, unit.types[y.ty as usize].record_len, y.definition), (SymbolKind::Function, 1, false));
    assert!(!unit.symbol(name("ext")).expect("ext").definition);
    assert_eq!(unit.symbols.iter().filter(|symbol| symbol.name == name("U")).count(), 1);
    assert_eq!(record_of(&unit, "Fwd").size, 4);
    let arr = unit.symbol(name("arr")).expect("arr");
    assert_eq!((arr.definition, unit.types[arr.ty as usize].count), (true, 1));
}

#[test]
fn typeof_atomic_and_the_unread_constructs() {
    let (unit, types) =
        clean("typeof(int *) p;\n__typeof__(char) c;\n_Atomic(int) a;\nconst typeof(char) q;\ntypeof(const int) r;\n");
    assert_eq!(types[0].kind, TypeKind::Pointer);
    assert_eq!((types[1].kind, types[2].kind, types[2].qualifiers), (TypeKind::Char, TypeKind::Qualified, QUAL_ATOMIC));
    assert_eq!((types[3].qualifiers, unit.types[types[3].target as usize].kind), (QUAL_CONST, TypeKind::Char));
    assert_eq!(types[4].qualifiers, QUAL_CONST);
    let unsupported = |source: &'static str, what: &'static str| {
        let (_, bound) = bind(source);
        assert_eq!(bound.errors[0].kind, BindErrorKind::Unsupported(what), "{source}");
    };
    unsupported("int x;\ntypeof(x) y;\n", "typeof of an expression");
    unsupported("__auto_type a = 1;\n", "__auto_type");
    unsupported("double _Complex z;\n", "_Complex");
    let kind_of = |source: &'static str| bind(source).1.errors[0].kind;
    assert_eq!(kind_of("int a[3][];\n"), BindErrorKind::InvalidArrayElement);
    assert_eq!(kind_of("struct S { void v; };\n"), BindErrorKind::InvalidMember(name_hash(b"v")));
    assert_eq!(kind_of("struct S { char c; int a[]; char d; };\n"), BindErrorKind::InvalidMember(name_hash(b"a")));
    assert_eq!(kind_of("struct S { int a : 33; };\n"), BindErrorKind::InvalidBitField(name_hash(b"a")));
    assert_eq!(kind_of("__NSConstantString s;\n"), BindErrorKind::UnboundTypedef(name_hash(b"__NSConstantString")));
    assert_eq!(kind_of("int a[1 + ];\n"), BindErrorKind::Expression(hearth_abi::expr::ExprErrorKind::CutShort));
}

#[test]
fn gccs_predefined_typedefs_have_their_sizes() {
    let source = "__builtin_ms_va_list ms; __int128_t i; __uint128_t u; _Float32 f; _Float64 d; __float128 q; _Float32x x; _Float64x y;\n__builtin_va_list ap;\n";
    let (unit, types) = clean(source);
    let sizes: Vec<u64> = types.iter().map(|ty| ty.size).collect();
    assert_eq!(sizes, [8, 16, 16, 4, 8, 16, 8, 16, 24]);
    let list = named(&unit, "ap");
    assert_eq!(list.kind, TypeKind::Array);
    let tag = &unit.types[list.target as usize];
    assert_eq!(
        (tag.kind, tag.align, members(&unit, tag).iter().map(|member| member.offset).collect::<Vec<_>>()),
        (TypeKind::Struct, 8, vec![0, 4, 8, 16])
    );
    // The two Objective-C string names are typedefs without a type.
    assert!(!unit.typedef_types.contains_key(&name_hash(b"__NSConstantString")));
    gcc_agrees(
        "typedef __builtin_va_list va_list;\nva_list ap; __builtin_ms_va_list ms; __int128_t i; __uint128_t u; _Float32 f; _Float64 d; __float128 q; _Float32x x; _Float64x y;\n",
    );
}

/// The SQLite amalgamation when `HEARTH_SQLITE` names it: every declaration binds, and
/// GCC accepts the size of every type and object, the offset of every member and the
/// value of every enumerator Hearth bound.
#[test]
fn the_amalgamation_sizes_offsets_and_values_are_gccs() {
    let Ok(path) = std::env::var("HEARTH_SQLITE") else {
        eprintln!("HEARTH_SQLITE is not set: the amalgamation was not checked against GCC");
        return;
    };
    let path = std::path::PathBuf::from(path);
    let (expansion, walk) = hearth_frontend::pp_target::preprocess_as_gcc(&path, "gnu99").expect("the walk");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [_] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let found = index::model(tokens);
    assert_eq!(found.status, 0, "{:?}", hearth_frontend::index::Index::errors(found.status));
    let read_started = std::time::Instant::now();
    let mut unit = read(tokens, &found, sources, arena);
    let read_for = read_started.elapsed();
    assert!(unit.records.errors.is_empty(), "{:?}", unit.records.errors.first());
    let bind_started = std::time::Instant::now();
    let bound = hearth_frontend::bind::bind(&mut unit);
    let bind_for = bind_started.elapsed();
    assert!(
        bound.errors.is_empty(),
        "{} declarations did not bind; the first: {:?}",
        bound.errors.len(),
        bound.errors.first()
    );
    assert!(bound.declared.iter().all(|&ty| ty != NO_TYPE));
    eprintln!(
        "{} declarations read in {read_for:?} and bound in {bind_for:?}: {} symbols, {} types, {} members, {} parameters, {} enumerators",
        unit.records.declarations.len(),
        unit.symbols.len(),
        unit.types.len(),
        unit.members.len(),
        unit.params.len(),
        unit.enumerators.len()
    );

    let assertions = assertions(&unit);
    let checks = assertions.lines().count();
    let dir = std::env::temp_dir().join(format!("hearth-sqlite-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the check directory");
    let file = dir.join("sqlite3.c");
    let mut text = std::fs::read(&path).expect("the amalgamation");
    text.extend_from_slice(b"\n#include <stddef.h>\n");
    text.extend_from_slice(assertions.as_bytes());
    std::fs::write(&file, &text).expect("the check file");
    let gcc = Command::new("gcc").args(["-std=gnu99", "-fsyntax-only"]).arg(&file).output().expect("gcc runs");
    let _ = std::fs::remove_dir_all(&dir);
    let stderr = String::from_utf8_lossy(&gcc.stderr);
    let failures: Vec<&str> = stderr.lines().filter(|line| line.contains("error:")).collect();
    eprintln!("{checks} static assertions; GCC reported {} errors", failures.len());
    assert!(
        gcc.status.success(),
        "GCC rejects {} of Hearth's {checks} assertions; the first:\n{}",
        failures.len(),
        failures.iter().take(20).copied().collect::<Vec<_>>().join("\n")
    );
    assert!(checks > 5_000, "{checks} assertions");
}
