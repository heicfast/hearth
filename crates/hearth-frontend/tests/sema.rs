//! The types of a function body on the host: every expression of small bodies typed as
//! written, the conversions C applies made nodes of their own, and the errors of what
//! does not type; and, when `HEARTH_SQLITE` names the SQLite amalgamation, every body
//! of it.

use hearth_abi::bind::Tables;
use hearth_abi::expr::{Convert, Expr};
use hearth_abi::pp::expand::PpToken;
use hearth_abi::pp::expand::name_hash;
use hearth_abi::types::{NO_TYPE, TypeKind};
use hearth_frontend::bind::bind;
use hearth_frontend::declare::{Unit, read};
use hearth_frontend::index::Index;
use hearth_frontend::pp::{self, MemoryHeaders};

/// The unit of `source`, read and bound.
fn unit(source: &'static str) -> (Unit<'static>, Index) {
    let mut files = std::collections::HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    let (expansion, walk) = pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .expect("the unit preprocesses");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [_] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let found = hearth_frontend::index::model(tokens);
    assert_eq!(found.status, 0, "{}", source);
    let mut unit = read(tokens, &found, sources, arena);
    let bound = bind(&mut unit);
    assert!(bound.errors.is_empty(), "{source}: {:?}", bound.errors);
    (unit, found)
}

/// Reads and types the body of the function definition `which` of the unit.
fn typed(unit: &mut Unit<'_>, index: &Index, which: usize) -> Result<(), hearth_abi::sema::SemaError> {
    let open = index.declarations[which].body;
    assert_ne!(open, hearth_abi::index::NO_TOKEN, "declaration {which} defines no function");
    let close = index.partner[open as usize];
    // The function's type, from the symbol its declarator binds.
    let record = unit.records.declarations[which];
    let init = unit.records.init_declarators[record.declarators.start as usize];
    let name = unit.records.declarators[init.declarator as usize].name;
    let function = unit.symbol(name).map(|symbol| symbol.ty).unwrap_or(NO_TYPE);
    let body = unit.read_body(open, close).expect("the body reads");
    unit.type_body(function, body)
}

/// The typed tree as text, a node a line: its index, its parse node, its type and kind.
fn show(unit: &Unit<'_>) -> String {
    let mut out = String::new();
    for (index, typed) in unit.typed.iter().enumerate() {
        let ty = unit.ty(typed.ty);
        out.push_str(&format!(
            "{index}: from {:?} {:?} {} {:?}\n",
            unit.typed_from[index],
            ty.kind,
            if typed.lvalue { "lvalue" } else { "value" },
            typed.node
        ));
    }
    out
}

#[test]
fn expressions_are_typed_as_written() {
    let source = "int g;\n\
                  double d;\n\
                  int f(int n, char *s) {\n\
                  char c = 'a'; short h; unsigned u; long l; float x; int *p; int a[4];\n\
                  c = n + h; h = c * 2; u = n - 1; l = u + 1; x = l / 2; d = x * 2;\n\
                  p = &a[1]; p = a + 1; p = p + 1; g = p - a; p = 0; p = (void *)0;\n\
                  n = sizeof(a); n = sizeof(c); n = c > h ? n : u; n = !n; n = ~c; n = -h;\n\
                  n = s[0]; n = a[n]; n = *p; n = (int)d; n = (char)n;\n\
                  n += 1; n <<= 1; c += 1; n = f(c, s) + 1; n = (n, n + 1);\n\
                  return n;\n\
                  }\n";
    let (mut unit, index) = unit(source);
    if let Err(error) = typed(&mut unit, &index, 2) {
        let around: Vec<String> = (error.at.saturating_sub(8)..(error.at + 4).min(unit.tokens.len() as u32))
            .map(|at| String::from_utf8_lossy(unit.spelling(at)).into_owned())
            .collect();
        panic!("{:?} at {} {:?}: {around:?}", error.kind, error.at, unit.spelling(error.at));
    }
    let tree = show(&unit);
    eprintln!("{tree}");
    let of = |node: u32| unit.ty(unit.typed[node as usize].ty).kind;
    let first = |pattern: fn(Expr) -> bool| {
        unit.typed.iter().position(|typed| pattern(typed.node)).unwrap_or(u32::MAX as usize)
    };
    // `c = n + h`: both promoted to int, the result converted to char; the left is the
    // lvalue.
    let assigned = first(|node| matches!(node, Expr::Assign(hearth_abi::expr::Assign::Plain, _, _)));
    let Expr::Assign(_, left, right) = unit.typed[assigned].node else { panic!("{tree}") };
    assert_eq!((of(left), of(right)), (TypeKind::Char, TypeKind::Char));
    assert!(unit.typed[left as usize].lvalue);
    let Expr::Convert(Convert::Assign, inner) = unit.typed[right as usize].node else { panic!("{tree}") };
    assert_eq!(of(inner), TypeKind::Int);
    // `u = u + 1`: the int converts to unsigned, the usual arithmetic conversion.
    let added = unit
        .typed
        .iter()
        .position(|typed| matches!(typed.node, Expr::Binary(hearth_abi::expr::Binary::Add, _, right) if matches!(unit.typed[right as usize].node, Expr::Convert(Convert::Arithmetic, _))))
        .expect("an addition with a converted operand");
    let Expr::Binary(hearth_abi::expr::Binary::Add, _, converted) = unit.typed[added].node else { panic!("{tree}") };
    assert_eq!(of(converted), TypeKind::UInt);
    // A pointer difference is a long, converted to int by the assignment.
    let differences = unit
        .typed
        .iter()
        .filter(|typed| {
            matches!(typed.node, Expr::Binary(hearth_abi::expr::Binary::Sub, _, _))
                && unit.ty(typed.ty).kind == TypeKind::Long
        })
        .count();
    assert_eq!(differences, 1, "{tree}");
    // `p = &a[1]`: the address of an element of the array.
    let addressed = first(|node| matches!(node, Expr::Unary(hearth_abi::expr::Unary::Address, _)));
    let Expr::Unary(hearth_abi::expr::Unary::Address, indexed) = unit.typed[addressed].node else { panic!("{tree}") };
    assert!(matches!(unit.typed[indexed as usize].node, Expr::Index(_, _)));
    assert_eq!(unit.ty(unit.typed[addressed].ty).kind, TypeKind::Pointer);
}

#[test]
fn the_statements_that_do_not_type_are_reported() {
    let cases: [(&str, hearth_abi::sema::SemaErrorKind); 6] = [
        (
            "int f(void) { return x; }\n",
            hearth_abi::sema::SemaErrorKind::Unbound(hearth_abi::pp::expand::name_hash(b"x")),
        ),
        ("int f(void) { int a; 1 = a; }\n", hearth_abi::sema::SemaErrorKind::NotAnLvalue),
        ("int f(void) { int a; int b[2]; b = a; }\n", hearth_abi::sema::SemaErrorKind::NotModifiable),
        ("int f(void) { struct { int x; } s; int a; a = s; }\n", hearth_abi::sema::SemaErrorKind::BadConversion),
        ("void f(void) { return 1; }\n", hearth_abi::sema::SemaErrorKind::BadReturn),
        (
            "int f(void) { goto end; }\n",
            hearth_abi::sema::SemaErrorKind::UnknownLabel(hearth_abi::pp::expand::name_hash(b"end")),
        ),
    ];
    for (source, kind) in cases {
        let (mut unit, index) = unit(source);
        let error = typed(&mut unit, &index, 0).expect_err(source);
        assert_eq!(error.kind, kind, "{source}");
    }
}

#[test]
fn the_scopes_of_a_block_end_with_it() {
    let source = "int f(void) {\n\
                  typedef int T;\n\
                  { typedef char T; T c = 1; { T d = c; } }\n\
                  T i = 2;\n\
                  { int T; T = 3; }\n\
                  { enum E { A, B } e = B; int n = A; }\n\
                  { struct S { int x; } s; s.x = 1; }\n\
                  return i;\n\
                  }\n";
    let (mut unit, index) = unit(source);
    if let Err(error) = typed(&mut unit, &index, 0) {
        let around: Vec<String> = (error.at.saturating_sub(3)..(error.at + 5).min(unit.tokens.len() as u32))
            .map(|at| String::from_utf8_lossy(unit.spelling(at)).into_owned())
            .collect();
        panic!("{:?} at {:?}: {around:?}", error.kind, unit.spelling(error.at));
    }
    let tree = show(&unit);
    eprintln!("{tree}");
    // `T = 3` assigns to the int declared in the block, `T` not being a type name there.
    let assigned =
        unit.typed.iter().position(|typed| matches!(typed.node, Expr::Assign(_, _, _))).expect("an assignment");
    let Expr::Assign(_, left, _) = unit.typed[assigned].node else { unreachable!() };
    assert_eq!(unit.ty(unit.typed[left as usize].ty).kind, TypeKind::Int);
    assert!(unit.typed[left as usize].lvalue);
    // The outer `T` is int again after the block: `i`, declared as `T`, is an int.
    assert!(
        unit.typed.iter().any(|typed| matches!(typed.node, Expr::Ident(name) if name == name_hash(b"i"))
            && unit.ty(typed.ty).kind == TypeKind::Int
            && typed.lvalue),
        "{tree}"
    );
    // The body's scope is closed once the body is typed: its names are no longer bound.
    assert!(!unit.scopes.iter().any(|(name, _)| *name == name_hash(b"i")), "{tree}");
    // `s.x = 1`: the member is an int lvalue of a structure.
    let member = unit.typed.iter().position(|typed| matches!(typed.node, Expr::Member(_, _, false))).expect("a member");
    let Expr::Member(base, _, false) = unit.typed[member].node else { unreachable!() };
    assert_eq!(unit.ty(unit.typed[base as usize].ty).kind, TypeKind::Struct);
    assert!(unit.typed[member].lvalue);
}

#[test]
fn the_amalgamations_bodies_type() {
    let Ok(path) = std::env::var("HEARTH_SQLITE") else {
        eprintln!("HEARTH_SQLITE is not set: the amalgamation's bodies were not typed");
        return;
    };
    let path = std::path::PathBuf::from(path);
    let (expansion, walk) = hearth_frontend::pp_target::preprocess_as_gcc(&path, "gnu99").expect("the walk");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [PpToken] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let found = hearth_frontend::index::model(tokens);
    let mut unit = read(tokens, &found, sources, arena);
    let bound = bind(&mut unit);
    assert!(bound.errors.is_empty(), "{:?}", bound.errors.iter().take(5).collect::<Vec<_>>());
    let started = std::time::Instant::now();
    let (mut bodies, mut errors, mut nodes) = (0usize, Vec::new(), 0usize);
    for which in 0..found.declarations.len() {
        if found.declarations[which].body == hearth_abi::index::NO_TOKEN {
            continue;
        }
        bodies += 1;
        if let Err(error) = typed(&mut unit, &found, which) {
            // The tokens around the error, as the unit spells them.
            let around: Vec<String> = (error.at.saturating_sub(6)..(error.at + 6).min(tokens.len() as u32))
                .map(|at| String::from_utf8_lossy(unit.spelling(at)).into_owned())
                .collect();
            errors.push(format!("declaration {which} at {:?}: {:?}: {around:?}", unit.spelling(error.at), error.kind));
        }
        nodes += unit.typed.len();
    }
    eprintln!("{bodies} bodies typed in {:?}; {nodes} typed nodes; {} with an error", started.elapsed(), errors.len());
    for error in errors.iter().take(16) {
        eprintln!("{error}");
    }
    assert!(errors.is_empty(), "{} bodies did not type", errors.len());
}

/// The operands of an `asm` statement are typed as GCC's rules measure them: an output
/// is an lvalue that is not read-only and its constraint begins with `=` or `+`; an
/// input is a value, or an lvalue when its constraint is memory alone; the symbolic
/// names are the operands' once each and the template's references among them; the
/// labels are the body's.
#[test]
fn the_operands_of_asm_are_typed_and_checked() {
    use hearth_abi::pp::expand::name_hash;
    use hearth_abi::sema::SemaErrorKind as Kind;
    let accepted = [
        "int f(int n) { int x; asm(\"\" : \"=r\"(x) : \"r\"(n + 1)); return x; }\n",
        "int f(int n) { asm(\"\" : \"+r\"(n)); return n; }\n",
        "int f(int n) { asm(\"mov %[out], %[in]\" : [out]\"=r\"(n) : [in]\"r\"(n)); return n; }\n",
        "int f(int n) { asm(\"\" : : \"m\"(n), \"rm\"(n + 1), \"m,g\"(1 + 1), \"g\"(1 + 1), \"i\"(5)); return n; }\n",
        "int f(int n) { asm volatile(\"\" : : \"r\"(n) : \"memory\", \"cc\"); return n; }\n",
        "int f(void) { asm goto(\"jmp %l0\" : : : : a, b); a: return 1; b: return 2; }\n",
        "int f(void) { int a[2]; asm(\"\" : \"=r\"(a)); return a[0]; }\n",
        "int f(int n) { asm(\"100%% %[a] x%[a]y\" : [a]\"+r\"(n)); return n; }\n",
        "int f(int n) { asm(\"\" \"\" : \"+r\" \"m\"(n)); return n; }\n",
        "int f(void) { asm(\"nop\"); __asm__ __volatile__ (\"\"); __asm volatile (\"\"); return 0; }\n",
        "int f(int n) { int x; asm(\"\" : \"=r\"(x) : \"r\"(n) : ); return x; }\n",
        "int f(int n) { int b[2]; asm(\"\" : \"=m\"(b[n]) : \"r\"(n)); return b[0]; }\n",
    ];
    for source in accepted {
        let (mut unit, index) = unit(source);
        typed(&mut unit, &index, 0).unwrap_or_else(|error| panic!("{source}: {error:?}"));
    }
    let rejected = [
        ("int f(void) { asm(\"\" : \"=r\"(1)); }\n", Kind::NotAnLvalue),
        ("int f(void) { const int x = 1; asm(\"\" : \"=r\"(x)); }\n", Kind::AsmReadOnlyOutput),
        ("int f(void) { const int a[2] = { 0, 1 }; asm(\"\" : \"=r\"(a)); }\n", Kind::AsmReadOnlyOutput),
        ("int f(void) { int x; asm(\"\" : \"r\"(x)); }\n", Kind::AsmOutputConstraint),
        ("int f(int n) { asm(\"\" : : \"=r\"(n)); }\n", Kind::AsmInputConstraint),
        ("int f(int n) { asm(\"\" : : \"+r\"(n)); }\n", Kind::AsmInputConstraint),
        ("int f(int n) { asm(\"\" : : \"m\"(n + 1)); }\n", Kind::AsmInputNotAddressable),
        ("int f(int n) { asm(\"\" : : \"m,V\"(n + 1)); }\n", Kind::AsmInputNotAddressable),
        ("int f(int n) { asm(\"\" : [a]\"+r\"(n) : [a]\"r\"(n)); }\n", Kind::AsmDuplicateOperand(name_hash(b"a"))),
        ("int f(int n) { asm(\"%[c]\" : [a]\"+r\"(n)); }\n", Kind::AsmUnknownOperand(name_hash(b"c"))),
        ("int f(int n) { asm(\"x%[a]y %[b]\" : [a]\"+r\"(n)); }\n", Kind::AsmUnknownOperand(name_hash(b"b"))),
        ("int f(int n) { asm(\"%[a\" : [a]\"+r\"(n)); }\n", Kind::AsmUnterminatedName),
        ("int f(void) { asm goto(\"\" : : : : nowhere); }\n", Kind::UnknownLabel(name_hash(b"nowhere"))),
        ("int f(void) { asm goto(\"jmp %l0\" : : : : a); return 0; }\n", Kind::UnknownLabel(name_hash(b"a"))),
    ];
    for (source, kind) in rejected {
        let (mut unit, index) = unit(source);
        let error = typed(&mut unit, &index, 0).expect_err(source);
        assert_eq!(error.kind, kind, "{source}");
    }

    // The operands' typed nodes: an output's is an lvalue of its expression's type, an
    // input's a value; a memory input's an lvalue.
    let (mut unit, index) = unit("int f(int n) { int x; asm(\"\" : \"=r\"(x) : \"r\"(n), \"m\"(n)); return x; }\n");
    typed(&mut unit, &index, 0).unwrap();
    let operands: Vec<(bool, hearth_abi::types::TypeKind)> = unit
        .typed
        .iter()
        .filter_map(|typed| match typed.node {
            hearth_abi::expr::Expr::AsmOperand { .. } => Some((typed.lvalue, unit.ty(typed.ty).kind)),
            _ => None,
        })
        .collect();
    assert_eq!(operands, [(true, TypeKind::Int), (false, TypeKind::Int), (true, TypeKind::Int)]);
}

/// A variably modified type — an array whose bound is not an integer constant
/// expression, declared in a block — is typed with its bound: the bound's typed node
/// is the type's, `sizeof` of the type is not a constant, and an object of the type has
/// automatic storage and no initializer but an empty one, as GCC's rules are.
#[test]
fn variably_modified_types_are_typed_with_their_bounds() {
    use hearth_abi::sema::SemaErrorKind as Kind;
    let accepted = [
        "int f(int n) { int a[n]; return a[0] + (int)sizeof a; }\n",
        "int f(int n) { int a[n][3]; return (int)sizeof a[0] + (int)(sizeof a / sizeof a[0]); }\n",
        "int f(int n, int m) { int a[n][m]; return (int)sizeof a[0][1]; }\n",
        "int f(int n) { typedef int T[n]; T t; return (int)sizeof t + t[0]; }\n",
        "int f(int n) { int a[n]; int (*p)[n] = &a; return (*p)[0]; }\n",
        "int f(int n) { int a[n++]; return (int)sizeof a; }\n",
        "int f(int n) { return (int)sizeof(int[n]) + (int)_Alignof(int[n]); }\n",
        "int f(int n) { int a[n] = {}; return a[0]; }\n",
        "int f(int n) { int a[n]; int b[sizeof a]; return b[0]; }\n",
        "int f(int n) { static int (*p)[n]; return p != 0; }\n",
        "void f(int n, int a[n]);\nvoid g(int n, int (*p)[n]) { p = 0; }\n",
    ];
    for source in accepted {
        let (mut unit, index) = unit(source);
        let which = index.declarations.iter().position(|d| d.body != hearth_abi::index::NO_TOKEN).unwrap_or(0);
        typed(&mut unit, &index, which).unwrap_or_else(|error| panic!("{source}: {error:?}"));
    }
    let rejected = [
        ("int f(int n) { int a[n] = { 1 }; return a[0]; }\n", Kind::VlaInitialized),
        ("int f(int n) { static int a[n]; return 0; }\n", Kind::VlaStorage),
        ("int f(int n) { extern int a[n]; return 0; }\n", Kind::VlaStorage),
        ("int f(int n) { int a[1.5]; return 0; }\n", Kind::NotInteger),
        ("int f(int n) { int a[n][m]; return 0; }\n", Kind::Unbound(name_hash(b"m"))),
        ("int f(int n) { int a[n]; switch (n) { case (int)sizeof a: return 1; } return 0; }\n", Kind::BadCase),
    ];
    for (source, kind) in rejected {
        let (mut unit, index) = unit(source);
        let which = index.declarations.iter().position(|d| d.body != hearth_abi::index::NO_TOKEN).unwrap_or(0);
        let error = typed(&mut unit, &index, which).expect_err(source);
        assert_eq!(error.kind, kind, "{source}");
    }

    // The bound's typed node is the type's record, and the object's type is the
    // variably modified array of it.
    let (mut unit, index) = unit("int f(int n) { int a[n]; return a[0]; }\n");
    typed(&mut unit, &index, 0).unwrap();
    let arrays: Vec<(u32, u32)> =
        unit.types.iter().filter(|ty| ty.is_variable()).map(|ty| (ty.count, ty.record)).collect();
    assert_eq!(arrays.len(), 1, "one variably modified type");
    assert_eq!(arrays[0].0, hearth_abi::types::VARIABLE);
    assert!(arrays[0].1 != hearth_abi::types::NO_BOUND, "the bound is typed");
}

/// A typed node that is an identifier names what the pass bound it to: the body's
/// init-declarator of an automatic object, a parameter's number, a block's enumerator,
/// or — by its name alone — a symbol of the unit.
#[test]
fn identifiers_name_their_bindings() {
    use hearth_abi::sema::{ENUMERATOR, NO_BINDING, PARAMETER};
    let (mut unit, index) =
        unit("int g(void); int f(int p) { int a = p; enum { E = 3 } e = E; return a + e + g(); }\n");
    typed(&mut unit, &index, 1).unwrap();
    let bindings: Vec<(u64, u32)> = unit
        .typed
        .iter()
        .filter_map(|typed| match typed.node {
            Expr::Ident(name) => Some((name, typed.binding)),
            _ => None,
        })
        .collect();
    let names: Vec<(u64, u32)> = bindings
        .iter()
        .map(|(name, binding)| {
            (
                *name,
                if *binding == NO_BINDING {
                    NO_BINDING
                } else if binding & PARAMETER != 0 {
                    PARAMETER
                } else if binding & ENUMERATOR != 0 {
                    ENUMERATOR
                } else {
                    0
                },
            )
        })
        .collect();
    assert_eq!(
        names,
        [
            (name_hash(b"p"), PARAMETER),
            (name_hash(b"E"), ENUMERATOR),
            (name_hash(b"a"), 0),
            (name_hash(b"e"), 0),
            (name_hash(b"g"), NO_BINDING),
        ]
    );
}
