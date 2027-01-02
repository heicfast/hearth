//! The statement grammar on the host: small bodies read as they are written, and, when
//! `HEARTH_SQLITE` names the SQLite amalgamation, every function body of it.

use hearth_abi::body::Stmt;
use hearth_abi::pp::expand::PpToken;
use hearth_frontend::declare::{Unit, read};
use hearth_frontend::index::Index;
use hearth_frontend::pp::{self, MemoryHeaders};

/// The unit of `source`, read and bound, with what a body's reading needs.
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
    let unit = read(tokens, &found, sources, arena);
    (unit, found)
}

/// The `{` and the `}` of the body of the function definition `which` of the unit.
fn body_of(index: &Index, which: usize) -> (u32, u32) {
    let open = index.declarations[which].body;
    assert_ne!(open, hearth_abi::index::NO_TOKEN, "declaration {which} defines no function");
    (open, index.partner[open as usize])
}

#[test]
fn statements_read_as_they_are_written() {
    let source = "int f(int n, char *s) {\n\
                  int a = 1, b[4] = { 1, 2 }, *p = &a;\n\
                  static const char *names[] = { \"x\", \"y\" };\n\
                  typedef unsigned long ulong_t; ulong_t big = 5;\n\
                  if (n > 0 && s[0]) { a += n; } else if (n < 0) a = -n; else a = 0;\n\
                  while (n--) { a *= 2; if (a > 100) break; else continue; }\n\
                  do { a++; } while (a < 10);\n\
                  for (int i = 0, j = 10; i < j; i++, j--) { p[i] = a; }\n\
                  for (;;) { break; }\n\
                  switch (a) { case 1: case 2: a = 3; break; default: ; }\n\
                  goto end;\n\
                  end: ;\n\
                  { int inner = a; a = inner ? inner : (int)sizeof(b); }\n\
                  __asm__ volatile (\"nop\" : : : \"memory\");\n\
                  return a ? f(a - 1, s + 1) : 0;\n\
                  }\n";
    let (mut unit, index) = unit(source);
    let (open, close) = body_of(&index, 0);
    let body = unit.read_body(open, close).expect("the body reads");
    let Stmt::Compound { first, .. } = unit.stmts[body as usize] else { panic!("the body is a compound statement") };
    // The statements of the body, in order.
    let mut seen = Vec::new();
    let mut at = first;
    while at != hearth_abi::body::NO_STMT {
        seen.push(unit.stmts[at as usize]);
        at = unit.next_stmt[at as usize];
    }
    let kinds: Vec<&str> = seen
        .iter()
        .map(|stmt| match stmt {
            Stmt::Decl { .. } => "decl",
            Stmt::If { .. } => "if",
            Stmt::While { .. } => "while",
            Stmt::DoWhile { .. } => "do",
            Stmt::For { .. } => "for",
            Stmt::Switch { .. } => "switch",
            Stmt::Goto(..) => "goto",
            Stmt::Label(..) => "label",
            Stmt::Compound { .. } => "block",
            Stmt::Asm { .. } => "asm",
            Stmt::Return { .. } => "return",
            other => panic!("a statement of another kind: {other:?}"),
        })
        .collect();
    assert_eq!(
        kinds,
        [
            "decl", "decl", "decl", "decl", "if", "while", "do", "for", "for", "switch", "goto", "label", "block",
            "asm", "return"
        ]
    );
    // The second statement declares `names`, a block declaration among the unit's records.
    let Stmt::Decl { declaration, .. } = seen[1] else { unreachable!() };
    let record = unit.body_declarations[declaration as usize];
    let initializer = unit.records.init_declarators[record.declarators.start as usize].initializer;
    assert!(unit.records.initializers[initializer as usize].braced);
    // The `for` with a declaration names it in its initial clause.
    let Stmt::For { init: Some(hearth_abi::body::ForInit::Decl { .. }), cond: Some(_), step: Some(_), .. } = seen[7]
    else {
        panic!("the first `for` declares its counter: {:?}", seen[7])
    };
}

#[test]
fn the_statements_that_do_not_read_are_reported() {
    let cases: [(&str, hearth_abi::body::BodyErrorKind); 5] = [
        ("int f(void) { break; }\n", hearth_abi::body::BodyErrorKind::Misplaced),
        ("int f(void) { continue; }\n", hearth_abi::body::BodyErrorKind::Misplaced),
        ("int f(void) { case 1: ; }\n", hearth_abi::body::BodyErrorKind::Misplaced),
        (
            "int f(void) { int a = ; }\n",
            hearth_abi::body::BodyErrorKind::Declaration(hearth_abi::declare::DeclareErrorKind::UnexpectedToken),
        ),
        ("int f(void) { a = (1 + 2; }\n", hearth_abi::body::BodyErrorKind::CutShort),
    ];
    for (source, kind) in cases {
        let (mut unit, index) = unit(source);
        let (open, close) = body_of(&index, 0);
        let error = unit.read_body(open, close).expect_err(source);
        assert_eq!(error.kind, kind, "{source}");
    }
}

#[test]
fn the_amalgamations_bodies_read() {
    let Ok(path) = std::env::var("HEARTH_SQLITE") else {
        eprintln!("HEARTH_SQLITE is not set: the amalgamation's bodies were not read");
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
    let started = std::time::Instant::now();
    let (mut bodies, mut errors) = (0usize, Vec::new());
    for which in 0..found.declarations.len() {
        if found.declarations[which].body == hearth_abi::index::NO_TOKEN {
            continue;
        }
        let (open, close) = body_of(&found, which);
        bodies += 1;
        if let Err(error) = unit.read_body(open, close) {
            // The tokens around the error, as the unit spells them.
            let around: Vec<String> = (error.at.saturating_sub(6)..(error.at + 6).min(tokens.len() as u32))
                .map(|at| String::from_utf8_lossy(unit.spelling(at)).into_owned())
                .collect();
            errors.push(format!("declaration {which} at {:?}: {:?}: {around:?}", unit.spelling(error.at), error.kind));
        }
    }
    eprintln!(
        "{bodies} bodies read in {:?}; {} statements; {} with an error",
        started.elapsed(),
        unit.stmts.len(),
        errors.len()
    );
    for error in errors.iter().take(12) {
        eprintln!("{error}");
    }
    assert!(errors.is_empty(), "{} bodies did not read", errors.len());
}
