//! The declarations of units as the host reads them with the grammar of
//! `hearth_abi::declare`: what each declaration's records say, built for the rules; and
//! a unit the size of a program, when `HEARTH_SQLITE` names the SQLite amalgamation.

use hearth_abi::declare::{
    DeclarationKind, DeclareErrorKind::NoName, DeclareErrorKind::NoTerminator, NO_NODE, SpecKind, SuffixKind,
};
use hearth_abi::pp::expand::name_hash;
use hearth_frontend::declare::{Unit, read};
use hearth_frontend::index;
use hearth_frontend::pp::{self, MemoryHeaders};

fn tokens_of(source: &str) -> Vec<hearth_abi::pp::expand::PpToken> {
    let mut files = std::collections::HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .expect("the unit preprocesses")
        .0
        .output
}

/// The unit of `source` as the host reads it.
fn unit(source: &'static str) -> Unit<'static> {
    let tokens = Box::leak(tokens_of(source).into_boxed_slice());
    let sources: &'static [&'static [u8]] = Box::leak(vec![source.as_bytes()].into_boxed_slice());
    let found = index::model(tokens);
    assert_eq!(found.status, 0, "{}", source);
    read(tokens, &found, sources, &[])
}

/// The declarators of the declaration number `which`, their names.
fn names(unit: &Unit<'_>, which: usize) -> Vec<u64> {
    let read = &unit.records;
    let declaration = read.declarations[which];
    read.init_declarators[declaration.declarators.start as usize..declaration.declarators.end as usize]
        .iter()
        .map(|init| read.declarators[init.declarator as usize].name)
        .collect()
}

#[test]
fn every_form_of_external_declaration_reads() {
    let unit = unit(
        "int x, *y[3];\n\
         static _Alignas(16) char buffer[4] = { 1, 2 };\n\
         extern int f(void), (*g)(int, ...), h(char *restrict s);\n\
         int (*(*k)(char *))[4];\n\
         typedef struct { int a : 3; unsigned : 0; char c, d; } T, *PT;\n\
         struct S;\n\
         union U { float f; int i; };\n\
         enum E { A, B = 2, C } e;\n\
         _Static_assert(sizeof(int) == 4, \"four\");\n\
         ;\n\
         __attribute__((aligned(8))) int aligned __asm__(\"_aligned\") __attribute__((unused));\n\
         int q(int a, char *b) { return a; }\n\
         const unsigned long long *const volatile p;\n\
         __extension__ typedef __signed__ __int128 s128;\n",
    );
    let read = &unit.records;
    assert!(read.errors.is_empty(), "{:?}", read.errors);
    let kinds: Vec<DeclarationKind> = read.declarations.iter().map(|declaration| declaration.kind).collect();
    assert_eq!(
        kinds,
        [
            DeclarationKind::Declared,
            DeclarationKind::Declared,
            DeclarationKind::Declared,
            DeclarationKind::Declared,
            DeclarationKind::Declared,
            DeclarationKind::Declared,
            DeclarationKind::Declared,
            DeclarationKind::Declared,
            DeclarationKind::Assertion,
            DeclarationKind::Declared,
            DeclarationKind::Function,
            DeclarationKind::Declared,
            DeclarationKind::Declared,
        ]
    );
    let name = |text: &str| name_hash(text.as_bytes());
    assert_eq!(names(&unit, 0), [name("x"), name("y")]);
    // `*y[3]`: an array of pointers.
    let y = read.declarators[read.init_declarators[1].declarator as usize];
    let layer = read.layers[y.layers.start as usize];
    assert_eq!((layer.pointers.len(), layer.suffixes.len(), layer.name), (1, 1, name("y")));
    // `buffer[4] = { 1, 2 }`: a braced initializer of five tokens, and an `_Alignas`.
    assert!(read.initializers[0].braced);
    assert_eq!(read.initializers[0].span.len(), 5);
    let buffer = read.specifiers[read.declarations[1].specs as usize];
    assert_eq!(
        (buffer.storage, buffer.alignas.len(), buffer.base),
        (hearth_abi::declare::STATIC, 3, hearth_abi::declare::Base::Char as u8)
    );
    // `f`, `(*g)(int, ...)`, `h(char *restrict s)`.
    assert_eq!(names(&unit, 2), [name("f"), name("g"), name("h")]);
    let g = read.declarators[read.init_declarators[4].declarator as usize];
    assert!(g.function);
    let outer = read.layers[g.layers.end as usize - 1];
    let suffix = read.suffixes[outer.suffixes.end as usize - 1];
    assert_eq!((suffix.kind, suffix.variadic, suffix.params.len()), (SuffixKind::Function, true, 1));
    let h = read.declarators[read.init_declarators[5].declarator as usize];
    let params = read.suffixes[read.layers[h.layers.start as usize].suffixes.start as usize].params;
    assert_eq!(read.params[params.start as usize].name, name("s"));
    // The anonymous structure defines a type, bound by two names.
    let typedef = read.specifiers[read.declarations[4].specs as usize];
    assert_eq!(
        (typedef.kind, typedef.storage, typedef.record.len()),
        (SpecKind::Struct, hearth_abi::declare::TYPEDEF, 4)
    );
    assert_eq!(names(&unit, 4), [name("T"), name("PT")]);
    assert_eq!(read.members[1].declarator, NO_NODE);
    assert_eq!(read.members[0].bits.len(), 1);
    // The function definition: its body's first token and its parameter.
    let function = read.declarations[11];
    assert_eq!((function.declarators.len(), function.body > function.span.start), (1, true));
    // The typedef of the last declaration binds `s128`; the empty declaration is the
    // index's to leave out, as it declares nothing.
    assert_eq!(read.typedefs.last(), Some(&(name("s128"), 12)));
    // Every identifier's spelling is kept by name.
    assert_eq!(unit.text(name("buffer")), b"buffer");
}

#[test]
fn a_typedefs_parentheses_are_a_declarators_and_a_later_names_are_a_parameter_list() {
    let unit = unit("typedef int (T)(int);\nint (T)(char);\n");
    let read = &unit.records;
    assert_eq!(names(&unit, 0), [name_hash(b"T")]);
    // `int (T)(char)` names nothing: an abstract function type, which a declaration
    // without a name cannot be, so the grammar reports it.
    assert_eq!(read.errors.len(), 1);
    assert_eq!(read.errors[0].1.kind, hearth_abi::declare::DeclareErrorKind::NoName);
}

#[test]
fn a_body_the_index_cuts_off_is_reported() {
    // The index ends a declaration at the `;` of the old style's parameter
    // declarations: the declarator is then followed by what is no `;` and no body, and
    // the body is a declaration of its own that names nothing. Both are reported.
    let unit = unit("int f(a, b) int a; { }");
    let read = &unit.records;
    assert_eq!(read.declarations.len() + read.errors.len(), 2);
    assert!(read.declarations.is_empty());
    let kinds: Vec<(u32, hearth_abi::declare::DeclareErrorKind)> =
        read.errors.iter().map(|(which, error)| (*which, error.kind)).collect();
    assert_eq!(kinds, [(0, NoTerminator), (1, NoName)]);
}

/// The SQLite amalgamation when `HEARTH_SQLITE` names it: every declaration reads, as
/// gcc's own headers leave it after the walk, and every one binds.
#[test]
fn the_amalgamation_reads_and_binds() {
    let Ok(path) = std::env::var("HEARTH_SQLITE") else {
        eprintln!("HEARTH_SQLITE is not set: the amalgamation's declarations were not read");
        return;
    };
    let path = std::path::PathBuf::from(path);
    let (expansion, walk) = hearth_frontend::pp_target::preprocess_as_gcc(&path, "gnu99").expect("the walk");
    let sources = walk.file_sources();
    let sources: &[&[u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &[_] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &[u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let found = index::model(tokens);
    assert_eq!(found.status, 0, "{:?}", hearth_frontend::index::Index::errors(found.status));
    let mut unit = read(tokens, &found, sources, arena);
    assert!(
        unit.records.errors.is_empty(),
        "{} of {} declarations did not read; the first: {:?}",
        unit.records.errors.len(),
        found.declarations.len(),
        unit.records.errors.first()
    );
    assert_eq!(unit.records.declarations.len(), found.declarations.len());
    assert!(unit.records.typedefs.len() > 400, "{} typedefs", unit.records.typedefs.len());
    assert!(unit.records.members.len() > 2000, "{} members", unit.records.members.len());
    let bound = hearth_frontend::bind::bind(&mut unit);
    let shown: Vec<String> = bound
        .errors
        .iter()
        .map(|error| {
            let declaration = unit.records.declarations[error.declaration as usize];
            let text: Vec<String> = (declaration.span.start..declaration.span.end)
                .take(12)
                .map(|at| String::from_utf8_lossy(unit.spelling(at)).into_owned())
                .collect();
            format!("{:?} at {} in {:?}", error.kind, error.at, text)
        })
        .collect();
    assert!(
        bound.errors.is_empty(),
        "{} of {} declarations did not bind: {:?}",
        shown.len(),
        unit.records.declarations.len(),
        &shown[..shown.len().min(12)]
    );
    assert!(unit.symbols.len() > 3000, "{} symbols", unit.symbols.len());
    assert!(unit.types.len() > 1000, "{} types", unit.types.len());
    eprintln!(
        "{} symbols, {} types, {} members, {} parameters, {} enumerators",
        unit.symbols.len(),
        unit.types.len(),
        unit.members.len(),
        unit.params.len(),
        unit.enumerators.len()
    );
}
