//! The declarations of units as the host reads them with the grammar of
//! `hearth_abi::declare`: what each declaration's records say, built for the rules; and
//! a unit the size of a program, when `HEARTH_SQLITE` names the SQLite amalgamation.

use hearth_abi::declare::{
    DeclarationKind, DeclareErrorKind::NoName, DeclareErrorKind::NoTerminator, NO_NODE, SpecKind, SuffixKind,
};
use hearth_abi::pp::expand::{PpToken, name_hash};
use hearth_frontend::declare::{Declarations, read};
use hearth_frontend::index::{self, Index};
use hearth_frontend::pp::{self, MemoryHeaders};

fn tokens_of(source: &str) -> Vec<PpToken> {
    let mut files = std::collections::HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .expect("the unit preprocesses")
        .0
        .output
}

/// The declarations of `source` as the host reads them; every declaration must read.
fn declarations(source: &str) -> Declarations {
    let tokens = tokens_of(source);
    let found = index::model(&tokens);
    assert_eq!(found.status, 0, "{}", source);
    let read = read(&tokens, &found, &|at| {
        &source.as_bytes()
            [tokens[at as usize].off as usize..(tokens[at as usize].off + tokens[at as usize].len) as usize]
    });
    assert!(read.errors.is_empty(), "{source}: {:?}", read.errors);
    read
}

/// The declarators of the declaration number `which`, their names.
fn names(read: &Declarations, which: usize) -> Vec<u64> {
    let declaration = read.declarations[which];
    read.init_declarators[declaration.declarators.start as usize..declaration.declarators.end as usize]
        .iter()
        .map(|init| read.declarators[init.declarator as usize].name)
        .collect()
}

#[test]
fn every_form_of_external_declaration_reads() {
    let read = declarations(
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
    assert_eq!(names(&read, 0), [name("x"), name("y")]);
    // `*y[3]`: an array of pointers.
    let y = read.declarators[read.init_declarators[1].declarator as usize];
    let layer = read.layers[y.layers.start as usize];
    assert_eq!((layer.pointers.len(), layer.suffixes.len(), layer.name), (1, 1, name("y")));
    // `buffer[4] = { 1, 2 }`: a braced initializer of nine tokens, and an `_Alignas`.
    assert!(read.initializers[0].braced);
    assert_eq!(read.initializers[0].span.len(), 5);
    let buffer = read.specifiers[read.declarations[1].specs as usize];
    assert_eq!(
        (buffer.storage, buffer.alignas.len(), buffer.base),
        (hearth_abi::declare::STATIC, 3, hearth_abi::declare::Base::Char as u8)
    );
    // `f`, `(*g)(int, ...)`, `h(char *restrict s)`.
    assert_eq!(names(&read, 2), [name("f"), name("g"), name("h")]);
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
    assert_eq!(names(&read, 4), [name("T"), name("PT")]);
    assert_eq!(read.members[1].declarator, NO_NODE);
    assert_eq!(read.members[0].bits.len(), 1);
    // The function definition: its body's first token and its parameter.
    let function = read.declarations[11];
    assert_eq!((function.declarators.len(), function.body > function.span.start), (1, true));
    // The typedef of the last declaration binds `s128`; the empty declaration is the
    // index's to leave out, as it declares nothing.
    assert_eq!(read.typedefs.last(), Some(&(name("s128"), 12)));
}

#[test]
fn a_typedefs_parentheses_are_a_declarators_and_a_later_names_are_a_parameter_list() {
    let source = "typedef int (T)(int);\nint (T)(char);\n";
    let tokens = tokens_of(source);
    let found = index::model(&tokens);
    let read = read(&tokens, &found, &|at| {
        &source.as_bytes()
            [tokens[at as usize].off as usize..(tokens[at as usize].off + tokens[at as usize].len) as usize]
    });
    assert_eq!(names(&read, 0), [name_hash(b"T")]);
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
    let source = "int f(a, b) int a; { }";
    let tokens = tokens_of(source);
    let found = index::model(&tokens);
    assert_eq!(found.status, 0);
    assert_eq!(found.declarations.len(), 2);
    let read = read(&tokens, &found, &|at| {
        &source.as_bytes()
            [tokens[at as usize].off as usize..(tokens[at as usize].off + tokens[at as usize].len) as usize]
    });
    assert!(read.declarations.is_empty());
    let kinds: Vec<(u32, hearth_abi::declare::DeclareErrorKind)> =
        read.errors.iter().map(|(which, error)| (*which, error.kind)).collect();
    assert_eq!(kinds, [(0, NoTerminator), (1, NoName)]);
}

/// The SQLite amalgamation when `HEARTH_SQLITE` names it: every declaration reads,
/// as gcc's own headers leave it after the walk.
#[test]
fn the_amalgamation_reads() {
    let Ok(path) = std::env::var("HEARTH_SQLITE") else {
        eprintln!("HEARTH_SQLITE is not set: the amalgamation's declarations were not read");
        return;
    };
    let path = std::path::PathBuf::from(path);
    let (expansion, walk) = hearth_frontend::pp_target::preprocess_as_gcc(&path, "gnu99").expect("the walk");
    let sources = walk.file_sources();
    let tokens = &expansion.output;
    let found = index::model(tokens);
    assert_eq!(found.status, 0, "{:?}", Index::errors(found.status));
    let read = hearth_frontend::declare::read_walked(tokens, &found, &sources, walk.arena());
    assert!(
        read.errors.is_empty(),
        "{} of {} declarations did not read; the first: {:?}",
        read.errors.len(),
        found.declarations.len(),
        read.errors.first()
    );
    assert_eq!(read.declarations.len(), found.declarations.len());
    assert!(read.typedefs.len() > 400, "{} typedefs", read.typedefs.len());
    assert!(read.members.len() > 2000, "{} members", read.members.len());
}
