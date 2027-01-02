//! Static initializers on the host: the image of every object a unit initializes, and
//! the addresses it holds, against GCC's object file — the bytes of each object, and
//! each relocation in it; and, when `HEARTH_SQLITE` names the SQLite amalgamation,
//! every initialized object of the amalgamation.

mod common;

use common::{ObjectFile, Relocation};
use hearth_abi::bind::Tables;
use hearth_abi::expr::EvalError;
use hearth_abi::init::{InitErrorKind, Target};
use hearth_abi::pp::expand::name_hash;
use hearth_abi::types::{Type, TypeKind};
use hearth_frontend::bind::Bound;
use hearth_frontend::declare::{Unit, read};
use hearth_frontend::index;
use hearth_frontend::init::Initializers;
use hearth_frontend::pp::{self, MemoryHeaders};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// The unit of `source`, read, bound and initialized.
fn initialized(source: &'static str) -> (Unit<'static>, Bound, Initializers) {
    let (mut unit, bound) = bound(source);
    let initializers = hearth_frontend::init::initialize(&mut unit, &bound);
    (unit, bound, initializers)
}

/// The unit of `source`, read and bound.
fn bound(source: &'static str) -> (Unit<'static>, Bound) {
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

/// A name of the unit as first written.
fn text(unit: &Unit<'_>, name: u64) -> String {
    unit.spellings.get(&name).map(|spelled| String::from_utf8_lossy(spelled).into_owned()).unwrap_or_default()
}

/// The tokens of a span as text.
fn source_text(unit: &Unit<'_>, span: hearth_abi::declare::Span) -> Vec<u8> {
    let mut out = Vec::new();
    for at in span.start..span.end {
        out.extend_from_slice(unit.spelling(at));
    }
    out
}

/// Whether GCC's object file holds each of Hearth's initialized objects with the same
/// bytes, and the same relocations.
fn compare(
    unit: &Unit<'_>,
    initializers: &Initializers,
    block: &[hearth_frontend::init::Object],
    gcc: &mut ObjectFile,
) {
    for (name, error) in &initializers.errors {
        let spelled = text(unit, *name);
        let declaration =
            unit.records.declarations[unit.symbol(*name).map(|symbol| symbol.declaration as usize).unwrap_or(0)];
        eprintln!(
            "error for {spelled}: {error:?} at {:?}: {}",
            unit.spelling(error.at),
            String::from_utf8_lossy(&source_text(unit, declaration.span))
        );
    }
    assert!(initializers.errors.is_empty(), "{} initializers did not write", initializers.errors.len());
    let mut addresses = 0usize;
    for object in &initializers.objects {
        let name = text(unit, object.name);
        let placed = *gcc.objects.get(&name).unwrap_or_else(|| {
            panic!("GCC's object file has no object {name}: {:?}", gcc.objects.keys().collect::<Vec<_>>())
        });
        assert_eq!(
            placed.size as usize,
            object.image.len(),
            "{name}: GCC sizes it {}, Hearth {}",
            placed.size,
            object.image.len()
        );
        // An object of internal linkage is a local symbol of GCC's.
        let symbol = unit.symbol(object.name).expect("the object's symbol");
        if symbol.storage & hearth_abi::declare::STATIC != 0 {
            assert_eq!(gcc.bindings[&name], "LOCAL", "{name}: the binding");
        }
        let (section_name, nobits) = (gcc.sections[&placed.section].name.clone(), gcc.sections[&placed.section].nobits);
        let expected: Vec<u8> = if nobits {
            vec![0; placed.size as usize]
        } else {
            let bytes = gcc.section_bytes(&section_name);
            bytes[placed.value as usize..(placed.value + placed.size) as usize].to_vec()
        };
        assert_eq!(object.image, expected, "{name}: Hearth's image is not GCC's");

        // The relocations within the object, by their offset from its start.
        let within: Vec<Relocation> = gcc
            .relocations
            .get(&section_name)
            .map(|found| {
                found
                    .iter()
                    .filter(|relocation| (placed.value..placed.value + placed.size).contains(&relocation.offset))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        let mut ours: BTreeMap<u64, hearth_frontend::init::Relocation> =
            object.relocations.iter().map(|relocation| (relocation.offset, *relocation)).collect();
        assert_eq!(
            ours.len(),
            within.len(),
            "{name}: GCC holds {} relocations, Hearth {}: {:?} against {:?}",
            within.len(),
            ours.len(),
            within.iter().map(|relocation| (relocation.offset - placed.value, &relocation.symbol)).collect::<Vec<_>>(),
            ours.values().map(|relocation| (relocation.offset, relocation.target)).collect::<Vec<_>>()
        );
        for relocation in within {
            let at = relocation.offset - placed.value;
            let ours =
                ours.remove(&at).unwrap_or_else(|| panic!("{name}: GCC relocates at {at:#x} where Hearth does not"));
            addresses += 1;
            match ours.target {
                Target::Symbol(symbol) => {
                    let spelled = text(unit, symbol);
                    assert_eq!(relocation.kind, "R_X86_64_64", "{name}: the relocation at {at:#x}");
                    // GCC names the symbol, or the section it stands in with the
                    // symbol's offset added to the addend.
                    if relocation.symbol.starts_with('.') {
                        let target =
                            gcc.defined.get(&spelled).unwrap_or_else(|| panic!("{name}: GCC has no {spelled}"));
                        let section = &gcc.sections[&target.section];
                        assert!(
                            relocation.symbol == section.name && relocation.addend == ours.addend + target.value as i64,
                            "{name}: the relocation at {at:#x}: {} + {:#x} against {} + {:#x}",
                            relocation.symbol,
                            relocation.addend,
                            spelled,
                            ours.addend
                        );
                    } else {
                        assert_eq!(
                            (relocation.symbol.as_str(), relocation.addend),
                            (spelled.as_str(), ours.addend),
                            "{name}: the relocation at {at:#x}"
                        );
                    }
                }
                Target::String(string) => {
                    // A string: GCC points into its read-only data, where the bytes of
                    // Hearth's string stand at the addend.
                    assert!(
                        relocation.symbol.starts_with(".rodata")
                            && ours.addend == 0
                            && relocation.kind == "R_X86_64_64",
                        "{name}: the relocation at {at:#x}: {} + {}",
                        relocation.symbol,
                        relocation.addend
                    );
                    let spelled = &unit.static_data.strings[string as usize];
                    let rodata = gcc.section_bytes(&relocation.symbol);
                    let start = relocation.addend as usize;
                    assert!(
                        rodata[start..].starts_with(&spelled[..spelled.len() - 1]),
                        "{name}: the string at {at:#x}: {:?} against {:?}",
                        &rodata[start..(start + spelled.len()).min(rodata.len())],
                        spelled
                    );
                }
            }
        }
        assert!(ours.is_empty(), "{name}: Hearth relocates where GCC does not");
    }
    assert!(!initializers.objects.is_empty(), "no object was compared");
    // The objects of function bodies, which GCC names with a number after a dot.
    let mut locals = 0usize;
    for object in block {
        let label = object.label.clone().expect("the bodies' objects are named");
        // GCC numbers the objects of bodies as Hearth does, by the order of their first
        // use: a label GCC does not have is a finding, not to be matched past.
        let placed = *gcc.objects.get(&label).unwrap_or_else(|| {
            let numbered = |names: Vec<String>| {
                let mut names: Vec<(u32, String)> = names
                    .into_iter()
                    .filter_map(|k| k.rsplit_once('.').and_then(|(_, n)| n.parse::<u32>().ok()).map(|n| (n, k)))
                    .collect();
                names.sort();
                names.into_iter().map(|(_, k)| k).collect::<Vec<_>>()
            };
            panic!(
                "GCC's object file has no object {label}: GCC numbers {:?}; Hearth {:?}",
                numbered(gcc.objects.keys().cloned().collect()),
                numbered(block.iter().filter_map(|o| o.label.clone()).collect())
            )
        });
        assert_eq!(gcc.bindings[&label], "LOCAL", "{label}: the binding");
        assert_eq!(placed.size as usize, object.image.len(), "{label}: the size");
        let (section_name, nobits) = (gcc.sections[&placed.section].name.clone(), gcc.sections[&placed.section].nobits);
        let expected: Vec<u8> = if nobits {
            vec![0; placed.size as usize]
        } else {
            let bytes = gcc.section_bytes(&section_name);
            bytes[placed.value as usize..(placed.value + placed.size) as usize].to_vec()
        };
        assert_eq!(object.image, expected, "{label}: Hearth's image is not GCC's");
        let within: Vec<Relocation> = gcc
            .relocations
            .get(&section_name)
            .map(|found| {
                found
                    .iter()
                    .filter(|relocation| (placed.value..placed.value + placed.size).contains(&relocation.offset))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        assert_eq!(object.relocations.len(), within.len(), "{label}: the relocations");
        for relocation in within {
            let at = relocation.offset - placed.value;
            let ours = object
                .relocations
                .iter()
                .find(|found| found.offset == at)
                .unwrap_or_else(|| panic!("{label}: GCC relocates at {at:#x} where Hearth does not"));
            addresses += 1;
            match ours.target {
                Target::Symbol(symbol) => {
                    let spelled = text(unit, symbol);
                    assert_eq!(relocation.kind, "R_X86_64_64", "{label}: the relocation at {at:#x}");
                    // GCC names the symbol, or the section it stands in with the
                    // symbol's offset added to the addend, for one of internal linkage.
                    if relocation.symbol.starts_with('.') {
                        let target =
                            gcc.defined.get(&spelled).unwrap_or_else(|| panic!("{label}: GCC has no {spelled}"));
                        let section = &gcc.sections[&target.section];
                        assert!(
                            relocation.symbol == section.name && relocation.addend == ours.addend + target.value as i64,
                            "{label}: the relocation at {at:#x}: {} + {:#x} against {} + {:#x}",
                            relocation.symbol,
                            relocation.addend,
                            spelled,
                            ours.addend
                        );
                    } else {
                        assert_eq!(
                            (relocation.symbol.as_str(), relocation.addend),
                            (spelled.as_str(), ours.addend),
                            "{label}: the relocation at {at:#x}"
                        );
                    }
                }
                Target::String(string) => {
                    let spelled = &unit.static_data.strings[string as usize];
                    let rodata = gcc.section_bytes(&relocation.symbol);
                    assert!(
                        relocation.symbol.starts_with(".rodata") && ours.addend == 0,
                        "{label}: the string at {at:#x}: {}",
                        relocation.symbol
                    );
                    assert!(
                        rodata[relocation.addend as usize..].starts_with(&spelled[..spelled.len() - 1]),
                        "{label}: the string at {at:#x}"
                    );
                }
            }
        }
        locals += 1;
    }
    // Every object GCC places in a section of bytes, an initialized one, is one of
    // Hearth's: none was left out.
    let compared: std::collections::BTreeSet<String> = initializers
        .objects
        .iter()
        .map(|object| text(unit, object.name))
        .chain(block.iter().filter_map(|object| object.label.clone()))
        .collect();
    for (name, placed) in &gcc.objects {
        if !gcc.sections[&placed.section].nobits && placed.size != 0 {
            assert!(compared.contains(name), "GCC holds the initialized object {name} that Hearth does not initialize");
        }
    }
    eprintln!(
        "{} objects of the unit, {locals} of bodies, and {addresses} relocations agree with GCC",
        initializers.objects.len()
    );
}

/// Reads and types every function body of the unit, so that the `static` objects the
/// bodies declare are written; the bodies' errors, when there are any.
fn typed_bodies(unit: &mut Unit<'_>, index: &index::Index) -> Result<(), hearth_abi::sema::SemaError> {
    for which in 0..index.declarations.len() {
        let open = index.declarations[which].body;
        if open == hearth_abi::index::NO_TOKEN {
            continue;
        }
        let record = unit.records.declarations[which];
        let init = unit.records.init_declarators[record.declarators.start as usize];
        let name = unit.records.declarators[init.declarator as usize].name;
        let function = unit.symbol(name).map(|symbol| symbol.ty).expect("the function is bound");
        let body = unit.read_body(open, index.partner[open as usize]).expect("the body reads");
        unit.typing = which as u32;
        unit.type_body(function, body)?;
    }
    Ok(())
}

/// Whether GCC's object file for `source` agrees with Hearth's initializers of it,
/// the objects of its function bodies included.
fn gcc_agrees(source: &'static str, unit: &mut Unit<'_>, initializers: &Initializers) {
    let index = index::model(unit.tokens);
    assert_eq!(index.status, 0, "{source}");
    typed_bodies(unit, &index).unwrap_or_else(|error| panic!("{source}: {error:?}"));
    let block = hearth_frontend::init::block_objects(unit);
    eprintln!(
        "statics: {:?}",
        unit.block_statics
            .iter()
            .map(|found| (text(unit, found.name), found.used, found.initializer))
            .collect::<Vec<_>>()
    );
    static SOURCES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let source_index = SOURCES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("hearth-init-source-{}-{source_index}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the source directory");
    let file = dir.join("unit.c");
    std::fs::write(&file, source).expect("the source file");
    let mut gcc = ObjectFile::of(&file);
    compare(unit, initializers, &block, &mut gcc);
    gcc.remove();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_images_of_objects_are_gccs() {
    let source = "int x, y[3]; int f(void);\n\
                  struct S { int m; int arr[2]; struct { int k; short s; } n; };\n\
                  static const char *names[2] = { \"alpha\", \"beta\" };\n\
                  static int *px = &x;\n\
                  static int *py = y + 1;\n\
                  static int *pz = &y[2];\n\
                  static int *pn = &y[-1];\n\
                  static char buf[6] = \"hi\\t\\\"\\\\\\x41\\101\";\n\
                  static char exact[3] = \"abc\";\n\
                  static char cut[2] = \"abc\";\n\
                  static char joined[5] = \"ab\" \"cd\";\n\
                  static char braced[] = { \"ab\" \"cd\" };\n\
                  static char braced_too[6] = { \"abc\" };\n\
                  static double d = 1.5;\n\
                  static float fl = -2.25f;\n\
                  static double from_int = 3;\n\
                  static unsigned u = 0xdeadbeefu;\n\
                  static long neg = -1;\n\
                  static unsigned char small = 300;\n\
                  static short wrap = 65535;\n\
                  static _Bool yes = 5, no = 0;\n\
                  static int *null;\n\
                  static int (*fp)(void) = f;\n\
                  static int (*fp2)(void) = &f;\n\
                  static struct S s = { 1, { 2, 3 }, { 4, 5 } };\n\
                  static struct S s2 = { .n = { 8, 9 }, .arr = { 10 }, .m = 11, 12, 13 };\n\
                  static struct S s3 = { 14, 15, 16, 17, 18 };\n\
                  static struct S s4 = { 19 };\n\
                  static int m[2][3] = { { 1, 2, 3 }, { 4, 5, 6 } };\n\
                  static int m2[2][3] = { 1, 2, 3, 4, 5, 6 };\n\
                  static int m3[2][3] = { [1] = { 7, 8 }, [0][2] = 9 };\n\
                  static int m4[2][3] = { [1][1] = 7 };\n\
                  static char *msgs[3] = { \"one\", \"two\", 0 };\n\
                  static struct { int a; char name[4]; } table[] = { { 1, \"ab\" }, { 2, \"cdef\" }, { .name = \"g\" } };\n\
                  static int shifted = (int)2.5 + (int)-2.5;\n\
                  static int floored = 2.99;\n\
                  static char *cast = (char*)\"cast\";\n\
                  static void *vp = (void*)&x;\n\
                  static char *cm = (char*)&s.n.s + 1;\n\
                  static const char *cs = \"const\";\n\
                  static const char *const cps[2] = { \"a\", \"bb\" };\n\
                  enum E { E0, E1, E2 = 10 };\n\
                  static int ev[4] = { E0, E1, E2, sizeof(struct S) };\n\
                  static char chars[4] = { 'a', '\\n', -1, 0x100 };\n\
                  static unsigned long long big = 0xdeadbeefcafebabeull;\n\
                  static __int128 wide = -5;\n\
                  static int ar[3] = { [0] = 1, 2 };\n\
                  static struct S sa[2] = { { .m = 1 }, { .arr[1] = 3 } };\n";
    let (mut unit, _, initializers) = initialized(source);
    gcc_agrees(source, &mut unit, &initializers);
}

#[test]
fn an_initializer_completes_an_arrays_type() {
    let source = "int a[] = { 1, 2, 3 };\n\
                  char s[] = \"abc\";\n\
                  char s2[] = \"\";\n\
                  int b[][2] = { 1, 2, 3 };\n\
                  struct { int x, y; } c[] = { { 1 }, { 2, 3 }, 4 };\n\
                  int d[] = { [4] = 1 };\n\
                  int e[] = { };\n\
                  int f[] = {};\n\
                  extern int a[];\n\
                  int g[];\n\
                  static int h[3];\n";
    let (mut unit, bound, initializers) = initialized(source);
    gcc_agrees(source, &mut unit, &initializers);
    let size = |unit: &Unit<'_>, name: &str| {
        let symbol = unit.symbol(name_hash(name.as_bytes())).expect("the name is bound");
        unit.types[symbol.ty as usize].size
    };
    assert!(bound.errors.is_empty(), "{:?}", bound.errors);
    // `int g[];` is a tentative definition of an array of one element, as GCC takes it.
    // `int b[][2] = { 1, 2, 3 }` has two rows: the third element opens the second.
    assert_eq!(
        ["a", "s", "s2", "b", "c", "d", "e", "f", "g", "h"].map(|name| size(&unit, name)),
        [12, 4, 1, 16, 24, 20, 0, 0, 4, 12]
    );
    // The completion is a type of its own: `int[3]`, which the table shares.
    let a = unit.symbol(name_hash(b"a")).expect("a");
    assert_eq!(unit.types[a.ty as usize], Type::array(TypeKind::Int as _, 3, 4, 4));
    assert_eq!(unit.type_ids[&Type::array(TypeKind::Int as _, 3, 4, 4)], a.ty);
}

#[test]
fn the_errors_of_initializers_are_reported() {
    use hearth_abi::bind::BindErrorKind;
    let cases: [(&str, Option<BindErrorKind>, Option<InitErrorKind>); 12] = [
        ("int a[2] = { 1, 2, 3 };", None, Some(InitErrorKind::ExcessInitializer)),
        ("struct { int a; } s = { .b = 1 };", None, Some(InitErrorKind::UnknownMember(name_hash(b"b")))),
        ("int a[2] = { [2] = 1 };", None, Some(InitErrorKind::InvalidDesignator)),
        ("struct { int a; } s = 5;", None, Some(InitErrorKind::InvalidInitializer)),
        ("char s[2] = \"abc\";", None, None),
        ("int a[2] = { 1, 2, 3, 4 };", None, Some(InitErrorKind::ExcessInitializer)),
        ("int a = 1 / 0;", None, Some(InitErrorKind::NotConstant(EvalError::DivisionByZero))),
        ("char *p = \"\\xzz\";", None, Some(InitErrorKind::String(hearth_abi::expr::StringError::Malformed))),
        ("int *p = &unbound;", None, Some(InitErrorKind::InvalidInitializer)),
        ("extern int a[] = { 1 };", Some(BindErrorKind::ExternWithInitializer), None),
        ("struct { int a; } s = { .a = 1, .a = 2 };", None, None),
        (
            "struct S { int m; int arr[2]; } sa[2] = { { .m = 1 }, .arr[1] = 3 };",
            None,
            Some(InitErrorKind::InvalidDesignator),
        ),
    ];
    for (source, binding, initializer) in cases {
        let (mut unit, bound) = bound(source);
        let initializers = hearth_frontend::init::initialize(&mut unit, &bound);
        assert_eq!(bound.errors.first().map(|error| error.kind), binding, "{source}");
        assert_eq!(initializers.errors.first().map(|(_, error)| error.kind), initializer, "{source}");
    }
}

#[test]
fn bit_fields_unions_and_packed_records_write_gccs_bytes() {
    let source = "struct B { unsigned a : 3; unsigned b : 5; int c : 20; unsigned d : 14; signed e : 4; };\n\
                  union U { int i; char c[4]; double d; };\n\
                  static struct B b = { 7, 31, -5, 10000, -8 };\n\
                  static struct B b2 = { .d = 1, .a = 2 };\n\
                  static struct B b3 = { .e = -1 };\n\
                  static union U u = { 0x11223344 };\n\
                  static union U u2 = { .c = { 1, 2, 3, 4 } };\n\
                  static union U u3 = { .d = 1.0 };\n\
                  static union U us[2] = { { 5 }, { .c = \"ab\" } };\n\
                  struct P { char c; int i; } __attribute__((packed));\n\
                  static struct P p = { 1, 0x02030405 };\n\
                  struct Q { char c; unsigned : 0; unsigned x : 4; };\n\
                  static struct Q q = { 'a', 15 };\n\
                  struct R { char c; int : 3; unsigned x : 4; };\n\
                  static struct R r = { 'a', 15 };\n\
                  struct T { unsigned a : 12; unsigned : 0; unsigned b : 12; } __attribute__((packed));\n\
                  static struct T t = { 0xabc, 0xdef };\n\
                  static union U u4 = { .i = 7 };\n\
                  static union U u5 = { 8 };\n\
                  static union U u6 = { 9.5 };\n\
                  struct V { unsigned char lo; unsigned hi : 9; unsigned rest : 7; };\n\
                  static struct V v = { 0xff, 0x1ff, 0x7f };\n";
    let (mut unit, _, initializers) = initialized(source);
    gcc_agrees(source, &mut unit, &initializers);
}

#[test]
fn the_static_objects_of_bodies_are_gccs() {
    let source = "static int g = 7;\n\
                  extern int use(const char *);\n\
                  int f(int n) {\n\
                  static int counter = 3;\n\
                  static const char *names[] = { \"a\", \"bb\" };\n\
                  static char buf[8] = \"abc\";\n\
                  static int arr[3] = { 1, 2, 3 };\n\
                  static int zero;\n\
                  static const char ro[] = \"readonly\";\n\
                  static int *p = &g;\n\
                  counter += n; return counter + names[0][0] + buf[0] + arr[1] + zero + ro[0] + *p;\n\
                  }\n\
                  int h(void) { static int counter = 5; static int other; return counter + other + g; }\n\
                  int k(void) { { static int inner = 9; return inner; } static int counter = 1; return counter; }\n\
                  int use(const char *s) { return s[0]; }\n";
    let (mut unit, _, initializers) = initialized(source);
    gcc_agrees(source, &mut unit, &initializers);
}

/// GCC numbers the private name of a static object of a body by the order of its first
/// use, which is the order the gimplifier reaches it: the right operand of an
/// assignment before the object stored into, an index before the array it indexes, the
/// address of an array passed to a call after the call's other arguments; a statement
/// without a side effect and the operand of `sizeof` use nothing, and the objects no
/// expression reads come first, in order of declaration.
#[test]
fn the_static_objects_of_bodies_are_numbered_by_their_first_use() {
    let source = "#define ArraySize(X) ((int)(sizeof(X)/sizeof(X[0])))
                  static int unit_scope = 7;
                  struct Op { int code; int n; int i; };
                  extern int add(int, int, const struct Op *, int);
                  extern int pick(int);
                  int rhs(void) {
                    static int a = 1; static int b = 2; static int c = 3;
                    return (a = b) + c;
                  }
                  int indexed(void) {
                    static int a[2] = { 1, 2 }; static int i = 1; static int c = 3;
                    a[i] = c;
                    return a[i] + c;
                  }
                  int call(void) {
                    static const int line = 7; static const struct Op ops[] = { { 1, 2, 3 } };
                    return add(0, ArraySize(ops), ops, line);
                  }
                  int dropped(void) {
                    static int a = 1; static int b = 2; static int c = 3; static int d = 4;
                    a; (void)b; pick(sizeof c);
                    return (d, a), b;
                  }
                  int unread(void) { static int a = 1; static int b = 2; return unit_scope; }
                  int used(int n) { static int a = 1; static int b = 2; return n ? b : a; }
                  int nested(void) {
                    static int a = 1;
                    { static int x = 2; }
                    static int c = 3;
                    { static int y = 4; static int z = 5; }
                    static int d = 6;
                    return a;
                  }
                  extern int pick(int n) { static int a = 1; return n + a; }
";
    let (mut unit, _, initializers) = initialized(source);
    gcc_agrees(source, &mut unit, &initializers);
    let numbered: Vec<String> = unit.block_statics.iter().map(|found| text(&unit, found.name)).collect();
    let declared = [
        "a", "b", "c", "a", "i", "c", "line", "ops", "a", "b", "c", "d", "a", "b", "a", "b", "a", "x", "c", "y", "z",
        "d", "a",
    ];
    assert!(numbered.iter().map(String::as_str).eq(declared), "{numbered:?}");
}

#[test]
fn the_amalgamations_initialized_objects_are_gccs() {
    let Ok(path) = std::env::var("HEARTH_SQLITE") else {
        eprintln!("HEARTH_SQLITE is not set: the amalgamation's initializers were not checked against GCC");
        return;
    };
    let path = PathBuf::from(path);
    let (expansion, walk) = hearth_frontend::pp_target::preprocess_as_gcc(&path, "gnu99").expect("the walk");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [_] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let found = index::model(tokens);
    assert_eq!(found.status, 0, "{:?}", hearth_frontend::index::Index::errors(found.status));
    let mut unit = read(tokens, &found, sources, arena);
    assert!(unit.records.errors.is_empty(), "{:?}", unit.records.errors.first());
    let bound = hearth_frontend::bind::bind(&mut unit);
    assert!(
        bound.errors.is_empty(),
        "{} declarations did not bind; the first: {:?}",
        bound.errors.len(),
        bound.errors.first()
    );
    let started = std::time::Instant::now();
    let initializers = hearth_frontend::init::initialize(&mut unit, &bound);
    eprintln!(
        "{} objects initialized in {:?}; {} strings; {} errors",
        initializers.objects.len(),
        started.elapsed(),
        initializers.strings.len(),
        initializers.errors.len()
    );
    typed_bodies(&mut unit, &found).unwrap_or_else(|error| panic!("{error:?}"));
    let block = hearth_frontend::init::block_objects(&mut unit);
    let initialized =
        unit.block_statics.iter().filter(|found| found.initializer != hearth_abi::declare::NO_NODE).count();
    eprintln!("{} static objects of function bodies, {} initialized", unit.block_statics.len(), initialized);
    let mut gcc = ObjectFile::of(&path);
    compare(&unit, &initializers, &block, &mut gcc);
    gcc.remove();
}

/// A string literal longer than a chunk of the reader, with escapes past the first
/// chunk: the reader goes on from the literal's byte it stopped at, not from as many
/// bytes as it wrote, so every byte after the first chunk is GCC's.
#[test]
fn a_long_string_literal_with_escapes_writes_gccs_bytes() {
    let text = format!(
        "static char long_text[] = \"{}\\n{}\\t\\\\\\\"{}\";\nstatic const char *parts = \"{}\\x41{}\\101\";\n",
        "a".repeat(70),
        "b".repeat(70),
        "c".repeat(70),
        "d".repeat(63),
        "z".repeat(65)
    );
    let source: &'static str = Box::leak(text.into_boxed_str());
    let (mut unit, _, initializers) = initialized(source);
    gcc_agrees(source, &mut unit, &initializers);
}
