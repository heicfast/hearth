//! The bindings attributes give a symbol — `weak`, `alias`, `weakref` and `section` —
//! against GCC's object file: the binding of every symbol the unit defines, the section
//! it stands in where one is named, and an alias standing where its target does.

// The object-file reader is shared with the initializer oracle; this test reads part.
#[allow(dead_code)]
mod common;

use common::ObjectFile;
use hearth_abi::bind::{BindErrorKind, NO_SECTION, WEAK, WEAK_REF};
use hearth_abi::declare::STATIC;
use hearth_frontend::bind::Bound;
use hearth_frontend::declare::{Unit, read};
use hearth_frontend::index;
use hearth_frontend::pp::{self, MemoryHeaders};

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

#[test]
fn weak_alias_weakref_and_section_bind_as_gcc_binds_them() {
    let source = "int a = 1;\n\
                  extern int b __attribute__((alias(\"a\")));\n\
                  void f(void) {}\n\
                  void g(void) __attribute__((alias(\"f\")));\n\
                  __attribute__((weak)) int w1 = 5;\n\
                  __attribute__((weak)) extern int w2;\n\
                  static int w3 __attribute__((weakref(\"w2\")));\n\
                  int s1 __attribute__((section(\"mysec\"))) = 7;\n\
                  static int s2 __attribute__((section(\"mysec2\")));\n\
                  void __attribute__((weak)) wf(void) { a = 2; }\n\
                  int __attribute__((weak)) w4;\n\
                  extern int plain;\n\
                  static int hidden = 3;\n\
                  int plain_later __attribute__((weak, section(\"another\")));\n";
    let (unit, bound) = bound(source);
    assert!(bound.errors.is_empty(), "{:?}", bound.errors);

    static CHECKS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let check = CHECKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("hearth-symbol-{}-{check}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the check directory");
    let file = dir.join("unit.c");
    std::fs::write(&file, source).expect("the source file");
    let gcc = ObjectFile::of(&file);

    let mut compared = 0usize;
    for symbol in &unit.symbols {
        let name = text(&unit, symbol.name);
        let expected = if symbol.flags & WEAK != 0 {
            "WEAK"
        } else if symbol.storage & STATIC != 0 && symbol.definition {
            "LOCAL"
        } else {
            "GLOBAL"
        };
        match gcc.defined.get(&name) {
            Some(placed) => {
                assert_eq!(gcc.bindings[&name], expected, "{name}: the binding");
                if symbol.section != NO_SECTION {
                    assert_eq!(
                        gcc.sections[&placed.section].name,
                        String::from_utf8_lossy(&unit.sections[symbol.section as usize]),
                        "{name}: the section"
                    );
                }
                compared += 1;
            }
            None => {
                // A declaration GCC does not emit is no definition of Hearth's either.
                assert!(!symbol.definition, "{name}: GCC emits no {name}, Hearth defines it");
            }
        }
        // An alias stands where its target does: the same section, value and size.
        if symbol.alias != u64::MAX && symbol.flags & WEAK_REF == 0 {
            let (spelled, target) = (name.clone(), text(&unit, symbol.alias));
            let (placed, alias) = (gcc.defined[&target], gcc.defined[&spelled]);
            assert_eq!(
                (placed.section, placed.value, placed.size),
                (alias.section, alias.value, alias.size),
                "{spelled} stands where {target} does"
            );
        }
    }
    gcc.remove();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(compared >= 10, "{compared} symbols compared");
}

#[test]
fn the_bindings_attributes_are_checked_as_gcc_checks_them() {
    let cases: [(&str, BindErrorKind); 4] = [
        ("int a = 1;\nint c __attribute__((alias(\"a\")));\n", BindErrorKind::AliasNotExtern),
        ("extern int w2;\nextern int w3 __attribute__((weakref(\"w2\")));\n", BindErrorKind::WeakRefNotStatic),
        ("static int s3 __attribute__((weak));\n", BindErrorKind::WeakNotPublic),
        (
            "extern int b2 __attribute__((alias(\"nosuch\")));\n",
            BindErrorKind::AliasTargetUndefined(hearth_abi::pp::expand::name_hash(b"nosuch")),
        ),
    ];
    for (source, kind) in cases {
        let (_, bound) = bound(source);
        let error = bound.errors.first().unwrap_or_else(|| panic!("{source}: is not reported"));
        assert_eq!(error.kind, kind, "{source}");
    }
}
