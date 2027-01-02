//! The driver compiles a translation unit to an object that links and runs as GCC's
//! does, to assembly GNU `as` assembles, and refuses a faulty unit with a diagnostic
//! at its position.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Where Cargo built `hearthc` for this test.
fn hearthc() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_hearthc"))
}

/// A directory of this test, by name.
fn directory(name: &str) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let directory = std::env::temp_dir().join(format!("hearthc-{name}-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("the directory is created");
    directory
}

fn run(command: &Path, arguments: &[&str]) -> Output {
    Command::new(command).args(arguments).output().unwrap_or_else(|error| panic!("{}: {error}", command.display()))
}

/// Compiles `source` with `hearthc` as `emission` writes it, links the object with
/// `gcc`, runs it, and returns the output.
fn hearth_runs(source: &str, emission: &str) -> Result<String, String> {
    hearth_runs_as(source, emission, "gnu17", "0")
}

/// [`hearth_runs`] under the standard `standard` and the optimizer tier `optimize`.
fn hearth_runs_as(source: &str, emission: &str, standard: &str, optimize: &str) -> Result<String, String> {
    let dir = directory("run");
    let c = dir.join("unit.c");
    let object = dir.join("unit.o");
    let binary = dir.join("unit");
    std::fs::write(&c, source).map_err(|found| found.to_string())?;
    let compiled = run(
        &hearthc(),
        &[
            "-c",
            c.to_str().unwrap(),
            "--emit",
            emission,
            "--standard",
            standard,
            "-O",
            optimize,
            "-o",
            object.to_str().unwrap(),
        ],
    );
    if !compiled.status.success() {
        return Err(format!("hearthc: {}", String::from_utf8_lossy(&compiled.stderr)));
    }
    let linked = run(Path::new("gcc"), &["-o", binary.to_str().unwrap(), object.to_str().unwrap()]);
    if !linked.status.success() {
        return Err(format!("gcc: {}", String::from_utf8_lossy(&compiled.stderr)));
    }
    let executed = run(&binary, &[]);
    if !executed.status.success() {
        return Err(format!("the program: {}", String::from_utf8_lossy(&executed.stderr)));
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(String::from_utf8_lossy(&executed.stdout).trim().to_string())
}

/// The output of GCC's `-O0` binary of `source`.
fn gcc_runs(source: &str) -> String {
    let dir = directory("gcc");
    let c = dir.join("unit.c");
    let binary = dir.join("unit");
    std::fs::write(&c, source).unwrap();
    let compiled = run(Path::new("gcc"), &["-std=gnu99", "-O0", "-o", binary.to_str().unwrap(), c.to_str().unwrap()]);
    assert!(compiled.status.success(), "{}", String::from_utf8_lossy(&compiled.stderr));
    let executed = run(&binary, &[]);
    assert!(executed.status.success());
    let _ = std::fs::remove_dir_all(&dir);
    String::from_utf8_lossy(&executed.stdout).trim().to_string()
}

const PROGRAMS: &[&str] = &[
    "#include <stdio.h>\nint main(void) { printf(\"hello\\n\"); return 0; }\n",
    "#include <stdio.h>\nint g = 5;\nstatic int twice(int x) { return 2 * x; }\nint main(void) { int a = 7; printf(\"%d %d\\n\", twice(a), g + a); return 0; }\n",
    "#include <stdio.h>\ndouble mean(double a, double b) { return (a + b) / 2; }\nint main(void) { printf(\"%.3f %.1f\\n\", mean(1.0, 2.0), (float)mean(3.0, 4.5)); return 0; }\n",
    "#include <stdio.h>\n#include <string.h>\nstruct P { int x, y; };\nstruct P add(struct P a, struct P b) { struct P r = { a.x + b.x, a.y + b.y }; return r; }\nint main(void) { struct P a = { 1, 2 }, b = { 30, 40 }; struct P c = add(a, b); char line[32]; sprintf(line, \"%d,%d\", c.x, c.y); puts(line); return 0; }\n",
    "#include <stdio.h>\n#include <stdarg.h>\nint sum(int n, ...) { va_list ap; int s = 0; va_start(ap, n); for (int i = 0; i < n; i++) s += va_arg(ap, int); va_end(ap); return s; }\nint main(void) { printf(\"%d\\n\", sum(9, 1, 2, 3, 4, 5, 6, 7, 8, 9)); return 0; }\n",
    "#include <stdio.h>\nint main(void) { int n = 5; int a[n]; for (int i = 0; i < n; i++) a[i] = i * i; int s = 0; for (int i = 0; i < n; i++) s += a[i]; printf(\"%d\\n\", s); return 0; }\n",
];

#[test]
fn an_object_of_the_allocated_code_runs_as_gcc_s_binary() {
    for source in PROGRAMS {
        let hearth = hearth_runs(source, "allocated");
        let gcc = gcc_runs(source);
        assert_eq!(hearth.as_deref(), Ok(gcc.as_str()), "{source}");
    }
}

#[test]
fn an_object_of_the_slotted_code_runs_as_gcc_s_binary() {
    for source in PROGRAMS {
        let hearth = hearth_runs(source, "slotted");
        let gcc = gcc_runs(source);
        assert_eq!(hearth.as_deref(), Ok(gcc.as_str()), "{source}");
    }
}

#[test]
fn the_assembly_is_the_assembler_s() {
    for source in PROGRAMS {
        let dir = directory("asm");
        let c = dir.join("unit.c");
        let assembly = dir.join("unit.s");
        let object = dir.join("unit.o");
        let binary = dir.join("unit");
        std::fs::write(&c, source).unwrap();
        let compiled =
            run(&hearthc(), &["-c", c.to_str().unwrap(), "--emit", "assembly", "-o", assembly.to_str().unwrap()]);
        assert!(compiled.status.success(), "{source}\n{}", String::from_utf8_lossy(&compiled.stderr));
        let assembled = run(Path::new("as"), &["--64", "-o", object.to_str().unwrap(), assembly.to_str().unwrap()]);
        assert!(assembled.status.success(), "{}", String::from_utf8_lossy(&assembled.stderr));
        let linked = run(Path::new("gcc"), &["-o", binary.to_str().unwrap(), object.to_str().unwrap()]);
        assert!(linked.status.success());
        let executed = run(&binary, &[]);
        assert!(executed.status.success());
        assert_eq!(String::from_utf8_lossy(&executed.stdout).trim(), gcc_runs(source), "{source}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn an_object_of_the_optimized_code_runs_as_gcc_s_binary() {
    for source in PROGRAMS {
        let hearth = hearth_runs_as(source, "allocated", "gnu17", "1");
        let gcc = gcc_runs(source);
        assert_eq!(hearth.as_deref(), Ok(gcc.as_str()), "{source}");
    }
}

#[test]
fn a_call_to_a_small_function_takes_its_records() {
    let source = "#include <stdio.h>\nstatic int twice(int x) { int y = x * 2; return y + 1; }\n\
                  int f(int a, int b) { return twice(a) + twice(b); }\n\
                  int main(void) { printf(\"%d\\n\", f(1, 2)); return 0; }\n";
    for emission in ["allocated", "assembly"] {
        let dir = directory("inline");
        let c = dir.join("unit.c");
        let object = dir.join("unit.o");
        std::fs::write(&c, source).unwrap();
        let compiled = run(
            &hearthc(),
            &["-c", c.to_str().unwrap(), "--emit", emission, "-O", "1", "-o", object.to_str().unwrap()],
        );
        assert!(compiled.status.success(), "{}", String::from_utf8_lossy(&compiled.stderr));
        let text = if emission == "assembly" {
            std::fs::read_to_string(&object).unwrap()
        } else {
            let shown = run(Path::new("objdump"), &["-d", object.to_str().unwrap()]);
            assert!(shown.status.success(), "{}", String::from_utf8_lossy(&shown.stderr));
            String::from_utf8_lossy(&shown.stdout).into_owned()
        };
        // `twice` is called from nowhere, nor is `f` once its calls are taken: the
        // library's `printf` is the one call left.
        let calls = text.lines().filter(|line| line.contains("call")).count();
        assert_eq!(calls, 1, "{emission}");
        // `objdump` spells the multiply without its suffix.
        assert!(text.matches("imul").count() >= 2, "{emission}");
        let _ = std::fs::remove_dir_all(&dir);
    }
    assert_eq!(hearth_runs_as(source, "allocated", "gnu17", "1").as_deref(), Ok("8"));
    assert_eq!(hearth_runs_as(source, "allocated", "gnu17", "0").as_deref(), Ok("8"));
}

#[test]
fn a_static_function_is_the_unit_s_own_and_an_unused_inline_one_is_not_written() {
    let source = "static __inline int unused(void) { return 1; }\n\
                  static __inline int rec(int n) { return n <= 0 ? 0 : rec(n - 1) + 1; }\n\
                  static __inline int used(int n) { return n * 2; }\n\
                  static int plain(void) { return 3; }\n\
                  int g(int n) { return used(n); }\n";
    for emission in ["allocated", "slotted", "assembly"] {
        let dir = directory("linkage");
        let c = dir.join("unit.c");
        let object = dir.join("unit.o");
        std::fs::write(&c, source).unwrap();
        let compiled =
            run(&hearthc(), &["-c", c.to_str().unwrap(), "--emit", emission, "-o", object.to_str().unwrap()]);
        assert!(compiled.status.success(), "{}", String::from_utf8_lossy(&compiled.stderr));
        let text = if emission == "assembly" {
            std::fs::read_to_string(&object).unwrap()
        } else {
            let shown = run(Path::new("nm"), &[object.to_str().unwrap()]);
            assert!(shown.status.success(), "{}", String::from_utf8_lossy(&shown.stderr));
            String::from_utf8_lossy(&shown.stdout).into_owned()
        };
        // As GCC's object has them: `used`, which a body calls, and `plain`, which is
        // no inline, are the unit's own (`t`, no `.globl`); `unused` and the recursive
        // `rec`, which nothing calls, have no code; `g` is the one with a global name.
        for (name, there) in [("used", true), ("plain", true), ("unused", false), ("rec", false)] {
            let own = if emission == "assembly" {
                text.contains(&format!("\n{name}:\n")) && !text.contains(&format!(".globl {name}\n"))
            } else {
                text.lines().any(|line| line.ends_with(&format!(" t {name}")))
            };
            assert_eq!(own, there, "{name} in {emission}:\n{text}");
        }
        let global = if emission == "assembly" {
            text.contains(".globl g\n")
        } else {
            text.lines().any(|line| line.ends_with(" T g"))
        };
        assert!(global, "g in {emission}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn a_faulty_unit_is_refused_at_its_position() {
    let dir = directory("fault");
    let c = dir.join("unit.c");
    std::fs::write(&c, "#include <stdio.h>\nint main(void) {\n    int x = 1;\n    return y + x;\n}\n").unwrap();
    let compiled = run(&hearthc(), &["-c", c.to_str().unwrap(), "-o", dir.join("unit.o").to_str().unwrap()]);
    assert!(!compiled.status.success());
    let stderr = String::from_utf8_lossy(&compiled.stderr);
    assert!(
        stderr.contains(&format!(
            "{}:4:12: error: a body could not be typed: use of an undeclared identifier `y`",
            c.display()
        )),
        "{stderr}"
    );
    assert!(stderr.contains("    return y + x;\n           ^"), "{stderr}");
    assert!(!dir.join("unit.o").exists(), "no object is written for a refused unit");
}

#[test]
fn the_standard_reaches_gcc_s_predefines() {
    let source = "#include <stdio.h>\nint main(void) { printf(\"%ld\\n\", (long)__STDC_VERSION__); return 0; }\n";
    assert_eq!(hearth_runs_as(source, "slotted", "gnu17", "0").unwrap(), "201710");
    assert_eq!(hearth_runs_as(source, "slotted", "gnu99", "0").unwrap(), "199901");
}

#[test]
fn an_implicit_function_declaration_is_a_warning_in_the_gnu_modes_and_an_error_otherwise() {
    let source = "#include <stdio.h>\nint main(void) { printf(\"%d\\n\", (int)strlen(\"hello\")); return 0; }\n";
    let dir = directory("implicit");
    let c = dir.join("unit.c");
    std::fs::write(&c, source).unwrap();
    let compiled =
        run(&hearthc(), &["-c", c.to_str().unwrap(), "--emit", "slotted", "-o", dir.join("unit.o").to_str().unwrap()]);
    assert!(compiled.status.success(), "{}", String::from_utf8_lossy(&compiled.stderr));
    let stderr = String::from_utf8_lossy(&compiled.stderr);
    assert!(stderr.contains("unit.c:2:38: warning: implicit declaration of function 'strlen'"), "{stderr}");
    assert_eq!(hearth_runs(source, "slotted").unwrap(), "5");
    let strict = run(
        &hearthc(),
        &[
            "-c",
            c.to_str().unwrap(),
            "--emit",
            "slotted",
            "--standard",
            "c17",
            "-o",
            dir.join("strict.o").to_str().unwrap(),
        ],
    );
    assert!(!strict.status.success());
    assert!(String::from_utf8_lossy(&strict.stderr).contains("error:"), "{:?}", strict);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_defines_and_the_include_directories_reach_the_unit() {
    let dir = directory("define");
    let sub = dir.join("sub");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(sub.join("cfg.h"), "#define TWO 2\nint twice(int);\n").unwrap();
    let c = dir.join("unit.c");
    std::fs::write(&c, "#include <stdio.h>\n#include \"cfg.h\"\nint twice(int x) { return x * TWO; }\nint main(void) { printf(\"%d %d %d\\n\", twice(21), VALUE, FN(3)); return 0; }\n").unwrap();
    let object = dir.join("unit.o");
    let binary = dir.join("unit");
    let compiled = run(
        &hearthc(),
        &[
            "-c",
            c.to_str().unwrap(),
            "--emit",
            "slotted",
            "-DVALUE=7",
            "-DFN(x)=((x)+1)",
            "--include",
            sub.to_str().unwrap(),
            "-o",
            object.to_str().unwrap(),
        ],
    );
    assert!(compiled.status.success(), "{}", String::from_utf8_lossy(&compiled.stderr));
    let linked = run(Path::new("gcc"), &["-o", binary.to_str().unwrap(), object.to_str().unwrap()]);
    assert!(linked.status.success());
    let executed = run(&binary, &[]);
    assert_eq!(String::from_utf8_lossy(&executed.stdout).trim(), "42 7 4");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_static_function_is_a_local_symbol_of_its_unit() {
    // Two units each keep a `static helper` of their own: the objects link, each
    // exported function reaches its unit's, and `nm` reads the helper as local.
    let first = "static int helper(int x) { return x + 1; }\nint first(int x) { return helper(x); }\n";
    let second = "static int helper(int x) { return x * 10; }\nint second(int x) { return helper(x); }\n";
    let main = "#include <stdio.h>\nint first(int);\nint second(int);\nint main(void) { printf(\"%d %d\\n\", first(4), second(4)); return 0; }\n";
    for emission in ["allocated", "slotted"] {
        let dir = directory("static");
        let objects = [dir.join("first.o"), dir.join("second.o")];
        for (source, object) in [(first, &objects[0]), (second, &objects[1])] {
            let c = dir.join(format!("{}.c", object.file_stem().unwrap().to_str().unwrap()));
            std::fs::write(&c, source).unwrap();
            let compiled =
                run(&hearthc(), &["-c", c.to_str().unwrap(), "--emit", emission, "-o", object.to_str().unwrap()]);
            assert!(compiled.status.success(), "{}", String::from_utf8_lossy(&compiled.stderr));
            let symbols = run(Path::new("nm"), &[object.to_str().unwrap()]);
            let symbols = String::from_utf8_lossy(&symbols.stdout);
            let helper = symbols.lines().find(|line| line.ends_with(" helper")).unwrap_or_else(|| panic!("{symbols}"));
            // `nm` writes the address, the type and the name; a local symbol's type is `t`.
            assert_eq!(helper.split_whitespace().nth(1), Some("t"), "{emission}: {helper}");
        }
        let main_c = dir.join("main.c");
        std::fs::write(&main_c, main).unwrap();
        let binary = dir.join("program");
        let linked = run(
            Path::new("gcc"),
            &[
                "-o",
                binary.to_str().unwrap(),
                main_c.to_str().unwrap(),
                objects[0].to_str().unwrap(),
                objects[1].to_str().unwrap(),
            ],
        );
        assert!(linked.status.success(), "{emission}: {}", String::from_utf8_lossy(&linked.stderr));
        let executed = run(&binary, &[]);
        assert_eq!(String::from_utf8_lossy(&executed.stdout).trim(), "5 40", "{emission}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
