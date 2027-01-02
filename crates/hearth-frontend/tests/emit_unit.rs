//! A whole unit's object written by `hearth_frontend::codegen`, linked with a `main` GCC
//! compiles and run, against the same unit GCC compiles: the calls between functions, the static functions and
//! objects, the arguments in integer and SSE registers and on the stack, the
//! structures passed and returned by registers and by memory, the variadic functions
//! and `va_arg`, the string constants and the addresses in static initializers.

use std::process::Command;

use hearth_frontend::bind::bind;
use hearth_frontend::declare::read;
use hearth_frontend::pp::{self, MemoryHeaders};

/// A scenario: the unit, what `main` needs declared, and what `main` does.
struct Scenario {
    source: &'static str,
    declarations: &'static str,
    main: &'static str,
}

const SCENARIOS: &[Scenario] = &[
    Scenario {
        source: r#"
int first(int n) {
  retry:
  n += 1;
  if (n < 5) goto retry;
  return n;
}
int second(int n) {
  retry:
  n *= 2;
  if (n < 100) goto retry;
  return n;
}
"#,
        declarations: "int first(int); int second(int);",
        main: r#"printf("%d %d\n", first(0), second(3));"#,
    },
    // A call passing one eightbyte on the stack, from frames of four sizes: the
    // callee's aligned SSE stores on its own stack fault unless every caller hands it
    // the stack 16-byte aligned, which the ABI requires at every call.
    Scenario {
        source: r#"
extern int printf(const char *, ...);
int seven(int a, int b, int c, int d, int e, int f, int g) { return printf("%d %d %.1f\n", a + g, b + f, 1.5); }
int one(int n) { int x = n; return seven(1, 2, 3, 4, 5, 6, x); }
int two(int n) { int x = n; int y = n * 2; return seven(1, 2, 3, 4, 5, 6, x + y); }
int three(int n) { int x = n; int y = n * 2; int z = n * 3; return seven(1, 2, 3, 4, 5, 6, x + y + z); }
int four(int n) { int x = n; int y = n * 2; int z = n * 3; int w = n * 4; return seven(1, 2, 3, 4, 5, 6, x + y + z + w); }
"#,
        declarations: "int one(int); int two(int); int three(int); int four(int);",
        main: r#"printf("%d\n", one(7) + two(7) + three(7) + four(7));"#,
    },
    // Static objects of different bodies under one name: each body's own.
    Scenario {
        source: r#"
int first(void) { static const char *const names[] = { "a", "b", 0 }; return names[0][0] + names[1][0]; }
int second(void) { static const char *const names[] = { "x", "yy", 0 }; return names[0][0] * names[1][1]; }
int third(void) { static int n = 5; static int m = 7; n++; return n * 10 + m; }
int fourth(void) { static int n = 9; n += 2; return n; }
int fifth(void) { static const char *const names[] = { "a", "b", 0 }; return names[1][1]; }
"#,
        declarations: "int first(void); int second(void); int third(void); int fourth(void); int fifth(void);",
        main: r#"printf("%d %d %d %d %d\n", first(), second(), third(), fourth(), fifth());"#,
    },
    // A structure passed by value from a unit's function to another, and a pointer
    // to one: the bytes in the registers, and the address alone.
    Scenario {
        source: r#"
struct Pair { int a, b; };
struct Pair make(int a, int b) { struct Pair p; p.a = a; p.b = b; return p; }
int use_pair(struct Pair p) { return p.a * 10 + p.b; }
int use_two(struct Pair p, struct Pair q) { return use_pair(p) * 100 + use_pair(q); }
int use_ref(struct Pair *p) { return p->a * 10 + p->b; }
int both(void) { struct Pair p = make(1, 2); struct Pair q = make(5, 6); return use_two(p, q) + use_ref(&p) + use_pair(p); }
"#,
        declarations: "struct Pair { int a, b; }; int both(void);",
        main: r#"printf("%d\n", both());"#,
    },
    Scenario {
        source: r#"
struct Big { long v[3]; };
double twice(double *d) { *d *= 2; return *d; }
long first(long *p) { return p[0]; }
int whole(struct Big *b) { return (int)(b->v[0] + b->v[1] + b->v[2]); }
int address_of_locals(void) {
    struct Big b = { { 1, 2, 3 } };
    double d = 1.5;
    long sum = twice(&d) + first(b.v) + whole(&b);
    return (int)sum;
}
"#,
        declarations: "struct Big { long v[3]; }; double twice(double *); long first(long *); int whole(struct Big *); int address_of_locals(void);",
        main: r#"printf("%d\n", address_of_locals());"#,
    },
    Scenario {
        source: r#"
int copies(char *out, const char *in) { __builtin_memcpy(out, in, 4); return (int)__builtin_strlen(in); }
int spread(char *out, char c) { __builtin_memset(out, c, 3); return out[0] + out[1] + out[2]; }
int order(const char *a, const char *b) { return __builtin_strcmp(a, b) * 10 + __builtin_memcmp(a, b, 2); }
unsigned swapped(unsigned x) { return __builtin_bswap32(x) + __builtin_bswap16((unsigned short)x); }
"#,
        declarations: "int copies(char *, const char *); int spread(char *, char); int order(const char *, const char *); unsigned swapped(unsigned);",
        main: r#"char buf[8]; char c[8] = "abcd"; printf("%d %d %d %u\n", copies(buf, c), spread(buf, 'x'), order("ab", "ac"), swapped(0x12345678u));"#,
    },
    Scenario {
        source: r#"
static int counter = 7;
int bump(int by) { counter += by; return counter; }
int twice(int x) { return 2 * x; }
static int thrice(int x) { return 3 * x; }
int call_thrice(int x) { return thrice(x); }
int apply(int (*f)(int), int x) { return f(x); }
int sum7(int a, int b, int c, int d, int e, int f, int g) { return a + b + c + d + e + f + g; }
int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
"#,
        declarations: "int bump(int); int twice(int); int call_thrice(int); int apply(int (*)(int), int); int sum7(int, int, int, int, int, int, int); int fib(int);",
        main: r#"printf("%d %d %d %d %d %d\n", bump(3), twice(21), call_thrice(7), apply(twice, 5), sum7(1, 2, 3, 4, 5, 6, 7), fib(10));"#,
    },
    Scenario {
        source: r#"
extern int printf(const char *, ...);
int show(void) { return printf("%d %d %d %d %d %d %d %d %d\n", 1, 2, 3, 4, 5, 6, 7, 8, 9); }
double mix(int a, double b, int c, double d, int e) { return a + b * 2 + c * 3 + d * 4 + e * 5; }
"#,
        declarations: "int show(void); double mix(int, double, int, double, int);",
        main: r#"show(); printf("%.1f\n", mix(1, 2.5, 3, 4.5, 5));"#,
    },
    Scenario {
        source: r#"
struct Pair { int a, b; };
struct Pair make(int a, int b) { struct Pair p = { a, b }; return p; }
int use_pair(struct Pair p) { return p.a * 10 + p.b; }
int use_two(struct Pair p, struct Pair q) { return p.a + q.b; }
struct Mix { int a; double b; };
struct Mix mk(int a, double b) { struct Mix m = { a, b }; return m; }
int use_mix(struct Mix m) { return m.a + (int)m.b; }
"#,
        declarations: "struct Pair { int a, b; }; struct Pair make(int, int); int use_pair(struct Pair); int use_two(struct Pair, struct Pair); struct Mix { int a; double b; }; struct Mix mk(int, double); int use_mix(struct Mix);",
        main: r#"struct Pair p = make(1, 2); struct Mix m = mk(3, 4.5); printf("%d %d %d\n", use_pair(p), use_two(p, make(5, 6)), use_mix(m));"#,
    },
    Scenario {
        source: r#"
struct Big { long v[3]; };
struct Big make_big(long v) { struct Big b = { { v, v * 2, v * 3 } }; return b; }
int use_big(struct Big b) { return (int)(b.v[0] + b.v[1] + b.v[2]); }
"#,
        declarations: "struct Big { long v[3]; }; struct Big make_big(long); int use_big(struct Big);",
        main: r#"printf("%d\n", use_big(make_big(4))); "#,
    },
    Scenario {
        source: r#"
int total(int n, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, n);
    int s = 0;
    for (int i = 0; i < n; i++) s += __builtin_va_arg(ap, int);
    __builtin_va_end(ap);
    return s;
}
double dtotal(int n, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, n);
    double s = 0;
    for (int i = 0; i < n; i++) s += __builtin_va_arg(ap, double);
    __builtin_va_end(ap);
    return s;
}
double mixed(int n, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, n);
    int a = __builtin_va_arg(ap, int);
    double b = __builtin_va_arg(ap, double);
    int c = __builtin_va_arg(ap, int);
    double d = __builtin_va_arg(ap, double);
    __builtin_va_end(ap);
    return a + b + c + d;
}
"#,
        declarations: "int total(int, ...); double dtotal(int, ...); double mixed(int, ...);",
        main: r#"printf("%d %.1f %.1f %.1f\n", total(5, 1, 2, 3, 4, 5), dtotal(3, 1.5, 2.5, 3.0), mixed(4, 1, 2.0, 3, 4.0), dtotal(10, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0));"#,
    },
    Scenario {
        source: r#"
int take(int n, __builtin_va_list ap) {
    int s = 0;
    for (int i = 0; i < n; i++) s += __builtin_va_arg(ap, int);
    return s;
}
double take_d(int n, __builtin_va_list ap) { double t = 0; for (int i = 0; i < n; i++) t += __builtin_va_arg(ap, double); return t; }
int forward(int n, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, n);
    int r = take(n, ap);
    __builtin_va_end(ap);
    return r;
}
double forward_d(int n, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, n);
    double r = take_d(n, ap);
    __builtin_va_end(ap);
    return r;
}
"#,
        declarations: "int forward(int, ...); double forward_d(int, ...);",
        main: r#"printf("%d %.1f\n", forward(4, 1, 2, 3, 4), forward_d(3, 1.5, 2.5, 3.0));"#,
    },
    Scenario {
        source: r#"
int g;
static int s = 5;
long big[4] = { 1, 2 };
const char *msg = "hi there";
int use_globals(void) { g = 3; return g + s + (int)big[1] + (int)msg[1]; }
static int twice2(int x);
int (*fp)(int) = twice2;
static int twice2(int x) { return 2 * x; }
int via_fp(int x) { return fp(x); }
int ticks(void) { static int n = 10; static int m; return ++n + m++; }
int e = 100;
int use_e(void) { extern int e; return e + 1; }
"#,
        declarations: "int use_globals(void); int via_fp(int); extern int g; int ticks(void); int use_e(void);",
        main: r#"printf("%d %d %d\n", use_globals(), via_fp(8), g); printf("%d", ticks()); printf(" %d %d\n", ticks(), use_e());"#,
    },
];

fn directory(name: &str) -> std::path::PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let directory = std::env::temp_dir().join(format!("hearth-emit-unit-{}-{}", std::process::id(), id));
    std::fs::create_dir_all(&directory).expect("the directory is created");
    directory.join(name)
}

fn run(command: &str, args: &[&str]) -> std::process::Output {
    let output = Command::new(command).args(args).output().unwrap_or_else(|error| panic!("{command}: {error}"));
    assert!(
        output.status.success(),
        "{command} {} failed:\n{}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

/// What the scenario's program prints as GCC compiles it at `-O0`.
fn gcc_runs(scenario: &Scenario) -> Result<String, String> {
    let dir = directory("gcc").with_extension("");
    std::fs::create_dir_all(&dir).map_err(|found| found.to_string())?;
    let program =
        format!("#include <stdio.h>\n{}\nint main(void) {{ {} return 0; }}\n", scenario.source, scenario.main);
    let c = dir.join("unit.c");
    let binary = dir.join("unit");
    std::fs::write(&c, program).map_err(|found| found.to_string())?;
    let compiled = Command::new("gcc")
        .args(["-std=gnu99", "-O0", "-o"])
        .arg(&binary)
        .arg(&c)
        .output()
        .map_err(|found| found.to_string())?;
    if !compiled.status.success() {
        return Err(format!("gcc: {}", String::from_utf8_lossy(&compiled.stderr)));
    }
    let output = Command::new(&binary).output().map_err(|found| found.to_string())?;
    let _ = std::fs::remove_dir_all(&dir);
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// What the scenario's program prints with its unit emitted by Hearth, and the
/// directory of the objects, for the test to remove once the outputs agree.
fn hearth_runs(scenario: &'static Scenario, which: usize) -> (Result<String, String>, std::path::PathBuf) {
    let dir = directory("hearth");
    let dir = dir.parent().expect("a parent").to_path_buf();
    (unit_runs(scenario, which, &dir), dir)
}

fn unit_runs(scenario: &'static Scenario, which: usize, dir: &std::path::Path) -> Result<String, String> {
    let source: &'static str = Box::leak(scenario.source.to_string().into_boxed_str());
    let mut files = std::collections::HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    let (expansion, walk) = pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .map_err(|error| format!("the preprocessor: {error:?}"))?;
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [_] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let index = hearth_frontend::index::model(tokens);
    if index.status != 0 {
        return Err(format!("the index: status {}", index.status));
    }
    let mut unit = read(tokens, &index, sources, arena);
    let bound = bind(&mut unit);
    if !bound.errors.is_empty() {
        return Err(format!("the binding: {:?}", bound.errors));
    }
    let bytes = hearth_frontend::codegen::object(&mut unit, &bound, &index).map_err(|error| error.to_string())?;
    if std::env::var_os("HEARTH_EMIT_TRACE").is_some() {
        for (at, record) in unit.ir.iter().enumerate() {
            eprintln!("{at} {record:?}");
        }
    }
    std::fs::create_dir_all(dir).map_err(|found| found.to_string())?;
    let unit_object = dir.join("unit.o");
    std::fs::write(&unit_object, &bytes).map_err(|found| found.to_string())?;
    let main = dir.join("main.c");
    let text =
        format!("#include <stdio.h>\n{}\nint main(void) {{ {} return 0; }}\n", scenario.declarations, scenario.main);
    std::fs::write(&main, text).map_err(|found| found.to_string())?;
    if let Ok(keep) = std::env::var("HEARTH_EMIT_KEEP") {
        let keep = format!("{keep}.{which}");
        std::fs::write(&keep, &bytes).ok();
        std::fs::copy(&main, format!("{keep}.c")).ok();
    }
    let main_object = dir.join("main.o");
    run("gcc", &["-c", main.to_str().unwrap(), "-o", main_object.to_str().unwrap()]);
    let program = dir.join("program");
    run(
        "gcc",
        &["-no-pie", unit_object.to_str().unwrap(), main_object.to_str().unwrap(), "-o", program.to_str().unwrap()],
    );
    let output = Command::new(&program).output().map_err(|found| found.to_string())?;
    if !output.status.success() {
        return Err(format!("the program exited with {}", output.status));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

#[test]
fn whole_units_mean_what_gcc_compiles() {
    let mut disagreements = Vec::new();
    for (index, scenario) in SCENARIOS.iter().enumerate() {
        let gcc = gcc_runs(scenario);
        let (hearth, dir) = hearth_runs(scenario, index);
        match (&gcc, &hearth) {
            (Ok(gcc), Ok(hearth)) if gcc == hearth => {
                // A scenario that agrees leaves nothing behind; one that does not keeps
                // its object and its `main` for looking at.
                if std::env::var_os("HEARTH_EMIT_KEEP").is_none() {
                    let _ = std::fs::remove_dir_all(&dir);
                }
            }
            _ => disagreements.push(format!("{}\n  gcc: {gcc:?}\n  hearth: {hearth:?}", scenario.source.trim())),
        }
    }
    assert!(
        disagreements.is_empty(),
        "{} of {} scenarios differ:\n{}",
        disagreements.len(),
        SCENARIOS.len(),
        disagreements.join("\n")
    );
}
