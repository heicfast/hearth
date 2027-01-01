//! The host expansion against `gcc -E`: the same token sequences for every source
//! of the corpus, compared token by token (kind and spelling), so that whitespace
//! does not matter. `gcc` is the oracle for the language; the engine must agree with
//! it wherever the two read the same directives. Conditional compilation and
//! includes are not part of these sources: they belong to the walk (ADR 0005).

use hearth_abi::TokenKind;
use hearth_frontend::pp::render;
use hearth_frontend::reference;

/// Sources that use only `#define` and `#undef`. Every one is expanded by `gcc`
/// and by Hearth.
const CORPUS: &[&str] = &[
    "#if 0\n#define BAD(\n#define WORSE x ##\n#define NO_VA __VA_ARGS__\n#endif\nint after;\n",
    "#define x 3\n#define f(a) f(x * (a))\n#undef x\n#define x 2\n#define g f\n#define z z[0]\n#define h g(~\n#define m(a) a(w)\n#define w 0,1\n#define t(a) a\n#define p() int\n#define q(x) x\n#define r(x,y) x ## y\n#define str(x) # x\nf(y+1) + f(f(z)) % t(t(g)(0) + t)(1);\ng(x+(3,4)-w) | h 5) & m\np() i[q()] = { q(1), r(2,3), r(4,), r(,5), r(,) }\nchar x[] = str(<newline>);\n",
    "#define f(a) a*g\n#define g(a) f(a)\nf(2)(9)\n",
    "#define f(a) a\n#define g(a) f(a)\nf(g)(2)\ng(g)(2)\n",
    "#define x 1 + x\nx x x\n",
    "#define a b\n#define b c\n#define c a\na b c\n",
    "#define cat(x,y) x ## y\ncat(a,b) cat(a,1) cat(1,2) cat(,x) cat(x,) cat(,)\ncat(+,+) cat(<,<) cat(a,b)c cat(a,cat(b,c))\n",
    "#define h(x) x ## y\nh() h(z)\n",
    "#define str(x) # x\nstr() str( ) str(a) str(\"hi\") str('c') str(a b) str(  a   b  ) str(a+b) str(\"a\" \"b\")\n",
    "#define xstr(s) str(s)\n#define str(s) # s\n#define foo 4\nstr(foo) xstr(foo) xstr(str(foo))\n",
    "#define glue(a,b) a ## b\n#define x 1\nglue(x,x) xglue(x,x)\n#define xglue(a,b) glue(a,b)\nxglue(x,x)\n",
    "#define eprintf(...) fprintf(stderr, __VA_ARGS__)\neprintf(\"%s\", \"x\")\n",
    "#define show(...) __VA_ARGS__\nshow() show(a) show(a, b) show((a, b)) show(a, (b, c))\n",
    "#define show(args...) f(args)\nshow(a, b)\nshow()\nshow(,)\n",
    "#define log(fmt, ...) printf(fmt, ##__VA_ARGS__)\nlog(\"x\") log(\"x\", 1) log(\"x\", 1, 2)\n",
    "#define log(fmt, ...) printf(fmt, ##__VA_ARGS__)\nlog(\"x\", ) log(\"x\", , 1) log()\n",
    "#define named(fmt, args...) printf(fmt, ## args)\nnamed(\"x\") named(\"x\", ) named(\"x\", 1) named()\n",
    "#define f(fmt, ...) printf(fmt __VA_OPT__(,) __VA_ARGS__)\nf(\"x\") f(\"x\", 1)\n",
    "#define g(x, ...) __VA_OPT__(x) __VA_OPT__(,) __VA_ARGS__\ng(1) g(1, 2) g(1, 2, 3)\n",
    "#define EMPTY\n#define f(x) [x]\nf(EMPTY) f() f(EMPTY EMPTY) EMPTY f(1) EMPTY\n",
    "#define LPAREN (\n#define RPAREN )\n#define f(x) x\nf LPAREN 1 RPAREN\n#define g(x) f x\n",
    "#define f(x) x\nf(\n1\n)\nf ( 1 )\nf(1) f( 2 )\n",
    "#define A 1\n#define B 2\n#define C A + B\n#define D C * C\nD\n",
    "#define f(x) g(x)\n#define g(x) f(x)\nf(1)(2)(3)\n",
    "#define p(x) x\n#define q(x) p(p(x))\nq(q(1))\n",
    "#define m !m\nm\n#define n m\nn\n",
    "#define f(a,b,c) a b c\nf(1,2,3) f((1,2),3,4) f(1,(2,3),4) f(1,2,(3,4))\n",
    "#define twice(x) ((x) + (x))\ntwice(twice(1))\n",
    "#define semicolon ;\nint a semicolon\n",
    "#define hash #\nhash hash\n",
    "#define h(x) x ## y\n#define g(x) h(x)\ng(a) g() h(1) h()\n",
    "#define f(x) x ## x\n#define g(x) f(x)\ng(1) g()\n",
    "#define a(x) x\n#define b(x) a(a(x))\n#define c(x) b(b(x))\nc(c(1))\n",
    "#define f(x) x ## x\nf() f(1) f(a) f(+)\n",
    "#define stringize(x) #x\n#define expand(x) stringize(x)\n#define concat(a,b) a##b\nexpand(concat(1,2)) stringize(concat(1,2))\n",
    "#define f(x) x\nf(f) f(g)\n",
    "#define apply(f, x) f(x)\n#define inc(x) ((x) + 1)\napply(inc, 2) apply(f, 1)\n",
    "#define f(x) x\n#define g f\ng\n(1)\n",
    "#define a 1\n#define b a\n#define c b\na b c\n#undef a\nb c\n",
    "#define f(x) x\nf(\n)\nf(  )\n",
    "#define x 1\n#define y x\nx + y\n#undef x\n#define x 2\nx + y\n",
    "#define f(x) #x\nf(  )\nf(\n)\n",
    "#define str(x) # x\nstr(a\nb)\n",
    "#define f(x) (x)\nf(a\\\nb)\n",
    "#def\\\nine x 1\nx\n",
    "#define f(a) a\nf(1) /* comment */ f(2)\n",
    "#if 1 + 1 == 2\nint yes;\n#else\nint no;\n#endif\n",
    "#if 0\nthis is 'not' code \" and may be lexed oddly\n#else\nint b;\n#endif\n",
    "#define A 1\n#if defined(A) && A == 1\nint a;\n#elif defined(B)\nint b;\n#else\nint c;\n#endif\n",
    "#define A 2\n#if A == 1\nint one;\n#elif A == 2\nint two;\n#elif A == 3\nint three;\n#else\nint other;\n#endif\n",
    "#ifdef X\nint x;\n#endif\n#ifndef X\nint y;\n#endif\n#define X\n#ifdef X\nint x2;\n#endif\n",
    "#if 1\n#if 0\nint inner;\n#else\nint inner_else;\n#endif\nint outer;\n#endif\n",
    "#if defined X\nint a;\n#else\nint b;\n#endif\n#define X\n#if defined(X)\nint c;\n#endif\n",
    "#if (1 << 4) == 0x10 && 010 == 8 && 0b101 == 5\nint bases;\n#endif\n",
    "#if -1 < 0\nint signed_cmp;\n#endif\n#if -1 > 0u\nint unsigned_cmp;\n#endif\n",
    "#if 'A' == 65 && '\\n' == 10 && '\\x41' == 'A' && '\\0' == 0\nint chars;\n#endif\n",
    "#if 1 ? 2 : (1 / 0)\nint ternary;\n#endif\n#if 0 && (1 / 0)\nint short_circuit;\n#endif\n#if 1 || (1 / 0)\nint short_circuit_or;\n#endif\n",
    "#if 7 / 2 == 3 && 7 % 2 == 1 && -7 / 2 == -3\nint division;\n#endif\n",
    "#if 18446744073709551615ULL == -1LL\nint wrap;\n#endif\n",
    "#if UNDEFINED_IDENTIFIER\nint no;\n#else\nint identifiers_are_zero;\n#endif\n#if UNDEFINED_IDENTIFIER == 0\nint yes;\n#endif\n",
    "#define EMPTY\n#if EMPTY 1 == 1\nint expanded_before_eval;\n#endif\n",
    "#define FOO(x) x\n#if FOO(1) == 1\nint function_macro_in_if;\n#endif\n",
    "#if 1\n#define INSIDE 1\n#endif\n#ifdef INSIDE\nint defined_inside;\n#endif\n",
    "#if 0\n#define SKIPPED 1\n#error this is not reached\n#endif\n#ifdef SKIPPED\nint no;\n#else\nint not_defined_in_skipped;\n#endif\n",
    "#if 0\n#elif 1\nint taken;\n#elif 1\nint not_taken;\n#else\nint no;\n#endif\n",
    "#if 0\n#else\nint else_taken;\n#endif\n#if 1\n#else\nint never;\n#endif\n#if 1\n#elif 1\nint never_either;\n#endif\n",
    "#define X 1\n#undef X\n#ifdef X\nint no;\n#else\nint undefined;\n#endif\n",
    "#if 1\nint a;\n#else\n#if 0\nint b;\n#endif\n#endif\nint after;\n",
    "#if 1\nint line = __LINE__;\n#endif\n",
    "#if 1 == 1 == 1\nint chained;\n#endif\n#if !0 && !!1 && ~0 == -1\nint unary;\n#endif\n",
    "#if (1 + 2) * 3 == 9 && 1 + 2 * 3 == 7\nint precedence;\n#endif\n#if 1 & 3 == 3\nint bitand;\n#endif\n",
    "#if 1\n#elif 1 / 0\nint never_evaluated;\n#endif\n",
    "#if 0\n#elif 0\n#elif 1\nint third;\n#endif\n",
    "#define P(q) q\n#if P(defined NOPE)\nint no;\n#else\nint defined_inside_macro;\n#endif\n",
    "void f(void){\n  if( a ){\n    b();\n  }else\n#if 1\n    if( x ){\n      y();\n    }else\n#endif\n    /*if( !cond )*/{\n      if( pTask->file2.pFd==0 ){\n        assert( 1 );\n      }\n    }\n}\n",
    "int a = 1 /* comment */ + 2;\nint b = /* leading */ 3;\n/* only a comment */\nint c = 4; // trailing\nint d = 5;\n",
];

fn tokens_of(text: &str) -> Vec<(TokenKind, String)> {
    let bytes = text.as_bytes();
    reference::lex(bytes)
        .into_iter()
        .map(|token| {
            let mut spelling = Vec::new();
            let mut index = token.off as usize;
            while index < token.off as usize + token.len as usize {
                if bytes[index] == b'\\'
                    && index + 1 < token.off as usize + token.len as usize
                    && bytes[index + 1] == b'\n'
                {
                    index += 2;
                    continue;
                }
                spelling.push(bytes[index]);
                index += 1;
            }
            (token.kind, String::from_utf8_lossy(&spelling).into_owned())
        })
        .collect()
}

fn gcc(source: &str) -> String {
    let dir = std::env::temp_dir().join(format!("hearth-pp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temporary directory");
    let path = dir.join(format!("{}-{}.c", module_path!().replace(':', "_"), source.len()));
    std::fs::write(&path, source).expect("write the source");
    let output = gcc_at(&path);
    std::fs::remove_file(&path).ok();
    output
}

/// The preprocessed text of the source stored at `path`, as gcc reports it for
/// that path.
fn gcc_at(path: &std::path::Path) -> String {
    let output = std::process::Command::new("gcc")
        .args(["-E", "-P", "-std=gnu99", "-Wall"])
        .arg(path)
        .output()
        .expect("gcc is installed");
    assert!(output.status.success(), "gcc failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8(output.stdout).expect("gcc output is UTF-8")
}

/// `tests/data/macros.c`, the unit the GPU's expansion workers are compared on,
/// expands as gcc expands it, under the path gcc is given, for `__FILE__`.
#[test]
fn the_macro_forms_file_expands_like_gcc_does() {
    let source =
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/macros.c"))
            .expect("macros.c is in the repository");
    let dir = std::env::temp_dir().join(format!("hearth-pp-forms-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temporary directory");
    let path = dir.join("macros.c");
    std::fs::write(&path, &source).expect("write the source");
    let expected = tokens_of(&gcc_at(&path));
    let mut files = std::collections::HashMap::new();
    files.insert(path.to_string_lossy().into_owned(), source.into_bytes());
    let name = path.to_string_lossy().into_owned();
    let actual = unit_tokens(&name, hearth_frontend::pp::MemoryHeaders { files, directories: Vec::new() })
        .expect("Hearth expands the macro forms");
    std::fs::remove_file(&path).ok();
    let first = actual.iter().zip(&expected).position(|(actual, expected)| actual != expected);
    assert_eq!(actual, expected, "the tokens differ from gcc's from token {first:?} on");
}

fn hearth(source: &str) -> Result<Vec<(TokenKind, String)>, hearth_abi::pp::expand::PpError> {
    let mut files = std::collections::HashMap::new();
    files.insert("file.c".to_string(), source.as_bytes().to_vec());
    unit_tokens("file.c", hearth_frontend::pp::MemoryHeaders { files, directories: Vec::new() })
}

#[test]
fn every_source_expands_like_gcc_does() {
    let mut failures = Vec::new();
    for (index, source) in CORPUS.iter().enumerate() {
        let expected = tokens_of(&gcc(source));
        let actual = std::panic::catch_unwind(|| hearth(source));
        match actual {
            Ok(Ok(actual)) if actual == expected => {}
            Ok(Ok(actual)) => failures.push(format!(
                "source {index} differs\n  gcc:    {expected:?}\n  hearth: {actual:?}\n  source: {source}"
            )),
            Ok(Err(error)) => failures.push(format!("source {index} failed: {error:?}\n  source: {source}")),
            Err(_) => failures.push(format!("source {index} panicked\n  source: {source}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A source with headers beside it, written to a directory before `gcc` and Hearth
/// read it.
struct WithHeaders {
    source: &'static str,
    /// Path relative to the directory, and contents.
    headers: &'static [(&'static str, &'static str)],
}

const HEADER_CASES: &[WithHeaders] = &[
    WithHeaders { source: "#include \"a.h\"\nint after;\n", headers: &[("a.h", "int from_a;\n")] },
    WithHeaders {
        source: "#include \"a.h\"\n#include \"a.h\"\nint after;\n",
        headers: &[("a.h", "#pragma once\nint from_a;\n")],
    },
    WithHeaders {
        source: "#include \"a.h\"\n#include \"a.h\"\nint after;\n",
        headers: &[("a.h", "#ifndef A_H\n#define A_H\nint from_a;\n#endif\n")],
    },
    WithHeaders {
        source: "#include \"a.h\"\nint x = A + B;\n",
        headers: &[("a.h", "#include \"b.h\"\n#define A (B + 1)\n"), ("b.h", "#define B 2\n")],
    },
    WithHeaders { source: "#include <c.h>\nint x = C;\n", headers: &[("c.h", "#define C 3\n")] },
    WithHeaders {
        source: "#if __has_include(\"a.h\") && !__has_include(\"nope.h\")\nint found;\n#endif\n",
        headers: &[("a.h", "")],
    },
    WithHeaders {
        source: "#include \"d.h\"\nint after;\n",
        headers: &[
            ("d.h", "#define NAME d\n#include \"e.h\"\nint in_d = NAME_LEN;\n"),
            ("e.h", "#define NAME_LEN 1\n"),
        ],
    },
    WithHeaders {
        source: "#define HEADER \"a.h\"\n#include HEADER\nint after;\n",
        headers: &[("a.h", "int from_a;\n")],
    },
    WithHeaders {
        source: "#include \"sub/a.h\"\nint after;\n",
        headers: &[("sub/a.h", "#include \"b.h\"\n"), ("sub/b.h", "int from_b;\n")],
    },
    WithHeaders {
        source: "#include \"a.h\"\nint after;\n",
        headers: &[("a.h", "#if 0\nint skipped;\n#endif\nint from_a;\n")],
    },
    WithHeaders {
        source: "#ifndef OUTER\n#define OUTER 1\n#include \"a.h\"\nint after = FROM_A;\n#endif\n",
        headers: &[("a.h", "#ifdef OUTER\n#define FROM_A 1\n#endif\n")],
    },
    WithHeaders {
        source: "#include \"lines.h\"\nint line = __LINE__;\nconst char *file = __FILE__;\n",
        headers: &[(
            "lines.h",
            "#line 100 \"renamed\"\nint a = __LINE__;\nconst char *inside = __FILE__;\n#line 7\nint b = __LINE__;\n",
        )],
    },
];

fn memory_headers(
    main: &str,
    source: &str,
    headers: &[(&str, &str)],
    directory: &str,
) -> hearth_frontend::pp::MemoryHeaders {
    let mut set = hearth_frontend::pp::MemoryHeaders::default();
    set.files.insert(main.to_string(), source.as_bytes().to_vec());
    for (path, contents) in headers {
        set.files.insert(format!("{directory}/{path}"), contents.as_bytes().to_vec());
    }
    set.directories.push(directory.to_string());
    set
}

/// Hearth's tokens for a unit read through `headers`, main file `main`.
fn unit_tokens(
    main: &str,
    headers: hearth_frontend::pp::MemoryHeaders,
) -> Result<Vec<(TokenKind, String)>, hearth_abi::pp::expand::PpError> {
    let (expansion, _) = hearth_frontend::pp::preprocess(Box::new(headers), main)?;
    Ok(expansion
        .output
        .iter()
        .map(|token| {
            let kind = TokenKind::from_raw(token.kind).expect("the lexer's kinds are representable");
            let text = render(&hearth_frontend::pp::Expansion {
                output: vec![*token],
                arena: expansion.arena.clone(),
                slabs: expansion.slabs.clone(),
            });
            (kind, text)
        })
        .collect())
}

#[test]
fn headers_are_included_as_gcc_includes_them() {
    let dir = std::env::temp_dir().join(format!("hearth-pp-headers-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temporary directory");
    let directory = dir.to_string_lossy().into_owned();
    let mut failures = Vec::new();
    for (index, case) in HEADER_CASES.iter().enumerate() {
        for (path, contents) in case.headers {
            let target = dir.join(path);
            std::fs::create_dir_all(target.parent().expect("a directory")).expect("directory for a header");
            std::fs::write(&target, contents).expect("write a header");
        }
        let main = dir.join(format!("main{index}.c"));
        std::fs::write(&main, case.source).expect("write the main file");
        let output = std::process::Command::new("gcc")
            .args(["-E", "-P", "-std=gnu99", "-Wall", "-I", &directory])
            .arg(&main)
            .output()
            .expect("gcc is installed");
        assert!(output.status.success(), "gcc failed: {}", String::from_utf8_lossy(&output.stderr));
        let expected = tokens_of(&String::from_utf8(output.stdout).expect("gcc output is UTF-8"));
        let main_path = main.to_string_lossy().into_owned();
        let actual = std::panic::catch_unwind(|| {
            unit_tokens(&main_path, memory_headers(&main_path, case.source, case.headers, &directory))
        });
        match actual {
            Ok(Ok(actual)) if actual == expected => {}
            Ok(Ok(actual)) => failures.push(format!(
                "case {index} differs\n  gcc:    {expected:?}\n  hearth: {actual:?}\n  source: {}",
                case.source
            )),
            Ok(Err(error)) => failures.push(format!("case {index} failed: {error:?}\n  source: {}", case.source)),
            Err(_) => failures.push(format!("case {index} panicked\n  source: {}", case.source)),
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_missing_header_is_reported() {
    let mut files = std::collections::HashMap::new();
    files.insert("main.c".to_string(), b"#include \"nope.h\"\n".to_vec());
    let headers = hearth_frontend::pp::MemoryHeaders { files, directories: Vec::new() };
    assert_eq!(
        hearth_frontend::pp::preprocess(Box::new(headers), "main.c").err(),
        Some(hearth_abi::pp::expand::PpError::MissingHeader { line: 1 })
    );
}

#[test]
fn include_next_searches_after_the_directory_of_the_including_file() {
    // Two directories hold a header of the same name; a header found in the first
    // one reaches the second with `#include_next`. A header included by its path
    // was found by no directory, so its `#include_next` searches from the first
    // directory, as does one in the primary file (where gcc warns).
    let dir = std::env::temp_dir().join(format!("hearth-pp-next-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (first, second, other) = (dir.join("first"), dir.join("second"), dir.join("other"));
    for directory in [&first, &second, &other] {
        std::fs::create_dir_all(directory).expect("directory for a header");
    }
    std::fs::write(
        first.join("chain.h"),
        "#ifndef FIRST_CHAIN_H\n#define FIRST_CHAIN_H\nint first_chain;\n#include_next <chain.h>\n#endif\n",
    )
    .expect("write a header");
    std::fs::write(second.join("chain.h"), "int second_chain;\n").expect("write a header");
    std::fs::write(other.join("wrap.h"), "int from_wrap;\n#include_next <chain.h>\n").expect("write a header");
    let wrap = other.join("wrap.h").to_string_lossy().into_owned();
    let sources = [
        "#include <chain.h>\nint after;\n".to_string(),
        format!("#include \"{wrap}\"\nint after;\n"),
        "#include_next <chain.h>\nint after;\n".to_string(),
    ];
    let mut failures = Vec::new();
    for (index, source) in sources.iter().enumerate() {
        let main = dir.join(format!("main{index}.c"));
        std::fs::write(&main, source).expect("write the main file");
        let gcc = std::process::Command::new("gcc")
            .args(["-E", "-P", "-std=gnu99", "-I"])
            .arg(&first)
            .arg("-I")
            .arg(&second)
            .arg(&main)
            .output()
            .expect("gcc is installed");
        assert!(gcc.status.success(), "gcc failed: {}", String::from_utf8_lossy(&gcc.stderr));
        let expected = tokens_of(&String::from_utf8(gcc.stdout).expect("gcc output is UTF-8"));
        let files = std::collections::HashMap::from([
            (main.to_string_lossy().into_owned(), source.as_bytes().to_vec()),
            (first.join("chain.h").to_string_lossy().into_owned(), std::fs::read(first.join("chain.h")).expect("read")),
            (
                second.join("chain.h").to_string_lossy().into_owned(),
                std::fs::read(second.join("chain.h")).expect("read"),
            ),
            (wrap.clone(), std::fs::read(&wrap).expect("read")),
        ]);
        let headers = hearth_frontend::pp::MemoryHeaders {
            files,
            directories: vec![first.to_string_lossy().into_owned(), second.to_string_lossy().into_owned()],
        };
        let actual = std::panic::catch_unwind(|| unit_tokens(&main.to_string_lossy(), headers));
        match actual {
            Ok(Ok(actual)) if actual == expected => {}
            Ok(Ok(actual)) => failures.push(format!(
                "case {index} differs\n  gcc:    {expected:?}\n  hearth: {actual:?}\n  source: {source}"
            )),
            Ok(Err(error)) => failures.push(format!("case {index} failed: {error:?}\n  source: {source}")),
            Err(_) => failures.push(format!("case {index} panicked\n  source: {source}")),
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The tokens of an expansion as (kind, spelling, line, file index, space): the
/// spelling arena offsets of two expansions of the same unit need not agree.
fn shaped(
    tokens: &[hearth_abi::pp::expand::PpToken],
    arena: &[u8],
    slabs: &[Vec<u8>],
) -> Vec<(TokenKind, String, u32, u16, bool)> {
    tokens
        .iter()
        .map(|token| {
            let text = render(&hearth_frontend::pp::Expansion {
                output: vec![*token],
                arena: arena.to_vec(),
                slabs: slabs.to_vec(),
            });
            (TokenKind::from_raw(token.kind).expect("lexer kind"), text, token.line, token.file, token.space)
        })
        .collect()
}

#[test]
fn ranges_expanded_one_worker_after_another_match_the_walk() {
    let mut failures = Vec::new();
    for (index, source) in CORPUS.iter().enumerate() {
        let mut files = std::collections::HashMap::new();
        files.insert("file.c".to_string(), source.as_bytes().to_vec());
        let headers = hearth_frontend::pp::MemoryHeaders { files, directories: Vec::new() };
        let (expansion, context) = match hearth_frontend::pp::preprocess(Box::new(headers), "file.c") {
            Ok(result) => result,
            Err(_) => continue,
        };
        let expected = shaped(&expansion.output, &expansion.arena, &expansion.slabs);
        for range_len in [1u32, 2, 3, 7, 64] {
            let mut files = std::collections::HashMap::new();
            files.insert("file.c".to_string(), source.as_bytes().to_vec());
            let headers = hearth_frontend::pp::MemoryHeaders { files, directories: Vec::new() };
            match context.expand_in_ranges(Box::new(headers), range_len) {
                Ok((actual, arena)) if shaped(&actual, &arena, &expansion.slabs) == expected => {}
                Ok((actual, _)) => failures.push(format!(
                    "source {index}, ranges of {range_len}: {} tokens against the walk's {}\n  source: {source}",
                    actual.len(),
                    expected.len()
                )),
                Err(error) => {
                    failures.push(format!("source {index}, ranges of {range_len}: {error:?}\n  source: {source}"))
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn the_kernel_transcription_of_the_directive_pass_matches_the_host_decoder() {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data");
    let mut sources: Vec<Vec<u8>> = Vec::new();
    for entry in std::fs::read_dir(data).expect("tests/data exists") {
        let path = entry.expect("directory entry").path();
        if path.extension().is_some_and(|e| e == "c") {
            sources.push(std::fs::read(&path).expect("readable corpus file"));
        }
    }
    sources.push(
        b"#define f(a, b) a + b\n#define g(x, ...) f(x, __VA_ARGS__)\n#define h(x) x ## y\nint z = g(1, 2);\n".to_vec(),
    );
    let borrowed: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();
    let slab = hearth_frontend::Slab::new(&borrowed).expect("slab");
    let tokens = hearth_frontend::reference_of_slab(&slab);
    let model = hearth_frontend::model_decode(&slab, &tokens);
    let decoded = hearth_frontend::Decoded {
        slab: slab.clone(),
        tokens: tokens.clone(),
        directives: model.dir_records[..model.dir_count as usize].to_vec(),
        params: model.params.clone(),
        hashes_head: Vec::new(),
        block_counts: Vec::new(),
        timing: Default::default(),
    };
    let differences = hearth_frontend::compare_decode(&decoded, &borrowed).expect("host decoding");
    assert!(differences.is_empty(), "{differences:#?}");
}
