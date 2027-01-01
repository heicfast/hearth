//! The host expansion against `gcc -E`: the same token sequences for every source
//! of the corpus, compared token by token (kind and spelling), so that whitespace
//! does not matter. `gcc` is the oracle for the language; the engine must agree with
//! it wherever the two read the same directives. Conditional compilation and
//! includes are not part of these sources: they belong to the walk (ADR 0005).

use hearth_abi::TokenKind;
use hearth_frontend::pp::{expand, prepare, render};
use hearth_frontend::reference;

/// Sources that use only `#define` and `#undef`. Every one is expanded by `gcc`
/// and by Hearth.
const CORPUS: &[&str] = &[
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
    let output = std::process::Command::new("gcc")
        .args(["-E", "-P", "-std=gnu99", "-Wall"])
        .arg(&path)
        .output()
        .expect("gcc is installed");
    std::fs::remove_file(&path).ok();
    assert!(output.status.success(), "gcc failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8(output.stdout).expect("gcc output is UTF-8")
}

fn hearth(source: &str) -> Result<Vec<(TokenKind, String)>, hearth_abi::pp::expand::PpError> {
    let prepared = prepare(source.as_bytes())?;
    let expansion = expand(&prepared)?;
    Ok(expansion
        .output
        .iter()
        .map(|token| {
            let kind = TokenKind::from_raw(token.kind).expect("the lexer's kinds are representable");
            let text = render(
                &hearth_frontend::pp::Expansion { output: vec![*token], arena: expansion.arena.clone() },
                &prepared,
            );
            (kind, text)
        })
        .collect())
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
