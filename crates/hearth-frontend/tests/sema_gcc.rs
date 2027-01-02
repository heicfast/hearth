//! The types the semantic pass gives every expression of a body, judged by GCC: the
//! unit is written again with an assertion after each statement that GCC's `typeof`
//! gives each expression in it the type Hearth typed it, and GCC compiles the result.
//! When `HEARTH_SQLITE` names the SQLite amalgamation, every body of it is judged.

use std::collections::HashMap;

use hearth_abi::bind::Tables;
use hearth_abi::body;
use hearth_abi::body::Stmt;
use hearth_abi::expr::Context as _;
use hearth_abi::expr::Expr;
use hearth_abi::pp::expand::PpToken;
use hearth_abi::sema::Context as _;
use hearth_abi::types::{TypeId, TypeKind, VARIADIC};
use hearth_frontend::bind::bind;
use hearth_frontend::declare::{Unit, read};
use hearth_frontend::index::Index;
use hearth_frontend::pp::{self, MemoryHeaders};

/// A unit read, bound and typed body by body.
struct Typed<'a> {
    unit: Unit<'a>,
    index: Index,
    /// The statements of one that are bodies of a `for` that declares, by their first
    /// and last tokens: written in braces of their own.
    braced: Vec<(u32, u32)>,
}

/// The unit of `source` typed.
fn typed(source: &'static str) -> Typed<'static> {
    let mut files = HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    let (expansion, walk) = pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .expect("the unit preprocesses");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [_] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let index = hearth_frontend::index::model(tokens);
    assert_eq!(index.status, 0, "{}", source);
    let mut unit = read(tokens, &index, sources, arena);
    let bound = bind(&mut unit);
    assert!(bound.errors.is_empty(), "{source}: {:?}", bound.errors);
    Typed { unit, index, braced: Vec::new() }
}

impl Typed<'_> {
    /// Reads and types every body of the unit; the bodies are judged by GCC in one
    /// compilation. The errors are the bodies Hearth could not type, and GCC's
    /// complaints.
    fn type_bodies(&mut self, step: usize) -> Vec<(usize, String)> {
        let mut errors = Vec::new();
        let mut bodies = Vec::new();
        for which in 0..self.index.declarations.len() {
            if self.index.declarations[which].body == hearth_abi::index::NO_TOKEN {
                continue;
            }
            let (function, body) = self.read(which);
            if let Err(error) = self.unit.type_body(function, body) {
                let around: Vec<String> = (error.at.saturating_sub(4)
                    ..(error.at + 4).min(self.unit.tokens.len() as u32))
                    .map(|at| String::from_utf8_lossy(self.unit.spelling(at)).into_owned())
                    .collect();
                errors.push((which, format!("{:?} at {:?}: {around:?}", error.kind, self.unit.spelling(error.at))));
            }
            // The body's statements keep their places; its typed tree is read before
            // the next body is typed over it.
            if which % step == 0 {
                let mut braced = Vec::new();
                let assertions = self.assertions_of(body, &mut braced);
                if !assertions.is_empty() {
                    self.braced.extend(braced);
                    bodies.push(assertions);
                }
            }
        }
        let assertions: usize = bodies.iter().map(Vec::len).sum();
        eprintln!("{} assertions over {} bodies", assertions, bodies.len());
        if !bodies.is_empty() {
            let source = self.with_assertions(&bodies);
            // A directory of this compilation's own: the tests run in one process.
            static COMPILATIONS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let serial = COMPILATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let directory = std::env::temp_dir().join(format!("hearth-sema-{}-{serial}", std::process::id()));
            std::fs::create_dir_all(&directory).expect("a directory of the test's own");
            let file = directory.join("unit.c");
            std::fs::write(&file, &source).expect("the unit is written");
            let gcc = std::process::Command::new("gcc")
                .args(["-std=gnu11", "-fsyntax-only"])
                .arg(&file)
                .output()
                .expect("gcc runs");
            if std::env::var_os("HEARTH_SEMA_KEEP").is_none() {
                std::fs::remove_dir_all(&directory).ok();
            }
            if !gcc.status.success() {
                let text = String::from_utf8_lossy(&gcc.stderr).into_owned();
                // Each failed assertion, with the expression it judges.
                let mut judged = HashMap::new();
                for assertions in bodies {
                    for (_, assertion) in assertions {
                        let node = assertion
                            .split("node ")
                            .nth(1)
                            .and_then(|found| found.split('"').next())
                            .unwrap_or("")
                            .to_string();
                        let expression = assertion
                            .split("typeof(")
                            .nth(1)
                            .and_then(|found| found.split("), ").next())
                            .unwrap_or("")
                            .to_string();
                        judged.insert(format!("node {node}"), expression);
                    }
                }
                let failures: Vec<String> = text
                    .lines()
                    .filter_map(|line| {
                        line.split_once("static assertion failed: ")
                            .map(|(_, found)| found.trim().trim_matches('"').to_string())
                    })
                    .map(|found| format!("{found}: {}", judged.get(&found).cloned().unwrap_or_default()))
                    .collect();
                errors.push((usize::MAX, format!("{} assertions failed: {failures:?}", failures.len())));
            }
        }
        errors
    }

    /// Reads the body of the function definition `which` and returns its function's
    /// type and its compound statement.
    fn read(&mut self, which: usize) -> (TypeId, u32) {
        let open = self.index.declarations[which].body;
        let close = self.index.partner[open as usize];
        let record = self.unit.records.declarations[which];
        let init = self.unit.records.init_declarators[record.declarators.start as usize];
        let name = self.unit.records.declarators[init.declarator as usize].name;
        let function = self.unit.symbol(name).map(|symbol| symbol.ty).expect("the function is bound");
        let body = self.unit.read_body(open, close).expect("the body reads");
        (function, body)
    }

    /// The assertions of the body `body`: for every expression the pass typed in it,
    /// the assertion that GCC's `typeof` gives it the type Hearth typed it, standing
    /// after the last token of the innermost statement holding the expression. The
    /// expressions of a `for` whose initial clause declares, and of its body when that
    /// is one statement, are asserted inside the body's braces, where the names are in
    /// scope; a body of one statement is written in braces of its own. The assertions
    /// are keyed by the token they stand after, with the statements to brace.
    fn assertions_of(&self, body: u32, braced: &mut Vec<(u32, u32)>) -> Vec<(u32, String)> {
        let unit = &self.unit;
        let (first, last) = (unit.stmt(body).tokens().start, unit.stmt(body).tokens().end);
        // Every parse node the pass typed, with the typed node that is the expression's
        // own: the one of the parse node's kind read from it. The conversions over it,
        // and the operation a compound assignment computes before it converts, are of
        // other kinds.
        let kind = |node: &Expr| leak_discriminant(node);
        let mut own: HashMap<u32, u32> = HashMap::new();
        for (index, typed) in unit.typed.iter().enumerate() {
            let from = unit.typed_from[index];
            if kind(&typed.node) == kind(&unit.expr(from)) {
                own.entry(from).or_insert(index as u32);
            }
        }
        // GCC's `typeof` cannot be applied to a bit-field: the member designations of
        // a bit-field, and every expression holding one, are left to the layout
        // oracle (`tests/bind.rs`).
        let mut bit_field: HashMap<u32, bool> = HashMap::new();
        for (&from, &typed) in &own {
            if let Expr::Member(base, name, arrow) = unit.typed[typed as usize].node {
                let ty = unit.ty(unit.typed[base as usize].ty);
                let record =
                    if arrow { hearth_abi::bind::unqualified(unit, ty.target) } else { unit.typed[base as usize].ty };
                bit_field.insert(from, is_bit_field(unit, record, name));
            }
        }
        let holds = |root: u32| holds_bit_field(unit, &bit_field, root);
        let span_of = |at: u32| unit.stmt(at).tokens();
        // The statements of the body, innermost first.
        let mut statements: Vec<u32> = Vec::new();
        let mut parent: HashMap<u32, u32> = HashMap::new();
        let mut stack = vec![(body, body)];
        while let Some((at, outer)) = stack.pop() {
            let stmt = unit.stmt(at);
            statements.push(at);
            parent.insert(at, outer);
            let mut push = |inner: u32| stack.push((inner, at));
            match stmt {
                Stmt::Compound { first, .. } => chain(unit, first).into_iter().for_each(&mut push),
                Stmt::If { then, otherwise, .. } => {
                    push(then);
                    otherwise.inspect(|inner| push(*inner));
                }
                Stmt::While { body: inner, .. }
                | Stmt::DoWhile { body: inner, .. }
                | Stmt::For { body: inner, .. }
                | Stmt::Switch { body: inner, .. }
                | Stmt::Case { body: inner, .. }
                | Stmt::Default { body: inner, .. }
                | Stmt::Label(_, inner, ..) => push(inner),
                _ => {}
            }
        }
        statements.sort_by_key(|at| span_of(*at).end - span_of(*at).start);
        let mut found: Vec<(u32, String)> = Vec::new();
        for (&from, &typed) in &own {
            let span = unit.expr_spans[from as usize];
            if span.start < first || span.end > last {
                continue;
            }
            let Some(&statement) =
                statements.iter().find(|&&at| span_of(at).start <= span.start && span.end <= span_of(at).end)
            else {
                continue;
            };
            if holds(from) {
                continue;
            }
            // A builtin's function type is Hearth's own, not GCC's.
            if let Expr::Ident(name) = unit.expr(from) {
                let text = String::from_utf8_lossy(unit.text(name)).into_owned();
                if text.starts_with("__builtin_") || text.starts_with("__atomic_") || text.starts_with("__sync_") {
                    continue;
                }
            }
            let ty = unit.typed[typed as usize].ty;
            // An enumeration, a structure or a union without a tag cannot be named.
            let Some(name) = type_name(unit, ty, "", "") else {
                continue;
            };
            let expression: Vec<String> =
                (span.start..span.end).map(|at| String::from_utf8_lossy(unit.spelling(at)).into_owned()).collect();
            // The message names the parse node, which tells a failure's assertion.
            let assertion = format!(
                "_Static_assert(__builtin_types_compatible_p(typeof({}), {name}), \"node {from}\");",
                expression.join(" ")
            );
            // The assertions of the branch of an `if` written without braces, and of
            // the body of a loop written without them, stand after the whole statement:
            // between the branch and its `else`, or the body and the loop's end, is no
            // place for a declaration.
            let mut statement = statement;
            while let Some(&outer) = parent.get(&statement) {
                let branch = matches!(
                    unit.stmt(outer),
                    Stmt::If { then, otherwise: Some(_), .. } if then == statement && !matches!(unit.stmt(statement), Stmt::Compound { .. })
                );
                if !branch {
                    break;
                }
                statement = outer;
            }
            // A `for` that declares keeps its names to its body.
            let (after, braced_body) = match unit.stmt(statement) {
                Stmt::For { init: Some(body::ForInit::Decl { .. }), body: inner, .. } => {
                    // Inside the body's closing brace; a body of one statement is
                    // written in braces of its own, and the assertions follow it.
                    let tokens = span_of(inner);
                    let compound = matches!(unit.stmt(inner), Stmt::Compound { .. });
                    (
                        if compound { tokens.end - 2 } else { tokens.end - 1 },
                        (!compound).then_some((tokens.start, tokens.end - 1)),
                    )
                }
                _ => (span_of(statement).end - 1, None),
            };
            if let Some(body) = braced_body
                && !braced.contains(&body)
            {
                braced.push(body);
            }
            found.push((after, assertion));
        }
        found
    }

    /// The whole unit as GCC reads it, with the assertions standing after the tokens
    /// they are keyed by; the tokens are written with a space between them.
    fn with_assertions(&self, bodies: &[Vec<(u32, String)>]) -> String {
        let unit = &self.unit;
        let mut after: HashMap<u32, Vec<String>> = HashMap::new();
        for assertions in bodies {
            for (at, assertion) in assertions {
                after.entry(*at).or_default().push(assertion.clone());
            }
        }
        let mut source = String::new();
        for at in 0..unit.tokens.len() as u32 {
            // A line every few hundred tokens, for GCC's diagnostics to name a place.
            if at % 200 == 0 {
                source.push('\n');
            }
            if self.braced.iter().any(|(start, _)| *start == at) {
                source.push_str("{ ");
            }
            source.push_str(&String::from_utf8_lossy(unit.spelling(at)));
            source.push(' ');
            // The assertions of a statement written in braces of its own stand inside
            // them.
            let inside = self.braced.iter().any(|(_, end)| *end == at);
            if let Some(found) = after.get(&at).filter(|_| inside) {
                for assertion in found {
                    source.push_str(assertion);
                    source.push(' ');
                }
            }
            if inside {
                source.push_str("} ");
            }
            if let Some(found) = after.get(&at).filter(|_| !inside) {
                for assertion in found {
                    source.push_str(assertion);
                    source.push(' ');
                }
            }
        }
        source
    }
}

/// Whether the expression `root`, or one of the expressions it holds, designates a
/// bit-field.
fn holds_bit_field(unit: &Unit<'_>, bit_field: &HashMap<u32, bool>, root: u32) -> bool {
    if bit_field.get(&root) == Some(&true) {
        return true;
    }
    let holds = |operand: u32| holds_bit_field(unit, bit_field, operand);
    match unit.expr(root) {
        Expr::Unary(_, operand) => holds(operand),
        // The operands of a binary operation, an assignment or a condition: the left
        // and the right of each.
        Expr::Binary(_, left, right) | Expr::Assign(_, left, right) | Expr::Index(left, right) => {
            holds(left) || holds(right)
        }
        Expr::Cond(condition, left, right) => holds(condition) || holds(left) || holds(right),
        Expr::Call(callee, args) => {
            let mut linked = args.first;
            while linked != hearth_abi::expr::NO_ARG {
                if holds(unit.arg(linked).expr) {
                    return true;
                }
                linked = unit.arg(linked).next;
            }
            holds(callee)
        }
        Expr::Member(object, _, _)
        | Expr::Cast(_, _, object)
        | Expr::SizeofExpr(object)
        | Expr::AlignofExpr(object)
        | Expr::VaArg(object, _, _) => holds(object),
        _ => false,
    }
}

/// Whether `name` is a bit-field of the structure or union `record`.
fn is_bit_field(unit: &Unit<'_>, record: TypeId, name: u64) -> bool {
    hearth_abi::sema::member(unit, hearth_abi::bind::unqualified(unit, record), name)
        .is_some_and(|member| member.bit_width != 0)
}

/// The discriminant of an expression's kind, to compare two nodes' kinds: every `Expr`
/// is `#[repr(u8)]`, so its first byte is the kind.
fn leak_discriminant(node: &Expr) -> u8 {
    unsafe { *(node as *const Expr).cast::<u8>() }
}

/// The statements of the block from `first`.
fn chain(unit: &Unit<'_>, first: u32) -> Vec<u32> {
    let mut found = Vec::new();
    let mut at = first;
    while at != body::NO_STMT {
        found.push(at);
        at = unit.next_stmt[at as usize];
    }
    found
}

/// The C name of the type `ty` with the abstract declarator `declarator` in it and
/// the qualifiers `prefix` before its specifiers, when the type can be named: an
/// enumeration, a structure or a union without a tag cannot be, and neither can its
/// pointers and arrays.
fn type_name(unit: &Unit<'_>, ty: TypeId, declarator: &str, prefix: &str) -> Option<String> {
    let record = unit.ty(ty);
    let base = |name: &str| Some(format!("{prefix}{name}{declarator}").trim_end().to_string());
    // A pointer declarator binds looser than a suffix: `*d[3]` is parenthesized
    // when the pointer is the array's or the function's.
    let suffixed = |declarator: &str, suffix: String| {
        if declarator.starts_with('*') { format!("({declarator}){suffix}") } else { format!("{declarator}{suffix}") }
    };
    match record.kind {
        TypeKind::Void => base("void"),
        TypeKind::Bool => base("_Bool"),
        TypeKind::Char => base("char"),
        TypeKind::SChar => base("signed char"),
        TypeKind::UChar => base("unsigned char"),
        TypeKind::Short => base("short"),
        TypeKind::UShort => base("unsigned short"),
        TypeKind::Int => base("int"),
        TypeKind::UInt => base("unsigned int"),
        TypeKind::Long => base("long"),
        TypeKind::ULong => base("unsigned long"),
        TypeKind::LongLong => base("long long"),
        TypeKind::ULongLong => base("unsigned long long"),
        TypeKind::Int128 => base("__int128"),
        TypeKind::UInt128 => base("unsigned __int128"),
        TypeKind::Float => base("float"),
        TypeKind::Double => base("double"),
        TypeKind::LongDouble => base("long double"),
        TypeKind::Float128 => base("_Float128"),
        TypeKind::Float32x => base("_Float32x"),
        TypeKind::Float64x => base("_Float64x"),
        TypeKind::Pointer => {
            // The pointee's qualifiers qualify the pointee's specifiers, unless it is
            // itself a pointer, whose qualifiers follow its `*`.
            let pointee = unit.ty(record.target);
            if pointee.kind == TypeKind::Qualified && unit.ty(pointee.target).kind != TypeKind::Pointer {
                type_name(
                    unit,
                    pointee.target,
                    &format!("*{declarator}"),
                    &format!("{prefix}{} ", qualifiers(pointee.qualifiers)),
                )
            } else {
                type_name(unit, record.target, &format!("*{declarator}"), prefix)
            }
        }
        TypeKind::Array => {
            let count =
                if record.count == hearth_abi::types::INCOMPLETE { String::new() } else { record.count.to_string() };
            type_name(unit, record.target, &suffixed(declarator, format!("[{count}]")), prefix)
        }
        TypeKind::Function => {
            let mut params = Vec::new();
            for at in record.record..record.record + record.record_len {
                params.push(type_name(unit, unit.param(at).ty, "", "")?);
            }
            if record.count & VARIADIC != 0 {
                params.push("...".to_string());
            }
            let params = if params.is_empty() { "void".to_string() } else { params.join(", ") };
            let params = if record.count & hearth_abi::types::PROTOTYPED == 0 { String::new() } else { params };
            type_name(unit, record.target, &suffixed(declarator, format!("({params})")), prefix)
        }
        TypeKind::Qualified => match unit.ty(record.target).kind {
            // A qualified pointer writes its qualifiers after its `*`.
            TypeKind::Pointer => {
                let pointer = unit.ty(record.target);
                let pointee = unit.ty(pointer.target);
                let (target, prefix) = if pointee.kind == TypeKind::Qualified {
                    (pointee.target, format!("{prefix}{} ", qualifiers(pointee.qualifiers)))
                } else {
                    (pointer.target, prefix.to_string())
                };
                type_name(unit, target, &format!("*{}{declarator}", qualifiers(record.qualifiers)), &prefix)
            }
            // A qualified array is an array of qualified elements: the qualifiers go
            // before the element's specifiers, or after its `*` when it is a pointer.
            TypeKind::Array => {
                let array = unit.ty(record.target);
                let count =
                    if array.count == hearth_abi::types::INCOMPLETE { String::new() } else { array.count.to_string() };
                let suffixed = suffixed(declarator, format!("[{count}]"));
                let element = unit.ty(array.target);
                if element.kind == TypeKind::Pointer {
                    let pointee = unit.ty(element.target);
                    let (target, prefix) = if pointee.kind == TypeKind::Qualified {
                        (pointee.target, format!("{prefix}{} ", qualifiers(pointee.qualifiers)))
                    } else {
                        (element.target, prefix.to_string())
                    };
                    type_name(unit, target, &format!("*{}{suffixed}", qualifiers(record.qualifiers)), &prefix)
                } else {
                    type_name(unit, array.target, &suffixed, &format!("{prefix}{} ", qualifiers(record.qualifiers)))
                }
            }
            _ => type_name(unit, record.target, declarator, &format!("{prefix}{} ", qualifiers(record.qualifiers))),
        },
        TypeKind::Enum | TypeKind::Struct | TypeKind::Union => None,
    }
}

fn qualifiers(flags: u8) -> String {
    let mut found = String::new();
    if flags & hearth_abi::types::QUAL_CONST != 0 {
        found.push_str("const ");
    }
    if flags & hearth_abi::types::QUAL_VOLATILE != 0 {
        found.push_str("volatile ");
    }
    if flags & hearth_abi::types::QUAL_RESTRICT != 0 {
        found.push_str("restrict ");
    }
    found.trim_end().to_string()
}

/// The bodies of `source` typed and judged by GCC.
fn judged(source: &'static str) -> Vec<(usize, String)> {
    let mut found = typed(source);
    found.type_bodies(1)
}

#[test]
fn gcc_agrees_with_the_types_of_a_body() {
    let source = "int g;\n\
                  double d;\n\
                  struct S { int x; char b; unsigned long u; } st;\n\
                  struct T { struct S inner; short a[3]; } t;\n\
                  int f(int n, char *s, double x);\n\
                  int f(int n, char *s, double x) {\n\
                  char c = 'a'; short h; unsigned u; long l; float y; int *p; int a[4];\n\
                  const int k = 1; volatile int v; _Bool b;\n\
                  c = n + h; h = c * 2; u = n - 1; l = u + 1; y = l / 2; d = y * 2;\n\
                  p = &a[1]; p = a + 1; p = p + 1; g = p - a; p = 0; p = (void *)0;\n\
                  n = sizeof(a); n = sizeof(c); n = sizeof(s); n = sizeof(t.a);\n\
                  n = c > h ? n : u; n = !n; n = ~c; n = -h; n = c << l; n = l >> u;\n\
                  n = s[0]; n = a[n]; n = *p; n = (int)d; n = (char)n; n = (long)c;\n\
                  n = st.x + st.b; n = t.inner.u; n = t.a[2]; p = &st.x; n = (int)(void *)p;\n\
                  n += 1; n <<= 1; c += 1; n = f(c, s, y) + 1; n = (n, n + 1);\n\
                  n = n == g; n = p == 0; n = p < p; n = b && n; p = c ? p : 0;\n\
                  v = k + 1; n = v; n = (int)(k + v);\n\
                  n = \"abc\"[1]; n = sizeof(\"abc\"); n = *\"x\";\n\
                  return n;\n\
                  }\n";
    let errors = judged(source);
    for (which, error) in &errors {
        eprintln!("declaration {which}: {error}");
    }
    assert!(errors.is_empty(), "{} bodies GCC disagreed with", errors.len());
}

#[test]
fn gcc_agrees_with_the_types_of_compound_literals() {
    let source = "struct S { int x; char b; };\n\
                  union U { int i; char c[4]; };\n\
                  int g(int *a, int n);\n\
                  int f(int n) {\n\
                  int s = 0; int *p = &(int){5}; s += *p; s += (int){3};\n\
                  struct S t = (struct S){1, 2}; s += t.x + t.b; s += (struct S){.b = 3}.b;\n\
                  union U u = (union U){.c = {1}}; s += u.c[0]; s += (union U){.i = 7}.i;\n\
                  g((int[]){1, 2, 3}, 3); s += (int[]){4, 5}[1]; s += sizeof((int[]){1, 2});\n\
                  s += (int){1} + (int){2}; s += *(int *)&(int){9}; s += ((struct S){6, 7}).x;\n\
                  const int *q = &(const int){8}; s += *q;\n\
                  return s;\n\
                  }\n";
    let errors = judged(source);
    for (which, error) in &errors {
        eprintln!("declaration {which}: {error}");
    }
    assert!(errors.is_empty(), "{} bodies GCC disagreed with", errors.len());
}

#[test]
fn gcc_agrees_with_the_types_of_statements() {
    let source = "extern int printf(const char *, ...);\n\
                  struct S { int x; };\n\
                  int h(int n) {\n\
                  int a[3] = { 1, 2, 3 }, i, sum = 0;\n\
                  struct S s = { 4 };\n\
                  for (i = 0; i < 3; i++) { sum += a[i]; }\n\
                  for (int j = 0; j < n; j++) sum += j;\n\
                  for (int j = 0; j < n; j++) if (j) sum -= j;\n\
                  while (sum > 10) sum >>= 1;\n\
                  do { sum++; } while (sum < n);\n\
                  switch (sum) { case 1: sum = 2; break; default: ; }\n\
                  if (sum) { a[0] = sum; } else a[1] = sum;\n\
                  { int inner = sum; sum = inner; }\n\
                  goto end;\n\
                  end: ;\n\
                  printf(\"%d\\n\", sum);\n\
                  return sum;\n\
                  }\n";
    let errors = judged(source);
    for (which, error) in &errors {
        eprintln!("declaration {which}: {error}");
    }
    assert!(errors.is_empty(), "{} bodies GCC disagreed with", errors.len());
}

#[test]
fn gcc_agrees_with_the_types_of_the_amalgamation() {
    let Ok(path) = std::env::var("HEARTH_SQLITE") else {
        eprintln!("HEARTH_SQLITE is not set: the amalgamation's types were not judged");
        return;
    };
    let path = std::path::PathBuf::from(path);
    let (expansion, walk) = hearth_frontend::pp_target::preprocess_as_gcc(&path, "gnu99").expect("the walk");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [PpToken] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let index = hearth_frontend::index::model(tokens);
    let mut unit = read(tokens, &index, sources, arena);
    let bound = bind(&mut unit);
    assert!(bound.errors.is_empty(), "{:?}", bound.errors.iter().take(5).collect::<Vec<_>>());
    // Every body is typed, and every seventh is judged by GCC in one compilation:
    // the assertions of all would make a unit of hundreds of megabytes.
    let step: usize = std::env::var("HEARTH_SEMA_STEP").ok().and_then(|found| found.parse().ok()).unwrap_or(7);
    let mut found = Typed { unit, index, braced: Vec::new() };
    let started = std::time::Instant::now();
    let errors = found.type_bodies(step);
    eprintln!("judged in {:?}", started.elapsed());
    for (which, error) in errors.iter().take(8) {
        eprintln!("declaration {which}: {error}");
    }
    assert!(errors.is_empty(), "{} bodies with an error", errors.len());
}
