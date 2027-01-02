//! The device's body context runs on the host: the kernel's thread body, the bodies
//! taken from a counter over host arrays, reads what the host's grammar reads and types
//! what the host's pass types into the host's tables. The device run on a T4 then checks
//! the kernel itself.

use hearth_abi::body::{self, Body, BodyParams, Layout, RECORDS};
use hearth_abi::declare::Slab;
use hearth_abi::pp::expand::PpToken;
use hearth_abi::types::TypeId;
use hearth_frontend::body_gpu::{
    Bodies, Names, Ranges, Storage, UnitCounts, differences, host_bodies, host_typed_bodies, typed_differences,
    unit_counts, unit_tables,
};
use hearth_frontend::declare::Unit;
use hearth_frontend::index::Index;
use hearth_frontend::pp::{self, MemoryHeaders};

/// The unit of `source`, preprocessed, read and bound, with its files and spelling arena.
fn prepared(source: &'static str) -> (Unit<'static>, Index) {
    let mut files = std::collections::HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    let (expansion, walk) = pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .expect("the unit preprocesses");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [PpToken] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let found = hearth_frontend::index::model(tokens);
    assert_eq!(found.status, 0, "{source}");
    let mut unit = hearth_frontend::declare::read(tokens, &found, sources, arena);
    assert!(unit.records.errors.is_empty(), "{}: {:?}", source, unit.records.errors.first());
    let bound = hearth_frontend::bind::bind(&mut unit);
    assert!(bound.errors.is_empty(), "{source}: {:?}", bound.errors.first());
    (unit, found)
}

/// The bodies as the kernel's thread body reads and types them over host arrays, with
/// the unit's tables as the device reads them: each body's region, the lengths of its
/// tables and what it came to.
fn device_bodies(
    unit: &Unit<'_>,
    counts: &UnitCounts,
    typing: u32,
    functions: &[TypeId],
    host: &[(hearth_abi::declare::Span, Ranges)],
) -> Bodies {
    let (tokens, sources, arena) = (unit.tokens, unit.sources, unit.arena);
    let (mut slab, mut starts) = (Vec::new(), Vec::new());
    for source in sources {
        starts.push(slab.len() as u32);
        slab.extend_from_slice(source);
    }
    let names = Names::of(unit);
    let tables = unit_tables(unit, counts, &names);
    let spans: Vec<Body> = {
        let mut region = 0u32;
        host.iter()
            .map(|(span, _)| {
                let found = Body { start: span.start, end: span.end, region };
                region += Layout::of(span.end - span.start).bytes;
                found
            })
            .collect()
    };
    let bytes = spans.last().map_or(0, |body| body.region + Layout::of(body.end - body.start).bytes) as usize;
    let mut regions = vec![0u8; bytes];
    let mut found = Bodies {
        spans: host.iter().map(|(span, _)| *span).collect(),
        storage: Storage::Regions(Vec::new()),
        lens: vec![0u32; host.len() * RECORDS],
        statuses: vec![body::Status { state: 0, kind: 0, nested: 0, at: 0 }; host.len().max(1)],
    };
    let mut taken = 0u32;
    let params = BodyParams {
        tokens: tokens.as_ptr(),
        token_count: tokens.len() as u32,
        slab: Slab { bytes: slab.as_ptr(), starts: starts.as_ptr() },
        arena: arena.as_ptr(),
        bodies: spans.as_ptr(),
        body_count: spans.len() as u32,
        unit: &tables,
        functions: functions.as_ptr(),
        max_depth: hearth_frontend::body_gpu::TYPE_DEPTH,
        typing,
        regions: regions.as_mut_ptr(),
        lens: found.lens.as_mut_ptr(),
        statuses: found.statuses.as_mut_ptr(),
        taken: &mut taken,
    };
    unsafe { hearth_device::body::body_thread(&params) };
    // The records packed as the lengths say, as the device's packing kernel does it.
    let mut at = Vec::with_capacity(spans.len());
    let mut packed_bytes = 0u64;
    for which in 0..spans.len() {
        at.push(packed_bytes as u32);
        let mut lens = [0u32; RECORDS];
        lens.copy_from_slice(&found.lens[which * RECORDS..(which + 1) * RECORDS]);
        packed_bytes += u64::from(Layout::packed_bytes(&lens));
    }
    let mut packed = vec![0u8; packed_bytes as usize];
    let packing = body::PackParams {
        bodies: spans.as_ptr(),
        body_count: spans.len() as u32,
        regions: regions.as_ptr(),
        lens: found.lens.as_ptr(),
        packed_at: at.as_ptr(),
        packed: packed.as_mut_ptr(),
    };
    unsafe { hearth_device::body::pack_thread(&packing) };
    found.storage = Storage::Packed { bytes: packed, at };
    found
}

/// Compares the device's reading with the host's for the unit of `source`.
fn agree(source: &'static str) {
    let (mut unit, index) = prepared(source);
    let counts = unit_counts(&unit);
    let host = host_bodies(&mut unit, &index);
    let found = device_bodies(&unit, &counts, body::READ_ONLY, &[], &host);
    let found = differences(&found, &unit, &host, &counts);
    assert!(found.is_empty(), "{source}\n{}", found.join("\n"));
}

/// Compares the device's reading and typing with the host's for the unit of `source`.
fn agree_typed(source: &'static str) {
    let (mut unit, index) = prepared(source);
    let counts = unit_counts(&unit);
    let host = host_typed_bodies(&mut unit, &index, &counts);
    let functions = hearth_frontend::body_gpu::function_types(&unit, &index);
    let spans = host.iter().map(|body| (body.span, body.ranges)).collect::<Vec<_>>();
    let found = device_bodies(&unit, &counts, body::TYPE, &functions, &spans);
    let errors = found.reading_errors();
    let host_errors: Vec<_> =
        host.iter().enumerate().filter_map(|(which, body)| body.error.as_ref().map(|error| (which, error))).collect();
    assert!(errors.is_empty(), "{source}\n{errors:?}\nthe host's: {host_errors:?}");
    let found = typed_differences(&found, &unit, &host, &counts);
    assert!(found.is_empty(), "{source}\n{}", found.join("\n"));
}

#[test]
fn the_device_reads_the_bodies_as_the_host_does() {
    agree(
        "int g(void) { return 1; }\n\
           int f(int n) {\n\
             int a = 1, b = 2;\n\
             typedef int T;\n\
             { T t = a; a = t + b; }\n\
             for (int i = 0; i < n; i++) { a += i; if (a > b) break; else continue; }\n\
             while (n) { switch (n) { case 1: n--; break; default: n = 0; } }\n\
             do { n--; } while (n > 0);\n\
             goto end;\n\
             end: return f(a) + g();\n\
           }\n\
           int h(struct S *s) { return (int)(long)s + sizeof(struct S) + __builtin_offsetof(struct S, x); }\n",
    );
}

#[test]
fn the_device_reads_and_types_the_amalgamations_bodies_as_the_host_does() {
    let Ok(path) = std::env::var("HEARTH_SQLITE") else {
        eprintln!(
            "HEARTH_SQLITE is not set: the amalgamation's bodies were not read nor typed by the device's context"
        );
        return;
    };
    let (expansion, walk) =
        hearth_frontend::pp_target::preprocess_as_gcc(std::path::Path::new(&path), "gnu99").expect("the walk");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [PpToken] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let index = hearth_frontend::index::model(tokens);
    assert_eq!(index.status, 0);
    let mut unit = hearth_frontend::declare::read(tokens, &index, sources, arena);
    assert!(unit.records.errors.is_empty(), "{:?}", unit.records.errors.first());
    let bound = hearth_frontend::bind::bind(&mut unit);
    assert!(bound.errors.is_empty(), "{:?}", bound.errors.first());
    let counts = unit_counts(&unit);
    // Read only.
    let started = std::time::Instant::now();
    let host = host_bodies(&mut unit, &index);
    let host_ns = started.elapsed();
    let started = std::time::Instant::now();
    let device = device_bodies(&unit, &counts, body::READ_ONLY, &[], &host);
    let device_ns = started.elapsed();
    eprintln!(
        "{} bodies read by the host in {host_ns:?} and by the device's thread body in {device_ns:?}; {} MiB of regions",
        host.len(),
        device.bytes() >> 20
    );
    let errors = device.reading_errors();
    assert!(errors.is_empty(), "{errors:?}");
    let found = differences(&device, &unit, &host, &counts);
    assert!(found.is_empty(), "{}\n{}", found.len(), found.join("\n"));
    // Read and typed, each body from the unit's own tables as on the device.
    let started = std::time::Instant::now();
    let host = host_typed_bodies(&mut unit, &index, &counts);
    let host_ns = started.elapsed();
    let functions = hearth_frontend::body_gpu::function_types(&unit, &index);
    let spans = host.iter().map(|body| (body.span, body.ranges)).collect::<Vec<_>>();
    let started = std::time::Instant::now();
    let device = device_bodies(&unit, &counts, body::TYPE, &functions, &spans);
    let device_ns = started.elapsed();
    let typed: usize = host.iter().map(|body| body.typed.len()).sum();
    let statics: usize = host.iter().map(|body| body.statics.len()).sum();
    eprintln!(
        "{} bodies with {typed} typed nodes and {statics} static objects typed by the host in {host_ns:?} and by the device's thread body in {device_ns:?}",
        host.len()
    );
    let errors = device.reading_errors();
    assert!(errors.is_empty(), "{errors:?}");
    let found = typed_differences(&device, &unit, &host, &counts);
    assert!(found.is_empty(), "{}\n{}", found.len(), found.join("\n"));
}

#[test]
fn the_device_types_the_bodies_as_the_host_does() {
    agree_typed(
        "extern int g(int, const char *);\n\
         extern char *name;\n\
         struct S { int a; unsigned b : 5; struct T { double x; } t; char s[4]; int arr[3]; };\n\
         enum E { E0, E1 = 7, E2 };\n\
         static int unit_static = 3;\n\
         int side(int x) { return x; }\n\
         int f(int n, char *p) {\n\
           static int counter;\n\
           static const char *words[] = { \"one\", \"two\", \"three\" };\n\
           static struct S the = { .a = 1, .t.x = 2.5, .arr = {[2] = 9}, .s = \"ab\" };\n\
           static int *ptr = &unit_static;\n\
           static int unread[4];\n\
           int local = counter++;\n\
           double d = (double)n / (local ? n : 1);\n\
           char c = (char)(n + 300);\n\
           unsigned u = (unsigned)-1;\n\
           long l = n * 2L + sizeof(struct S) + _Alignof(double);\n\
           unsigned long long big = 1ULL << 40;\n\
           int *q = &local, *r = p ? (int *)p : 0;\n\
           const char *w = words[n & 1];\n\
           struct S s = the; s.a += n; s.t.x -= 1; s.b = n; s.arr[1] = s.arr[0] + 1;\n\
           enum E e = E2; int ei = e == E1 ? 1 : 0;\n\
           n = g(local, name) + side(n - 1) + ei;\n\
           { typedef int T; T t = n; static T inner_static = 5; n += t + inner_static; }\n\
           { struct U { int x; } u = { n }; n += u.x; { static int deep; deep = n; n = deep; } }\n\
           { enum F { F0 } f = F0; n += f; }\n\
           { int (*fp)(void) = 0; int (*gp)(int, ...) = 0; n += fp != 0 && gp != 0; }\n\
           for (int i = 0; i < 3; i++) { static int in_for; in_for += i; n += in_for; }\n\
           while (n > 10) { n >>= 1; if (n == 42) goto out; }\n\
           switch (n) { case 2: n &= 3; break; default: n |= 1; }\n\
           int (*fp)(int) = side; n = fp(n) + (*fp)(n);\n\
           n += ({ int t = n * 2; t + 1; });\n\
           n += __builtin_offsetof(struct S, t.x) + __builtin_expect(n > 0, 1);\n\
           n += (int){n} + (struct S){.a = 2}.a + *(int *)&(int){7} + (int[]){3, 4}[1] + sizeof((int[]){1, 2});\n\
           n = (int)(long)&local + (int)(unsigned long)(n ? &n : 0);\n\
           l += (long)g(n, 0);\n\
           char buf[8]; buf[0] = 'x'; buf[1] = 0;\n\
           n += buf[0] == 'x' && !buf[1];\n\
           int ax; asm(\"\" : \"=r\"(ax) : \"r\"(n + 1), \"m\"(local), \"g\"(d), [in]\"rm\"(n)); n += ax;\n\
           asm volatile(\"mov %[out], %[in]\" : [out]\"+r\"(n) : [in]\"r\"(n) : \"memory\", \"cc\");\n\
           asm(\"\" : \"+m\"(counter)); asm(\"nop\"); __asm__ __volatile__ (\"\");\n\
           asm goto(\"jmp %l0\" : : : : asm_label); asm_label: n += 1;\n\
           n += ({ asm(\"\" : \"=r\"(ax)); ax; });\n\
           int vla[n & 3]; vla[0] = n; n += (int)sizeof vla + (int)sizeof(int[n & 1]);\n\
           int grid[n & 1][2]; grid[0][1] = 1; n += (int)(sizeof grid / sizeof grid[0]);\n\
           { typedef int Vla[n & 7]; Vla v = {}; n += (int)sizeof v; }\n\
           int (*to_vla)[n & 3] = &vla; n += (*to_vla)[0] + (to_vla == 0);\n\
           counter = n; ptr = &counter;\n\
           out: return n + (int)d + c + (int)u + (int)l + (int)big + (q == r) + (w != 0);\n\
         }\n",
    );
}

#[test]
fn a_body_nested_beyond_a_thread_s_depth_is_reported_as_too_deep() {
    let depth = hearth_frontend::body_gpu::TYPE_DEPTH as usize;
    // Each `1+(...)` is a binary operand nested in the last: a level of the pass's recursion.
    let parens = |count: usize| format!("{}n{}", "1+(".repeat(count), ")".repeat(count));
    let source: &'static str = Box::leak(
        format!(
            "int shallow(int n) {{ return {}; }}\nint deep(int n) {{ return {}; }}\n",
            parens(depth - 10),
            parens(depth + 10)
        )
        .into_boxed_str(),
    );
    let (mut unit, index) = prepared(source);
    let counts = unit_counts(&unit);
    let host = host_typed_bodies(&mut unit, &index, &counts);
    assert!(
        host.iter().all(|body| body.error.is_none()),
        "the host types both: {:?}",
        host.iter().map(|body| body.error).collect::<Vec<_>>()
    );
    let functions = hearth_frontend::body_gpu::function_types(&unit, &index);
    let spans = host.iter().map(|body| (body.span, body.ranges)).collect::<Vec<_>>();
    let found = device_bodies(&unit, &counts, body::TYPE, &functions, &spans);
    assert_eq!(found.statuses[0].state, body::TYPED, "a body nested within the limit types on the device");
    let deep = &found.statuses[1];
    assert_eq!(
        (deep.state, deep.kind),
        (body::TYPE_ERROR, hearth_abi::sema::SemaErrorKind::TooDeep.code()),
        "a body nested beyond it is reported"
    );
    let found = typed_differences(&found, &unit, &host, &counts);
    assert!(found.is_empty(), "{}", found.join("\n"));
}
