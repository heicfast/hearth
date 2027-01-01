//! The device's body context runs on the host: the kernel's thread body, the bodies
//! taken from a counter over host arrays, reads what the host's grammar reads into the
//! host's tables. The device run on a T4 then checks the kernel itself.

use hearth_abi::body::{Body, BodyParams, Layout, RECORDS};
use hearth_abi::declare::Slab;
use hearth_abi::pp::expand::PpToken;
use hearth_frontend::body_gpu::{Bodies, Ranges, differences, host_bodies};
use hearth_frontend::declare::Unit;
use hearth_frontend::index::Index;
use hearth_frontend::pp::{self, MemoryHeaders};

/// The unit of `source`, preprocessed, read and bound, with its files and spelling arena.
fn prepared(source: &'static str) -> (Unit<'static>, Index, &'static [&'static [u8]], &'static [u8]) {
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
    (unit, found, sources, arena)
}

/// The bodies as the kernel's thread body reads them over host arrays: each body's
/// region, the lengths of its tables and what reading it came to.
fn device_bodies(
    tokens: &[PpToken],
    sources: &[&[u8]],
    arena: &[u8],
    typedef_names: &[u64],
    host: &[(hearth_abi::declare::Span, Ranges)],
) -> Bodies {
    let (mut slab, mut starts) = (Vec::new(), Vec::new());
    for source in sources {
        starts.push(slab.len() as u32);
        slab.extend_from_slice(source);
    }
    let capacity = (2 * typedef_names.len() + 64).next_power_of_two();
    let mut typedefs = vec![0u64; capacity];
    let mask = capacity as u64 - 1;
    for &name in typedef_names {
        let mut slot = name & mask;
        while typedefs[slot as usize] != 0 && typedefs[slot as usize] != name {
            slot = (slot + 1) & mask;
        }
        typedefs[slot as usize] = name;
    }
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
    let mut found = Bodies {
        spans: host.iter().map(|(span, _)| *span).collect(),
        regions: vec![0u8; bytes],
        lens: vec![0u32; host.len() * RECORDS],
        statuses: vec![hearth_abi::body::Status { read: 0, kind: 0, nested: 0, at: 0 }; host.len().max(1)],
    };
    let mut taken = 0u32;
    let params = BodyParams {
        tokens: tokens.as_ptr(),
        token_count: tokens.len() as u32,
        slab: Slab { bytes: slab.as_ptr(), starts: starts.as_ptr() },
        arena: arena.as_ptr(),
        bodies: spans.as_ptr(),
        body_count: spans.len() as u32,
        typedefs: typedefs.as_ptr(),
        typedef_capacity: capacity as u32,
        regions: found.regions.as_mut_ptr(),
        lens: found.lens.as_mut_ptr(),
        statuses: found.statuses.as_mut_ptr(),
        taken: &mut taken,
    };
    unsafe { hearth_device::body::body_thread(&params) };
    found
}

/// Compares the device's reading with the host's for the unit of `source`.
fn agree(source: &'static str) {
    let (mut unit, index, sources, arena) = prepared(source);
    let typedef_names = unit.bound.keys().copied().collect::<Vec<_>>();
    let host = host_bodies(&mut unit, &index);
    let found = device_bodies(unit.tokens, sources, arena, &typedef_names, &host);
    let found = differences(&found, &unit, &host);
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
fn the_device_reads_the_amalgamations_bodies_as_the_host_does() {
    let Ok(path) = std::env::var("HEARTH_SQLITE") else {
        eprintln!("HEARTH_SQLITE is not set: the amalgamation's bodies were not read by the device's context");
        return;
    };
    let (expansion, walk) =
        hearth_frontend::pp_target::preprocess_as_gcc(std::path::Path::new(&path), "gnu99").expect("the walk");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [PpToken] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let found = hearth_frontend::index::model(tokens);
    assert_eq!(found.status, 0);
    let mut unit = hearth_frontend::declare::read(tokens, &found, sources, arena);
    assert!(unit.records.errors.is_empty(), "{:?}", unit.records.errors.first());
    let bound = hearth_frontend::bind::bind(&mut unit);
    assert!(bound.errors.is_empty(), "{:?}", bound.errors.first());
    let typedef_names = unit.bound.keys().copied().collect::<Vec<_>>();
    let started = std::time::Instant::now();
    let host = host_bodies(&mut unit, &found);
    let host_ns = started.elapsed();
    let started = std::time::Instant::now();
    let found = device_bodies(unit.tokens, sources, arena, &typedef_names, &host);
    let device_ns = started.elapsed();
    eprintln!(
        "{} bodies read by the host in {host_ns:?} and by the device's thread body in {device_ns:?}; {} MiB of regions",
        host.len(),
        found.regions.len() >> 20
    );
    let errors = found.errors();
    assert!(errors.is_empty(), "{errors:?}");
    let found = differences(&found, &unit, &host);
    assert!(found.is_empty(), "{}\n{}", found.len(), found.join("\n"));
}
