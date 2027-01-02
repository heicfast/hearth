//! The device's declaration contexts run on the host: the kernels' thread bodies, one
//! declaration at a time over host arrays, read what the host's grammar reads. The
//! device run on a T4 then checks the kernels themselves.

use hearth_abi::declare::{DeclareParams, Slab, TABLES, Table};
use hearth_abi::pp::expand::{PpToken, name_hash};
use hearth_frontend::declare::{Declarations, GCC_TYPEDEFS, read};
use hearth_frontend::index::Index;
use hearth_frontend::pp::{self, MemoryHeaders};

/// The declarations of `source` as the host's grammar reads them, with what the
/// reading needs.
fn host(source: &'static str) -> (&'static [PpToken], Index, Vec<&'static [u8]>, Vec<u8>, Declarations) {
    let mut files = std::collections::HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    let (expansion, walk) = pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .expect("the unit preprocesses");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let tokens: &'static [_] = Box::leak(expansion.output.into_boxed_slice());
    let arena = walk.arena().to_vec();
    let found = hearth_frontend::index::model(tokens);
    assert_eq!(found.status, 0, "{}", source);
    let unit = read(tokens, &found, &sources, &arena);
    let records = unit.records;
    (tokens, found, sources, arena, records)
}

/// The declarations as the device's contexts read them, the kernels' thread bodies run
/// over host arrays as [`hearth_frontend::declare_gpu::GpuDeclarer`] runs the kernels,
/// the typedef kernel's errors included.
fn device(tokens: &[PpToken], index: &Index, sources: &[&[u8]], arena: &[u8]) -> Declarations {
    let (mut slab, mut starts) = (Vec::new(), Vec::new());
    for source in sources {
        starts.push(slab.len() as u32);
        slab.extend_from_slice(source);
    }
    let declarations = index.declarations.len();
    let capacity = (2 * declarations + 4 * GCC_TYPEDEFS.len() + 64).next_power_of_two();
    let mut typedefs = vec![0u64; capacity];
    for name in GCC_TYPEDEFS {
        let name = name_hash(name.as_bytes());
        typedefs[(name % capacity as u64) as usize] = name;
    }
    let (mut counts, mut bases, mut errors, mut found) = (
        vec![0u32; declarations * TABLES],
        vec![0u32; declarations * TABLES],
        vec![0u32; declarations.max(1)],
        vec![unsafe { std::mem::zeroed() }; declarations.max(1)],
    );
    let mut params = DeclareParams {
        tokens: tokens.as_ptr(),
        token_count: tokens.len() as u32,
        declarations: index.declarations.as_ptr(),
        declaration_count: declarations as u32,
        slab: Slab { bytes: slab.as_ptr(), starts: starts.as_ptr() },
        arena: arena.as_ptr(),
        arena_len: arena.len() as u32,
        typedefs: typedefs.as_mut_ptr(),
        typedef_capacity: capacity as u32,
        counts: counts.as_mut_ptr(),
        bases: bases.as_ptr(),
        specifiers: std::ptr::null_mut(),
        layers: std::ptr::null_mut(),
        pointers: std::ptr::null_mut(),
        suffixes: std::ptr::null_mut(),
        declarators: std::ptr::null_mut(),
        members: std::ptr::null_mut(),
        enumerators: std::ptr::null_mut(),
        params: std::ptr::null_mut(),
        initializers: std::ptr::null_mut(),
        init_declarators: std::ptr::null_mut(),
        attributes: std::ptr::null_mut(),
        errors: errors.as_mut_ptr(),
        found: found.as_mut_ptr(),
    };
    // The typedef names, until they settle. A name the table could not take is the
    // error the host reports.
    let mut known = typedefs.iter().filter(|&&name| name != 0).count();
    for _ in 0..hearth_frontend::declare_gpu::MOST_TYPEDEF_LAUNCHES {
        for which in 0..declarations as u32 {
            unsafe { hearth_device::declare::typedefs_thread(&params, which) };
        }
        for (&word, declaration) in errors.iter().zip(0..) {
            assert!(DeclareParams::unpack(word).is_none(), "the typedef kernel failed on declaration {declaration}");
        }
        let found = typedefs.iter().filter(|&&name| name != 0).count();
        if found == known {
            break;
        }
        known = found;
    }
    // The counts, the bases and the records.
    for which in 0..declarations as u32 {
        unsafe { hearth_device::declare::count_thread(&params, which) };
    }
    let mut totals = [0u32; TABLES];
    for declaration in 0..declarations {
        for table in 0..TABLES {
            bases[declaration * TABLES + table] = totals[table];
            totals[table] += counts[declaration * TABLES + table];
        }
    }
    params.bases = bases.as_ptr();
    let mut specifiers = vec![unsafe { std::mem::zeroed() }; totals[Table::Specifiers as usize] as usize];
    let mut layers = vec![unsafe { std::mem::zeroed() }; totals[Table::Layers as usize] as usize];
    let mut pointers = vec![0u32; totals[Table::Pointers as usize] as usize];
    let mut suffixes = vec![unsafe { std::mem::zeroed() }; totals[Table::Suffixes as usize] as usize];
    let mut declarators = vec![unsafe { std::mem::zeroed() }; totals[Table::Declarators as usize] as usize];
    let mut members = vec![unsafe { std::mem::zeroed() }; totals[Table::Members as usize] as usize];
    let mut enumerators = vec![unsafe { std::mem::zeroed() }; totals[Table::Enumerators as usize] as usize];
    let mut params_of = vec![unsafe { std::mem::zeroed() }; totals[Table::Params as usize] as usize];
    let mut initializers = vec![unsafe { std::mem::zeroed() }; totals[Table::Initializers as usize] as usize];
    let mut init_declarators = vec![unsafe { std::mem::zeroed() }; totals[Table::InitDeclarators as usize] as usize];
    let mut attributes = vec![unsafe { std::mem::zeroed() }; totals[Table::Attributes as usize] as usize];
    params.specifiers = specifiers.as_mut_ptr();
    params.layers = layers.as_mut_ptr();
    params.pointers = pointers.as_mut_ptr();
    params.suffixes = suffixes.as_mut_ptr();
    params.declarators = declarators.as_mut_ptr();
    params.members = members.as_mut_ptr();
    params.enumerators = enumerators.as_mut_ptr();
    params.params = params_of.as_mut_ptr();
    params.initializers = initializers.as_mut_ptr();
    params.init_declarators = init_declarators.as_mut_ptr();
    params.attributes = attributes.as_mut_ptr();
    for which in 0..declarations as u32 {
        unsafe { hearth_device::declare::write_thread(&params, which) };
    }
    Declarations {
        declarations: found,
        specifiers,
        layers,
        pointers,
        suffixes,
        declarators,
        members,
        enumerators,
        params: params_of,
        initializers,
        init_declarators,
        attributes,
        typedefs: Vec::new(),
        errors: errors
            .iter()
            .zip(0..)
            .filter_map(|(&word, declaration)| DeclareParams::unpack(word).map(|error| (declaration, error)))
            .collect(),
    }
}

#[test]
fn the_device_contexts_read_what_the_host_reads() {
    let sources = [
        "typedef unsigned long ulong_t; typedef ulong_t *ulong_ptr; typedef int arr_t[4]; typedef int (*fn_t)(int x, char *);\n\
         typedef fn_t fn_ptr_t; typedef struct { int a; arr_t b; } rec_t; typedef rec_t *rec_ptr;\n\
         arr_t g; ulong_ptr p = 0; fn_ptr_t fp; rec_ptr rp; struct S { unsigned a : 3; int b; } s = { 1, 2 };\n\
         static const char *names[] = { \"one\", \"two\" }; int m[2][3] = { { 1 }, { 4, 5 } }; extern int ext[];\n",
        "int a[] = { 1, 2, 3 }; char s[] = \"abc\"; union U { int i; char c[4]; } u = { .c = { 1 } };\n\
         void f(int (*cb)(void *, size_t), ...) __attribute__((weak, alias(\"g\")));\n\
         __attribute__((section(\"mysec\"))) int in_section = 7;\n",
        "typedef int T; int T_use(T x) { return x; } struct Q { T t; } q = { 1 };\n",
    ];
    for source in sources {
        let (tokens, index, files, arena, expected) = host(source);
        let found = device(tokens, &index, &files, &arena);
        let differences = hearth_frontend::declare_gpu::differences(&found, &expected);
        assert!(differences.is_empty(), "{source}\n{}", differences.join("\n"));
    }
}

#[test]
fn the_amalgamation_reads_the_same_in_both_contexts() {
    let Ok(path) = std::env::var("HEARTH_SQLITE") else {
        eprintln!("HEARTH_SQLITE is not set: the device contexts were not run on the amalgamation");
        return;
    };
    let path = std::path::PathBuf::from(path);
    let (expansion, walk) = hearth_frontend::pp_target::preprocess_as_gcc(&path, "gnu99").expect("the walk");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let tokens: &'static [_] = Box::leak(expansion.output.into_boxed_slice());
    let arena = walk.arena().to_vec();
    let found = hearth_frontend::index::model(tokens);
    let unit = read(tokens, &found, &sources, &arena);
    let started = std::time::Instant::now();
    let device = device(tokens, &found, &sources, &arena);
    eprintln!(
        "the device contexts read {} declarations on the host in {:?}",
        device.declarations.len(),
        started.elapsed()
    );
    let differences = hearth_frontend::declare_gpu::differences(&device, &unit.records);
    assert!(differences.is_empty(), "{:?}", differences);
}

/// A declaration's own specifier list follows the records of a structure it defines, so
/// the kernel that finds the typedef names sees its storage class whatever the
/// structure's size, and a typedef declaration names its typedefs however many it
/// declares.
#[test]
fn the_typedef_names_of_a_large_structure_and_of_many_declarators_are_found() {
    let members = (0..90).map(|n| format!("int member{n};")).collect::<String>();
    let names = (0..70).map(|n| format!("name{n}")).collect::<Vec<_>>();
    let declared = names.iter().map(|name| format!("{name} a_{name};")).collect::<Vec<_>>().join(" ");
    let source: &'static str = Box::leak(
        format!(
            "struct large {{ {members} }}; struct large one;\ntypedef struct {{ {members} }} {} ;\n{declared}\n",
            names.join(", ")
        )
        .into_boxed_str(),
    );
    let (tokens, index, files, arena, expected) = host(source);
    let found = device(tokens, &index, &files, &arena);
    assert!(found.errors.is_empty(), "{:?}", found.errors);
    let differences = hearth_frontend::declare_gpu::differences(&found, &expected);
    assert!(differences.is_empty(), "{differences:#?}");
}
