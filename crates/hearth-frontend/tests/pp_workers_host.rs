//! The expansion worker of pass C, compiled for the host, expands every unit as the
//! walk does. Each task runs alone over exactly sized storage, so that Miri checks
//! every address the worker forms:
//! `cargo +nightly miri test -p hearth-frontend --test pp_workers_host`.

use std::time::Duration;

use hearth_abi::Token;
use hearth_abi::pp::expand::PpToken;
use hearth_abi::pp::worker::{Task, WorkerParams, WorkerResult, WorkerStatus};
use hearth_frontend::pp::{self, MemoryHeaders};
use hearth_frontend::{
    DeviceExpansion, MAX_ROUNDS, NO_TOKEN, Run, Shape, Slab, Timing, WorkerCapacity, WorkerData, accepted,
    device_shapes, reference, unsettled, walk_shapes, worker_data,
};

#[path = "common/corpus.rs"]
mod corpus;

/// A unit as the walk left it and as the workers read it: the slab with every file's
/// tokens, at the slab's offsets.
struct Unit {
    walk: pp::HostContext,
    output: Vec<PpToken>,
    slabs: Vec<Vec<u8>>,
    slab: Slab,
    tokens: Vec<Token>,
}

fn unit(main: &str, source: &str, headers: &[(&str, &str)]) -> Unit {
    let mut files = std::collections::HashMap::new();
    files.insert(main.to_string(), source.as_bytes().to_vec());
    for (name, contents) in headers {
        files.insert(format!("dir/{name}"), contents.as_bytes().to_vec());
    }
    let directories = if headers.is_empty() { Vec::new() } else { vec!["dir".to_string()] };
    let (expansion, walk) =
        pp::preprocess(Box::new(MemoryHeaders { files, directories }), main).expect("the walk succeeds");
    let sources = walk.file_sources();
    let slabs: Vec<Vec<u8>> = sources.iter().map(|source| source.to_vec()).collect();
    let slab = Slab::new(&sources).expect("the unit fits in a slab");
    let tokens: Vec<Token> = sources
        .iter()
        .zip(&slab.starts)
        .flat_map(|(source, &start)| {
            reference::lex(source).into_iter().map(move |token| Token { off: token.off + start, ..token })
        })
        .collect();
    Unit { walk, output: expansion.output, slabs, slab, tokens }
}

/// The storage of one worker, no byte more than the worker may use.
struct Storage {
    work: Vec<PpToken>,
    output: Vec<PpToken>,
    arguments: Vec<PpToken>,
    hides: Vec<u64>,
    arena: Vec<u8>,
    tasks: [Task; 1],
    results: [WorkerResult; 1],
}

impl Storage {
    fn new(capacity: WorkerCapacity, task: Task) -> Self {
        Self {
            work: vec![NO_TOKEN; capacity.work as usize],
            output: vec![NO_TOKEN; capacity.output as usize],
            arguments: vec![NO_TOKEN; capacity.arguments as usize],
            hides: vec![0; 2 * capacity.hides as usize],
            arena: vec![0; capacity.arena as usize + 16],
            tasks: [task],
            results: [WorkerResult::PENDING],
        }
    }
}

/// Runs `task` alone as the host build's worker and returns its report with the tokens
/// and the spellings it produced.
fn run(unit: &Unit, data: &WorkerData, capacity: WorkerCapacity, task: Task) -> (WorkerResult, Vec<PpToken>, Vec<u8>) {
    let mut storage = Storage::new(capacity, task);
    let params = WorkerParams {
        src: unit.slab.bytes.as_ptr(),
        tokens: unit.tokens.as_ptr(),
        token_count: unit.tokens.len() as u32,
        params: data.params.as_ptr(),
        params_count: data.params.len() as u32,
        file_starts: unit.slab.starts.as_ptr(),
        file_count: unit.slab.starts.len() as u32,
        file_names: data.file_names.as_ptr(),
        shared: data.shared.as_ptr(),
        shared_len: data.shared.len() as u32,
        supported: data.supported.as_ptr(),
        supported_count: data.supported.len() as u32,
        segments: data.segments.as_ptr(),
        events: data.events.as_ptr(),
        names: data.names.as_ptr(),
        name_slots: data.names.len() as u32,
        base_file: data.base_file,
        tasks: storage.tasks.as_ptr(),
        task_count: 1,
        results: storage.results.as_mut_ptr(),
        work: storage.work.as_mut_ptr(),
        output: storage.output.as_mut_ptr(),
        arguments: storage.arguments.as_mut_ptr(),
        hides: storage.hides.as_mut_ptr(),
        arena: storage.arena.as_mut_ptr(),
        work_capacity: capacity.work,
        output_capacity: capacity.output,
        arguments_capacity: capacity.arguments,
        hides_capacity: capacity.hides,
        arena_capacity: capacity.arena,
        counter_name: data.counter_name,
        has_include_name: data.has_include_name,
    };
    hearth_device::simt::as_thread(0, 0, 256, 1, || unsafe { hearth_device::pp::hearth_pp_expand(&params) });
    let result = storage.results[0];
    let tokens = storage.output[..result.output as usize].to_vec();
    let arena = storage.arena[..result.arena as usize].to_vec();
    (result, tokens, arena)
}

/// The workers' expansion of `unit` with tasks of `range` tokens, run as the GPU
/// driver runs them: a wave over every task, then waves over those unsettled.
fn expand(unit: &Unit, range: u32) -> DeviceExpansion {
    let data = worker_data(&unit.walk, unit.tokens.len() as u32, range, &unit.slab.starts).expect("the workers' data");
    let capacity = WorkerCapacity::default();
    let mut runs: Vec<Option<Run>> = vec![None; data.tasks.len()];
    let mut pending: Vec<(usize, Task)> = data.tasks.iter().enumerate().map(|(index, &task)| (index, task)).collect();
    let mut rounds = 0;
    while !pending.is_empty() {
        rounds += 1;
        assert!(rounds <= MAX_ROUNDS, "the tasks did not settle in {rounds} waves");
        for &(index, task) in &pending {
            let (result, tokens, arena) = run(unit, &data, capacity, task);
            let flags: Vec<WorkerStatus> = WorkerStatus::flags(result.status).collect();
            assert!(flags.is_empty(), "task {index} {task:?} stopped with {flags:?}");
            runs[index] = Some(Run::new(task.start, result.consumed, tokens, arena));
        }
        pending = unsettled(&data, &mut runs);
    }
    DeviceExpansion {
        segments: accepted(&data, &runs),
        shared: data.shared,
        rounds,
        timing: Timing {
            upload: Duration::ZERO,
            kernels: Duration::ZERO,
            download: Duration::ZERO,
            total: Duration::ZERO,
        },
    }
}

fn assert_matches_walk(unit: &Unit, range: u32, what: &str) {
    let expansion = expand(unit, range);
    let expected = walk_shapes(&unit.output, unit.walk.arena(), &unit.slabs);
    let actual = device_shapes(&expansion, &unit.slabs);
    let shapes = |tokens: &[Shape]| {
        tokens
            .iter()
            .map(|shape| {
                format!("{}{:?}", if shape.space { " " } else { "" }, String::from_utf8_lossy(&shape.spelling))
            })
            .collect::<String>()
    };
    assert!(
        actual == expected,
        "{what}, range {range}: {} tokens against the walk's {}\n  worker: {}\n  walk:   {}",
        actual.len(),
        expected.len(),
        shapes(&actual),
        shapes(&expected)
    );
}

#[test]
fn every_corpus_source_expands_like_the_walk_at_every_range() {
    for source in corpus::CORPUS {
        for range in [1, 3, 8, 64] {
            assert_matches_walk(&unit("file.c", source, &[]), range, source);
        }
    }
}

#[test]
fn the_macro_forms_file_expands_like_the_walk_at_every_range() {
    let source =
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/macros.c"))
            .expect("macros.c is in the repository");
    for range in [1, 2, 8, 64, 4096] {
        assert_matches_walk(&unit("macros.c", &source, &[]), range, "macros.c");
    }
}

#[test]
fn a_unit_with_headers_expands_like_the_walk_at_every_range() {
    let source = "#include \"a.h\"\n#include \"b.h\"\nint main = A + B + twice(A);\n";
    let headers = [
        ("a.h", "#pragma once\n#define A 1\n#include \"b.h\"\n"),
        ("b.h", "#pragma once\n#define B 2\n#define twice(x) ((x) + (x))\n"),
    ];
    for range in [1, 4, 64] {
        assert_matches_walk(&unit("main.c", source, &headers), range, "the unit with headers");
    }
}

#[test]
fn a_unit_with_line_directives_and_undefinitions_expands_like_the_walk() {
    let source = "#define A 1\n#line 100 \"other.c\"\nint a = A;\n#undef A\n#define A 2\nint b = A;\n#line 7\nint c = __LINE__;\n";
    for range in [1, 3, 64] {
        assert_matches_walk(&unit("file.c", source, &[]), range, "the unit with #line and #undef");
    }
}

#[test]
fn counter_and_has_include_report_sequential() {
    let unit =
        unit("file.c", "#define C __COUNTER__\nint a = C;\n#if __has_include(\"nope.h\")\nint b;\n#endif\n", &[]);
    let data = worker_data(&unit.walk, unit.tokens.len() as u32, 64, &unit.slab.starts).expect("the workers' data");
    let statuses: Vec<u32> =
        data.tasks.iter().map(|&task| run(&unit, &data, WorkerCapacity::default(), task).0.status).collect();
    let sequential = WorkerStatus::Sequential as u32;
    assert!(statuses.iter().all(|&status| status & sequential != 0), "{statuses:#x?}");
    assert!(statuses.iter().any(|&status| status != sequential), "{statuses:#x?}");
}
