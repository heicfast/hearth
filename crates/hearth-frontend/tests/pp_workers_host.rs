//! The expansion worker of pass C, compiled for the host, expands every unit as the
//! walk does. Each task runs alone over exactly sized storage, so that Miri checks
//! every address the worker forms:
//! `cargo +nightly miri test -p hearth-frontend --test pp_workers_host`.

use std::time::Duration;

use hearth_abi::Token;
use hearth_abi::pp::expand::PpToken;
use hearth_abi::pp::worker::{
    ARENA_SLACK, CutParams, GatherParams, OP_KINDS, Task, WorkerOps, WorkerParams, WorkerResult, WorkerStatus,
};
use hearth_frontend::pp::{self, MemoryHeaders};
use hearth_frontend::{
    DeviceExpansion, Layout, MAX_ROUNDS, NO_TOKEN, Run, Shape, Slab, Timing, WorkerCapacity, WorkerData, accepted,
    cuts, device_shapes, pack_offsets, reference, tasks, unsettled, walk_shapes, worker_data,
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
    bounds: Vec<u32>,
    arena: Vec<u8>,
    tasks: [Task; 1],
    results: [WorkerResult; 1],
    ops: [WorkerOps; 1],
}

impl Storage {
    fn new(capacity: WorkerCapacity, task: Task) -> Self {
        Self {
            work: vec![NO_TOKEN; capacity.work as usize],
            output: vec![NO_TOKEN; capacity.output as usize],
            arguments: vec![NO_TOKEN; capacity.arguments as usize],
            hides: vec![0; capacity.hides as usize],
            bounds: vec![0; capacity.bounds as usize],
            arena: vec![0; capacity.arena as usize + 16],
            tasks: [task],
            results: [WorkerResult::PENDING],
            ops: [WorkerOps::ZERO],
        }
    }
}

/// The flags of the storages a worker can run out of.
const OVERFLOW: u32 = WorkerStatus::WorkOverflow as u32
    | WorkerStatus::OutputOverflow as u32
    | WorkerStatus::ArgumentsOverflow as u32
    | WorkerStatus::HidesOverflow as u32
    | WorkerStatus::ArenaOverflow as u32
    | WorkerStatus::BoundsOverflow as u32;

/// Runs `task` alone as the host build's worker and returns its report with the tokens
/// and the spellings it produced.
fn run(unit: &Unit, data: &WorkerData, capacity: WorkerCapacity, task: Task) -> (WorkerResult, Vec<PpToken>, Vec<u8>) {
    let (result, tokens, arena) = run_once(unit, data, capacity, task);
    if result.status & OVERFLOW != 0 {
        // The driver's rule: a task that overflows its storage runs again alone
        // over the large storage.
        return run_once(unit, data, WorkerCapacity::large(), task);
    }
    (result, tokens, arena)
}

fn run_once(
    unit: &Unit,
    data: &WorkerData,
    capacity: WorkerCapacity,
    task: Task,
) -> (WorkerResult, Vec<PpToken>, Vec<u8>) {
    let mut storage = Storage::new(capacity, task);
    let params = WorkerParams {
        src: unit.slab.bytes.as_ptr(),
        tokens: unit.tokens.as_ptr(),
        token_count: unit.tokens.len() as u32,
        params: data.params.as_ptr(),
        params_count: data.params.len() as u32,
        param_hashes: data.param_hashes.as_ptr(),
        strides: 1,
        file_starts: unit.slab.starts.as_ptr(),
        file_count: unit.slab.starts.len() as u32,
        file_names: data.file_names.as_ptr(),
        shared: data.shared.as_ptr(),
        shared_len: data.shared.len() as u32,
        supported: data.supported.as_ptr(),
        supported_count: data.supported.len() as u32,
        has_includes: data.has_includes.as_ptr(),
        has_include_count: data.has_includes.len() as u32,
        segments: data.segments.as_ptr(),
        events: data.events.as_ptr(),
        names: data.names.as_ptr(),
        name_slots: data.names.len() as u32,
        base_file: data.base_file,
        tasks: storage.tasks.as_ptr(),
        task_count: 1,
        results: storage.results.as_mut_ptr(),
        ops: storage.ops.as_mut_ptr(),
        work: storage.work.as_mut_ptr(),
        output: storage.output.as_mut_ptr(),
        arguments: storage.arguments.as_mut_ptr(),
        hides: storage.hides.as_mut_ptr(),
        bounds: storage.bounds.as_mut_ptr(),
        arena: storage.arena.as_mut_ptr(),
        work_capacity: capacity.work,
        output_capacity: capacity.output,
        arguments_capacity: capacity.arguments,
        hides_capacity: capacity.hides,
        bounds_capacity: capacity.bounds,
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

/// The workers' data for `unit`, and its tasks cut every `range` tokens and where
/// the host's model of the cuts says.
fn planned(unit: &Unit, range: u32) -> (WorkerData, Vec<Task>) {
    let data = worker_data(&unit.walk, unit.tokens.len() as u32, &unit.slab.starts).expect("the workers' data");
    let cuts = cuts(&unit.tokens, &unit.slab.bytes, &data);
    let tasks = tasks(&data, &cuts, range);
    (data, tasks)
}

/// The workers' expansion of `unit` with tasks of `range` tokens, run as the GPU
/// driver runs them: a wave over every task, then waves over those unsettled.
fn expand(unit: &Unit, range: u32) -> DeviceExpansion {
    let (data, tasks) = planned(unit, range);
    let capacity = WorkerCapacity::default();
    let mut runs: Vec<Option<Run>> = vec![None; tasks.len()];
    let (mut outputs, mut spellings) = (Vec::<PpToken>::new(), Vec::<u8>::new());
    let mut pending: Vec<(usize, Task)> = tasks.iter().enumerate().map(|(index, &task)| (index, task)).collect();
    let mut rounds = 0;
    while !pending.is_empty() {
        rounds += 1;
        assert!(rounds <= MAX_ROUNDS, "the tasks did not settle in {rounds} waves");
        for &(index, task) in &pending {
            let (result, tokens, arena) = run(unit, &data, capacity, task);
            let flags: Vec<WorkerStatus> = WorkerStatus::flags(result.status).collect();
            assert!(flags.is_empty(), "task {index} {task:?} stopped with {flags:?}");
            let mut kept = Run::new(task.start, result.consumed);
            kept.set_output(
                outputs.len()..outputs.len() + tokens.len(),
                spellings.len()..spellings.len() + arena.len(),
            );
            outputs.extend(tokens);
            spellings.extend(arena);
            runs[index] = Some(kept);
        }
        pending = unsettled(&data, &tasks, &mut runs);
    }
    DeviceExpansion {
        init_ticks: 0,
        expand_ticks: 0,
        op_ticks: [0; OP_KINDS],
        ops: [0; OP_KINDS],
        retries: 0,
        // The host build has no kernel to ask.
        kernel: hearth_gpu::Resources { registers: 0, local_bytes: 0, shared_bytes: 0, max_threads_per_block: 0 },
        kernel_blocks_per_multiprocessor: 0,
        overflows: [0; 32],
        heaviest_retried: None,
        waves: Vec::new(),
        segments: accepted(&data, &tasks, &runs),
        outputs,
        spellings,
        shared: data.shared,
        rounds,
        timing: Timing {
            upload: Duration::ZERO,
            lex: Duration::ZERO,
            decode: Duration::ZERO,
            decode_kernels: Duration::ZERO,
            decode_download: Duration::ZERO,
            plan: Duration::ZERO,
            tables: Duration::ZERO,
            collected: Duration::ZERO,
            slab: Duration::ZERO,
            slab_copy: Duration::ZERO,
            lexed: Duration::ZERO,
            marks: Duration::ZERO,
            kernels: Duration::ZERO,
            download: Duration::ZERO,
            locked: Duration::ZERO,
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
    // A function-like macro before the includes: the walk then lists parameter names
    // ahead of the headers' tokens, which the workers' indices must not count.
    let source = "#define early(x) ((x))\n#include \"a.h\"\n#include \"b.h\"\nint main = early(A) + B + twice(A);\n";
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
fn counter_reports_sequential() {
    let unit = unit("file.c", "#define C __COUNTER__\nint a = C;\n", &[]);
    let (data, tasks) = planned(&unit, 64);
    let statuses: Vec<u32> =
        tasks.iter().map(|&task| run(&unit, &data, WorkerCapacity::default(), task).0.status).collect();
    let sequential = WorkerStatus::Sequential as u32;
    // The task that starts at `C` meets the counter; the one before it has no macro.
    // The stop is reported by its flag alone: it is no failure.
    assert!(statuses.contains(&sequential), "{statuses:#x?}");
    assert!(statuses.iter().all(|&status| status == 0 || status == sequential), "{statuses:#x?}");
}

/// `__has_include` is answered from the walk's table of answers, by file and operand;
/// a query outside it reports `Sequential`.
#[test]
fn has_include_is_answered_from_the_walks_table() {
    let source = "#include \"a.h\"\n#if __has_include(\"b.h\") && __has_include(<c.h>) && !__has_include(\"nope.h\")\nint found = 1;\n#else\nint found = 0;\n#endif\n#if a_has_b\nint a_saw_b = 1;\n#endif\n";
    let headers = [
        (
            "a.h",
            "#pragma once\n#define a_has_b __has_include(\"b.h\")\n#define a_has_d __has_include(\"d.h\")\nint d_seen = a_has_d;\n",
        ),
        ("b.h", "#pragma once\n#define B 2\n"),
        ("c.h", "#pragma once\n#define C 3\n"),
        ("d.h", "#pragma once\n#define D 4\n"),
    ];
    let with_headers = unit("main.c", source, &headers);
    assert_eq!(with_headers.walk.has_includes().len(), 4, "one answer per file and operand");
    for range in [1, 4, 64] {
        assert_matches_walk(&with_headers, range, "the unit with __has_include");
    }
    // A query the walk never made is outside the table.
    let outside = unit("main.c", "#if __has_include(\"b.h\")\nint b = 1;\n#endif\n", &[]);
    let (data, tasks) = planned(&outside, 64);
    let statuses: Vec<u32> =
        tasks.iter().map(|&task| run(&outside, &data, WorkerCapacity::default(), task).0.status).collect();
    let sequential = WorkerStatus::Sequential as u32;
    assert!(statuses.iter().all(|&status| status == sequential), "{statuses:#x?}");
}

/// Three tasks run as the threads of one launch over three slots of storage; the
/// gather then packs the outputs of the first and the third, as the driver does for
/// the runs that stand.
#[test]
fn the_gather_packs_the_kept_outputs_of_a_wave() {
    let unit = unit(
        "file.c",
        "#define twice(x) ((x) + (x))\n#define paste(a, b) a ## b\nint a = twice(1); int b = twice(paste(1, 2)); int c = twice(3);\n",
        &[],
    );
    let (data, tasks) = planned(&unit, 7);
    assert!(tasks.len() >= 3, "the unit has three tasks at least: {}", tasks.len());
    let tasks: Vec<Task> = tasks.iter().take(3).copied().collect();
    let capacity = WorkerCapacity::default();
    let slots = tasks.len();
    let mut work = vec![NO_TOKEN; slots * capacity.work as usize];
    let mut output = vec![NO_TOKEN; slots * capacity.output as usize];
    let mut arguments = vec![NO_TOKEN; slots * capacity.arguments as usize];
    let mut hides = vec![0u64; slots * capacity.hides as usize];
    let mut bounds = vec![0u32; slots * capacity.bounds as usize];
    let mut arena = vec![0u8; slots * (capacity.arena as usize + 16)];
    let mut results = vec![WorkerResult::PENDING; slots];
    let mut ops = vec![WorkerOps::ZERO; slots];
    let params = WorkerParams {
        src: unit.slab.bytes.as_ptr(),
        tokens: unit.tokens.as_ptr(),
        token_count: unit.tokens.len() as u32,
        params: data.params.as_ptr(),
        params_count: data.params.len() as u32,
        param_hashes: data.param_hashes.as_ptr(),
        strides: slots as u32,
        file_starts: unit.slab.starts.as_ptr(),
        file_count: unit.slab.starts.len() as u32,
        file_names: data.file_names.as_ptr(),
        shared: data.shared.as_ptr(),
        shared_len: data.shared.len() as u32,
        supported: data.supported.as_ptr(),
        supported_count: data.supported.len() as u32,
        has_includes: data.has_includes.as_ptr(),
        has_include_count: data.has_includes.len() as u32,
        segments: data.segments.as_ptr(),
        events: data.events.as_ptr(),
        names: data.names.as_ptr(),
        name_slots: data.names.len() as u32,
        base_file: data.base_file,
        tasks: tasks.as_ptr(),
        task_count: slots as u32,
        results: results.as_mut_ptr(),
        ops: ops.as_mut_ptr(),
        work: work.as_mut_ptr(),
        output: output.as_mut_ptr(),
        arguments: arguments.as_mut_ptr(),
        hides: hides.as_mut_ptr(),
        bounds: bounds.as_mut_ptr(),
        arena: arena.as_mut_ptr(),
        work_capacity: capacity.work,
        output_capacity: capacity.output,
        arguments_capacity: capacity.arguments,
        hides_capacity: capacity.hides,
        bounds_capacity: capacity.bounds,
        arena_capacity: capacity.arena,
        counter_name: data.counter_name,
        has_include_name: data.has_include_name,
    };
    for w in 0..slots as u32 {
        hearth_device::simt::as_thread(0, w, 256, 1, || unsafe { hearth_device::pp::hearth_pp_expand(&params) });
        assert_eq!(results[w as usize].status, 0, "slot {w}");
        assert!(results[w as usize].output > 0, "slot {w} produced tokens");
    }
    let kept = [true, false, true];
    let (token_offsets, arena_offsets, token_total, arena_total) = pack_offsets(&results, &kept);
    let mut packed_tokens = vec![NO_TOKEN; token_total as usize];
    let mut packed_arena = vec![0u8; arena_total as usize];
    let gather = GatherParams {
        outputs: output.as_ptr(),
        arenas: arena.as_ptr(),
        strides: slots as u32,
        output_capacity: capacity.output,
        arena_extent: capacity.arena + ARENA_SLACK,
        token_offsets: token_offsets.as_ptr(),
        arena_offsets: arena_offsets.as_ptr(),
        results: results.as_ptr(),
        slots: slots as u32,
        packed_tokens: packed_tokens.as_mut_ptr(),
        packed_arena: packed_arena.as_mut_ptr(),
        token_total,
        arena_total,
    };
    let threads = token_total + arena_total;
    for t in 0..threads {
        let blocks = threads.div_ceil(256);
        hearth_device::simt::as_thread(t / 256, t % 256, 256, blocks, || unsafe {
            hearth_device::pp::hearth_pp_gather(&gather)
        });
    }
    // The outputs interleave: element `k` of slot `w` is the `k * slots + w`-th.
    for (w, is_kept) in kept.iter().enumerate() {
        let result = results[w];
        let interleaved = |k: usize| k * slots + w;
        if *is_kept {
            let at = token_offsets[w] as usize;
            let expected: Vec<_> = (0..result.output as usize).map(|k| output[interleaved(k)]).collect();
            assert_eq!(&packed_tokens[at..at + result.output as usize], expected.as_slice());
            let at = arena_offsets[w] as usize;
            let expected: Vec<_> = (0..result.arena as usize).map(|k| arena[interleaved(k)]).collect();
            assert_eq!(&packed_arena[at..at + result.arena as usize], expected.as_slice());
        }
    }
}

/// The kernel marking where tasks may start marks what the host's model of it marks:
/// every name of a macro in force, a function-like one only before `(`, and nothing
/// in an inactive region or after an `#undef`. The header holds a use too: its
/// segment comes first in the walk's order and last in the slab, so the kernel must
/// not take the segments as lying in token order.
#[test]
fn the_kernel_marks_the_starts_the_model_marks() {
    let headers = [("lib.h", "#define USED 1\n#define CALL(x) ((x) + 1)\n#define GONE 2\nint h = USED;\n")];
    let source = "#include \"lib.h\"\nint z = LATER;\n#define LATER 3\nint y = LATER;\nint a = USED; int b = CALL(USED); int c = CALL; CALL;\n#undef GONE\nint d = GONE;\n#if 0\nint e = USED;\n#endif\nint f = CALL(\n    USED);\n";
    let unit = unit("main.c", source, &headers);
    let data = worker_data(&unit.walk, unit.tokens.len() as u32, &unit.slab.starts).expect("the workers' data");
    let model = cuts(&unit.tokens, &unit.slab.bytes, &data);
    let mut marked = vec![1u8; unit.tokens.len()];
    let params = CutParams {
        src: unit.slab.bytes.as_ptr(),
        tokens: unit.tokens.as_ptr(),
        token_count: unit.tokens.len() as u32,
        segments: data.segments.as_ptr(),
        segment_count: data.segments.len() as u32,
        by_start: data.by_start.as_ptr(),
        events: data.events.as_ptr(),
        event_count: data.events.len() as u32,
        names: data.names.as_ptr(),
        name_slots: data.names.len() as u32,
        cuts: marked.as_mut_ptr(),
    };
    for t in 0..unit.tokens.len() as u32 {
        hearth_device::simt::as_thread(0, t, 256, 1, || unsafe { hearth_device::pp::hearth_pp_cuts(&params) });
    }
    assert_eq!(marked, model);
    let spelled = |t: usize| {
        std::str::from_utf8(
            &unit.slab.bytes[unit.tokens[t].off as usize..(unit.tokens[t].off + unit.tokens[t].len) as usize],
        )
        .unwrap_or("?")
    };
    let starts: Vec<&str> = (0..unit.tokens.len()).filter(|&t| model[t] == 1).map(spelled).collect();
    // `y`'s use (not `z`'s, before the definition); `a`'s use; `b`'s call and the use
    // inside its arguments; the call across a line end and the use inside its
    // arguments; the header's use, last in the slab. A function-like name without `(`
    // after it, a name past its `#undef` and a name in a false branch start nothing.
    assert_eq!(starts, ["LATER", "USED", "CALL", "USED", "CALL", "USED", "USED"]);
    let header = data.segments.iter().position(|segment| segment.file == 1).expect("the header's segment");
    assert!(header == 0 && data.segments[1].tokens[0] < data.segments[0].tokens[0], "the header's segment comes first");
}

/// The SQLite amalgamation with the system headers, as gcc reads it, through the
/// workers task by task; needs the amalgamation at the path below and gcc.
///     cargo test --release -p hearth-frontend --test pp_workers_host -- --ignored
#[test]
#[ignore = "needs tests/data/../../sqlite3.c; see the test's documentation"]
fn the_sqlite_amalgamation_expands_like_the_walk() {
    let main = std::path::PathBuf::from("/tmp/sqlite/sqlite-amalgamation-3470200/sqlite3.c");
    if !main.is_file() {
        eprintln!("skipped: {} is not present", main.display());
        return;
    }
    let (expansion, walk) = hearth_frontend::pp_target::preprocess_as_gcc(&main, "gnu99").expect("the walk succeeds");
    let sources = walk.file_sources();
    let slab = Slab::new(&sources).expect("the unit fits in a slab");
    let tokens: Vec<Token> = sources
        .iter()
        .zip(&slab.starts)
        .flat_map(|(source, &start)| {
            reference::lex(source).into_iter().map(move |token| Token { off: token.off + start, ..token })
        })
        .collect();
    let slabs: Vec<Vec<u8>> = sources.iter().map(|source| source.to_vec()).collect();
    let unit = Unit { walk, output: expansion.output, slabs, slab, tokens };
    assert_matches_walk(&unit, 256, "the SQLite amalgamation");
}

/// A cascade whose expansion exceeds a wave's work storage: the task then runs again
/// over the large storage and still matches the walk.
#[test]
fn a_task_that_overflows_its_storage_runs_again_over_the_large_storage() {
    let mut source = String::new();
    source.push_str("#define a0 x\n");
    for k in 1..=7 {
        source.push_str(&format!("#define a{k} a{} a{} a{} a{}\n", k - 1, k - 1, k - 1, k - 1));
    }
    source.push_str("int v = a7;\n");
    let unit = unit("file.c", &source, &[]);
    let (data, tasks) = planned(&unit, 64);
    let cascade = tasks
        .iter()
        .copied()
        .find(|task| {
            unit.tokens[task.start as usize..task.limit as usize].iter().any(|token| {
                std::str::from_utf8(&unit.slabs[0][token.off as usize..(token.off + token.len) as usize])
                    .is_ok_and(|text| text == "a7")
            })
        })
        .expect("the task holding the cascade");
    let (small, _, _) = run_once(&unit, &data, WorkerCapacity::default(), cascade);
    // Which storage runs short first is not the point; that one does.
    assert_eq!(
        small.status & (OVERFLOW | WorkerStatus::Failed as u32),
        small.status,
        "the wave's storage is too small: {small:#?}"
    );
    assert_ne!(small.status & OVERFLOW, 0, "the wave's storage is too small: {small:#?}");
    let (large, _, _) = run_once(&unit, &data, WorkerCapacity::large(), cascade);
    assert_eq!(large.status, 0, "the large storage holds the cascade");
    assert_matches_walk(&unit, 64, "the cascade");
}

/// The workers' storage lies worker by worker or interleaved: the expansion is the
/// same, and the gather kernel finds each worker's output in either.
#[test]
fn the_expansion_is_the_same_however_the_storage_lies() {
    let unit = unit(
        "file.c",
        "#define twice(x) ((x) + (x))\n#define paste(a, b) a ## b\n#define str(s) # s\n#define show(fmt, ...) printf(fmt __VA_OPT__(,) __VA_ARGS__)\nint a = twice(1); int b = twice(paste(1, 2)); int c = str(twice(3));\nshow(a) show(a, b)\n",
        &[],
    );
    let (data, tasks) = planned(&unit, 12);
    let capacity = WorkerCapacity::medium();
    let slots = tasks.len();
    let tasks: Vec<Task> = tasks.clone();
    // Interleaved with one stride more than there are workers: no worker may take the
    // stride for their number.
    // Packed, a worker's part is `capacity` elements whatever the stride says.
    for (strides, layout) in [(1, Layout::Packed), (slots + 1, Layout::Interleaved)] {
        let parts = strides.max(slots);
        let mut work = vec![NO_TOKEN; parts * capacity.work as usize];
        let mut output = vec![NO_TOKEN; parts * capacity.output as usize];
        let mut arguments = vec![NO_TOKEN; parts * capacity.arguments as usize];
        let mut hides = vec![0u64; slots * capacity.hides as usize];
        let mut bounds = vec![0u32; parts * capacity.bounds as usize];
        let mut arena = vec![0u8; parts * (capacity.arena as usize + ARENA_SLACK as usize)];
        let mut results = vec![WorkerResult::PENDING; slots];
        let mut ops = vec![WorkerOps::ZERO; slots];
        let params = WorkerParams {
            src: unit.slab.bytes.as_ptr(),
            tokens: unit.tokens.as_ptr(),
            token_count: unit.tokens.len() as u32,
            params: data.params.as_ptr(),
            params_count: data.params.len() as u32,
            param_hashes: data.param_hashes.as_ptr(),
            file_starts: unit.slab.starts.as_ptr(),
            file_count: unit.slab.starts.len() as u32,
            file_names: data.file_names.as_ptr(),
            shared: data.shared.as_ptr(),
            shared_len: data.shared.len() as u32,
            supported: data.supported.as_ptr(),
            supported_count: data.supported.len() as u32,
            has_includes: data.has_includes.as_ptr(),
            has_include_count: data.has_includes.len() as u32,
            segments: data.segments.as_ptr(),
            events: data.events.as_ptr(),
            names: data.names.as_ptr(),
            name_slots: data.names.len() as u32,
            base_file: data.base_file,
            tasks: tasks.as_ptr(),
            task_count: slots as u32,
            results: results.as_mut_ptr(),
            ops: ops.as_mut_ptr(),
            strides: strides as u32,
            work: work.as_mut_ptr(),
            output: output.as_mut_ptr(),
            arguments: arguments.as_mut_ptr(),
            hides: hides.as_mut_ptr(),
            bounds: bounds.as_mut_ptr(),
            arena: arena.as_mut_ptr(),
            work_capacity: capacity.work,
            output_capacity: capacity.output,
            arguments_capacity: capacity.arguments,
            hides_capacity: capacity.hides,
            bounds_capacity: capacity.bounds,
            arena_capacity: capacity.arena,
            counter_name: data.counter_name,
            has_include_name: data.has_include_name,
        };
        for w in 0..slots as u32 {
            hearth_device::simt::as_thread(0, w, 256, 1, || unsafe { hearth_device::pp::hearth_pp_expand(&params) });
            assert_eq!(results[w as usize].status, 0, "slot {w}, {layout:?}");
        }
        let produced = |w: usize, per: usize, len: usize| -> Vec<usize> {
            (0..len)
                .map(|k| match layout {
                    Layout::Packed => w * per + k,
                    Layout::Interleaved => k * strides + w,
                })
                .collect()
        };
        for (w, &task) in tasks.iter().enumerate() {
            let (expected, tokens, spellings) = run(&unit, &data, capacity, task);
            let result = results[w];
            assert_eq!(
                (result.consumed, result.output, result.arena),
                (expected.consumed, expected.output, expected.arena),
                "slot {w}, {layout:?}"
            );
            let at: Vec<usize> = produced(w, capacity.output as usize, result.output as usize);
            let found: Vec<PpToken> = at.iter().map(|&k| output[k]).collect();
            assert_eq!(found, tokens, "the tokens of slot {w}, {layout:?}");
            let at: Vec<usize> = produced(w, capacity.arena as usize + ARENA_SLACK as usize, result.arena as usize);
            let found: Vec<u8> = at.iter().map(|&k| arena[k]).collect();
            assert_eq!(found, spellings, "the spellings of slot {w}, {layout:?}");
        }
        // Every output is kept, and the gather kernel packs them in slot order.
        let kept = vec![true; slots];
        let (token_offsets, arena_offsets, token_total, arena_total) = pack_offsets(&results, &kept);
        let mut packed_tokens = vec![NO_TOKEN; token_total as usize];
        let mut packed_arena = vec![0u8; arena_total as usize];
        let gather = GatherParams {
            outputs: output.as_ptr(),
            arenas: arena.as_ptr(),
            strides: strides as u32,
            output_capacity: capacity.output,
            arena_extent: capacity.arena + ARENA_SLACK,
            token_offsets: token_offsets.as_ptr(),
            arena_offsets: arena_offsets.as_ptr(),
            results: results.as_ptr(),
            slots: slots as u32,
            packed_tokens: packed_tokens.as_mut_ptr(),
            packed_arena: packed_arena.as_mut_ptr(),
            token_total,
            arena_total,
        };
        let threads = token_total + arena_total;
        let blocks = threads.div_ceil(256);
        for t in 0..threads {
            hearth_device::simt::as_thread(t / 256, t % 256, 256, blocks, || unsafe {
                hearth_device::pp::hearth_pp_gather(&gather)
            });
        }
        for w in 0..slots {
            let at = produced(w, capacity.output as usize, results[w].output as usize);
            let expected: Vec<PpToken> = at.iter().map(|&k| output[k]).collect();
            let at = token_offsets[w] as usize;
            assert_eq!(
                &packed_tokens[at..at + expected.len()],
                expected.as_slice(),
                "packed tokens of slot {w}, {layout:?}"
            );
            let at = produced(w, capacity.arena as usize + ARENA_SLACK as usize, results[w].arena as usize);
            let expected: Vec<u8> = at.iter().map(|&k| arena[k]).collect();
            let at = arena_offsets[w] as usize;
            assert_eq!(
                &packed_arena[at..at + expected.len()],
                expected.as_slice(),
                "packed spellings of slot {w}, {layout:?}"
            );
        }
    }
}
