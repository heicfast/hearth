//! Benchmark harness for Hearth. Every run writes a JSON record with the environment it
//! ran in and all raw samples; `docs/BENCHMARKS.md` numbers must cite such a record.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use std::collections::BTreeMap;

use clap::{Parser, Subcommand};
use hearth_abi::pp::worker::{OP_KINDS, WorkerStatus};
use hearth_frontend::BenchRun;
use hearth_frontend::{
    BLOCK, DeviceExpansion, DeviceShapes, GpuLexer, GpuPreprocessor, Shape, Slab, WORKERS, Wave, compare_decode,
    compare_stages, first_mismatch, model_slab, model_stages, reference, reference_of_slab, walk_shapes,
};
use serde::Serialize;

#[derive(Parser)]
#[command(name = "hearth-bench", version, about = "Measure Hearth stages on a GPU")]
struct Cli {
    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    device: u32,
    /// Write the full report to this file.
    #[arg(long)]
    json: Option<PathBuf>,
    /// Label stored in the report, for example the run id.
    #[arg(long, default_value = "ad-hoc")]
    label: String,
    /// Print the name of every GPU stage as it starts.
    #[arg(long)]
    trace: bool,
    /// Abort when one stage takes longer than this many seconds; 0 disables the limit.
    #[arg(long, default_value_t = 120.0)]
    watchdog_secs: f64,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Tokenize files on the GPU, optionally checking the result against the reference
    /// lexer, and time repeated runs.
    Lex {
        /// Source file, optionally followed by :N to repeat it N times; repeat the
        /// flag for several inputs.
        #[arg(long = "input", required = true)]
        inputs: Vec<String>,
        /// Repeat factor for inputs without their own :N suffix.
        #[arg(long, default_value_t = 1)]
        tile: usize,
        /// Timed iterations per input.
        #[arg(long, default_value_t = 20)]
        iterations: u32,
        /// Load the device with the input for this long before the timed iterations,
        /// so that they run in the sustained clock state.
        #[arg(long, default_value_t = 1000)]
        warmup_ms: u64,
        /// Compare the GPU tokens with the reference lexer.
        #[arg(long)]
        verify: bool,
        /// Limit the token buffer to N tokens; the run must then fail with an overflow
        /// error, which proves that truncation is reported rather than hidden.
        #[arg(long)]
        token_capacity: Option<u32>,
    },
    /// Time the probe kernels that isolate the region walkers' cost components.
    Probe {
        /// Source file, optionally followed by :N to repeat it N times.
        #[arg(long = "input", required = true)]
        inputs: Vec<String>,
        /// Timed launches per probe.
        #[arg(long, default_value_t = 20)]
        iterations: u32,
        /// Load the device with the input for this long before the timed launches.
        #[arg(long, default_value_t = 1000)]
        warmup_ms: u64,
    },
    /// Time copies between the host and the device through ordinary and through
    /// page-locked memory, the locking of that memory and a copy of it on the host,
    /// at each size.
    Transfer {
        /// Bytes per copy, one set of measurements per size.
        #[arg(long, value_delimiter = ',', default_value = "65536,262144,1048576,4194304,16777216")]
        bytes: Vec<usize>,
        /// Timed copies per size and kind, after one that warms the path.
        #[arg(long, default_value_t = 20)]
        iterations: u32,
    },
    /// Measure what two readings of the device's clock differ by.
    ProbeClock {
        /// Blocks of 256 threads to launch; a T4 has one for each of its
        /// multiprocessors at forty.
        #[arg(long, default_value_t = 40)]
        blocks: u32,
    },
    /// Lex several files as one slab on the GPU and compare every file with the
    /// reference lexer.
    Slab {
        /// Source files, laid out in the given order.
        #[arg(long = "input", required = true, num_args = 1..)]
        inputs: Vec<PathBuf>,
        /// Compare the GPU tokens with the reference lexer.
        #[arg(long)]
        verify: bool,
        /// Timed iterations of the whole slab; none when zero.
        #[arg(long, default_value_t = 0)]
        iterations: u32,
        /// Load the device with the slab for this long before the timed iterations.
        #[arg(long, default_value_t = 1000)]
        warmup_ms: u64,
    },
    /// Lex the files as one slab, decode their directives on the GPU and compare the
    /// decoding with the host's.
    PpDecode {
        /// Source files, in the given order.
        #[arg(long = "input", required = true, num_args = 1..)]
        inputs: Vec<PathBuf>,
    },
    /// Expand a translation unit with the GPU's workers, after a host walk, and
    /// compare the expansion with the host's.
    PpExpand {
        /// The main file of the unit; its headers are found beside it.
        #[arg(long = "input", required = true)]
        inputs: PathBuf,
        /// Tokens per worker task; small values exercise the workers' hand-over.
        #[arg(long, default_value_t = 64)]
        range: u32,
        /// The most registers a thread of a kernel may hold, one expansion per value;
        /// the device code is assembled again for each, as the driver's own compilation
        /// ignores a limit. Zero is the assembler's choice.
        #[arg(long, value_delimiter = ',', default_value = "0")]
        max_registers: Vec<u32>,
        /// How many tasks run in one wave, one expansion per value; the default is
        /// the library's.
        #[arg(long, value_delimiter = ',')]
        workers: Vec<usize>,
        /// Threads per block of the expansion workers, one expansion per value with
        /// each wave size; the default is the library's.
        #[arg(long, value_delimiter = ',')]
        block: Vec<u32>,
        /// How the workers' parts of their storage lie, one expansion per value: each
        /// worker's contiguous, or interleaved with the others'.
        #[arg(long, value_delimiter = ',')]
        layout: Vec<LayoutArg>,
        /// The clock state the expansions are timed in. A GPU raises its clock from
        /// idle towards its boost clock while it is busy, over seconds; an expansion
        /// started on an idle GPU runs its kernels at a fraction of the clock of one
        /// started under load. Each expansion's clock readings are on record.
        #[arg(long, default_value = "any")]
        clock: ClockArg,
    },
    /// Index a preprocessed translation unit on the GPU, compare the index with the
    /// host's model of it, and time repeated indexings.
    Index {
        /// The main file of the unit; its headers are found beside it.
        #[arg(long = "input", required = true)]
        inputs: PathBuf,
        /// Timed indexings, each compared with the model.
        #[arg(long, default_value_t = 20)]
        iterations: u32,
        /// The clock state the indexings are timed in; see `PpExpand::clock`.
        #[arg(long, default_value = "any")]
        clock: ClockArg,
    },
    /// Read a preprocessed translation unit's declarations on the GPU, compare every
    /// record with the host grammar's, and time repeated readings.
    Declare {
        /// The main file of the unit; its headers are found beside it.
        #[arg(long = "input", required = true)]
        inputs: PathBuf,
        /// Timed readings, each compared with the host's.
        #[arg(long, default_value_t = 20)]
        iterations: u32,
        /// The clock state the readings are timed in; see `PpExpand::clock`.
        #[arg(long, default_value = "any")]
        clock: ClockArg,
    },
    /// Read a preprocessed translation unit's function bodies on the GPU, type them
    /// with `--typing`, compare every record with the host's, and time repeated runs.
    Body {
        /// The main file of the unit; its headers are found beside it.
        #[arg(long = "input", required = true)]
        inputs: PathBuf,
        /// Timed runs, each compared with the host's.
        #[arg(long, default_value_t = 20)]
        iterations: u32,
        /// Type each body on the device after reading it, against the host's typing.
        #[arg(long)]
        typing: bool,
        /// The clock state the readings are timed in; see `PpExpand::clock`.
        #[arg(long, default_value = "any")]
        clock: ClockArg,
    },
    /// Describe the GPU and the kernel module without running anything.
    Info,
}

/// The expanding kernel's registers, local memory and largest block, and the blocks
/// of it one multiprocessor keeps resident.
#[derive(Serialize)]
struct KernelReport {
    registers: u32,
    local_bytes: usize,
    shared_bytes: usize,
    max_threads_per_block: u32,
    blocks_per_multiprocessor: u32,
}

/// A wave of tasks and what it cost the host, in nanoseconds.
#[derive(Serialize)]
struct WaveReport {
    tasks: usize,
    /// The tasks whose output the wave kept; those run again over the medium storage;
    /// and those run again alone over the largest.
    kept: usize,
    retried: usize,
    retried_alone: usize,
    /// The tokens the retried tasks produced together, and the most of one of them.
    retried_tokens: u32,
    largest_retried_tokens: u32,
    tokens: u32,
    arena_bytes: u32,
    kernel_ns: u64,
    /// Downloading the workers' reports, the tasks run again, the host's decisions,
    /// the arrays and device buffers for the packed outputs, the packing kernel, and
    /// downloading those outputs.
    reports_ns: u64,
    retries_ns: u64,
    host_ns: u64,
    alloc_ns: u64,
    gather_ns: u64,
    packed_ns: u64,
    /// Over the wave's workers, the ticks spent expanding; and the most of one worker.
    expand_ticks: u128,
    max_expand_ticks: u64,
    /// The worker that expanded the longest in the wave, with its operation counts.
    heaviest: Option<HeavyReport>,
    /// After the round the wave ends: the tasks left unsettled, how many because the
    /// reading was carried past their start, and the first few as planned start,
    /// limit and start again.
    unsettled: Option<UnsettledReport>,
}

impl WaveReport {
    fn of(wave: &Wave, quoted: &Quoted) -> Self {
        Self {
            tasks: wave.tasks,
            kept: wave.kept,
            retried: wave.retried,
            retried_alone: wave.retried_alone,
            retried_tokens: wave.retried_tokens,
            largest_retried_tokens: wave.largest_retried_tokens,
            tokens: wave.tokens,
            arena_bytes: wave.arena_bytes,
            kernel_ns: wave.kernel_ns,
            reports_ns: wave.reports_ns,
            retries_ns: wave.retries_ns,
            host_ns: wave.host_ns,
            alloc_ns: wave.alloc_ns,
            gather_ns: wave.gather_ns,
            packed_ns: wave.packed_ns,
            expand_ticks: wave.expand_ticks,
            max_expand_ticks: wave.max_expand_ticks,
            heaviest: wave.heaviest.as_ref().map(|heaviest| HeavyReport {
                segment: heaviest.task.segment,
                start: heaviest.task.start,
                limit: heaviest.task.limit,
                expand_ticks: heaviest.expand_ticks,
                tokens: heaviest.output,
                ops: heaviest.ops.to_vec(),
                op_ticks: heaviest.op_ticks.to_vec(),
                text: quoted.around(heaviest.task.start, heaviest.task.limit),
            }),
            unsettled: wave.unsettled.map(|unsettled| UnsettledReport {
                count: unsettled.count,
                carried: unsettled.carried,
                first: unsettled.first.iter().copied().filter(|entry| entry[1] != 0).collect(),
            }),
        }
    }
}

/// How the workers' storage lies, as the command line names it; see
/// [`hearth_frontend::Layout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum LayoutArg {
    Packed,
    Interleaved,
}

impl From<LayoutArg> for hearth_frontend::Layout {
    fn from(layout: LayoutArg) -> Self {
        match layout {
            LayoutArg::Packed => hearth_frontend::Layout::Packed,
            LayoutArg::Interleaved => hearth_frontend::Layout::Interleaved,
        }
    }
}

/// The clock state a variant's timed expansions start in; see `PpExpand::clock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum ClockArg {
    /// Whatever the GPU's clock is when the expansion starts.
    Any,
    /// The GPU loaded with the same expansion until its clock stops rising: the
    /// state of a later unit of a build.
    Warm,
    /// The GPU left idle until its clock stops falling: the state of a first unit
    /// after a quiet period.
    Cold,
}

/// The clock readings around a variant's timed expansions, in MHz.
#[derive(Serialize)]
struct ClockReport {
    /// The policy the variant asked for.
    policy: &'static str,
    /// The clock the GPU was left at before the first expansion, and how long the
    /// GPU was loaded or left idle to get there.
    settled_mhz: Option<u32>,
    waited_ms: u128,
    /// The clock read before and after each timed expansion. None where the
    /// driver's management interface does not report a clock.
    first: [Option<u32>; 2],
    steady: [Option<u32>; 2],
}

/// The GPU's clock in MHz, as `nvidia-smi` reports it for the device at `bus_id`;
/// none where that tool is absent or names no such device.
fn sm_clock(bus_id: &str) -> Option<u32> {
    let output = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=clocks.sm", "--format=csv,noheader,nounits", "--id", bus_id])
        .output()
        .ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    text.lines().next()?.trim().parse().ok()
}

/// Brings the GPU to the clock state `policy` asks for, reading the clock after
/// every step, and returns the last reading and the time taken. A reading is only
/// taken as settled after two steps that did not change it; without any reading
/// the policy cannot be pursued and nothing is done. The load is a run of `load`:
/// it has to keep the GPU busy without pause, as an expansion does not, its
/// transfers and host work leaving the GPU idle for more of its time than not.
fn settle_clock(bus_id: &str, policy: ClockArg, load: &mut dyn FnMut()) -> (Option<u32>, u128) {
    let started = Instant::now();
    let mut reading = sm_clock(bus_id);
    if policy == ClockArg::Any || reading.is_none() {
        return (reading, 0);
    }
    let (budget, least) = match policy {
        ClockArg::Warm => (Duration::from_secs(15), Duration::from_millis(2500)),
        ClockArg::Cold => (Duration::from_secs(30), Duration::from_millis(2500)),
        ClockArg::Any => return (reading, 0),
    };
    let mut flat = 0;
    while started.elapsed() < budget {
        match policy {
            ClockArg::Warm => load(),
            ClockArg::Cold => std::thread::sleep(Duration::from_millis(250)),
            ClockArg::Any => {}
        }
        let Some(now) = sm_clock(bus_id) else { break };
        flat = if now == reading.unwrap_or(u32::MAX) { flat + 1 } else { 0 };
        reading = Some(now);
        if flat >= 2 && started.elapsed() >= least {
            break;
        }
    }
    (reading, nanos(started.elapsed()) / 1_000_000)
}

/// The tasks a round leaves unsettled.
#[derive(Serialize)]
struct UnsettledReport {
    count: usize,
    carried: usize,
    first: Vec<[u32; 7]>,
}

/// One setting of the device's expansion, as the bench varies it.
#[derive(Debug, Clone, Copy)]
struct Setting {
    max_registers: u32,
    workers: usize,
    block: u32,
    layout: hearth_frontend::Layout,
}

/// One expansion of the unit by the device's workers, under one setting.
#[derive(Serialize)]
struct Variant {
    /// The most registers a thread may hold; zero leaves the choice to the assembler.
    max_registers: u32,
    /// How many tasks ran in one wave.
    workers: usize,
    /// The threads per block of the expansion workers.
    block: u32,
    /// Whether each worker's part of its storage is contiguous; false when the
    /// workers' parts interleave.
    packed: bool,
    /// Tasks the workers ran, counting every run again; and the rounds of settling.
    tasks: usize,
    rounds: usize,
    /// Whether the host's walk expanded the unit: a unit whose expansion depends on
    /// the order its parts are read in (`__COUNTER__`) is read in order by the walk,
    /// the workers having reported where they stopped ([`ExpandError::Sequential`]).
    expanded_by_host: bool,
    /// Differences from the host's expansion, at most sixteen, and their number.
    differences: Vec<String>,
    difference_count: usize,
    /// Wall time of the device expansion, including the walk's upload; and of the
    /// one after it, with the device's arrays already allocated.
    device_ns: SingleCall,
    steady_ns: SingleCall,
    /// The workers' clock ticks over every task run: setting up the engines, and
    /// expanding.
    init_ticks: u128,
    /// The GPU's clock around the two timed expansions, and the state it was
    /// brought to before them.
    clock: ClockReport,
    expand_ticks: u128,
    /// Of those expanding ticks, the ticks spent in each kind of context operation
    /// and how many of each ran: reading input tokens, hashing names, looking macros
    /// up, hide sets, and writing tokens. The rest is the engine's own work.
    op_ticks: [u128; OP_KINDS],
    ops: [u128; OP_KINDS],
    /// Tasks run again over larger storage.
    retries: usize,
    /// The expanding kernel's needs, and how much of a multiprocessor it fills.
    kernel: KernelReport,
    /// How many task runs ended with each overflow flag set: the storage that ran
    /// short, by name.
    overflows: BTreeMap<&'static str, usize>,
    /// The task run again over larger storage that took the most ticks: its segment
    /// and range, its ticks and its tokens.
    heaviest_retried: Option<HeavyReport>,
    waves: Vec<WaveReport>,
    /// What kept the variant from being a device expansion, when something did.
    note: Option<String>,
    ok: bool,
}

/// A retried task and what it cost.
#[derive(Serialize)]
struct HeavyReport {
    segment: u32,
    start: u32,
    limit: u32,
    expand_ticks: u64,
    tokens: u32,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    ops: Vec<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    op_ticks: Vec<u64>,
    /// The slab's tokens from a few before the task's range to a few after it, the
    /// range's own in brackets.
    #[serde(skip_serializing_if = "String::is_empty")]
    text: String,
}

/// What the device's expansion of a unit is compared with, and what quotes its tasks.
struct Expected {
    /// The host walk's expansion, token by token as the comparison sees them.
    shapes: Vec<Shape>,
    /// The unit's files, to read the device's spellings from.
    slabs: Vec<Vec<u8>>,
    quoted: Quoted,
}

/// The slab's tokens, for the report to quote a task's range of them.
struct Quoted {
    bytes: Vec<u8>,
    tokens: Vec<hearth_abi::Token>,
}

impl Quoted {
    fn new(slab: &Slab, sources: &[&[u8]]) -> Self {
        let tokens = sources
            .iter()
            .zip(&slab.starts)
            .flat_map(|(source, &start)| {
                reference::lex(source)
                    .into_iter()
                    .map(move |token| hearth_abi::Token { off: token.off + start, ..token })
            })
            .collect();
        Self { bytes: slab.bytes.clone(), tokens }
    }

    /// The spellings of the tokens around `start..limit`, six on either side, the
    /// range's own in brackets.
    fn around(&self, start: u32, limit: u32) -> String {
        let (count, context) = (self.tokens.len(), 6usize);
        let spell = |at: usize| {
            std::str::from_utf8(
                &self.bytes[self.tokens[at].off as usize..(self.tokens[at].off + self.tokens[at].len) as usize],
            )
            .unwrap_or("?")
            .to_string()
        };
        let from = start.saturating_sub(context as u32) as usize;
        let to = (limit as usize + context).min(count);
        let mut parts: Vec<String> =
            self.tokens[from..start as usize].iter().enumerate().map(|(at, _)| spell(from + at)).collect();
        parts.push("[".to_string());
        parts.extend((start as usize..limit as usize).filter(|&at| at < count).map(spell));
        parts.push("]".to_string());
        parts.extend((limit as usize..to).map(spell));
        parts.join(" ")
    }
}

#[derive(Serialize)]
struct ExpandReport {
    schema: u32,
    path: String,
    range: u32,
    segments: usize,
    /// Tokens in the host's expansion.
    tokens: usize,
    /// Wall time of the host walk that produced the workers' input.
    walk_ns: u128,
    /// One expansion per setting asked for.
    variants: Vec<Variant>,
    /// Differences over every variant, at most sixteen, and their number.
    differences: Vec<String>,
    difference_count: usize,
    /// Whether every setting's expansion matched the host's.
    ok: bool,
}

/// The overflow flags by name, with the storages that never ran short left out.
fn overflow_kinds(overflows: &[usize; 32]) -> BTreeMap<&'static str, usize> {
    let name = |flag: WorkerStatus| match flag {
        WorkerStatus::WorkOverflow => "work",
        WorkerStatus::OutputOverflow => "output",
        WorkerStatus::ArgumentsOverflow => "arguments",
        WorkerStatus::HidesOverflow => "hides",
        WorkerStatus::ArenaOverflow => "arena",
        WorkerStatus::BoundsOverflow => "bounds",
        WorkerStatus::Sequential => "sequential",
        WorkerStatus::Failed => "failed",
        WorkerStatus::Pending => "pending",
    };
    (0..overflows.len() as u32)
        .filter_map(|bit| WorkerStatus::flags(1 << bit).next().map(|flag| (name(flag), overflows[bit as usize])))
        .filter(|(_, count)| *count > 0)
        .collect()
}

/// The differences of the device's expansion from the host's `expected`, at most
/// sixteen, and their number.
/// The device's shapes against the host's, one buffer for the spelling of the shape
/// at hand: the comparison must not leave the allocator hundreds of thousands of
/// spellings to free, which the next call would pay for.
fn differences(device: &DeviceExpansion, expected: &[Shape], slabs: &[Vec<u8>]) -> (Vec<String>, usize) {
    let mut shapes = DeviceShapes::new(device, slabs);
    let mut actual = Shape { kind: 0, spelling: Vec::new(), line: 0, file: 0, space: false };
    let mut differences = Vec::new();
    let mut count = 0;
    let mut index = 0;
    while shapes.next_into(&mut actual) {
        match expected.get(index) {
            Some(host) if &actual == host => {}
            Some(host) => {
                count += 1;
                if differences.len() < 16 {
                    differences.push(format!(
                        "token {index}: device {actual:?}, host {host:?}; around: {:?}",
                        expected[index.saturating_sub(4)..(index + 4).min(expected.len())]
                            .iter()
                            .map(|s| String::from_utf8_lossy(&s.spelling).into_owned())
                            .collect::<Vec<_>>()
                    ));
                }
            }
            None => {}
        }
        index += 1;
    }
    if index != expected.len() {
        differences.push(format!("{index} tokens against the host's {}", expected.len()));
    }
    count += index.abs_diff(expected.len());
    (differences, count)
}

/// The record of an expansion that did not complete.
fn failed_variant(differences: Vec<String>, setting: Setting, clock: ClockReport) -> Variant {
    let Setting { max_registers, workers, block, layout } = setting;
    Variant {
        max_registers,
        workers,
        block,
        packed: layout == hearth_frontend::Layout::Packed,
        tasks: 0,
        rounds: 0,
        expanded_by_host: false,
        difference_count: differences.len(),
        differences,
        device_ns: empty_call(),
        steady_ns: empty_call(),
        init_ticks: 0,
        clock,
        expand_ticks: 0,
        op_ticks: [0; OP_KINDS],
        ops: [0; OP_KINDS],
        retries: 0,
        kernel: KernelReport {
            registers: 0,
            local_bytes: 0,
            shared_bytes: 0,
            max_threads_per_block: 0,
            blocks_per_multiprocessor: 0,
        },
        overflows: BTreeMap::new(),
        heaviest_retried: None,
        waves: Vec::new(),
        note: None,
        ok: false,
    }
}

#[derive(Serialize)]
struct DecodeReport {
    schema: u32,
    files: Vec<DecodeFile>,
    directives: usize,
    /// Differences from the host's decoding, at most sixteen, and their number.
    differences: Vec<String>,
    difference_count: usize,
    /// Wall time of the lexer's kernels, and of the directive pass's, each with its
    /// transfers, in nanoseconds.
    lex_ns: SingleCall,
    decode_ns: SingleCall,
    /// The first directive token indices, and the directives per block of tokens.
    hashes_head: Vec<u32>,
    block_counts: Vec<u32>,
    ok: bool,
}

#[derive(Serialize)]
struct DecodeFile {
    path: String,
    bytes: usize,
    /// Directives of the file as the device decoded them.
    directives: usize,
}

#[derive(Serialize)]
struct SlabReport {
    schema: u32,
    files: Vec<SlabFile>,
    /// Intermediate arrays that differ from the host model, in kernel order.
    stage_differences: Vec<String>,
    /// The warnings the lexer reported and those the reference finds.
    warnings: Vec<String>,
    expected_warnings: Vec<String>,
    /// Wall time of upload, kernels and download for one call, in nanoseconds.
    single_call_ns: Option<SingleCall>,
    /// Kernel time per iteration, in nanoseconds.
    samples_ns: Vec<u128>,
    /// Driver-measured time of each kernel; one entry per kernel.
    kernels: Vec<KernelTimes>,
    ok: bool,
}

#[derive(Serialize)]
struct SlabFile {
    path: String,
    bytes: usize,
    tokens: usize,
    mismatches: Option<usize>,
    /// The first differing positions, with the source text around them.
    mismatch_details: Vec<Mismatch>,
}

#[derive(Serialize)]
struct Report {
    schema: u32,
    label: String,
    environment: Environment,
    results: Vec<InputResult>,
}

#[derive(Serialize)]
struct Environment {
    device_ordinal: u32,
    device_name: String,
    compute_capability: String,
    multiprocessors: u32,
    driver_version: u32,
    kernel_target: String,
    ptx_isa: Option<String>,
    host: String,
    rustc: String,
    commit: String,
}

#[derive(Serialize)]
struct InputResult {
    path: String,
    bytes: usize,
    tokens: usize,
    /// Wall time of upload, kernel launches with synchronisation, and download for one
    /// call of `GpuLexer::lex`, in nanoseconds.
    single_call_ns: SingleCall,
    /// Kernel time per iteration (launches plus synchronisation), in nanoseconds.
    samples_ns: Vec<u128>,
    /// Unix time in milliseconds at the start of each iteration.
    sample_wall_ms: Vec<u128>,
    /// Runs of the warm-up before the timed iterations.
    warmup_iterations: u32,
    /// Driver-measured time of each kernel; one entry per kernel.
    kernels: Vec<KernelTimes>,
    mismatches: Option<usize>,
    /// The first differing positions, with the source text around them.
    mismatch_details: Vec<Mismatch>,
    /// Intermediate arrays that differ from the host model, in kernel order.
    stage_differences: Vec<String>,
    /// `token_count` and `status` after the run.
    counters: Option<[u32; 2]>,
    /// Every intermediate array of the run, transition functions in hexadecimal.
    arrays: Option<StageArrays>,
}

#[derive(Serialize)]
struct StageArrays {
    chunk_func: Vec<String>,
    chunk_func_prefix: Vec<String>,
    block_func: Vec<String>,
    block_func_prefix: Vec<String>,
    chunk_newlines: Vec<u32>,
    chunk_safe: Vec<u32>,
    chunk_safe_prefix: Vec<u32>,
    chunk_first: Vec<u32>,
    block_safe_max: Vec<u32>,
    block_safe_prefix: Vec<u32>,
    block_first: Vec<u32>,
    file_exit: Vec<u32>,
    chunk_tokens: Vec<u32>,
    block_tokens: Vec<u32>,
    block_token_prefix: Vec<u32>,
    counters: [u32; 2],
}

/// At most this many leading entries of each intermediate array are recorded; the
/// differences against the model are listed in full regardless.
const ARRAY_RECORD_LIMIT: usize = 4096;

impl From<hearth_frontend::StageDiagnostics> for StageArrays {
    fn from(run: hearth_frontend::StageDiagnostics) -> Self {
        let hex =
            |values: &[u64]| values.iter().take(ARRAY_RECORD_LIMIT).map(|v| format!("{v:#018x}")).collect::<Vec<_>>();
        let head = |values: Vec<u32>| values.into_iter().take(ARRAY_RECORD_LIMIT).collect::<Vec<_>>();
        Self {
            chunk_func: hex(&run.chunk_func),
            chunk_func_prefix: hex(&run.chunk_func_prefix),
            block_func: hex(&run.block_func),
            block_func_prefix: hex(&run.block_func_prefix),
            chunk_newlines: head(run.chunk_newlines),
            chunk_safe: head(run.chunk_safe),
            chunk_safe_prefix: head(run.chunk_safe_prefix),
            chunk_first: head(run.chunk_first),
            block_safe_max: head(run.block_safe_max),
            block_safe_prefix: head(run.block_safe_prefix),
            block_first: head(run.block_first),
            file_exit: head(run.file_exit),
            chunk_tokens: head(run.chunk_tokens),
            block_tokens: head(run.block_tokens),
            block_token_prefix: head(run.block_token_prefix),
            counters: run.counters,
        }
    }
}

#[derive(Serialize)]
struct Mismatch {
    index: usize,
    expected: TokenRecord,
    actual: Option<TokenRecord>,
    /// Source bytes from 24 bytes before the expected token to the end of the longer of
    /// the two tokens.
    context: String,
}

#[derive(Serialize)]
struct TokenRecord {
    off: u32,
    len: u32,
    line: u32,
    kind: String,
    flags: u16,
}

impl TokenRecord {
    fn of(token: hearth_abi::Token) -> Self {
        Self {
            off: token.off,
            len: token.len,
            line: token.line,
            kind: token.kind.name().to_owned(),
            flags: token.flags,
        }
    }
}

#[derive(Serialize)]
struct KernelTimes {
    name: &'static str,
    median_ns: u128,
    samples_ns: Vec<u128>,
}

#[derive(Serialize, Default)]
struct SingleCall {
    upload_ns: u128,
    /// Of the upload: the lexing and the directive decoding.
    lex_ns: u128,
    decode_ns: u128,
    /// Of the decoding: its kernels and its downloads.
    decode_kernels_ns: u128,
    decode_download_ns: u128,
    /// Of the upload, after the lexing and the decoding: the host's worker data
    /// made from the walk, and the device arrays found for it.
    plan_ns: u128,
    tables_ns: u128,
    /// Of the upload, before the layout: the walk's files collected for it.
    collected_ns: u128,
    /// Laying the files out in the slab buffer before the lexing; the slab's bytes
    /// copied to the device before the lexing's kernels; and the whole of the
    /// lexing call.
    slab_ns: u128,
    slab_copy_ns: u128,
    lexed_ns: u128,
    marks_ns: u128,
    kernels_ns: u128,
    download_ns: u128,
    /// Of the upload and the download: the page-locked memory locked for the call's
    /// copies; a later call over the same buffers locks none.
    locked_ns: u128,
    total_ns: u128,
}

/// Median and all samples of every kernel over the iterations.
fn kernel_times(bench: &BenchRun) -> Vec<KernelTimes> {
    hearth_frontend::KERNEL_NAMES
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let mut samples = bench.kernel_samples.iter().map(|row| nanos(row[index])).collect::<Vec<_>>();
            samples.sort_unstable();
            KernelTimes { name, median_ns: samples[samples.len() / 2], samples_ns: samples }
        })
        .collect()
}

fn single_call(timing: hearth_frontend::Timing) -> SingleCall {
    SingleCall {
        upload_ns: nanos(timing.upload),
        lex_ns: nanos(timing.lex),
        decode_ns: nanos(timing.decode),
        decode_kernels_ns: nanos(timing.decode_kernels),
        decode_download_ns: nanos(timing.decode_download),
        plan_ns: nanos(timing.plan),
        tables_ns: nanos(timing.tables),
        collected_ns: nanos(timing.collected),
        slab_ns: nanos(timing.slab),
        slab_copy_ns: nanos(timing.slab_copy),
        lexed_ns: nanos(timing.lexed),
        marks_ns: nanos(timing.marks),
        kernels_ns: nanos(timing.kernels),
        download_ns: nanos(timing.download),
        locked_ns: nanos(timing.locked),
        total_ns: nanos(timing.total),
    }
}

fn nanos(duration: Duration) -> u128 {
    duration.as_nanos()
}

/// Times the probe kernels on each input and prints their medians.
/// The parameter of `hearth_probe_clock`: its rounds, the chain its loads follow, and
/// six `u64` per thread to write; the device's `ClockProbe`.
#[derive(Clone, Copy)]
#[repr(C)]
struct ClockProbe {
    rounds: u32,
    chain: *const u32,
    chain_mask: u32,
    deltas: *mut u64,
}

fn probe_clock(cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    let Command::ProbeClock { blocks } = cli.command else {
        return Err("probe-clock called without the probe-clock command".into());
    };
    let (context, module) = hearth_gpu::open_device(cli.device)?;
    let kernel = module.function(c"hearth_probe_clock")?;
    let threads = blocks as usize * 256;
    let deltas = context.alloc::<u64>(6 * threads)?;
    // A cycle through a million entries in a scattered order, every entry's index
    // far from its own: four megabytes, more than the caches hold.
    let entries = 1usize << 20;
    let mut order: Vec<usize> = (0..entries).collect();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for k in (1..entries).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = (state % (k as u64 + 1)) as usize;
        order.swap(k, j);
    }
    let mut chain = vec![0u32; entries];
    for k in 0..entries {
        chain[order[k]] = order[(k + 1) % entries] as u32;
    }
    let chain_buffer = context.alloc::<u32>(entries)?;
    chain_buffer.upload(&chain)?;
    // A second launch, after the first brought the clock up.
    for _ in 0..2 {
        let probe = ClockProbe {
            rounds: 1024,
            chain: chain_buffer.as_ptr(),
            chain_mask: (entries - 1) as u32,
            deltas: deltas.as_ptr(),
        };
        unsafe { kernel.launch(blocks, 256, 0, &probe)? };
        context.synchronize()?;
    }
    let mut read = vec![0u64; 6 * threads];
    deltas.download(&mut read)?;
    let names = [
        "back to back",
        "with a product",
        "four global loads",
        "four global loads, a reading between",
        "four local loads",
        "four local loads, a reading between",
    ];
    for (at, name) in names.iter().enumerate() {
        let mut values: Vec<u64> = (0..threads).map(|t| read[6 * t + at]).collect();
        values.sort_unstable();
        let mean = values.iter().sum::<u64>() / threads as u64;
        println!("{name}: mean {mean} min {} median {} max {}", values[0], values[threads / 2], values[threads - 1]);
    }
    Ok(())
}

fn probe(cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    let Command::Probe { inputs, iterations, warmup_ms } = &cli.command else {
        return Err("probe called without the probe command".into());
    };
    let (context, module) = hearth_gpu::open_device(cli.device)?;
    let mut lexer = GpuLexer::new(&context, &module)?;
    for spec in inputs {
        let (path, repeats) = input_spec(spec, 1)?;
        let base = std::fs::read(&path)?;
        let mut source = Vec::with_capacity(base.len() * repeats);
        for _ in 0..repeats {
            source.extend_from_slice(&base);
        }
        let samples = lexer.probe(&source, *iterations, Duration::from_millis(*warmup_ms))?;
        println!("{}:{repeats}: {} bytes", path.display(), source.len());
        for (name, times) in hearth_frontend::PROBE_NAMES.iter().zip(samples) {
            let mut micros = times.iter().map(|t| t.as_secs_f64() * 1e6).collect::<Vec<_>>();
            micros.sort_by(f64::total_cmp);
            println!("  {name:<28} median {:8.1} us  min {:8.1} us", micros[micros.len() / 2], micros[0]);
        }
    }
    Ok(())
}

fn run(cli: Cli) -> Result<Report, Box<dyn std::error::Error>> {
    let (context, module) = hearth_gpu::open_device(cli.device)?;
    let device = context.device();
    let mut lexer = GpuLexer::new(&context, &module)?;
    let watchdog = Watchdog::start(cli.watchdog_secs);
    let print_stages = cli.trace;
    lexer.set_stage_hook(move |stage| {
        if print_stages {
            eprintln!("hearth-bench: {stage}");
        }
        watchdog.enter(stage);
    });
    let mut results = Vec::new();

    if let Command::Lex { inputs, tile, iterations, warmup_ms, verify, token_capacity } = &cli.command {
        for path in inputs {
            let (path, repeats) = input_spec(path, *tile)?;
            let base = std::fs::read(&path)?;
            let mut source = Vec::with_capacity(base.len() * repeats);
            for _ in 0..repeats {
                source.extend_from_slice(&base);
            }
            let single = match lexer.lex(&source) {
                Ok(output) => output,
                Err(error) => {
                    // Only a kernel status can be located in the intermediate arrays;
                    // after a host-side failure they belong to the previous input.
                    let differences = match &error {
                        hearth_frontend::Error::TokenOverflow { .. } | hearth_frontend::Error::KernelStatus { .. } => {
                            stage_differences(&mut lexer, &source)
                        }
                        _ => Vec::new(),
                    };
                    let listed = differences.iter().take(16).cloned().collect::<Vec<_>>().join("; ");
                    return Err(if listed.is_empty() {
                        error.to_string()
                    } else {
                        format!("{error}; stage differences: {listed}")
                    }
                    .into());
                }
            };
            let (mismatches, details) = if *verify {
                let expected = reference::lex(&source);
                (
                    Some(count_mismatches(&expected, &single.tokens)),
                    describe_mismatches(&source, &expected, &single.tokens),
                )
            } else {
                (None, Vec::new())
            };
            if let Some(capacity) = token_capacity {
                lexer.set_token_capacity_limit(*capacity);
                match lexer.lex(&source) {
                    Err(hearth_frontend::Error::TokenOverflow { count, capacity }) => {
                        println!(
                            "{}: overflow reported as required: {count} tokens, buffer {capacity}",
                            path.display()
                        );
                    }
                    Ok(_) => {
                        return Err(format!(
                            "{}: a buffer of {capacity} tokens did not report an overflow",
                            path.display()
                        )
                        .into());
                    }
                    Err(error) => return Err(error.into()),
                }
                lexer.clear_token_capacity_limit();
            }
            let stage_differences = stage_differences(&mut lexer, &source);
            let arrays = StageArrays::from(lexer.diagnostics()?);
            let bench = lexer.bench(&source, *iterations, Duration::from_millis(*warmup_ms))?;
            results.push(InputResult {
                path: format!("{}:{repeats}", path.display()),
                bytes: source.len(),
                tokens: bench.token_count as usize,
                single_call_ns: SingleCall {
                    upload_ns: nanos(single.timing.upload),
                    lex_ns: nanos(single.timing.lex),
                    decode_ns: nanos(single.timing.decode),
                    decode_kernels_ns: nanos(single.timing.decode_kernels),
                    decode_download_ns: nanos(single.timing.decode_download),
                    plan_ns: nanos(single.timing.plan),
                    tables_ns: nanos(single.timing.tables),
                    collected_ns: nanos(single.timing.collected),
                    slab_ns: nanos(single.timing.slab),
                    slab_copy_ns: nanos(single.timing.slab_copy),
                    lexed_ns: nanos(single.timing.lexed),
                    marks_ns: nanos(single.timing.marks),
                    kernels_ns: nanos(single.timing.kernels),
                    download_ns: nanos(single.timing.download),
                    locked_ns: nanos(single.timing.locked),
                    total_ns: nanos(single.timing.total),
                },
                samples_ns: bench.samples.iter().map(|sample| nanos(*sample)).collect(),
                sample_wall_ms: bench.wall_ms.clone(),
                warmup_iterations: bench.warmup_iterations,
                kernels: kernel_times(&bench),
                mismatches,
                mismatch_details: details,
                stage_differences,
                counters: Some(arrays.counters),
                arrays: Some(arrays),
            });
        }
    }

    Ok(Report { schema: 1, label: cli.label, environment: environment(device)?, results })
}

/// The device and the build a report was measured on.
fn environment(device: &hearth_gpu::Device) -> Result<Environment, Box<dyn std::error::Error>> {
    let (major, minor) = device.compute_capability()?;
    Ok(Environment {
        device_ordinal: device.ordinal(),
        device_name: device.name()?,
        compute_capability: format!("sm_{major}{minor}"),
        multiprocessors: device.multiprocessors()?,
        driver_version: device.driver().version()?,
        kernel_target: hearth_gpu::TARGET_SM.to_owned(),
        ptx_isa: hearth_gpu::ptx_isa_version().map(str::to_owned),
        host: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        rustc: option_env!("HEARTH_RUSTC_VERSION").unwrap_or("unknown").to_owned(),
        commit: option_env!("HEARTH_COMMIT").unwrap_or("unknown").to_owned(),
    })
}

#[derive(Serialize)]
struct TransferReport {
    schema: u32,
    label: String,
    environment: Environment,
    results: Vec<TransferAt>,
}

/// The copies of one size, each the median of the timed copies and the least of them.
#[derive(Serialize)]
struct TransferAt {
    bytes: usize,
    /// Locking the page-locked memory of this size, once.
    lock_ns: u128,
    /// A copy of the bytes on the host, as the stages make from page-locked memory
    /// into their own arrays.
    host_copy_ns: u128,
    pageable_htod_ns: u128,
    pageable_dtoh_ns: u128,
    pinned_htod_ns: u128,
    pinned_dtoh_ns: u128,
    least: TransferLeast,
}

#[derive(Serialize)]
struct TransferLeast {
    pageable_htod_ns: u128,
    pageable_dtoh_ns: u128,
    pinned_htod_ns: u128,
    pinned_dtoh_ns: u128,
}

fn transfer(cli: &Cli) -> Result<TransferReport, Box<dyn std::error::Error>> {
    let Command::Transfer { bytes, iterations } = &cli.command else {
        return Err("transfer called without the transfer command".into());
    };
    let (context, module) = hearth_gpu::open_device(cli.device)?;
    let _ = module;
    let mut results = Vec::new();
    for &bytes in bytes {
        let device = context.alloc::<u8>(bytes)?;
        let pageable = vec![0u8; bytes];
        let mut out = vec![0u8; bytes];
        let locked = Instant::now();
        let mut pinned = context.alloc_pinned(bytes, 0u8)?;
        let lock = locked.elapsed();
        let pinned_copy = {
            let mut copy = vec![0u8; bytes];
            let started = Instant::now();
            copy.copy_from_slice(&pinned);
            started.elapsed()
        };
        let time =
            |work: &mut dyn FnMut() -> Result<(), hearth_gpu::Error>| -> Result<Vec<Duration>, hearth_gpu::Error> {
                work()?;
                let mut samples = Vec::with_capacity(*iterations as usize);
                for _ in 0..*iterations {
                    let started = Instant::now();
                    work()?;
                    samples.push(started.elapsed());
                }
                Ok(samples)
            };
        let pageable_htod = time(&mut || device.upload(&pageable))?;
        let pageable_dtoh = time(&mut || device.download(&mut out))?;
        let pinned_htod = time(&mut || device.upload(&pinned))?;
        let pinned_dtoh = time(&mut || device.download(&mut pinned))?;
        let median = |samples: &[Duration]| {
            let mut ordered = samples.to_vec();
            ordered.sort();
            ordered[ordered.len() / 2]
        };
        let least = |samples: &[Duration]| samples.iter().min().copied().unwrap_or(Duration::ZERO);
        results.push(TransferAt {
            bytes,
            lock_ns: lock.as_nanos(),
            host_copy_ns: pinned_copy.as_nanos(),
            pageable_htod_ns: median(&pageable_htod).as_nanos(),
            pageable_dtoh_ns: median(&pageable_dtoh).as_nanos(),
            pinned_htod_ns: median(&pinned_htod).as_nanos(),
            pinned_dtoh_ns: median(&pinned_dtoh).as_nanos(),
            least: TransferLeast {
                pageable_htod_ns: least(&pageable_htod).as_nanos(),
                pageable_dtoh_ns: least(&pageable_dtoh).as_nanos(),
                pinned_htod_ns: least(&pinned_htod).as_nanos(),
                pinned_dtoh_ns: least(&pinned_dtoh).as_nanos(),
            },
        });
    }
    Ok(TransferReport { schema: 1, label: cli.label.clone(), environment: environment(context.device())?, results })
}

/// Bounds the time one GPU stage may take. A deadlocked kernel never returns from a
/// synchronising driver call, and the session would hold its GPU until the platform
/// reclaims it; the watchdog aborts the process instead and names the stage.
struct Watchdog {
    limit: Duration,
    state: Arc<Mutex<(&'static str, Instant)>>,
}

impl Watchdog {
    /// Starts the watchdog unless `seconds` is zero.
    fn start(seconds: f64) -> Self {
        let watchdog =
            Self { limit: Duration::from_secs_f64(seconds), state: Arc::new(Mutex::new(("start", Instant::now()))) };
        if watchdog.limit.is_zero() {
            return watchdog;
        }
        let state = Arc::clone(&watchdog.state);
        let limit = watchdog.limit;
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_millis(250));
                let (stage, since) = *state.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                if since.elapsed() > limit {
                    eprintln!("hearth-bench: stage {stage:?} exceeded {limit:?}; aborting");
                    std::process::abort();
                }
            }
        });
        watchdog
    }

    fn enter(&self, stage: &'static str) {
        *self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = (stage, Instant::now());
    }
}

/// Splits `FILE[:N]` into the path and its repeat factor; without a suffix the default
/// applies.
fn input_spec(spec: &str, default_tile: usize) -> Result<(PathBuf, usize), Box<dyn std::error::Error>> {
    match spec.rsplit_once(':') {
        Some((path, count))
            if !count.is_empty()
                && count.bytes().all(|b| b.is_ascii_digit())
                && count.parse::<usize>().is_ok_and(|n| n > 0) =>
        {
            Ok((PathBuf::from(path), count.parse::<usize>()?))
        }
        _ => Ok((PathBuf::from(spec), default_tile)),
    }
}

/// Compares the arrays of the last run with the host model, formatted for the report.
/// Differences after a successful run are evidence too, so they are reported rather
/// than hidden.
fn stage_differences(lexer: &mut GpuLexer, source: &[u8]) -> Vec<String> {
    match lexer.diagnostics() {
        Ok(run) => match model_stages(source) {
            Ok(model) => compare_stages(&run, &model).iter().map(ToString::to_string).collect(),
            Err(error) => vec![format!("model unavailable: {error}")],
        },
        Err(error) => vec![format!("diagnostics unavailable: {error}")],
    }
}

/// At most [`MISMATCH_LIMIT`] differing positions, in source order.
const MISMATCH_LIMIT: usize = 16;

fn describe_mismatches(source: &[u8], expected: &[hearth_abi::Token], actual: &[hearth_abi::Token]) -> Vec<Mismatch> {
    let mut details = Vec::new();
    let (mut expected_rest, mut actual_rest) = (expected, actual);
    while details.len() < MISMATCH_LIMIT {
        let Some((skipped, want, got)) = first_mismatch(expected_rest, actual_rest) else {
            break;
        };
        let at = want.map_or(0, |token| token.off as usize);
        let from = at.saturating_sub(24);
        let to = want.zip(got).map_or(at, |(w, g)| (at + w.len.max(g.len) as usize).min(source.len()));
        details.push(Mismatch {
            index: expected.len() - expected_rest.len() + skipped,
            expected: TokenRecord::of(want.copied().unwrap_or(hearth_abi::Token::EMPTY)),
            actual: got.copied().map(TokenRecord::of),
            context: String::from_utf8_lossy(&source[from..to]).into_owned(),
        });
        let skip = (skipped + 1).min(expected_rest.len()).min(actual_rest.len());
        expected_rest = &expected_rest[skip..];
        actual_rest = &actual_rest[skip..];
        if expected_rest.is_empty() || actual_rest.is_empty() {
            break;
        }
    }
    details
}

fn count_mismatches(expected: &[hearth_abi::Token], actual: &[hearth_abi::Token]) -> usize {
    let positional = expected.iter().zip(actual).filter(|(e, a)| e != a).count();
    positional + expected.len().abs_diff(actual.len())
}

fn print_summary(report: &Report) {
    let environment = &report.environment;
    println!(
        "{} ({}, {} SMs), driver {}, kernels for {}",
        environment.device_name,
        environment.compute_capability,
        environment.multiprocessors,
        environment.driver_version,
        environment.kernel_target
    );
    for result in &report.results {
        let mut samples = result.samples_ns.clone();
        samples.sort_unstable();
        let median = samples[samples.len() / 2];
        let best = samples[0];
        let gbps = |ns: u128| result.bytes as f64 / ns as f64;
        println!(
            "{}: {} bytes, {} tokens; median {} us ({:.2} GB/s), best {} us ({:.2} GB/s), single call {} us",
            result.path,
            result.bytes,
            result.tokens,
            median / 1000,
            gbps(median),
            best / 1000,
            gbps(best),
            result.single_call_ns.total_ns / 1000,
        );
        for difference in &result.stage_differences {
            println!("  stage difference: {difference}");
        }
        let kernels = result
            .kernels
            .iter()
            .map(|kernel| format!("{} {:.0}", kernel.name, kernel.median_ns as f64 / 1000.0))
            .collect::<Vec<_>>()
            .join(", ");
        println!("  kernels (median us): {kernels}");
        if let Some(mismatches) = result.mismatches {
            println!("  verification: {mismatches} mismatching tokens");
            for detail in &result.mismatch_details {
                println!(
                    "    #{} expected {}+{}, got {}",
                    detail.index,
                    detail.expected.off,
                    detail.expected.len,
                    detail.actual.as_ref().map_or("nothing".to_owned(), |t| format!("{}+{}", t.off, t.len))
                );
            }
        }
    }
}

/// Lays the files out as one slab, lexes them in one run of the kernels and compares
/// every file with the reference lexer.
fn slab(cli: &Cli) -> Result<SlabReport, Box<dyn std::error::Error>> {
    let Command::Slab { inputs, verify, iterations, warmup_ms } = &cli.command else {
        return Err("not a slab command".into());
    };
    let sources = inputs.iter().map(std::fs::read).collect::<Result<Vec<_>, _>>()?;
    let sources = sources.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let layout = Slab::new(&sources)?;
    let (context, module) = hearth_gpu::open_device(cli.device)?;
    let mut lexer = GpuLexer::new(&context, &module)?;
    let output = lexer.lex_slab(&layout)?;
    let stage_differences =
        compare_stages(&lexer.diagnostics()?, &model_slab(&layout)).iter().map(ToString::to_string).collect::<Vec<_>>();
    let mut files = Vec::new();
    let mut mismatches_total = 0;
    if *verify {
        let expected = reference_of_slab(&layout);
        for (f, path) in inputs.iter().enumerate() {
            let mine = |token: &hearth_abi::Token| layout.file_of(token.off) == f;
            let actual: Vec<_> = output.tokens.iter().copied().filter(mine).collect();
            let wanted: Vec<_> = expected.iter().copied().filter(mine).collect();
            let mismatches = count_mismatches(&wanted, &actual);
            mismatches_total += mismatches;
            files.push(SlabFile {
                path: path.display().to_string(),
                bytes: sources[f].len(),
                tokens: actual.len(),
                mismatches: Some(mismatches),
                mismatch_details: describe_mismatches(&layout.bytes, &wanted, &actual),
            });
        }
    } else {
        for (f, path) in inputs.iter().enumerate() {
            let tokens = output.tokens.iter().filter(|token| layout.file_of(token.off) == f).count();
            files.push(SlabFile {
                path: path.display().to_string(),
                bytes: sources[f].len(),
                tokens,
                mismatches: None,
                mismatch_details: Vec::new(),
            });
        }
    }
    let warnings = output.warnings.iter().map(|warning| format!("{warning:?}")).collect();
    let model = model_slab(&layout);
    let expected_warnings = model
        .file_exit
        .iter()
        .enumerate()
        .filter(|(_, state)| hearth_abi::lex_state::BLOCK_COMMENT_FAMILY.contains(state))
        .map(|(file, _)| format!("UnterminatedComment {{ file: {file} }}"))
        .collect();
    let single_call_ns = Some(SingleCall {
        upload_ns: nanos(output.timing.upload),
        lex_ns: nanos(output.timing.lex),
        decode_ns: nanos(output.timing.decode),
        decode_kernels_ns: nanos(output.timing.decode_kernels),
        decode_download_ns: nanos(output.timing.decode_download),
        plan_ns: nanos(output.timing.plan),
        tables_ns: nanos(output.timing.tables),
        collected_ns: nanos(output.timing.collected),
        slab_ns: nanos(output.timing.slab),
        slab_copy_ns: nanos(output.timing.slab_copy),
        lexed_ns: nanos(output.timing.lexed),
        marks_ns: nanos(output.timing.marks),
        kernels_ns: nanos(output.timing.kernels),
        download_ns: nanos(output.timing.download),
        locked_ns: nanos(output.timing.locked),
        total_ns: nanos(output.timing.total),
    });
    let (samples_ns, kernels) = if *iterations == 0 {
        (Vec::new(), Vec::new())
    } else {
        let bench = lexer.bench_slab(&layout, *iterations, Duration::from_millis(*warmup_ms))?;
        (bench.samples.iter().map(|sample| sample.as_nanos()).collect(), kernel_times(&bench))
    };
    let ok = mismatches_total == 0 && stage_differences.is_empty() && warnings == expected_warnings;
    Ok(SlabReport {
        schema: 1,
        files,
        stage_differences,
        warnings,
        expected_warnings,
        single_call_ns,
        samples_ns,
        kernels,
        ok,
    })
}

/// Lexes the files as one slab, runs the directive pass and compares it with the host.
fn pp_decode(cli: &Cli) -> Result<DecodeReport, Box<dyn std::error::Error>> {
    let Command::PpDecode { inputs } = &cli.command else {
        return Err("not a pp-decode command".into());
    };
    let sources = inputs.iter().map(std::fs::read).collect::<Result<Vec<_>, _>>()?;
    let borrowed = sources.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let (context, module) = hearth_gpu::open_device(cli.device)?;
    let mut preprocessor = GpuPreprocessor::new(&context, &module)?;
    let decoded = preprocessor.decode(&borrowed)?;
    let differences =
        compare_decode(&decoded, &borrowed).map_err(|error| format!("host decoding failed: {error:?}"))?;
    let mut files = Vec::new();
    for (f, path) in inputs.iter().enumerate() {
        let first = decoded.tokens.partition_point(|token| token.off < decoded.slab.starts[f]);
        let next = decoded
            .slab
            .starts
            .get(f + 1)
            .map_or(decoded.tokens.len(), |&start| decoded.tokens.partition_point(|token| token.off < start));
        let directives =
            decoded.directives.iter().filter(|record| (first..next).contains(&(record.hash as usize))).count();
        files.push(DecodeFile { path: path.display().to_string(), bytes: borrowed[f].len(), directives });
    }
    Ok(DecodeReport {
        schema: 1,
        files,
        directives: decoded.directives.len(),
        difference_count: differences.len(),
        differences: differences.iter().take(16).map(ToString::to_string).collect(),
        lex_ns: single_call(decoded.lex),
        decode_ns: single_call(decoded.decode),
        hashes_head: decoded.hashes_head.iter().copied().take(16).collect(),
        block_counts: decoded.block_counts.clone(),
        ok: differences.is_empty(),
    })
}

/// A variant whose unit the host's walk expanded: nothing was compared against the
/// walk, since its expansion is the result, and `note` says where the workers stopped.
fn host_variant(setting: Setting, clock: ClockReport, note: String) -> Variant {
    Variant {
        max_registers: setting.max_registers,
        workers: setting.workers,
        block: setting.block,
        packed: setting.layout == hearth_frontend::Layout::Packed,
        tasks: 0,
        rounds: 0,
        expanded_by_host: true,
        difference_count: 0,
        differences: Vec::new(),
        device_ns: empty_call(),
        steady_ns: empty_call(),
        init_ticks: 0,
        clock,
        expand_ticks: 0,
        op_ticks: [0; OP_KINDS],
        ops: [0; OP_KINDS],
        retries: 0,
        kernel: KernelReport {
            registers: 0,
            local_bytes: 0,
            shared_bytes: 0,
            max_threads_per_block: 0,
            blocks_per_multiprocessor: 0,
        },
        overflows: BTreeMap::new(),
        heaviest_retried: None,
        waves: Vec::new(),
        note: Some(note),
        ok: true,
    }
}

/// A call that did not happen.
fn empty_call() -> SingleCall {
    SingleCall {
        upload_ns: 0,
        lex_ns: 0,
        decode_ns: 0,
        decode_kernels_ns: 0,
        decode_download_ns: 0,
        plan_ns: 0,
        tables_ns: 0,
        collected_ns: 0,
        slab_ns: 0,
        slab_copy_ns: 0,
        lexed_ns: 0,
        marks_ns: 0,
        kernels_ns: 0,
        download_ns: 0,
        locked_ns: 0,
        total_ns: 0,
    }
}

/// Where the GPU's clock is read for a variant: the device, by its PCI name, the
/// state it is brought to first, and the load that brings it there.
struct Clocking {
    bus_id: String,
    policy: ClockArg,
    load: Box<dyn FnMut()>,
}

/// Expands the unit once with `preprocessor` and records the outcome.
fn variant(
    preprocessor: &mut GpuPreprocessor,
    walk: &hearth_frontend::pp::HostContext,
    expected: &Expected,
    range: u32,
    setting: Setting,
    clocking: &mut Clocking,
) -> Result<Variant, Box<dyn std::error::Error>> {
    let Setting { max_registers, workers, block, layout } = setting;
    let (settled_mhz, waited_ms) = settle_clock(&clocking.bus_id, clocking.policy, &mut clocking.load);
    let before = sm_clock(&clocking.bus_id);
    let mut device = match preprocessor.expand(walk, range) {
        Ok(device) => device,
        Err(hearth_frontend::ExpandError::Sequential { segment, start, limit }) => {
            // The unit's expansion depends on the order its parts are read in: the
            // host's walk reads it in order, and its expansion is the unit's.
            return Ok(host_variant(
                Setting { max_registers, workers, block, layout },
                ClockReport {
                    policy: clock_policy_name(clocking.policy),
                    settled_mhz,
                    waited_ms,
                    first: [before, sm_clock(&clocking.bus_id)],
                    steady: [None, None],
                },
                format!("the workers stopped at segment {segment}, token {start}, limit {limit}"),
            ));
        }
        Err(error) => {
            let clock = ClockReport {
                policy: clock_policy_name(clocking.policy),
                settled_mhz,
                waited_ms,
                first: [before, sm_clock(&clocking.bus_id)],
                steady: [None, None],
            };
            return Ok(failed_variant(vec![format!("{error}")], setting, clock));
        }
    };
    let after = sm_clock(&clocking.bus_id);
    let kernel = KernelReport {
        registers: device.kernel.registers,
        local_bytes: device.kernel.local_bytes,
        shared_bytes: device.kernel.shared_bytes,
        max_threads_per_block: device.kernel.max_threads_per_block,
        blocks_per_multiprocessor: device.kernel_blocks_per_multiprocessor,
    };
    let (found, difference_count) = differences(&device, &expected.shapes, &expected.slabs);
    preprocessor.recycle(&mut device);
    // Again, with the device's arrays allocated: what a later translation unit costs.
    let before_steady = sm_clock(&clocking.bus_id);
    let mut again = match preprocessor.expand(walk, range) {
        Ok(again) => again,
        Err(error) => {
            let clock = ClockReport {
                policy: clock_policy_name(clocking.policy),
                settled_mhz,
                waited_ms,
                first: [before, after],
                steady: [before_steady, sm_clock(&clocking.bus_id)],
            };
            return Ok(failed_variant(vec![format!("expanding again: {error}")], setting, clock));
        }
    };
    let after_steady = sm_clock(&clocking.bus_id);
    let (found_again, again_count) = differences(&again, &expected.shapes, &expected.slabs);
    preprocessor.recycle(&mut again);
    let differences: Vec<String> = found.into_iter().chain(found_again).take(16).collect();
    Ok(Variant {
        max_registers,
        workers,
        block,
        packed: layout == hearth_frontend::Layout::Packed,
        tasks: device.segments.iter().map(Vec::len).sum(),
        rounds: device.rounds,
        expanded_by_host: false,
        difference_count: difference_count + again_count,
        differences,
        device_ns: single_call(device.timing),
        steady_ns: single_call(again.timing),
        init_ticks: device.init_ticks,
        clock: ClockReport {
            policy: clock_policy_name(clocking.policy),
            settled_mhz,
            waited_ms,
            first: [before, after],
            steady: [before_steady, after_steady],
        },
        expand_ticks: device.expand_ticks,
        op_ticks: device.op_ticks,
        ops: device.ops,
        retries: device.retries,
        kernel,
        overflows: overflow_kinds(&device.overflows),
        heaviest_retried: device.heaviest_retried.map(|(task, expand_ticks, tokens)| HeavyReport {
            segment: task.segment,
            start: task.start,
            limit: task.limit,
            expand_ticks,
            tokens,
            ops: Vec::new(),
            op_ticks: Vec::new(),
            text: expected.quoted.around(task.start, task.limit),
        }),
        waves: device.waves.iter().map(|wave| WaveReport::of(wave, &expected.quoted)).collect(),
        note: None,
        ok: difference_count == 0,
    })
}

fn clock_policy_name(policy: ClockArg) -> &'static str {
    match policy {
        ClockArg::Any => "any",
        ClockArg::Warm => "warm",
        ClockArg::Cold => "cold",
    }
}

/// Expands a unit on the GPU after a host walk, once per setting, and compares each
/// expansion with the host's.
fn pp_expand(cli: &Cli) -> Result<ExpandReport, Box<dyn std::error::Error>> {
    let Command::PpExpand { inputs, range, max_registers, workers, block, layout, clock } = &cli.command else {
        return Err("not a pp-expand command".into());
    };
    let main = inputs.canonicalize()?;
    // The walk reads the unit as gcc does: gcc's predefined macros, its include
    // directories and its answers to the `__has_*` queries.
    let walking = Instant::now();
    let (expansion, walk) = hearth_frontend::pp_target::preprocess_as_gcc(&main, "gnu99")
        .map_err(|error| format!("host walk failed: {error}"))?;
    let walk_ns = nanos(walking.elapsed());
    let slabs: Vec<Vec<u8>> = walk.file_sources().iter().map(|s| s.to_vec()).collect();
    let expected = Expected {
        shapes: walk_shapes(&expansion.output, walk.arena(), &slabs),
        slabs,
        quoted: Quoted::new(&Slab::new(&walk.file_sources())?, &walk.file_sources()),
    };
    let waves: Vec<usize> =
        if workers.is_empty() { vec![WORKERS] } else { workers.iter().map(|wave| (*wave).max(1)).collect() };
    let blocks: Vec<u32> = if block.is_empty() { vec![BLOCK] } else { block.to_vec() };
    let layouts: Vec<hearth_frontend::Layout> = if layout.is_empty() {
        vec![hearth_frontend::Layout::Interleaved]
    } else {
        layout.iter().map(|layout| (*layout).into()).collect()
    };
    let mut variants = Vec::new();
    for registers in max_registers {
        let (context, module) = if *registers == 0 {
            hearth_gpu::open_device(cli.device)?
        } else {
            let ptxas =
                std::env::var_os("HEARTH_PTXAS").ok_or("HEARTH_PTXAS is not set: it names the CUDA assembler")?;
            let image =
                hearth_gpu::assemble(hearth_gpu::DEVICE_PTX, hearth_gpu::TARGET_SM, *registers, Path::new(&ptxas))?;
            hearth_gpu::open_device_with_image(cli.device, &image)?
        };
        let mut preprocessor = GpuPreprocessor::new(&context, &module)?;
        // The load that raises the GPU's clock: the unit's lexing, run after run.
        let slab = Slab::new(&walk.file_sources())?;
        let mut lexer = GpuLexer::new(&context, &module)?;
        // A step of the load: the lexing kernels alone, over the slab uploaded once,
        // for 400 ms. Lexing the slab again would upload the source every time, and
        // leave the GPU idle for most of each step.
        let load = Box::new(move || {
            let _ = lexer.bench_slab(&slab, 0, Duration::from_millis(400));
        });
        let mut clocking = Clocking { bus_id: context.device().pci_bus_id()?, policy: *clock, load };
        for wave in &waves {
            preprocessor.set_wave(*wave);
            for block in &blocks {
                preprocessor.set_block(*block)?;
                for layout in &layouts {
                    preprocessor.set_layout(*layout);
                    variants.push(variant(
                        &mut preprocessor,
                        &walk,
                        &expected,
                        *range,
                        Setting { max_registers: *registers, workers: *wave, block: *block, layout: *layout },
                        &mut clocking,
                    )?);
                }
            }
        }
    }
    let differences: Vec<String> = variants
        .iter()
        .flat_map(|variant| {
            variant.differences.iter().map(move |difference| {
                format!(
                    "registers {}, wave {}, block {}, packed {}: {difference}",
                    variant.max_registers, variant.workers, variant.block, variant.packed
                )
            })
        })
        .take(16)
        .collect();
    let difference_count: usize = variants.iter().map(|variant| variant.difference_count).sum();
    Ok(ExpandReport {
        schema: 6,
        path: main.display().to_string(),
        range: *range,
        segments: walk.segments().len(),
        tokens: expected.shapes.len(),
        walk_ns,
        ok: variants.iter().all(|variant| variant.ok),
        difference_count,
        differences,
        variants,
    })
}

/// One indexing on the device, in nanoseconds: the upload of the tokens, each kernel
/// with the wait for it, and the download of the index.
#[derive(Serialize)]
struct IndexCall {
    upload_ns: u128,
    kernel_ns: [u128; hearth_frontend::index::KERNELS.len()],
    download_ns: u128,
    total_ns: u128,
}

impl From<hearth_frontend::index::Timing> for IndexCall {
    fn from(timing: hearth_frontend::index::Timing) -> Self {
        Self {
            upload_ns: timing.upload_ns,
            kernel_ns: timing.kernel_ns,
            download_ns: timing.download_ns,
            total_ns: timing.total_ns,
        }
    }
}

/// What indexing a unit on the device cost and how its index compares with the host's
/// model of it.
#[derive(Serialize)]
struct IndexReport {
    schema: u32,
    path: String,
    tokens: usize,
    declarations: usize,
    /// The declarations defining a function.
    functions: usize,
    /// The host's model of the index, in nanoseconds.
    model_ns: u128,
    /// The kernels, in the order of every call's `kernel_ns`.
    kernels: [&'static str; hearth_frontend::index::KERNELS.len()],
    /// The clock policy and the readings around the first and the last indexing.
    clock: ClockReport,
    ok: bool,
    differences: Vec<String>,
    calls: Vec<IndexCall>,
}

/// Indexes a unit on the device, `iterations` times, comparing every index with the
/// model's.
fn index(cli: &Cli) -> Result<IndexReport, Box<dyn std::error::Error>> {
    let Command::Index { inputs, iterations, clock } = &cli.command else {
        return Err("not an index command".into());
    };
    let main = inputs.canonicalize()?;
    let (expansion, _) = hearth_frontend::pp_target::preprocess_as_gcc(&main, "gnu99")
        .map_err(|error| format!("host walk failed: {error}"))?;
    let tokens = &expansion.output;
    let modelling = Instant::now();
    let expected = hearth_frontend::index::model(tokens);
    let model_ns = nanos(modelling.elapsed());
    if expected.status != 0 {
        return Err(format!(
            "the model's index of {main:?}: {}",
            hearth_frontend::index::Index::errors(expected.status).join(", ")
        )
        .into());
    }
    let (context, module) = hearth_gpu::open_device(cli.device)?;
    let mut indexer = hearth_frontend::index::GpuIndexer::new(&context, &module)?;
    let bus_id = context.device().pci_bus_id()?;
    // The load that raises the GPU's clock: the indexing itself, run after run.
    let (settled_mhz, waited_ms) = settle_clock(&bus_id, *clock, &mut || {
        let _ = indexer.index(tokens);
    });
    let kernels = hearth_frontend::index::KERNELS.map(|name| name.to_str().expect("a kernel's name is UTF-8"));
    let (mut differences, mut calls) = (Vec::new(), Vec::with_capacity(*iterations as usize));
    let mut clocks = [None; 4];
    for iteration in 0..*iterations {
        if iteration == 0 {
            clocks[0] = sm_clock(&bus_id);
        }
        if iteration + 1 == *iterations {
            clocks[2] = sm_clock(&bus_id);
        }
        let found = indexer.index(tokens);
        if iteration == 0 {
            clocks[1] = sm_clock(&bus_id);
        }
        if iteration + 1 == *iterations {
            clocks[3] = sm_clock(&bus_id);
        }
        match found {
            Ok((found, timing)) => {
                differences.extend(
                    hearth_frontend::index::differences(&found, &expected)
                        .into_iter()
                        .map(|difference| format!("indexing {iteration}: {difference}")),
                );
                calls.push(timing.into());
            }
            Err(error) => differences.extend(std::iter::once(format!("indexing {iteration}: {error}"))),
        }
    }
    differences.truncate(16);
    let functions =
        expected.declarations.iter().filter(|declaration| declaration.body != hearth_abi::index::NO_TOKEN).count();
    Ok(IndexReport {
        schema: 1,
        path: main.display().to_string(),
        tokens: tokens.len(),
        declarations: expected.declarations.len(),
        functions,
        model_ns,
        kernels,
        clock: ClockReport {
            policy: clock_policy_name(*clock),
            settled_mhz,
            waited_ms,
            first: [clocks[0], clocks[1]],
            steady: [clocks[2], clocks[3]],
        },
        ok: differences.is_empty(),
        differences,
        calls,
    })
}

/// What reading a unit's declarations on the device cost and how its records compare
/// with the host grammar's.
#[derive(Serialize)]
struct DeclareReport {
    schema: u32,
    path: String,
    tokens: usize,
    declarations: usize,
    /// The records of every table the host grammar read.
    records: usize,
    /// The host grammar's reading, in nanoseconds.
    host_ns: u128,
    /// The launches that found the typedef names before they settled, and the names.
    typedef_launches: u32,
    typedef_names: usize,
    kernels: [&'static str; hearth_frontend::declare_gpu::KERNELS.len()],
    /// The clock policy and the readings around the first and the last reading.
    clock: ClockReport,
    ok: bool,
    differences: Vec<String>,
    calls: Vec<DeclareCall>,
}

/// One reading on the device, in nanoseconds: the upload, the launches that found the
/// typedef names, the counting, the writing and the download.
#[derive(Serialize)]
struct DeclareCall {
    upload_ns: u128,
    typedef_ns: u128,
    count_ns: u128,
    write_ns: u128,
    download_ns: u128,
    total_ns: u128,
}

impl From<hearth_frontend::declare_gpu::Timing> for DeclareCall {
    fn from(timing: hearth_frontend::declare_gpu::Timing) -> Self {
        Self {
            upload_ns: timing.upload_ns,
            typedef_ns: timing.typedef_ns,
            count_ns: timing.count_ns,
            write_ns: timing.write_ns,
            download_ns: timing.download_ns,
            total_ns: timing.total_ns,
        }
    }
}

/// Reads a unit's declarations on the device, `iterations` times, comparing every
/// reading with the host grammar's.
fn declare(cli: &Cli) -> Result<DeclareReport, Box<dyn std::error::Error>> {
    let Command::Declare { inputs, iterations, clock } = &cli.command else {
        return Err("not a declare command".into());
    };
    let main = inputs.canonicalize()?;
    let (expansion, walk) = hearth_frontend::pp_target::preprocess_as_gcc(&main, "gnu99")
        .map_err(|error| format!("host walk failed: {error}"))?;
    let tokens = &expansion.output;
    let sources: Vec<&[u8]> = walk.file_sources().iter().map(|source| &source[..]).collect();
    let arena = walk.arena();
    let index = hearth_frontend::index::model(tokens);
    if index.status != 0 {
        return Err(format!(
            "the index of {main:?}: {}",
            hearth_frontend::index::Index::errors(index.status).join(", ")
        )
        .into());
    }
    let reading = Instant::now();
    let host = hearth_frontend::declare::read(tokens, &index, &sources, arena);
    let host_ns = nanos(reading.elapsed());
    let records: usize = [
        host.records.specifiers.len(),
        host.records.layers.len(),
        host.records.pointers.len(),
        host.records.suffixes.len(),
        host.records.declarators.len(),
        host.records.members.len(),
        host.records.enumerators.len(),
        host.records.params.len(),
        host.records.initializers.len(),
        host.records.init_declarators.len(),
        host.records.attributes.len(),
    ]
    .iter()
    .sum();

    let (context, module) = hearth_gpu::open_device(cli.device)?;
    let mut declarer = hearth_frontend::declare_gpu::GpuDeclarer::new(&context, &module)?;
    let bus_id = context.device().pci_bus_id()?;
    // The load that raises the GPU's clock: the readings themselves, run after run.
    let (settled_mhz, waited_ms) = settle_clock(&bus_id, *clock, &mut || {
        let _ = declarer.declare(tokens, &index, &sources, arena);
    });
    let kernels = hearth_frontend::declare_gpu::KERNELS.map(|name| name.to_str().expect("a kernel's name is UTF-8"));
    let (mut differences, mut calls) = (Vec::new(), Vec::with_capacity(*iterations as usize));
    let (mut launches, mut names) = (0u32, 0usize);
    let mut clocks = [None; 4];
    for iteration in 0..*iterations {
        if iteration == 0 {
            clocks[0] = sm_clock(&bus_id);
        }
        let found = declarer.declare(tokens, &index, &sources, arena);
        if iteration == 0 {
            clocks[1] = sm_clock(&bus_id);
        }
        if iteration + 1 == *iterations {
            clocks[2] = sm_clock(&bus_id);
        }
        match found {
            Ok((found, timing)) => {
                differences.extend(
                    hearth_frontend::declare_gpu::differences(&found, &host.records)
                        .into_iter()
                        .map(|difference| format!("reading {iteration}: {difference}")),
                );
                launches = timing.typedef_launches;
                names = timing.typedef_names;
                calls.push(timing.into());
            }
            Err(error) => differences.extend(std::iter::once(format!("reading {iteration}: {error}"))),
        }
        if iteration + 1 == *iterations {
            clocks[3] = sm_clock(&bus_id);
        }
    }
    differences.truncate(16);
    Ok(DeclareReport {
        schema: 1,
        path: main.display().to_string(),
        tokens: tokens.len(),
        declarations: index.declarations.len(),
        records,
        host_ns,
        typedef_launches: launches,
        typedef_names: names,
        kernels,
        clock: ClockReport {
            policy: clock_policy_name(*clock),
            settled_mhz,
            waited_ms,
            first: [clocks[0], clocks[1]],
            steady: [clocks[2], clocks[3]],
        },
        ok: differences.is_empty(),
        differences,
        calls,
    })
}

/// What reading a unit's function bodies on the device cost and how their records
/// compare with the host grammar's.
#[derive(Serialize)]
struct BodyReport {
    schema: u32,
    path: String,
    tokens: usize,
    bodies: usize,
    /// The statements and expressions the host grammar read into every body.
    records: usize,
    /// Whether the device typed each body after reading it.
    typing: bool,
    /// The typed nodes of every body, when typed.
    typed_nodes: usize,
    /// The host grammar's reading of every body, with its typing when `typing`, in
    /// nanoseconds.
    host_ns: u128,
    /// The upload of the unit's bound tables, once a unit, in nanoseconds.
    unit_ns: u128,
    /// The bytes of the bodies' regions on the device.
    regions: usize,
    /// The most stack the device gives a thread, in bytes, and the per-thread stack the
    /// driver gave the kernel.
    largest_stack: usize,
    stack: usize,
    /// The depth a thread types to with it.
    max_depth: u32,
    kernels: [&'static str; 2],
    /// The clock policy and the readings around the first and the last reading.
    clock: ClockReport,
    ok: bool,
    differences: Vec<String>,
    calls: Vec<BodyCall>,
}

/// One reading on the device, in nanoseconds: the upload, the kernel and the download.
#[derive(Serialize)]
struct BodyCall {
    upload_ns: u128,
    kernel_ns: u128,
    download_ns: u128,
    total_ns: u128,
}

impl From<hearth_frontend::body_gpu::Timing> for BodyCall {
    fn from(timing: hearth_frontend::body_gpu::Timing) -> Self {
        Self {
            upload_ns: timing.upload_ns,
            kernel_ns: timing.kernel_ns,
            download_ns: timing.download_ns,
            total_ns: timing.total_ns,
        }
    }
}

/// The host's bodies as read, or as read and typed.
enum Either {
    Read(Vec<(hearth_abi::declare::Span, hearth_frontend::body_gpu::Ranges)>),
    Typed(Vec<hearth_frontend::body_gpu::TypedBody>),
}

/// Reads a unit's function bodies on the device, `iterations` times, typing them when
/// asked to, and comparing every run's records with the host's.
fn body(cli: &Cli) -> Result<BodyReport, Box<dyn std::error::Error>> {
    let Command::Body { inputs, iterations, typing, clock } = &cli.command else {
        return Err("not a body command".into());
    };
    let main = inputs.canonicalize()?;
    let (expansion, walk) = hearth_frontend::pp_target::preprocess_as_gcc(&main, "gnu99")
        .map_err(|error| format!("host walk failed: {error}"))?;
    let tokens = &expansion.output;
    let sources: Vec<&[u8]> = walk.file_sources().iter().map(|source| &source[..]).collect();
    let arena = walk.arena();
    let index = hearth_frontend::index::model(tokens);
    if index.status != 0 {
        return Err(format!(
            "the index of {main:?}: {}",
            hearth_frontend::index::Index::errors(index.status).join(", ")
        )
        .into());
    }
    let mut unit = hearth_frontend::declare::read(tokens, &index, &sources, arena);
    if let Some(error) = unit.records.errors.first() {
        return Err(format!("the host's declaration grammar: {error:?}").into());
    }
    let bound = hearth_frontend::bind::bind(&mut unit);
    if let Some(error) = bound.errors.first() {
        return Err(format!("the host's binding pass: {error:?}").into());
    }
    let counts = hearth_frontend::body_gpu::unit_counts(&unit);
    let (host, spans, records, typed_nodes, host_ns, differences) = if *typing {
        let reading = Instant::now();
        let host = hearth_frontend::body_gpu::host_typed_bodies(&mut unit, &index, &counts);
        let host_ns = nanos(reading.elapsed());
        let records: usize = host
            .iter()
            .map(|body| {
                (body.ranges.statements.1 - body.ranges.statements.0 + body.ranges.expressions.1
                    - body.ranges.expressions.0) as usize
            })
            .sum();
        let typed_nodes: usize = host.iter().map(|body| body.typed.len()).sum();
        let spans = host.iter().map(|body| (body.span, body.ranges)).collect::<Vec<_>>();
        let differences = host
            .iter()
            .enumerate()
            .filter_map(|(which, body)| {
                body.error.as_ref().map(|error| format!("the host's typing of body {which}: {error:?}"))
            })
            .collect();
        (Either::Typed(host), spans, records, typed_nodes, host_ns, differences)
    } else {
        let reading = Instant::now();
        let host = hearth_frontend::body_gpu::host_bodies(&mut unit, &index);
        let host_ns = nanos(reading.elapsed());
        let records: usize = host
            .iter()
            .map(|(_, ranges)| {
                (ranges.statements.1 - ranges.statements.0 + ranges.expressions.1 - ranges.expressions.0) as usize
            })
            .sum();
        let spans = host.clone();
        (Either::Read(host), spans, records, 0, host_ns, Vec::new())
    };
    let (context, module) = hearth_gpu::open_device(cli.device)?;
    let mut reader = hearth_frontend::body_gpu::GpuBodyReader::new(&context, &module)?;
    let bus_id = context.device().pci_bus_id()?;
    let uploading = Instant::now();
    let gpu_unit = hearth_frontend::body_gpu::GpuUnit::upload(&context, &unit, &counts)?;
    let unit_ns = nanos(uploading.elapsed());
    let functions = if *typing { hearth_frontend::body_gpu::function_types(&unit, &index) } else { Vec::new() };
    let typing_flag = if *typing { hearth_abi::body::TYPE } else { hearth_abi::body::READ_ONLY };
    // The load that raises the GPU's clock: the runs themselves, run after run.
    let input = hearth_frontend::body_gpu::UnitInput {
        tokens,
        sources: &sources,
        arena,
        unit: &gpu_unit,
        functions: &functions,
        typing: typing_flag,
    };
    let (settled_mhz, waited_ms) = settle_clock(&bus_id, *clock, &mut || {
        let _ = reader.read(hearth_frontend::body_gpu::UnitInput { ..input }, &spans);
    });
    let kernels = [
        hearth_frontend::body_gpu::KERNEL.to_str().expect("the kernel's name is UTF-8"),
        hearth_frontend::body_gpu::PACK_KERNEL.to_str().expect("the kernel's name is UTF-8"),
    ];
    let (mut differences, mut calls) = (differences, Vec::with_capacity(*iterations as usize));
    let mut regions = 0usize;
    let mut clocks = [None; 4];
    for iteration in 0..*iterations {
        if iteration == 0 {
            clocks[0] = sm_clock(&bus_id);
        }
        let found = reader.read(hearth_frontend::body_gpu::UnitInput { ..input }, &spans);
        if iteration == 0 {
            clocks[1] = sm_clock(&bus_id);
        }
        if iteration + 1 == *iterations {
            clocks[2] = sm_clock(&bus_id);
        }
        match found {
            Ok((found, timing)) => {
                differences.extend(
                    match &host {
                        Either::Read(host) => hearth_frontend::body_gpu::differences(&found, &unit, host, &counts),
                        Either::Typed(host) => {
                            hearth_frontend::body_gpu::typed_differences(&found, &unit, host, &counts)
                        }
                    }
                    .into_iter()
                    .map(|difference| format!("run {iteration}: {difference}")),
                );
                regions = found.bytes();
                calls.push(timing.into());
            }
            Err(error) => differences.extend(std::iter::once(format!("run {iteration}: {error}"))),
        }
        if iteration + 1 == *iterations {
            clocks[3] = sm_clock(&bus_id);
        }
    }
    differences.truncate(16);
    Ok(BodyReport {
        schema: 2,
        path: main.display().to_string(),
        tokens: tokens.len(),
        bodies: spans.len(),
        records,
        typing: *typing,
        typed_nodes,
        host_ns,
        unit_ns,
        regions,
        largest_stack: reader.largest_stack(),
        stack: reader.stack(),
        max_depth: reader.typing_depth(),
        kernels,
        clock: ClockReport {
            policy: clock_policy_name(*clock),
            settled_mhz,
            waited_ms,
            first: [clocks[0], clocks[1]],
            steady: [clocks[2], clocks[3]],
        },
        ok: differences.is_empty(),
        differences,
        calls,
    })
}

fn main() -> std::process::ExitCode {
    let cli = Cli::parse();
    let json_path = cli.json.clone();
    if let Command::Body { .. } = cli.command {
        let report = match body(&cli) {
            Ok(report) => report,
            Err(error) => return failure(error),
        };
        let ok = report.ok;
        let json = match serde_json::to_string_pretty(&report) {
            Ok(json) => json,
            Err(error) => return failure(error),
        };
        println!("{json}");
        if let Some(path) = json_path
            && let Err(error) = std::fs::write(&path, json.as_bytes())
        {
            return failure(error);
        }
        return if ok { std::process::ExitCode::SUCCESS } else { std::process::ExitCode::FAILURE };
    }
    if let Command::Declare { .. } = cli.command {
        let report = match declare(&cli) {
            Ok(report) => report,
            Err(error) => return failure(error),
        };
        let ok = report.ok;
        let json = match serde_json::to_string_pretty(&report) {
            Ok(json) => json,
            Err(error) => return failure(error),
        };
        println!("{json}");
        if let Some(path) = json_path
            && let Err(error) = std::fs::write(&path, json.as_bytes())
        {
            return failure(error);
        }
        return if ok { std::process::ExitCode::SUCCESS } else { std::process::ExitCode::FAILURE };
    }
    if let Command::Index { .. } = cli.command {
        let report = match index(&cli) {
            Ok(report) => report,
            Err(error) => return failure(error),
        };
        let ok = report.ok;
        let json = match serde_json::to_string_pretty(&report) {
            Ok(json) => json,
            Err(error) => return failure(error),
        };
        println!("{json}");
        if let Some(path) = json_path
            && let Err(error) = std::fs::write(&path, json.as_bytes())
        {
            return failure(error);
        }
        return if ok { std::process::ExitCode::SUCCESS } else { std::process::ExitCode::FAILURE };
    }
    if let Command::PpExpand { .. } = cli.command {
        let report = match pp_expand(&cli) {
            Ok(report) => report,
            Err(error) => return failure(error),
        };
        let ok = report.ok;
        let json = match serde_json::to_string_pretty(&report) {
            Ok(json) => json,
            Err(error) => return failure(error),
        };
        println!("{json}");
        if let Some(path) = json_path
            && let Err(error) = std::fs::write(&path, json.as_bytes())
        {
            return failure(error);
        }
        return if ok { std::process::ExitCode::SUCCESS } else { std::process::ExitCode::FAILURE };
    }
    if let Command::PpDecode { .. } = cli.command {
        let report = match pp_decode(&cli) {
            Ok(report) => report,
            Err(error) => return failure(error),
        };
        let ok = report.ok;
        let json = match serde_json::to_string_pretty(&report) {
            Ok(json) => json,
            Err(error) => return failure(error),
        };
        println!("{json}");
        if let Some(path) = json_path
            && let Err(error) = std::fs::write(&path, json.as_bytes())
        {
            return failure(error);
        }
        return if ok { std::process::ExitCode::SUCCESS } else { std::process::ExitCode::FAILURE };
    }
    if let Command::Slab { .. } = cli.command {
        let report = match slab(&cli) {
            Ok(report) => report,
            Err(error) => return failure(error),
        };
        let ok = report.ok;
        let json = match serde_json::to_string_pretty(&report) {
            Ok(json) => json,
            Err(error) => return failure(error),
        };
        println!("{json}");
        if let Some(path) = json_path
            && let Err(error) = std::fs::write(&path, json.as_bytes())
        {
            return failure(error);
        }
        return if ok { std::process::ExitCode::SUCCESS } else { std::process::ExitCode::FAILURE };
    }
    if let Command::Info = cli.command {
        let (context, _) = match hearth_gpu::open_device(cli.device) {
            Ok(opened) => opened,
            Err(error) => return failure(error),
        };
        let device = context.device();
        let stack = match context.largest_stack_size(hearth_frontend::body_gpu::BODY_STACK) {
            Ok(stack) => stack,
            Err(error) => return failure(error),
        };
        for line in [
            format!("device {}: {}", device.ordinal(), device.name().unwrap_or_default()),
            format!("compute capability: {:?}", device.compute_capability().unwrap_or_default()),
            format!("multiprocessors: {}", device.multiprocessors().unwrap_or_default()),
            format!(
                "the most stack a thread may have of the kernel's {:?} bytes asked: {stack} bytes",
                hearth_frontend::body_gpu::BODY_STACK
            ),
            format!("driver version: {}", device.driver().version().unwrap_or_default()),
            format!("kernel module: PTX for {}, {} bytes", hearth_gpu::TARGET_SM, hearth_gpu::DEVICE_PTX.len()),
        ] {
            println!("{line}");
        }
        return std::process::ExitCode::SUCCESS;
    }
    if let Command::Probe { .. } = cli.command {
        return match probe(&cli) {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(error) => failure(error),
        };
    }
    if let Command::ProbeClock { .. } = cli.command {
        return match probe_clock(&cli) {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(error) => failure(error),
        };
    }
    if let Command::Transfer { .. } = cli.command {
        return match transfer(&cli) {
            Ok(report) => {
                for at in &report.results {
                    println!(
                        "{:>9} bytes: lock {:8.3} ms; host copy {:8.3} ms; pageable h->d {:8.3} d->h {:8.3}; page-locked h->d {:8.3} d->h {:8.3} ms",
                        at.bytes,
                        at.lock_ns as f64 / 1e6,
                        at.host_copy_ns as f64 / 1e6,
                        at.pageable_htod_ns as f64 / 1e6,
                        at.pageable_dtoh_ns as f64 / 1e6,
                        at.pinned_htod_ns as f64 / 1e6,
                        at.pinned_dtoh_ns as f64 / 1e6,
                    );
                }
                if let Some(path) = json_path {
                    let written = serde_json::to_string_pretty(&report)
                        .map_err(|error| error.to_string())
                        .and_then(|json| std::fs::write(&path, json.as_bytes()).map_err(|error| error.to_string()));
                    if let Err(error) = written {
                        return failure(error);
                    }
                    eprintln!("report written to {}", path.display());
                }
                std::process::ExitCode::SUCCESS
            }
            Err(error) => failure(error),
        };
    }
    let report = match run(cli) {
        Ok(report) => report,
        Err(error) => return failure(error),
    };
    print_summary(&report);
    if let Some(path) = json_path {
        let json = match serde_json::to_string_pretty(&report) {
            Ok(json) => json,
            Err(error) => return failure(error),
        };
        if let Err(error) = std::fs::write(&path, json.as_bytes()) {
            return failure(error);
        }
        eprintln!("report written to {}", path.display());
    }
    std::process::ExitCode::SUCCESS
}

/// Prints `error` and returns the failure exit code.
fn failure(error: impl std::fmt::Display) -> std::process::ExitCode {
    eprintln!("hearth-bench: {error}");
    std::process::ExitCode::FAILURE
}

#[cfg(test)]
mod tests {
    use super::{count_mismatches, input_spec};
    use hearth_abi::{Token, TokenKind};

    #[test]
    fn input_specification_defaults_and_suffixes() {
        let parse = |spec: &str, tile| input_spec(spec, tile).map(|(p, n)| (p.display().to_string(), n));
        assert_eq!(parse("a.c", 3).ok(), Some(("a.c".to_owned(), 3)));
        assert_eq!(parse("a.c:16", 3).ok(), Some(("a.c".to_owned(), 16)));
        assert_eq!(parse("dir/x.c:0", 3).ok(), Some(("dir/x.c:0".to_owned(), 3)));
        assert_eq!(parse("dir:x/y.c", 3).ok(), Some(("dir:x/y.c".to_owned(), 3)));
    }

    #[test]
    fn mismatch_count_covers_values_and_lengths() {
        let a = vec![Token::EMPTY; 2];
        let b = vec![Token::EMPTY, Token { kind: TokenKind::If, ..Token::EMPTY }, Token::EMPTY];
        assert_eq!(count_mismatches(&a, &b), 2);
        assert_eq!(count_mismatches(&a, &b[..2]), 1);
        assert_eq!(count_mismatches(&a, &a), 0);
    }
}
