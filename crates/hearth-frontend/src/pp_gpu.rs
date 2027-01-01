//! The preprocessor's passes on the GPU. The first pass decodes the directives of a
//! translation unit's files (decision record `docs/adr/0005-preprocessor-structure.md`);
//! the kernels are in `crates/hearth-device/src/pp.rs`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use hearth_abi::Token;
use hearth_abi::pp::MAX_PARAMS;
use hearth_abi::pp::directive::DirectiveRecord;
use hearth_abi::pp::expand::{PpToken, SPELLING_ARENA};
use hearth_abi::pp::worker::{
    ARENA_SLACK, CutParams, EventRecord, GatherParams, HasIncludeAnswer, NameEntry, OP_KINDS, SegmentRecord, Span,
    Task, WorkerOps, WorkerResult, WorkerStatus,
};
use hearth_gpu::{Context, DeviceBuffer, Function, Module};

use crate::lex::{Error, GpuLexer, Slab, Timing};
use crate::pp_workers::{
    ExpandError, Layout, MAX_ROUNDS, NO_TOKEN, RETRY_WORKERS, Run, TaskOutput, WORKER_STACK, WORKERS, WorkerCapacity,
    WorkerData, accepted, pack_offsets, tasks, unsettled, worker_data,
};
use crate::staging::{Lease, Staging};

/// Entry names of the directive pass, in launch order.
pub const DECODE_KERNEL_NAMES: [&str; 3] =
    ["hearth_pp_mark_directives", "hearth_pp_scan_dir_blocks", "hearth_pp_decode_directives"];

/// Threads per block of the kernels, and of the expansion workers unless set otherwise.
pub const BLOCK: u32 = 256;

struct Kernels {
    mark: Function,
    scan_blocks: Function,
    decode: Function,
    expand: Function,
    gather: Function,
    cuts: Function,
}

impl Kernels {
    fn load(module: &Arc<Module>) -> hearth_gpu::Result<Self> {
        Ok(Self {
            mark: module.function(c"hearth_pp_mark_directives")?,
            scan_blocks: module.function(c"hearth_pp_scan_dir_blocks")?,
            decode: module.function(c"hearth_pp_decode_directives")?,
            expand: module.function(c"hearth_pp_expand")?,
            gather: module.function(c"hearth_pp_gather")?,
            cuts: module.function(c"hearth_pp_cuts")?,
        })
    }
}

/// Device arrays of the directive pass. Buffers only grow.
struct Scratch {
    tokens: usize,
    block_dir_tokens: DeviceBuffer<u32>,
    block_dirs: DeviceBuffer<u32>,
    block_dir_prefix: DeviceBuffer<u32>,
    dir_hash: DeviceBuffer<u32>,
    dir_records: DeviceBuffer<DirectiveRecord>,
    dir_count: DeviceBuffer<u32>,
    /// Parameter slots allocated so far, in tokens.
    params: usize,
    dir_params: DeviceBuffer<Token>,
}

impl Scratch {
    fn new(context: &Arc<Context>) -> hearth_gpu::Result<Self> {
        Ok(Self {
            tokens: 0,
            block_dir_tokens: context.alloc::<u32>(1)?,
            block_dirs: context.alloc::<u32>(1)?,
            block_dir_prefix: context.alloc::<u32>(1)?,
            dir_hash: context.alloc::<u32>(1)?,
            dir_records: context.alloc::<DirectiveRecord>(1)?,
            dir_count: context.alloc::<u32>(1)?,
            params: 0,
            dir_params: context.alloc::<hearth_abi::Token>(1)?,
        })
    }

    fn ensure(&mut self, context: &Arc<Context>, tokens: u32) -> hearth_gpu::Result<()> {
        if tokens as usize > self.tokens {
            let (t, b) = (tokens as usize, tokens.div_ceil(BLOCK).max(1) as usize);
            self.tokens = t;
            // Addressed by block and slot: one entry per thread of every block.
            self.block_dir_tokens = context.alloc::<u32>(b * BLOCK as usize)?;
            self.block_dirs = context.alloc::<u32>(b)?;
            self.block_dir_prefix = context.alloc::<u32>(b)?;
            self.dir_hash = context.alloc::<u32>(hearth_abi::pp::PpParams::max_directives(tokens) as usize)?;
            self.dir_records = context.alloc::<DirectiveRecord>(t)?;
        }
        Ok(())
    }

    fn ensure_params(&mut self, context: &Arc<Context>, directives: u32) -> hearth_gpu::Result<()> {
        let slots = directives as usize * MAX_PARAMS;
        if slots > self.params {
            self.params = slots;
            self.dir_params = context.alloc::<Token>(slots.max(1))?;
        }
        Ok(())
    }
}

/// Runs the preprocessor's passes after the lexer.
pub struct GpuPreprocessor {
    context: Arc<Context>,
    kernels: Kernels,
    scratch: Scratch,
    pub lexer: GpuLexer,
    /// The unit's files laid out as one slab in page-locked memory, kept from one
    /// expansion to the next: the buffer is refilled where it is large enough, and
    /// its pages stay locked.
    slab: Staging<u8>,
    /// The page-locked buffers of the expansion before this one, for the outputs of
    /// the next: a [`Lease`] on each is taken by [`Self::expand`] and released by
    /// [`Self::recycle`]. Their pages stay locked, where locking them and faulting
    /// fresh ones is the cost of a new buffer.
    outputs: Staging<PpToken>,
    spellings: Staging<u8>,
    /// The expansion workers' arrays, allocated with the first expansion.
    workers: Option<WorkerScratch>,
    /// The medium storage of a wave's overflowing tasks, run together; and the largest
    /// storage of the few that overflow again, run one at a time.
    medium: Option<RetryWorkers>,
    large: Option<RetryWorkers>,
    /// How many tasks run in one wave.
    wave: usize,
    /// Threads per block of the expansion workers: how many threads a multiprocessor
    /// holds is the register file's, and the block size decides how the blocks spread
    /// over the multiprocessors when a wave is small.
    block: u32,
    /// How the workers' parts of their storage lie.
    layout: Layout,
}

/// How a run of workers is launched and laid out.
#[derive(Debug, Clone, Copy)]
struct Launch {
    block: u32,
    strides: u32,
}

/// The directive pass over one slab.
#[derive(Debug)]
pub struct Decoded {
    pub slab: Slab,
    /// How many tokens the lexing produced.
    pub token_count: u32,
    /// The unit's tokens, in slab order; empty when lexed with [`Tokens::Device`].
    pub tokens: Vec<hearth_abi::Token>,
    /// The directives, in source order, with token indices into `tokens`; a
    /// `#define`'s parameter names lie in `params` at `directive * MAX_PARAMS`.
    pub directives: Vec<DirectiveRecord>,
    pub params: Vec<hearth_abi::Token>,
    /// The first directive token indices as the kernels listed them, for diagnosis.
    pub hashes_head: Vec<u32>,
    /// The directives per block of tokens, for diagnosis.
    pub block_counts: Vec<u32>,
    /// The lexing of the slab.
    pub lex: Timing,
    /// The three kernels of the pass with their downloads; the pass uploads nothing
    /// but its parameters.
    pub decode: Timing,
}

impl GpuPreprocessor {
    pub fn new(context: &Arc<Context>, module: &Arc<Module>) -> Result<Self> {
        context.set_stack_size(WORKER_STACK)?;
        Ok(Self {
            context: Arc::clone(context),
            kernels: Kernels::load(module)?,
            scratch: Scratch::new(context)?,
            lexer: GpuLexer::new(context, module)?,
            slab: Staging::new(context)?,
            outputs: Staging::new(context)?,
            spellings: Staging::new(context)?,
            workers: None,
            medium: None,
            large: None,
            wave: WORKERS,
            block: BLOCK,
            layout: Layout::Interleaved,
        })
    }

    /// Takes an expansion's output buffers back, to hold the outputs of the next
    /// expansion; the expansion's outputs are empty from then on, so the caller
    /// reads them first. Its records are untouched.
    pub fn recycle(&mut self, expansion: &mut DeviceExpansion) {
        expansion.outputs.release();
        expansion.spellings.release();
    }

    /// Sets how many tasks run in one wave.
    pub fn set_wave(&mut self, tasks: usize) {
        self.wave = tasks.max(1);
    }

    /// Sets how the workers' parts of their storage lie.
    pub fn set_layout(&mut self, layout: Layout) {
        self.layout = layout;
    }

    /// Sets the threads per block of the expansion workers: a multiple of 32 from 32
    /// to [`BLOCK`].
    pub fn set_block(&mut self, threads: u32) -> std::result::Result<(), ExpandError> {
        if threads == 0 || threads > BLOCK || threads % 32 != 0 {
            return Err(ExpandError::Block(threads));
        }
        self.block = threads;
        Ok(())
    }

    /// Lexes the files as one slab, leaving the tokens on the device where the
    /// expansion workers read them; the host receives their number, the slab and the
    /// lexing's timing. The workers take the directives and the macros from the walk.
    pub fn lex(&mut self, sources: &[&[u8]]) -> Result<(Vec<u32>, u32, Timing)> {
        let (starts, total) = Slab::layout(sources)?;
        let lexed = self.lexer.lex_laid_out_counted(sources, &self.slab, &starts, total)?;
        Ok((starts, lexed.tokens, lexed.timing))
    }

    /// Lexes the files as one slab and decodes their directives, downloading the
    /// tokens with the pass's records.
    pub fn decode(&mut self, sources: &[&[u8]]) -> Result<Decoded> {
        let slab = Slab::new(sources)?;
        let lexed = self.lexer.lex_slab(&slab)?;
        let count = lexed.tokens.len() as u32;
        let crate::LexOutput { tokens: host_tokens, slab, timing: lex, .. } = lexed;
        let tokens = count as usize;
        self.scratch.ensure(&self.context, tokens as u32)?;
        let blocks = (tokens as u32).div_ceil(BLOCK).max(1);
        let scratch = &self.scratch;
        let mut params = hearth_abi::pp::PpParams {
            src: self.lexer.device_source(),
            tokens: self.lexer.device_tokens(),
            token_count: tokens as u32,
            block_dir_tokens: scratch.block_dir_tokens.as_ptr(),
            block_dirs: scratch.block_dirs.as_ptr(),
            block_dir_prefix: scratch.block_dir_prefix.as_ptr(),
            dir_hash: scratch.dir_hash.as_ptr(),
            dir_records: scratch.dir_records.as_ptr(),
            dir_params: scratch.dir_params.as_ptr(),
            dir_count: scratch.dir_count.as_ptr(),
        };
        let decode_started = std::time::Instant::now();
        unsafe {
            self.kernels.mark.launch(blocks, BLOCK, 0, &params)?;
            self.kernels.scan_blocks.launch(1, BLOCK, 0, &params)?;
        }
        self.context.synchronize()?;
        let mut kernels = decode_started.elapsed();
        let mut count = [0u32; 1];
        self.scratch.dir_count.download(&mut count)?;
        self.scratch.ensure_params(&self.context, count[0])?;
        params.dir_params = self.scratch.dir_params.as_ptr();
        let second = std::time::Instant::now();
        unsafe { self.kernels.decode.launch(count[0].div_ceil(BLOCK).max(1), BLOCK, 0, &params)? };
        self.context.synchronize()?;
        kernels += second.elapsed();
        let download_started = std::time::Instant::now();
        let mut directives = vec![DirectiveRecord::EMPTY; count[0] as usize];
        self.scratch.dir_records.download_prefix(&mut directives)?;
        let mut params_out = vec![hearth_abi::Token::EMPTY; count[0] as usize * MAX_PARAMS];
        self.scratch.dir_params.download_prefix(&mut params_out)?;
        let mut hashes_head = vec![0u32; count[0] as usize];
        self.scratch.dir_hash.download_prefix(&mut hashes_head)?;
        let mut block_counts = vec![0u32; blocks as usize];
        self.scratch.block_dirs.download_prefix(&mut block_counts)?;
        Ok(Decoded {
            slab,
            token_count: tokens as u32,
            tokens: host_tokens.to_vec(),
            directives,
            params: params_out,
            hashes_head,
            block_counts,
            lex,
            decode: Timing {
                upload: Duration::ZERO,
                lex: Duration::ZERO,
                decode: Duration::ZERO,
                decode_kernels: kernels,
                decode_download: download_started.elapsed(),
                plan: Duration::ZERO,
                collected: Duration::ZERO,
                tables: Duration::ZERO,
                slab: Duration::ZERO,
                slab_copy: Duration::ZERO,
                lexed: Duration::ZERO,
                marks: Duration::ZERO,
                kernels,
                download: download_started.elapsed(),
                locked: Duration::ZERO,
                total: decode_started.elapsed(),
            },
        })
    }
}

/// One difference between the device's decoding of a file and the host's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeMismatch {
    pub file: usize,
    /// The directive's position in its file.
    pub directive: usize,
    pub field: &'static str,
    pub expected: String,
    pub actual: String,
}

impl std::fmt::Display for DecodeMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "file {}, directive {}: {} expected {}, got {}",
            self.file, self.directive, self.field, self.expected, self.actual
        )
    }
}

/// Compares the device's directives with what the host's [`crate::pp::prepare`] finds
/// for each file: kind, token ranges, and for a `#define` its shape and parameter
/// names. Host indices are relative to the file's tokens; the device's are made so
/// through the first token of the file.
pub fn compare_decode(
    decoded: &Decoded,
    sources: &[&[u8]],
) -> std::result::Result<Vec<DecodeMismatch>, hearth_abi::pp::expand::PpError> {
    let mut mismatches = Vec::new();
    // The tokens and the directives are in slab order: a file's directives are those
    // whose `#` lies between the file's first token and the next file's.
    let first_tokens: Vec<usize> = (0..sources.len())
        .map(|file| decoded.tokens.partition_point(|token| token.off < decoded.slab.starts[file]))
        .collect();
    for (file, &source) in sources.iter().enumerate() {
        let prepared = crate::pp::prepare(source)?;
        let first_token = first_tokens[file];
        let next_token = first_tokens.get(file + 1).copied().unwrap_or(decoded.tokens.len());
        let first_directive = decoded.directives.partition_point(|record| (record.hash as usize) < first_token);
        let next_directive = decoded.directives.partition_point(|record| (record.hash as usize) < next_token);
        let mine = &decoded.directives[first_directive..next_directive];
        for (index, directive) in prepared.directives.iter().enumerate() {
            let Some(record) = mine.get(index) else {
                mismatches.push(DecodeMismatch {
                    file,
                    directive: index,
                    field: "directive",
                    expected: "present".to_string(),
                    actual: "missing".to_string(),
                });
                break;
            };
            // The segment before the directive ends at its `#`; the one after it
            // begins where the directive line ends.
            let hash = prepared.segments[index].start() + prepared.segments[index].len();
            let end = prepared.segments[index + 1].start();
            let mut check = |field: &'static str, expected: String, actual: String| {
                if expected != actual {
                    mismatches.push(DecodeMismatch { file, directive: index, field, expected, actual });
                }
            };
            check("kind", format!("{:?}", directive.kind), format!("{:?}", kind_of(record)));
            check("hash", hash.to_string(), (record.hash - first_token as u32).to_string());
            check("end", end.to_string(), (record.end - first_token as u32).to_string());
            check(
                "operands",
                directive.operands.start().min(end).to_string(),
                (record.operands - first_token as u32).to_string(),
            );
            if record.kind != hearth_abi::pp::directive::DirectiveKind::Define.code() {
                check("error", "0".to_string(), record.error.to_string());
                continue;
            }
            match directive.define.unwrap_or(Err(hearth_abi::pp::expand::PpError::MalformedDirective { line: 0 })) {
                Ok(define) => {
                    check("error", "0".to_string(), record.error.to_string());
                    check(
                        "function_like",
                        format!("{}", u8::from(define.function_like)),
                        format!("{}", record.function_like),
                    );
                    check(
                        "variadic",
                        define.variadic.map_or("none".to_string(), |v| v.to_string()),
                        if record.variadic != hearth_abi::pp::directive::VARIADIC_NONE {
                            record.variadic.to_string()
                        } else {
                            "none".to_string()
                        },
                    );
                    check("parameters", define.parameters.len().to_string(), record.parameters.to_string());
                    check("body", define.body.start().to_string(), (record.body - first_token as u32).to_string());
                    let names = &prepared.tokens[define.parameters.start() as usize
                        ..(define.parameters.start() + define.parameters.len()) as usize];
                    let slot = (first_directive + index) * MAX_PARAMS;
                    // The device's parameter tokens carry offsets into the slab; the
                    // host's into the file.
                    let file_start = decoded.slab.starts[file];
                    for (want, got) in names.iter().zip(&decoded.params[slot..slot + names.len()]) {
                        let got = hearth_abi::Token { off: got.off - file_start, ..*got };
                        check("parameter", format!("{want:?}"), format!("{got:?}"));
                    }
                }
                Err(_) => check(
                    "error",
                    format!("{}", hearth_abi::pp::directive::DefineError::Malformed as u8),
                    format!("{}", record.error),
                ),
            }
        }
        if mine.len() != prepared.directives.len() {
            mismatches.push(DecodeMismatch {
                file,
                directive: prepared.directives.len(),
                field: "count",
                expected: prepared.directives.len().to_string(),
                actual: mine.len().to_string(),
            });
        }
    }
    Ok(mismatches)
}

fn kind_of(record: &DirectiveRecord) -> hearth_abi::pp::directive::DirectiveKind {
    hearth_abi::pp::directive::DirectiveKind::from_code(record.kind)
}

/// The errors of this module are the lexer stage's.
pub type Result<T> = std::result::Result<T, Error>;

/// The arrays of the directive pass computed sequentially, as the kernels compute
/// them, so that a device run can be located to one kernel.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct DecodeModel {
    pub block_dir_tokens: Vec<u32>,
    pub block_dirs: Vec<u32>,
    pub block_dir_prefix: Vec<u32>,
    pub dir_hash: Vec<u32>,
    pub dir_records: Vec<DirectiveRecord>,
    pub params: Vec<hearth_abi::Token>,
    pub dir_count: u32,
}

/// Computes the directive pass for `tokens` of `slab` the way the kernels do.
pub fn model_decode(slab: &Slab, tokens: &[hearth_abi::Token]) -> DecodeModel {
    use hearth_abi::pp::directive::{DefineError, DirectiveKind, VARIADIC_NONE, decode_define, directive_kind};
    let token_count = tokens.len() as u32;
    let blocks = token_count.div_ceil(BLOCK).max(1) as usize;
    let mut model = DecodeModel {
        block_dir_tokens: vec![u32::MAX; blocks * BLOCK as usize],
        block_dirs: vec![0; blocks],
        block_dir_prefix: vec![0; blocks],
        dir_hash: vec![0; token_count as usize],
        dir_records: vec![DirectiveRecord::EMPTY; token_count as usize],
        params: Vec::new(),
        dir_count: 0,
    };
    for t in 0..token_count as usize {
        let token = tokens[t];
        if token.kind != hearth_abi::TokenKind::Hash || token.flags & hearth_abi::FLAG_STARTS_LINE == 0 {
            continue;
        }
        let slot = t / BLOCK as usize * BLOCK as usize + model.block_dirs[t / BLOCK as usize] as usize;
        model.block_dir_tokens[slot] = t as u32;
        model.block_dirs[t / BLOCK as usize] += 1;
    }
    let mut running = 0u32;
    for b in 0..blocks {
        let count = model.block_dirs[b];
        model.block_dir_prefix[b] = running;
        for k in 0..count as usize {
            model.dir_hash[running as usize + k] = model.block_dir_tokens[b * BLOCK as usize + k];
        }
        running += count;
    }
    model.dir_count = running;
    let token_at = |index: u32| tokens[index as usize];
    let name_of = |token: hearth_abi::Token| crate::pp::token_hash_public(&slab.bytes, token);
    let adjacent = |a: u32, b: u32| {
        let (a, b) = (token_at(a), token_at(b));
        let gap = &slab.bytes[a.off as usize + a.len as usize..b.off as usize];
        gap.is_empty() || gap == b"\\\n" || gap == b"\\\r\n"
    };
    model.params = vec![hearth_abi::Token::EMPTY; running as usize * MAX_PARAMS];
    let params = &mut model.params;
    for d in 0..running as usize {
        let hash = model.dir_hash[d];
        let mut end = hash + 1;
        while end < token_count && tokens[end as usize].flags & hearth_abi::FLAG_STARTS_LINE == 0 {
            end += 1;
        }
        let mut record = DirectiveRecord {
            hash,
            end,
            operands: end.min(hash + 2),
            body: end,
            kind: DirectiveKind::Null.code(),
            error: 0,
            function_like: 0,
            variadic: VARIADIC_NONE,
            parameters: 0,
        };
        let word = (hash + 1 < end).then(|| {
            let token = token_at(hash + 1);
            (name_of(token), token.kind == hearth_abi::TokenKind::Number)
        });
        let kind = directive_kind(word.map(|(hash, _)| hash), word.is_some_and(|(_, number)| number));
        record.kind = kind.code();
        if kind == DirectiveKind::Define {
            let slot = d * MAX_PARAMS;
            let base = token_count + slot as u32;
            let mut stored = 0u32;
            let define = decode_define(
                token_at,
                adjacent,
                |token| {
                    params[slot + stored as usize] = token;
                    stored += 1;
                    base + stored - 1
                },
                |at| name_of(token_at(at)),
                hash,
                end,
            );
            match define {
                Ok(define) => {
                    record.function_like = u8::from(define.function_like);
                    record.variadic = define.variadic.map_or(VARIADIC_NONE, |index| index as u8);
                    record.parameters = stored as u8;
                    record.body = define.body.start();
                }
                Err(_) => record.error = DefineError::Malformed as u8,
            }
        }
        model.dir_records[d] = record;
    }
    model
}

/// The status flags that mean a worker's storage ran short.
const OVERFLOW: u32 = WorkerStatus::WorkOverflow as u32
    | WorkerStatus::OutputOverflow as u32
    | WorkerStatus::ArgumentsOverflow as u32
    | WorkerStatus::HidesOverflow as u32
    | WorkerStatus::ArenaOverflow as u32
    | WorkerStatus::BoundsOverflow as u32;

/// A retried task's report and account, and its output when it finished.
type Retry = (WorkerResult, WorkerOps, Option<(Vec<PpToken>, Vec<u8>)>);

/// The storage of the tasks that overflowed their wave's: as many workers' worth of
/// `capacity` as the caller runs together, laid out as [`WorkerParams::strides`]
/// describes; and the buffers the packing of their outputs uses.
struct RetryWorkers {
    capacity: WorkerCapacity,
    work: DeviceBuffer<PpToken>,
    output: DeviceBuffer<PpToken>,
    arguments: DeviceBuffer<PpToken>,
    hides: DeviceBuffer<u64>,
    bounds: DeviceBuffer<u32>,
    arena: DeviceBuffer<u8>,
    tasks: DeviceBuffer<Task>,
    results: DeviceBuffer<WorkerResult>,
    ops: DeviceBuffer<WorkerOps>,
    token_offsets: Grown<u32>,
    arena_offsets: Grown<u32>,
    packed_tokens: Grown<PpToken>,
    packed_arena: Grown<u8>,
}

impl RetryWorkers {
    fn new(context: &Arc<Context>, capacity: WorkerCapacity, count: usize) -> hearth_gpu::Result<Self> {
        Ok(Self {
            capacity,
            work: context.alloc::<PpToken>(count * capacity.work as usize)?,
            output: context.alloc::<PpToken>(count * capacity.output as usize)?,
            arguments: context.alloc::<PpToken>(count * capacity.arguments as usize)?,
            hides: context.alloc::<u64>(count * capacity.hides as usize)?,
            bounds: context.alloc::<u32>(count * capacity.bounds as usize)?,
            arena: context.alloc::<u8>(count * (capacity.arena as usize + ARENA_SLACK as usize))?,
            tasks: context.alloc::<Task>(count)?,
            results: context.alloc::<WorkerResult>(count)?,
            ops: context.alloc::<WorkerOps>(count)?,
            token_offsets: Grown::new(context)?,
            arena_offsets: Grown::new(context)?,
            packed_tokens: Grown::new(context)?,
            packed_arena: Grown::new(context)?,
        })
    }

    /// Runs the tasks together, each over its own storage, and downloads their reports
    /// and outputs, the latter packed by the gather kernel as the outputs interleave.
    fn run(
        &mut self,
        context: &Arc<Context>,
        kernel: &Function,
        gather: &Function,
        base: &hearth_abi::pp::worker::WorkerParams,
        tasks: &[Task],
        launch: Launch,
    ) -> std::result::Result<Vec<Retry>, ExpandError> {
        let params = hearth_abi::pp::worker::WorkerParams {
            task_count: tasks.len() as u32,
            tasks: self.tasks.as_ptr(),
            results: self.results.as_ptr(),
            ops: self.ops.as_ptr(),
            strides: launch.strides,
            work: self.work.as_ptr(),
            output: self.output.as_ptr(),
            arguments: self.arguments.as_ptr(),
            hides: self.hides.as_ptr(),
            bounds: self.bounds.as_ptr(),
            arena: self.arena.as_ptr(),
            work_capacity: self.capacity.work,
            output_capacity: self.capacity.output,
            arguments_capacity: self.capacity.arguments,
            hides_capacity: self.capacity.hides,
            bounds_capacity: self.capacity.bounds,
            arena_capacity: self.capacity.arena,
            ..*base
        };
        self.tasks.upload_prefix(tasks)?;
        unsafe { kernel.launch(tasks.len().div_ceil(launch.block as usize).max(1) as u32, launch.block, 0, &params)? };
        context.synchronize()?;
        let mut reports = vec![WorkerResult::PENDING; tasks.len()];
        self.results.download_prefix(&mut reports)?;
        let accounts = download_accounts(&self.ops, tasks.len())?;
        // The outputs of the tasks that finished, packed one after another.
        let kept: Vec<bool> = reports.iter().map(|report| report.status == 0).collect();
        let (token_offsets, arena_offsets, token_total, arena_total) = pack_offsets(&reports, &kept);
        let mut packed_tokens = vec![NO_TOKEN; token_total as usize];
        let mut packed_arena = vec![0u8; arena_total as usize];
        if token_total + arena_total > 0 {
            self.token_offsets.upload(context, &token_offsets)?;
            self.arena_offsets.upload(context, &arena_offsets)?;
            self.packed_tokens.ensure(context, packed_tokens.len())?;
            self.packed_arena.ensure(context, packed_arena.len())?;
            let gather_params = GatherParams {
                outputs: self.output.as_ptr(),
                arenas: self.arena.as_ptr() as *const u8,
                strides: launch.strides,
                output_capacity: self.capacity.output,
                arena_extent: self.capacity.arena + ARENA_SLACK,
                token_offsets: self.token_offsets.as_ptr() as *const u32,
                arena_offsets: self.arena_offsets.as_ptr() as *const u32,
                results: self.results.as_ptr() as *const WorkerResult,
                slots: tasks.len() as u32,
                packed_tokens: self.packed_tokens.as_ptr(),
                packed_arena: self.packed_arena.as_ptr(),
                token_total,
                arena_total,
            };
            let threads = token_total + arena_total;
            unsafe { gather.launch(threads.div_ceil(BLOCK).max(1), BLOCK, 0, &gather_params)? };
            context.synchronize()?;
            self.packed_tokens.buffer.download_prefix(&mut packed_tokens)?;
            self.packed_arena.buffer.download_prefix(&mut packed_arena)?;
        }
        Ok(reports
            .into_iter()
            .zip(accounts.unwrap_or_default())
            .zip(kept)
            .enumerate()
            .map(|(slot, ((report, account), kept))| {
                let output = kept.then(|| {
                    let tokens = token_offsets[slot] as usize;
                    let arena = arena_offsets[slot] as usize;
                    (
                        packed_tokens[tokens..tokens + report.output as usize].to_vec(),
                        packed_arena[arena..arena + report.arena as usize].to_vec(),
                    )
                });
                (report, account, output)
            })
            .collect())
    }
}

/// The workers' accounts of their context operations, one a slot; none where the
/// kernel counts none, so that nothing is downloaded for them.
fn download_accounts(ops: &DeviceBuffer<WorkerOps>, count: usize) -> hearth_gpu::Result<Option<Vec<WorkerOps>>> {
    if !hearth_gpu::COUNTED {
        return Ok(None);
    }
    let mut accounts = vec![WorkerOps::ZERO; count];
    ops.download_prefix(&mut accounts)?;
    Ok(Some(accounts))
}

/// A device buffer that grows with its content.
struct Grown<T> {
    buffer: DeviceBuffer<T>,
}

impl<T> Grown<T> {
    fn new(context: &Arc<Context>) -> hearth_gpu::Result<Self> {
        Ok(Self { buffer: context.alloc::<T>(1)? })
    }

    fn ensure(&mut self, context: &Arc<Context>, len: usize) -> hearth_gpu::Result<()> {
        if len > self.buffer.len() {
            // Twice the size: a buffer that grew once usually grows again, and each
            // time costs the device a new allocation.
            self.buffer = context.alloc::<T>(len.max(2 * self.buffer.len()))?;
        }
        Ok(())
    }

    fn upload(&mut self, context: &Arc<Context>, data: &[T]) -> hearth_gpu::Result<()> {
        self.ensure(context, data.len())?;
        self.buffer.upload_prefix(data)
    }

    fn as_ptr(&self) -> *mut T {
        self.buffer.as_ptr()
    }
}

/// The device arrays of the workers: the unit's data, the tasks of the wave in
/// progress and the storage of every worker.
struct WorkerScratch {
    capacity: WorkerCapacity,
    shared: Grown<u8>,
    file_names: Grown<Span>,
    segments: Grown<SegmentRecord>,
    /// The segments' indices in order of their first token.
    by_start: Grown<u32>,
    events: Grown<EventRecord>,
    names: Grown<NameEntry>,
    params: Grown<Token>,
    param_hashes: Grown<u64>,
    supported: Grown<u64>,
    has_includes: Grown<HasIncludeAnswer>,
    /// One byte per token of the unit: where a task may start.
    cuts: Grown<u8>,
    tasks: Grown<Task>,
    results: Grown<WorkerResult>,
    ops: Grown<WorkerOps>,
    /// The packing of a wave's kept outputs.
    token_offsets: Grown<u32>,
    arena_offsets: Grown<u32>,
    packed_tokens: Grown<PpToken>,
    packed_arena: Grown<u8>,
    work: Grown<PpToken>,
    output: Grown<PpToken>,
    arguments: Grown<PpToken>,
    hides: Grown<u64>,
    bounds: Grown<u32>,
    arena: Grown<u8>,
}

impl WorkerScratch {
    /// Runs the kernel marking where tasks may start over the unit's tokens, and
    /// returns its byte per token.
    fn mark_cuts(
        &mut self,
        context: &Arc<Context>,
        kernel: &Function,
        src: *const u8,
        tokens: *const Token,
        token_count: u32,
        data: &WorkerData,
    ) -> std::result::Result<Vec<u8>, ExpandError> {
        self.cuts.ensure(context, token_count as usize)?;
        let params = CutParams {
            src,
            tokens,
            token_count,
            segments: self.segments.as_ptr(),
            segment_count: data.segments.len() as u32,
            by_start: self.by_start.as_ptr(),
            events: self.events.as_ptr(),
            event_count: data.events.len() as u32,
            names: self.names.as_ptr(),
            name_slots: data.names.len() as u32,
            cuts: self.cuts.as_ptr(),
        };
        let blocks = token_count.div_ceil(BLOCK).max(1);
        unsafe { kernel.launch(blocks, BLOCK, 0, &params)? };
        context.synchronize()?;
        let mut cuts = vec![0u8; token_count as usize];
        self.cuts.buffer.download_prefix(&mut cuts)?;
        Ok(cuts)
    }

    fn new(context: &Arc<Context>, capacity: WorkerCapacity) -> hearth_gpu::Result<Self> {
        Ok(Self {
            capacity,
            shared: Grown::new(context)?,
            file_names: Grown::new(context)?,
            segments: Grown::new(context)?,
            by_start: Grown::new(context)?,
            events: Grown::new(context)?,
            names: Grown::new(context)?,
            params: Grown::new(context)?,
            param_hashes: Grown::new(context)?,
            supported: Grown::new(context)?,
            has_includes: Grown::new(context)?,
            cuts: Grown::new(context)?,
            tasks: Grown::new(context)?,
            results: Grown::new(context)?,
            ops: Grown::new(context)?,
            token_offsets: Grown::new(context)?,
            arena_offsets: Grown::new(context)?,
            packed_tokens: Grown::new(context)?,
            packed_arena: Grown::new(context)?,
            work: Grown::new(context)?,
            output: Grown::new(context)?,
            arguments: Grown::new(context)?,
            hides: Grown::new(context)?,
            bounds: Grown::new(context)?,
            arena: Grown::new(context)?,
        })
    }

    fn ensure_workers(&mut self, context: &Arc<Context>, workers: usize) -> hearth_gpu::Result<()> {
        let c = self.capacity;
        self.work.ensure(context, workers * c.work as usize)?;
        self.output.ensure(context, workers * c.output as usize)?;
        self.arguments.ensure(context, workers * c.arguments as usize)?;
        self.hides.ensure(context, workers * c.hides as usize)?;
        self.bounds.ensure(context, workers * c.bounds as usize)?;
        self.arena.ensure(context, workers * (c.arena as usize + ARENA_SLACK as usize))?;
        self.tasks.ensure(context, workers)?;
        self.results.ensure(context, workers)?;
        self.ops.ensure(context, workers)?;
        Ok(())
    }
}

/// What one wave of tasks cost, in the host's nanoseconds: its kernel, and the parts
/// of the time from the kernel's end to the wave's outputs being on the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave {
    pub tasks: usize,
    /// The tasks whose output the wave kept.
    pub kept: usize,
    /// The tasks run again over the medium storage, and over the largest; the tokens
    /// they produced together and the most of one of them.
    pub retried: usize,
    pub retried_alone: usize,
    pub retried_tokens: u32,
    pub largest_retried_tokens: u32,
    /// Tokens and arena bytes kept and packed.
    pub tokens: u32,
    pub arena_bytes: u32,
    pub kernel_ns: u64,
    /// Downloading the workers' reports.
    pub reports_ns: u64,
    /// Running the tasks that overflowed again, and downloading their outputs.
    pub retries_ns: u64,
    /// Deciding which runs stand, and where their outputs go.
    pub host_ns: u64,
    /// The host arrays of the packed outputs, and the device's growing to hold them.
    pub alloc_ns: u64,
    /// The packing kernel.
    pub gather_ns: u64,
    /// Downloading the packed outputs.
    pub packed_ns: u64,
    /// Over the wave's workers: the ticks spent expanding, and the most of one worker.
    pub expand_ticks: u128,
    pub max_expand_ticks: u64,
    /// The worker that expanded the longest, with what it counted.
    pub heaviest: Option<Heaviest>,
    /// After the round this wave ends: how many tasks run again, how many of them
    /// because the reading was carried past where they were to start, and the first
    /// few of those: where each was to start, its limit, where it runs again, and
    /// where its last run started and stopped reading.
    pub unsettled: Option<Unsettled>,
}

/// The tasks a round leaves unsettled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unsettled {
    pub count: usize,
    pub carried: usize,
    /// Of up to eight: the task's index, its segment, its planned start and limit,
    /// the start of the run again, and the last run's start and stop.
    pub first: [[u32; 7]; 8],
}

/// A wave's slowest worker: its task, and its report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Heaviest {
    pub task: Task,
    pub expand_ticks: u64,
    pub output: u32,
    pub ops: [u32; OP_KINDS],
    pub op_ticks: [u64; OP_KINDS],
}

/// Nanoseconds of a duration, at most [`u64::MAX`].
fn nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// The device workers' expansion of a unit.
#[derive(Debug)]
pub struct DeviceExpansion {
    /// Per segment, its accepted tasks in order, as ranges into `outputs` and
    /// `spellings`.
    pub segments: Vec<Vec<TaskOutput>>,
    /// Every kept run's tokens, and every kept run's spellings, in the page-locked
    /// memory the device copied them into.
    pub outputs: Lease<PpToken>,
    pub spellings: Lease<u8>,
    /// Over every task run: the workers' clock ticks spent setting up their engines
    /// and expanding, and the tasks run again over the large storage.
    pub init_ticks: u128,
    pub expand_ticks: u128,
    /// Over every task run, indexed by operation kind: the ticks the workers spent
    /// in the context's operations, and how many of each ran.
    pub op_ticks: [u128; OP_KINDS],
    pub ops: [u128; OP_KINDS],
    pub retries: usize,
    /// What the expanding kernel needs of a thread, and how much of a multiprocessor
    /// it can fill: the limits on how many workers run at once.
    pub kernel: hearth_gpu::Resources,
    /// Blocks of [`BLOCK`] expanding threads one multiprocessor keeps resident.
    pub kernel_blocks_per_multiprocessor: u32,
    /// How many task runs ended with each [`WorkerStatus`] overflow flag set, indexed
    /// by the flag's bit.
    pub overflows: [usize; 32],
    /// The task run again over larger storage that took the most ticks, with its
    /// ticks and its tokens, when any was.
    pub heaviest_retried: Option<(Task, u64, u32)>,
    /// Each wave of tasks, in the order they ran.
    pub waves: Vec<Wave>,
    /// The shared spellings the workers read.
    pub shared: Vec<u8>,
    /// How many waves of tasks ran.
    pub rounds: usize,
    pub timing: Timing,
}

impl GpuPreprocessor {
    /// Expands the unit whose files the walk reached, in the walk's order, with the
    /// device workers: `range_len` tokens per task, a wave of [`WORKERS`] tasks at a
    /// time, and a task run again from wherever the worker before it stopped reading.
    /// A worker that stops for any other reason is an error.
    pub fn expand(
        &mut self,
        walk: &crate::pp::HostContext,
        range_len: u32,
    ) -> std::result::Result<DeviceExpansion, ExpandError> {
        if range_len == 0 {
            return Err(ExpandError::EmptyRange);
        }
        let started = Instant::now();
        let sources = walk.file_sources();
        let lexing = Instant::now();
        let collected = lexing.duration_since(started);
        let (file_starts, token_count, mut lex) = self.lex(&sources)?;
        lex.lexed = lexing.elapsed();
        let planning = Instant::now();
        let data = worker_data(walk, token_count, &file_starts)?;
        let context = Arc::clone(&self.context);
        let scratch = match &mut self.workers {
            Some(scratch) => scratch,
            slot @ None => slot.insert(WorkerScratch::new(&context, WorkerCapacity::default())?),
        };
        let planned = planning.elapsed();
        let tabling = Instant::now();
        let params = {
            scratch.shared.upload(&context, &data.shared)?;
            scratch.file_names.upload(&context, &data.file_names)?;
            scratch.segments.upload(&context, &data.segments)?;
            scratch.by_start.upload(&context, &data.by_start)?;
            scratch.events.upload(&context, &data.events)?;
            scratch.names.upload(&context, &data.names)?;
            scratch.params.upload(&context, &data.params)?;
            scratch.param_hashes.upload(&context, &data.param_hashes)?;
            scratch.supported.upload(&context, &data.supported)?;
            scratch.has_includes.upload(&context, &data.has_includes)?;
            scratch.ensure_workers(&context, self.wave)?;
            let strides = self.layout.strides(self.wave);
            hearth_abi::pp::worker::WorkerParams {
                src: self.lexer.device_source(),
                tokens: self.lexer.device_tokens(),
                token_count,
                params: scratch.params.as_ptr(),
                params_count: data.params.len() as u32,
                param_hashes: scratch.param_hashes.as_ptr(),
                file_starts: self.lexer.device_file_starts(),
                file_count: sources.len() as u32,
                file_names: scratch.file_names.as_ptr(),
                shared: scratch.shared.as_ptr(),
                shared_len: data.shared.len() as u32,
                supported: scratch.supported.as_ptr(),
                supported_count: data.supported.len() as u32,
                has_includes: scratch.has_includes.as_ptr(),
                has_include_count: data.has_includes.len() as u32,
                segments: scratch.segments.as_ptr(),
                events: scratch.events.as_ptr(),
                names: scratch.names.as_ptr(),
                name_slots: data.names.len() as u32,
                base_file: data.base_file,
                tasks: scratch.tasks.as_ptr(),
                task_count: 0,
                results: scratch.results.as_ptr(),
                ops: scratch.ops.as_ptr(),
                strides,
                work: scratch.work.as_ptr(),
                output: scratch.output.as_ptr(),
                arguments: scratch.arguments.as_ptr(),
                hides: scratch.hides.as_ptr(),
                bounds: scratch.bounds.as_ptr(),
                arena: scratch.arena.as_ptr(),
                work_capacity: scratch.capacity.work,
                output_capacity: scratch.capacity.output,
                arguments_capacity: scratch.capacity.arguments,
                hides_capacity: scratch.capacity.hides,
                bounds_capacity: scratch.capacity.bounds,
                arena_capacity: scratch.capacity.arena,
                counter_name: data.counter_name,
                has_include_name: data.has_include_name,
            }
        };
        let tables = tabling.elapsed();
        let uploaded = started.elapsed();
        let marked = Instant::now();
        let cuts = scratch.mark_cuts(
            &context,
            &self.kernels.cuts,
            self.lexer.device_source(),
            self.lexer.device_tokens(),
            token_count,
            &data,
        )?;
        let marked = marked.elapsed();
        let tasks = tasks(&data, &cuts, range_len);
        let mut kernels = Duration::ZERO;
        let mut downloads = Duration::ZERO;
        let kernel = &self.kernels.expand;
        let mut runs: Vec<Option<Run>> = vec![None; tasks.len()];
        let mut pending: Vec<(usize, Task)> = tasks.iter().enumerate().map(|(index, &task)| (index, task)).collect();
        let (mut init_ticks, mut expand_ticks, mut retries, mut alone) = (0u128, 0u128, 0usize, 0usize);
        // The outputs of every kept run, in the order the waves kept them, in the
        // buffers of the expansion before this one where there was one.
        let mut outputs = Lease::new(&self.outputs, &context, 1)?;
        let mut spellings = Lease::new(&self.spellings, &context, 1)?;
        let mut heaviest_retried = None;
        let (mut op_ticks, mut ops) = ([0u128; OP_KINDS], [0u128; OP_KINDS]);
        let mut overflows = [0usize; 32];
        let mut waves = Vec::new();
        let mut rounds = 0;
        while !pending.is_empty() {
            rounds += 1;
            if rounds > MAX_ROUNDS {
                return Err(ExpandError::NotSettled { rounds });
            }
            for chunk in pending.chunks(self.wave) {
                let wave_tasks: Vec<Task> = chunk.iter().map(|(_, task)| *task).collect();
                scratch.tasks.upload(&context, &wave_tasks)?;
                let mut params = params;
                params.task_count = wave_tasks.len() as u32;
                let mut wave = Wave {
                    tasks: wave_tasks.len(),
                    kept: 0,
                    retried: 0,
                    retried_alone: 0,
                    retried_tokens: 0,
                    largest_retried_tokens: 0,
                    tokens: 0,
                    arena_bytes: 0,
                    kernel_ns: 0,
                    reports_ns: 0,
                    retries_ns: 0,
                    host_ns: 0,
                    alloc_ns: 0,
                    gather_ns: 0,
                    packed_ns: 0,
                    expand_ticks: 0,
                    max_expand_ticks: 0,
                    heaviest: None,
                    unsettled: None,
                };
                let part = Instant::now();
                let launched = Instant::now();
                unsafe {
                    kernel.launch(
                        wave_tasks.len().div_ceil(self.block as usize).max(1) as u32,
                        self.block,
                        0,
                        &params,
                    )?
                };
                self.context.synchronize()?;
                kernels += launched.elapsed();
                wave.kernel_ns = nanos(part.elapsed());
                let (wave_retries_before, alone_before) = (retries, alone);
                let downloading = Instant::now();
                let part = Instant::now();
                let mut results = vec![WorkerResult::PENDING; wave_tasks.len()];
                scratch.results.buffer.download_prefix(&mut results)?;
                let accounts = download_accounts(&scratch.ops.buffer, wave_tasks.len())?;
                wave.reports_ns = nanos(part.elapsed());
                let part = Instant::now();
                // A task whose storage ran short runs again: a wave's such tasks
                // together over storage eight times the size, and the few that overflow
                // again one at a time over the largest. Their outputs come from there.
                let mut retried: Vec<Option<(Vec<PpToken>, Vec<u8>)>> = vec![None; wave_tasks.len()];
                // Every run counts towards the ticks, a run cut short by a full
                // storage included.
                let zero = WorkerOps::ZERO;
                let mut account = |result: WorkerResult, counted: &WorkerOps| {
                    init_ticks += u128::from(result.init_ticks);
                    expand_ticks += u128::from(result.expand_ticks);
                    wave.expand_ticks += u128::from(result.expand_ticks);
                    wave.max_expand_ticks = wave.max_expand_ticks.max(result.expand_ticks);
                    for kind in 0..OP_KINDS {
                        op_ticks[kind] += u128::from(counted.ticks[kind]);
                        ops[kind] += u128::from(counted.counts[kind]);
                    }
                    // The flags set, one at a time: a result's status is usually zero.
                    let mut flags = result.status;
                    while flags != 0 {
                        overflows[flags.trailing_zeros() as usize] += 1;
                        flags &= flags - 1;
                    }
                };
                let mut heaviest: Option<(usize, u64)> = None;
                for (slot, (index, task)) in chunk.iter().enumerate() {
                    let result = results[slot];
                    if result.expand_ticks > heaviest.map_or(0, |(_, ticks)| ticks) {
                        heaviest = Some((slot, result.expand_ticks));
                    }
                    if result.status == WorkerStatus::Sequential as u32 {
                        return Err(ExpandError::Sequential {
                            segment: task.segment,
                            start: task.start,
                            limit: task.limit,
                        });
                    }
                    if result.status & OVERFLOW == 0 {
                        if result.status != 0 {
                            return Err(ExpandError::WorkerStopped {
                                task: *index,
                                segment: task.segment,
                                start: task.start,
                                limit: task.limit,
                                status: result.status,
                            });
                        }
                        continue;
                    }
                    account(result, accounts.as_ref().map_or(&zero, |accounts| &accounts[slot]));
                }
                wave.heaviest = heaviest.map(|(slot, _)| {
                    let result = results[slot];
                    Heaviest {
                        task: chunk[slot].1,
                        expand_ticks: result.expand_ticks,
                        output: result.output,
                        ops: accounts.as_ref().map_or([0; OP_KINDS], |accounts| accounts[slot].counts),
                        op_ticks: accounts.as_ref().map_or([0; OP_KINDS], |accounts| accounts[slot].ticks),
                    }
                });
                let overflowing: Vec<(usize, Task)> = chunk
                    .iter()
                    .enumerate()
                    .filter(|(slot, _)| results[*slot].status & OVERFLOW != 0)
                    .map(|(slot, (_, task))| (slot, *task))
                    .collect();
                for batch in overflowing.chunks(RETRY_WORKERS) {
                    let tasks: Vec<Task> = batch.iter().map(|(_, task)| *task).collect();
                    let medium = match &mut self.medium {
                        Some(medium) => medium,
                        slot @ None => {
                            slot.insert(RetryWorkers::new(&context, WorkerCapacity::medium(), RETRY_WORKERS)?)
                        }
                    };
                    let launch = Launch { block: self.block, strides: self.layout.strides(tasks.len()) };
                    for ((slot, task), (report, report_ops, output)) in
                        batch.iter().zip(medium.run(&context, kernel, &self.kernels.gather, &params, &tasks, launch)?)
                    {
                        account(report, &report_ops);
                        let (report, output) = if report.status & OVERFLOW != 0 {
                            let large = match &mut self.large {
                                Some(large) => large,
                                slot @ None => slot.insert(RetryWorkers::new(&context, WorkerCapacity::large(), 1)?),
                            };
                            alone += 1;
                            let (report, ops, output) = large
                                .run(&context, kernel, &self.kernels.gather, &params, &[*task], launch)?
                                .pop()
                                .ok_or(ExpandError::MissingReport)?;
                            account(report, &ops);
                            (report, output)
                        } else {
                            (report, output)
                        };
                        if report.status != 0 {
                            return Err(ExpandError::WorkerStopped {
                                task: chunk[*slot].0,
                                segment: task.segment,
                                start: task.start,
                                limit: task.limit,
                                status: report.status,
                            });
                        }
                        results[*slot] = report;
                        retried[*slot] = output;
                        retries += 1;
                        wave.retried_tokens += report.output;
                        wave.largest_retried_tokens = wave.largest_retried_tokens.max(report.output);
                        if heaviest_retried.is_none_or(|(_, ticks, _)| report.expand_ticks > ticks) {
                            heaviest_retried = Some((*task, report.expand_ticks, report.output));
                        }
                    }
                }
                wave.retries_ns = nanos(part.elapsed());
                wave.retried = retries - wave_retries_before;
                wave.retried_alone = alone - alone_before;
                let part = Instant::now();
                for (slot, result) in results.iter().enumerate() {
                    account(*result, accounts.as_ref().map_or(&zero, |accounts| &accounts[slot]));
                }
                for (slot, (_, task)) in chunk.iter().enumerate() {
                    runs[chunk[slot].0] = Some(Run::new(task.start, results[slot].consumed));
                }
                // Which of the wave's runs stand is decided before their outputs
                // leave the device: only those are packed and downloaded.
                unsettled(&data, &tasks, &mut runs);
                let kept: Vec<bool> = chunk
                    .iter()
                    .enumerate()
                    .map(|(slot, (index, _))| runs[*index].is_some() && retried[slot].is_none())
                    .collect();
                let (token_offsets, arena_offsets, token_total, arena_total) = pack_offsets(&results, &kept);
                wave.kept = kept.iter().filter(|kept| **kept).count();
                wave.tokens = token_total;
                wave.arena_bytes = arena_total;
                wave.host_ns = nanos(part.elapsed());
                let part = Instant::now();
                // The packed outputs land at the end of the expansion's buffers. Their
                // room is taken once, after the first wave: what the wave kept, over
                // the tasks it ran of all of them, says how large the expansion is,
                // and a third is added. A buffer that grew at every wave copied
                // itself and faulted its new pages in each time.
                let tokens_from = outputs.len();
                let spellings_from = spellings.len();
                if token_total + arena_total > 0 {
                    let (room_tokens, room_arena) = if waves.is_empty() {
                        let whole = |kept: u32| u64::from(kept) * tasks.len() as u64 / chunk.len() as u64;
                        (whole(token_total) * 4 / 3, whole(arena_total) * 4 / 3)
                    } else {
                        (u64::from(token_total), u64::from(arena_total))
                    };
                    outputs.reserve(&context, room_tokens as usize)?;
                    spellings.reserve(&context, room_arena as usize)?;
                    scratch.token_offsets.upload(&context, &token_offsets)?;
                    scratch.arena_offsets.upload(&context, &arena_offsets)?;
                    scratch.packed_tokens.ensure(&context, token_total as usize)?;
                    scratch.packed_arena.ensure(&context, arena_total as usize)?;
                }
                wave.alloc_ns = nanos(part.elapsed());
                let part = Instant::now();
                if token_total + arena_total > 0 {
                    let gather = GatherParams {
                        outputs: scratch.output.as_ptr(),
                        arenas: scratch.arena.as_ptr() as *const u8,
                        strides: params.strides,
                        output_capacity: scratch.capacity.output,
                        arena_extent: scratch.capacity.arena + ARENA_SLACK,
                        token_offsets: scratch.token_offsets.as_ptr() as *const u32,
                        arena_offsets: scratch.arena_offsets.as_ptr() as *const u32,
                        results: scratch.results.as_ptr() as *const WorkerResult,
                        slots: wave_tasks.len() as u32,
                        packed_tokens: scratch.packed_tokens.as_ptr(),
                        packed_arena: scratch.packed_arena.as_ptr(),
                        token_total,
                        arena_total,
                    };
                    let threads = token_total + arena_total;
                    unsafe { self.kernels.gather.launch(threads.div_ceil(BLOCK).max(1), BLOCK, 0, &gather)? };
                    self.context.synchronize()?;
                }
                wave.gather_ns = nanos(part.elapsed());
                let part = Instant::now();
                if token_total > 0 {
                    outputs.receive_append(&context, &scratch.packed_tokens.buffer, token_total as usize)?;
                }
                if arena_total > 0 {
                    spellings.receive_append(&context, &scratch.packed_arena.buffer, arena_total as usize)?;
                }
                wave.packed_ns = nanos(part.elapsed());
                let part = Instant::now();
                // Each kept run's record names its output: where the wave's packed
                // outputs lie in the expansion's buffers, or, for a task run again
                // over larger storage, the copy of that run's output appended here.
                let mut keep =
                    |tokens: &[PpToken], arena: &[u8], run: &mut Run| -> std::result::Result<(), ExpandError> {
                        let at = (outputs.len(), spellings.len());
                        outputs.extend_from_slice(&context, tokens)?;
                        spellings.extend_from_slice(&context, arena)?;
                        run.set_output(at.0..at.0 + tokens.len(), at.1..at.1 + arena.len());
                        Ok(())
                    };
                for (slot, (index, _)) in chunk.iter().enumerate() {
                    let Some(run) = &mut runs[*index] else { continue };
                    let result = results[slot];
                    match retried[slot].take() {
                        Some((tokens, arena)) => keep(&tokens, &arena, run)?,
                        None => {
                            run.set_output(
                                tokens_from + token_offsets[slot] as usize
                                    ..tokens_from + token_offsets[slot] as usize + result.output as usize,
                                spellings_from + arena_offsets[slot] as usize
                                    ..spellings_from + arena_offsets[slot] as usize + result.arena as usize,
                            );
                        }
                    }
                }
                wave.host_ns += nanos(part.elapsed());
                waves.push(wave);
                downloads += downloading.elapsed();
            }
            let spans: Vec<(u32, u32)> = runs.iter().map(|run| run.as_ref().map_or((u32::MAX, 0), Run::span)).collect();
            pending = unsettled(&data, &tasks, &mut runs);
            if let Some(wave) = waves.last_mut() {
                wave.unsettled = Some(Unsettled {
                    count: pending.len(),
                    carried: pending.iter().filter(|(index, task)| task.start != tasks[*index].start).count(),
                    first: core::array::from_fn(|at| {
                        pending.get(at).map_or([0; 7], |&(index, task)| {
                            let (from, to) = spans[index];
                            [index as u32, tasks[index].segment, tasks[index].start, task.limit, task.start, from, to]
                        })
                    }),
                });
            }
        }
        let segments = accepted(&data, &tasks, &runs);
        let kernel = self.kernels.expand.resources()?;
        let kernel_blocks_per_multiprocessor = self.kernels.expand.max_blocks_per_multiprocessor(BLOCK, 0)?;
        Ok(DeviceExpansion {
            segments,
            outputs,
            spellings,
            init_ticks,
            expand_ticks,
            op_ticks,
            ops,
            retries,
            kernel,
            kernel_blocks_per_multiprocessor,
            overflows,
            heaviest_retried,
            waves,
            shared: data.shared,
            rounds,
            timing: Timing {
                upload: uploaded,
                lex: lex.total,
                decode: Duration::ZERO,
                decode_kernels: Duration::ZERO,
                decode_download: Duration::ZERO,
                plan: planned,
                tables,
                collected,
                slab: lex.slab,
                slab_copy: lex.upload,
                lexed: lex.lexed,
                marks: marked,
                kernels,
                download: downloads,
                locked: Duration::ZERO,
                total: started.elapsed(),
            },
        })
    }
}

/// A token as the comparison sees it: kind, spelling, line, file and spacing. The
/// spellings of two expansions of one unit may lie at different arena offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape {
    pub kind: u16,
    pub spelling: Vec<u8>,
    pub line: u32,
    pub file: u16,
    pub space: bool,
}

/// The spelling of a walk token: from the walk's arena, whose offsets are absolute,
/// or from the file.
fn walk_spelling(token: PpToken, slabs: &[Vec<u8>], arena: &[u8]) -> Vec<u8> {
    if token.file == SPELLING_ARENA {
        return arena[token.off as usize..(token.off + token.len) as usize].to_vec();
    }
    crate::pp::spelling_bytes(&slabs[token.file as usize], token.off, token.len)
}

/// The spelling of a worker's token: the workers' offsets count from the start of the
/// shared spellings and run on into the worker's own arena.
fn worker_spelling_into(token: PpToken, slabs: &[Vec<u8>], shared: &[u8], arena: &[u8], out: &mut Vec<u8>) {
    if token.file == SPELLING_ARENA {
        let start = token.off as usize;
        let (bytes, start) = if start < shared.len() { (shared, start) } else { (arena, start - shared.len()) };
        out.clear();
        out.extend_from_slice(&bytes[start..start + token.len as usize]);
        return;
    }
    crate::pp::spelling_into(&slabs[token.file as usize], &[], token, out)
}

/// The device's shapes in order, each written into a caller's [`Shape`] whose
/// spelling storage is reused: a comparison over a unit the size of a program
/// allocates no more than once, where one holding every shape allocates a spelling
/// per token and frees them all before the next call, which the host's allocator
/// then charges to that call.
pub struct DeviceShapes<'a> {
    outputs: &'a [PpToken],
    spellings: &'a [u8],
    shared: &'a [u8],
    slabs: &'a [Vec<u8>],
    tasks: std::iter::Flatten<std::slice::Iter<'a, Vec<TaskOutput>>>,
    task: Option<(&'a TaskOutput, &'a [PpToken], usize)>,
}

impl<'a> DeviceShapes<'a> {
    /// An expansion's shapes.
    pub fn new(expansion: &'a DeviceExpansion, slabs: &'a [Vec<u8>]) -> Self {
        Self::from_parts(&expansion.segments, &expansion.outputs, &expansion.spellings, &expansion.shared, slabs)
    }

    /// The shapes of an expansion's parts: its segments' task records, its outputs,
    /// its spellings and the shared spellings.
    pub fn from_parts(
        segments: &'a [Vec<TaskOutput>],
        outputs: &'a [PpToken],
        spellings: &'a [u8],
        shared: &'a [u8],
        slabs: &'a [Vec<u8>],
    ) -> Self {
        Self { outputs, spellings, shared, slabs, tasks: segments.iter().flatten(), task: None }
    }

    /// Writes the next shape into `shape` and returns whether there was one.
    pub fn next_into(&mut self, shape: &mut Shape) -> bool {
        loop {
            if let Some((task, tokens, at)) = &mut self.task {
                if let Some(&token) = tokens.get(*at) {
                    *at += 1;
                    let arena = &self.spellings[task.arena.clone()];
                    worker_spelling_into(token, self.slabs, self.shared, arena, &mut shape.spelling);
                    shape.kind = token.kind;
                    shape.line = token.line;
                    shape.file = token.file;
                    shape.space = token.space;
                    return true;
                }
                self.task = None;
            }
            match self.tasks.next() {
                Some(task) => {
                    let tokens = &self.outputs[task.tokens.clone()];
                    self.task = Some((task, tokens, 0));
                }
                None => return false,
            }
        }
    }
}

pub fn device_shapes(expansion: &DeviceExpansion, slabs: &[Vec<u8>]) -> Vec<Shape> {
    device_shapes_of(&expansion.segments, &expansion.outputs, &expansion.spellings, &expansion.shared, slabs)
}

/// The device's shapes in order, from an expansion's parts, as
/// [`DeviceShapes::from_parts`] takes them.
pub fn device_shapes_of(
    segments: &[Vec<TaskOutput>],
    outputs: &[PpToken],
    spellings: &[u8],
    shared: &[u8],
    slabs: &[Vec<u8>],
) -> Vec<Shape> {
    let mut shapes = DeviceShapes::from_parts(segments, outputs, spellings, shared, slabs);
    let mut shape = Shape { kind: 0, spelling: Vec::new(), line: 0, file: 0, space: false };
    let mut all = Vec::new();
    while shapes.next_into(&mut shape) {
        all.push(Shape { spelling: shape.spelling.clone(), ..shape });
    }
    all
}

fn shape(token: PpToken, spelling: Vec<u8>) -> Shape {
    Shape { kind: token.kind, spelling, line: token.line, file: token.file, space: token.space }
}

/// The shapes of the walk's output.
pub fn walk_shapes(output: &[PpToken], arena: &[u8], slabs: &[Vec<u8>]) -> Vec<Shape> {
    output.iter().map(|&token| shape(token, walk_spelling(token, slabs, arena))).collect()
}
