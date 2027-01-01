//! GPU lexer stage: allocates scratch, launches the kernels in order and returns the
//! token stream. Scratch buffers persist across calls so that repeated runs measure the
//! kernels rather than the allocator.

use std::ffi::CStr;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hearth_abi::{LEX_BLOCK, LEX_CHUNK, LEX_STATUS_TOKEN_OVERFLOW, LexParams, Token};
use hearth_gpu::{Context, DeviceBuffer, Event, Function, Module};

use crate::staging::{PinnedSlice, Staging};

/// Probe kernels that isolate cost components of the region walkers.
pub const PROBE_NAMES: [&str; 4] =
    ["hearth_probe_bounds", "hearth_probe_walk_count", "hearth_probe_walk_emit", "hearth_probe_store"];

/// Names of the lexer kernels in launch order.
pub const KERNEL_NAMES: [&str; 7] = [
    "hearth_lex_scan_chunks",
    "hearth_lex_scan_blocks",
    "hearth_lex_safe_points",
    "hearth_lex_safe_blocks",
    "hearth_lex_count_tokens",
    "hearth_lex_scan_counts",
    "hearth_lex_emit_tokens",
];

struct Kernels {
    scan_chunks: Function,
    scan_blocks: Function,
    safe_points: Function,
    safe_blocks: Function,
    count_tokens: Function,
    scan_counts: Function,
    emit_tokens: Function,
    probes: [Function; 4],
}

/// Entry names of the kernels as C strings, in [`KERNEL_NAMES`] order.
const KERNEL_SYMBOLS: [&CStr; KERNEL_NAMES.len()] = [
    c"hearth_lex_scan_chunks",
    c"hearth_lex_scan_blocks",
    c"hearth_lex_safe_points",
    c"hearth_lex_safe_blocks",
    c"hearth_lex_count_tokens",
    c"hearth_lex_scan_counts",
    c"hearth_lex_emit_tokens",
];

/// Entry names of the probes as C strings, in [`PROBE_NAMES`] order.
const PROBE_SYMBOLS: [&CStr; PROBE_NAMES.len()] =
    [c"hearth_probe_bounds", c"hearth_probe_walk_count", c"hearth_probe_walk_emit", c"hearth_probe_store"];

impl Kernels {
    fn load(module: &Arc<Module>) -> hearth_gpu::Result<Self> {
        let [scan_chunks, scan_blocks, safe_points, safe_blocks, count_tokens, scan_counts, emit_tokens] = [
            module.function(KERNEL_SYMBOLS[0])?,
            module.function(KERNEL_SYMBOLS[1])?,
            module.function(KERNEL_SYMBOLS[2])?,
            module.function(KERNEL_SYMBOLS[3])?,
            module.function(KERNEL_SYMBOLS[4])?,
            module.function(KERNEL_SYMBOLS[5])?,
            module.function(KERNEL_SYMBOLS[6])?,
        ];
        let probes = [
            module.function(PROBE_SYMBOLS[0])?,
            module.function(PROBE_SYMBOLS[1])?,
            module.function(PROBE_SYMBOLS[2])?,
            module.function(PROBE_SYMBOLS[3])?,
        ];
        Ok(Self { scan_chunks, scan_blocks, safe_points, safe_blocks, count_tokens, scan_counts, emit_tokens, probes })
    }
}

/// Device arrays sized by the input. Buffers only grow, and only those whose
/// requirement grew are reallocated.
struct Scratch {
    chunks: u32,
    source: DeviceBuffer<u8>,
    chunk_func: DeviceBuffer<u64>,
    chunk_func_prefix: DeviceBuffer<u64>,
    chunk_newlines: DeviceBuffer<u32>,
    chunk_safe: DeviceBuffer<u32>,
    chunk_safe_prefix: DeviceBuffer<u32>,
    chunk_line_prefix: DeviceBuffer<u32>,
    chunk_first: DeviceBuffer<u32>,
    chunk_tokens: DeviceBuffer<u32>,
    chunk_region_start: DeviceBuffer<u32>,
    block_func: DeviceBuffer<u64>,
    block_newlines: DeviceBuffer<u32>,
    block_func_prefix: DeviceBuffer<u64>,
    block_newline_prefix: DeviceBuffer<u32>,
    block_safe_max: DeviceBuffer<u32>,
    block_safe_prefix: DeviceBuffer<u32>,
    block_first: DeviceBuffer<u32>,
    block_tokens: DeviceBuffer<u32>,
    block_token_prefix: DeviceBuffer<u32>,
    tokens: DeviceBuffer<Token>,
    file_starts: DeviceBuffer<u32>,
    file_exit: DeviceBuffer<u32>,
    /// `token_count` in the first element, `status` in the second.
    counters: DeviceBuffer<u32>,
    /// The tokens of the last download, as one transfer from the device before they
    /// are copied into the caller's vector.
    host_tokens: Staging<Token>,
    /// The slab of the last upload, as one transfer to the device after it is copied
    /// out of the caller's buffer.
    host_source: Staging<u8>,
}

impl Scratch {
    fn new(context: &Arc<Context>) -> hearth_gpu::Result<Self> {
        Ok(Self {
            chunks: 0,
            source: context.alloc::<u8>(1)?,
            chunk_func: context.alloc::<u64>(1)?,
            chunk_func_prefix: context.alloc::<u64>(1)?,
            chunk_newlines: context.alloc::<u32>(1)?,
            chunk_safe: context.alloc::<u32>(1)?,
            chunk_safe_prefix: context.alloc::<u32>(1)?,
            chunk_line_prefix: context.alloc::<u32>(1)?,
            chunk_first: context.alloc::<u32>(1)?,
            chunk_tokens: context.alloc::<u32>(1)?,
            chunk_region_start: context.alloc::<u32>(1)?,
            block_func: context.alloc::<u64>(1)?,
            block_newlines: context.alloc::<u32>(1)?,
            block_func_prefix: context.alloc::<u64>(1)?,
            block_newline_prefix: context.alloc::<u32>(1)?,
            block_safe_max: context.alloc::<u32>(1)?,
            block_safe_prefix: context.alloc::<u32>(1)?,
            block_first: context.alloc::<u32>(1)?,
            block_tokens: context.alloc::<u32>(1)?,
            block_token_prefix: context.alloc::<u32>(1)?,
            tokens: context.alloc::<Token>(1)?,
            file_starts: context.alloc::<u32>(1)?,
            file_exit: context.alloc::<u32>(1)?,
            counters: context.alloc::<u32>(2)?,
            host_tokens: Staging::new(context)?,
            host_source: Staging::new(context)?,
        })
    }

    fn ensure(
        &mut self,
        context: &Arc<Context>,
        bytes: usize,
        chunks: u32,
        blocks: u32,
        files: usize,
    ) -> hearth_gpu::Result<()> {
        if files > self.file_starts.len() {
            self.file_starts = context.alloc::<u32>(files)?;
            self.file_exit = context.alloc::<u32>(files)?;
        }
        if chunks > self.chunks {
            self.chunks = chunks;
            let (c, b) = (chunks as usize, blocks as usize);
            self.chunk_func = context.alloc::<u64>(c)?;
            self.chunk_func_prefix = context.alloc::<u64>(c)?;
            self.chunk_newlines = context.alloc::<u32>(c)?;
            self.chunk_safe = context.alloc::<u32>(c)?;
            self.chunk_safe_prefix = context.alloc::<u32>(c)?;
            self.chunk_line_prefix = context.alloc::<u32>(c)?;
            self.chunk_first = context.alloc::<u32>(c)?;
            self.chunk_tokens = context.alloc::<u32>(c)?;
            self.chunk_region_start = context.alloc::<u32>(c)?;
            self.block_func = context.alloc::<u64>(b)?;
            self.block_newlines = context.alloc::<u32>(b)?;
            self.block_func_prefix = context.alloc::<u64>(b)?;
            self.block_newline_prefix = context.alloc::<u32>(b)?;
            self.block_safe_max = context.alloc::<u32>(b)?;
            self.block_safe_prefix = context.alloc::<u32>(b)?;
            self.block_first = context.alloc::<u32>(b)?;
            self.block_tokens = context.alloc::<u32>(b)?;
            self.block_token_prefix = context.alloc::<u32>(b)?;
        }
        // The kernels load the source in aligned 16-byte groups, so the buffer is
        // rounded up to a whole number of groups; the slack is never interpreted.
        let padded = bytes.div_ceil(16) * 16;
        if padded > self.source.len() {
            self.source = context.alloc::<u8>(padded.max(16))?;
        }
        Ok(())
    }

    fn ensure_tokens(&mut self, context: &Arc<Context>, count: u32, limit: Option<u32>) -> hearth_gpu::Result<()> {
        let wanted = limit.map_or(count, |cap| count.min(cap)) as usize;
        if wanted > self.tokens.len() {
            self.tokens = context.alloc::<Token>(wanted)?;
        }
        Ok(())
    }

    fn params(&self, len: u32, token_capacity: u32, chunks: u32, files: u32) -> LexParams {
        LexParams {
            src: self.source.as_ptr(),
            len,
            chunk_count: chunks,
            file_starts: self.file_starts.as_ptr(),
            file_count: files,
            file_exit: self.file_exit.as_ptr(),
            tokens: self.tokens.as_ptr(),
            token_capacity,
            token_count: self.counters.as_ptr(),
            status: unsafe { self.counters.as_ptr().add(1) },
            chunk_func: self.chunk_func.as_ptr(),
            chunk_func_prefix: self.chunk_func_prefix.as_ptr(),
            chunk_newlines: self.chunk_newlines.as_ptr(),
            chunk_safe: self.chunk_safe.as_ptr(),
            chunk_safe_prefix: self.chunk_safe_prefix.as_ptr(),
            chunk_line_prefix: self.chunk_line_prefix.as_ptr(),
            chunk_first: self.chunk_first.as_ptr(),
            chunk_tokens: self.chunk_tokens.as_ptr(),
            chunk_region_start: self.chunk_region_start.as_ptr(),
            block_func: self.block_func.as_ptr(),
            block_newlines: self.block_newlines.as_ptr(),
            block_func_prefix: self.block_func_prefix.as_ptr(),
            block_newline_prefix: self.block_newline_prefix.as_ptr(),
            block_safe_max: self.block_safe_max.as_ptr(),
            block_safe_prefix: self.block_safe_prefix.as_ptr(),
            block_first: self.block_first.as_ptr(),
            block_tokens: self.block_tokens.as_ptr(),
            block_token_prefix: self.block_token_prefix.as_ptr(),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Gpu(#[from] hearth_gpu::Error),
    #[error("input of {len} bytes exceeds the lexer limit of {limit} bytes")]
    InputTooLarge { len: usize, limit: usize },
    #[error("the {index}th file does not end in the normal lexical state (state {state})")]
    FileNotClosed { index: usize, state: u32 },
    #[error("lexer kernels reported status {status:#x}")]
    KernelStatus { status: u32 },
    #[error("{count} tokens do not fit the token buffer of {capacity}")]
    TokenOverflow { count: u32, capacity: u32 },
    #[error("the system clock precedes the Unix epoch: {0}")]
    Clock(#[from] std::time::SystemTimeError),
}

type Result<T> = std::result::Result<T, Error>;

fn epoch_millis() -> Result<u128> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis())
}

fn check_status(status: u32, count: u32, capacity: u32) -> Result<()> {
    if status & LEX_STATUS_TOKEN_OVERFLOW != 0 || count > capacity {
        return Err(Error::TokenOverflow { count, capacity });
    }
    if status != 0 {
        return Err(Error::KernelStatus { status });
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Timing {
    pub upload: Duration,
    /// Of the upload: the lexing of the slab, and the decoding of the directives;
    /// zero for the lexer itself.
    pub lex: Duration,
    pub decode: Duration,
    /// Of the decoding: its kernels, with the launches and waits around them, and
    /// its downloads; zero for the lexer.
    pub decode_kernels: Duration,
    pub decode_download: Duration,
    /// Of the upload, after the lexing and the decoding: the host's worker data
    /// made from the walk, and its copying to the device.
    /// Of the upload, after the lexing: the host's worker data made from the walk,
    /// and the device arrays found for it.
    pub plan: Duration,
    pub tables: Duration,
    /// Of the upload, before the layout: the walk's files collected for it. Zero for
    /// the lexer itself, which is given its files.
    pub collected: Duration,
    /// Laying the files out in a [`Slab`] on the host before the lexing, when the
    /// lexer is given one; zero when they are laid out in page-locked memory, which
    /// [`Timing::slab_copy`] then includes.
    pub slab: Duration,
    /// Of the lexing, before its kernels: the lexer's own upload, the files' starts
    /// and the slab's bytes copied to the device. `upload` for the lexer itself.
    pub slab_copy: Duration,
    /// The whole of the lexing call, the layout and the lexing's own timing within
    /// it: what lies between is the call's own.
    pub lexed: Duration,
    /// The kernel marking where the expansion's tasks may start, with the download
    /// of its marks; zero for the lexer.
    pub marks: Duration,
    pub kernels: Duration,
    pub download: Duration,
    /// Of the upload and the download: the page-locked memory locked for the call's
    /// copies. A later call over the same buffers locks none.
    pub locked: Duration,
    pub total: Duration,
}

/// A defect the lexer reports without stopping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LexWarning {
    /// A comment of the file is not closed; it ends with the file.
    UnterminatedComment { file: usize },
}

/// A lexing that left its tokens on the device: how many there are. The slab stays
/// the caller's.
#[derive(Debug)]
pub struct LexCount {
    pub tokens: u32,
    pub warnings: Vec<LexWarning>,
    pub timing: Timing,
}

#[derive(Debug)]
pub struct LexOutput {
    /// The tokens, in the page-locked memory the lexer copied them into; they stay
    /// readable until the output is dropped, and a lexing made while it is still
    /// alive takes a buffer of its own. Offsets in `tokens` are into `slab`.
    pub tokens: PinnedSlice<Token>,
    /// Offsets in `tokens` are into the slab the files were laid out in.
    pub slab: Slab,
    pub warnings: Vec<LexWarning>,
    pub timing: Timing,
}

/// Files laid out as the lexer reads them: one after another, each starting on a
/// chunk boundary and followed by at least one newline. No chunk spans two files, so
/// a line comment or a backslash at the end of a file ends there, and every file
/// starts in the normal state with line numbers from one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slab {
    pub bytes: Vec<u8>,
    /// Offset of each file's first byte, in order; the first is zero.
    pub starts: Vec<u32>,
}

impl Slab {
    /// Lays out `files` in the given order. A file is never empty of padding, so
    /// that the newline after it is always there.
    pub fn new(files: &[&[u8]]) -> Result<Self> {
        let mut slab = Self { bytes: Vec::new(), starts: Vec::new() };
        slab.relayout(files)?;
        Ok(slab)
    }

    /// Where each file starts in the layout of `files`, and the layout's length:
    /// each file padded with newlines to a chunk boundary.
    pub fn layout(files: &[&[u8]]) -> Result<(Vec<u32>, usize)> {
        let padded = |file: &[u8]| file.len() + LEX_CHUNK as usize - file.len() % LEX_CHUNK as usize;
        let total: usize = files.iter().map(|file| padded(file)).sum();
        if total > GpuLexer::max_input() {
            return Err(Error::InputTooLarge { len: total, limit: GpuLexer::max_input() });
        }
        let mut starts = Vec::with_capacity(files.len());
        let mut at = 0usize;
        for file in files {
            starts.push(at as u32);
            at += padded(file);
        }
        Ok((starts, total))
    }

    /// Lays the files out again in the buffer the slab already holds: where it is
    /// large enough, nothing is allocated, and the pages are already the slab's.
    /// Faulting fresh pages in is what laying out a large slab costs.
    pub fn relayout(&mut self, files: &[&[u8]]) -> Result<()> {
        let (starts, total) = Self::layout(files)?;
        self.bytes.clear();
        self.bytes.resize(total, b'\n');
        self.starts = starts;
        for (file, &start) in files.iter().zip(&self.starts) {
            self.bytes[start as usize..start as usize + file.len()].copy_from_slice(file);
        }
        Ok(())
    }

    /// The file that holds `offset`.
    pub fn file_of(&self, offset: u32) -> usize {
        self.starts.partition_point(|&start| start <= offset) - 1
    }
}

#[derive(Debug)]
pub struct BenchRun {
    /// The tokens of the last iteration, in the lexer's page-locked memory.
    pub tokens: PinnedSlice<Token>,
    /// Wall time of the kernel launches plus synchronisation, one per iteration.
    pub samples: Vec<Duration>,
    /// Wall-clock time (milliseconds since the Unix epoch) at the start of each
    /// iteration, so that a sample can be related to a GPU clock log taken beside it.
    pub wall_ms: Vec<u128>,
    /// Runs of the warm-up that preceded the timed iterations.
    pub warmup_iterations: u32,
    /// Driver-measured time of each kernel per iteration, in [`KERNEL_NAMES`] order.
    pub kernel_samples: Vec<[Duration; KERNEL_NAMES.len()]>,
    pub token_count: u32,
}

/// Receives the name of each stage of [`GpuLexer`] before the stage starts.
pub type StageHook = Box<dyn FnMut(&'static str) + Send>;

pub struct GpuLexer {
    context: Arc<Context>,
    kernels: Kernels,
    scratch: Scratch,
    token_capacity: u32,
    stage: Option<StageHook>,
    /// Chunk count of the input prepared last.
    chunks: u32,
    /// File count of the input prepared last.
    files: u32,
    /// Upper bound on the token buffer when a test needs to provoke an overflow.
    capacity_limit: Option<u32>,
    /// Events recorded after each launch while kernel timing is enabled.
    marks: Option<Vec<Event>>,
}

/// Intermediate arrays of the last run, as the kernels wrote them. Compare with
/// [`model_stages`](crate::model_stages) to locate a fault to one kernel.
#[derive(Debug)]
pub struct StageDiagnostics {
    pub chunk_func: Vec<u64>,
    /// `hearth_lex_scan_chunks`: composition of the chunk functions before each chunk
    /// in its block.
    pub chunk_func_prefix: Vec<u64>,
    pub block_func: Vec<u64>,
    pub block_func_prefix: Vec<u64>,
    pub chunk_newlines: Vec<u32>,
    pub chunk_safe: Vec<u32>,
    pub chunk_safe_prefix: Vec<u32>,
    /// `hearth_lex_safe_blocks`: whether the token after each chunk's safe point
    /// starts a line.
    pub chunk_first: Vec<u32>,
    /// `hearth_lex_count_tokens`: where each chunk's region starts.
    pub chunk_region_start: Vec<u32>,
    pub chunk_tokens: Vec<u32>,
    pub block_safe_max: Vec<u32>,
    pub block_safe_prefix: Vec<u32>,
    /// `hearth_lex_safe_blocks`: the line-start effect of every earlier block.
    pub block_first: Vec<u32>,
    pub block_tokens: Vec<u32>,
    pub block_token_prefix: Vec<u32>,
    /// `hearth_lex_scan_counts`: the lexical state after each file's last byte.
    pub file_exit: Vec<u32>,
    /// `token_count` and `status` after the last synchronised kernel.
    pub counters: [u32; 2],
}

impl GpuLexer {
    pub fn new(context: &Arc<Context>, module: &Arc<Module>) -> Result<Self> {
        Ok(Self {
            context: Arc::clone(context),
            kernels: Kernels::load(module)?,
            scratch: Scratch::new(context)?,
            token_capacity: 0,
            stage: None,
            chunks: 0,
            files: 1,
            marks: None,
            capacity_limit: None,
        })
    }

    /// Caps the token buffer at `capacity` tokens, so that a larger input reports an
    /// overflow. Used by tests of the overflow path.
    pub fn set_token_capacity_limit(&mut self, capacity: u32) {
        self.capacity_limit = Some(capacity);
    }

    /// Removes the limit set by [`Self::set_token_capacity_limit`].
    pub fn clear_token_capacity_limit(&mut self) {
        self.capacity_limit = None;
    }

    /// Times each probe kernel on `src` `iterations` times, after a complete counting
    /// pass so that the regions are known. Returns the samples per probe in
    /// [`PROBE_NAMES`] order.
    pub fn probe(&mut self, src: &[u8], iterations: u32, warmup: Duration) -> Result<Vec<Vec<Duration>>> {
        let len = self.prepare(&Slab::new(&[src])?)?;
        self.run_count(len)?;
        self.warm_up(len, warmup)?;
        let slots = self.chunks as usize * 16;
        let buffer = self.context.alloc::<Token>(slots)?;
        let params = LexParams { tokens: buffer.as_ptr(), ..self.count_params(len) };
        let mut results = Vec::new();
        for function in &self.kernels.probes {
            let mut samples = Vec::with_capacity(iterations as usize);
            for _ in 0..iterations {
                let start = self.context.event()?;
                let end = self.context.event()?;
                start.record()?;
                unsafe { function.launch(self.chunks.div_ceil(LEX_BLOCK).max(1), LEX_BLOCK, 0, &params)? };
                end.record()?;
                end.synchronize()?;
                samples.push(end.elapsed_since(&start)?);
            }
            results.push(samples);
        }
        Ok(results)
    }

    /// The tokens of the input lexed last, as they lie on the device; the first as
    /// many as the output holds are the tokens. Valid until the next call to `lex`,
    /// `lex_slab`, `bench` or `bench_slab`; the caller must not write through it.
    pub fn device_tokens(&self) -> *const Token {
        self.scratch.tokens.as_ptr()
    }

    /// The source of the input prepared last, as it lies on the device. Valid as long
    /// as [`Self::device_tokens`].
    pub fn device_source(&self) -> *const u8 {
        self.scratch.source.as_ptr()
    }

    /// The first byte of every file of the input prepared last, as it lies on the
    /// device. Valid as long as [`Self::device_tokens`].
    pub fn device_file_starts(&self) -> *const u32 {
        self.scratch.file_starts.as_ptr()
    }

    /// Downloads the arrays of the input prepared last. The last launch must have
    /// completed.
    pub fn diagnostics(&self) -> Result<StageDiagnostics> {
        let blocks = LexParams::block_count(self.chunks) as usize;
        let chunks = self.chunks as usize;
        let mut chunk_func = vec![0; chunks];
        let mut chunk_func_prefix = vec![0; chunks];
        let mut block_func = vec![0; blocks];
        let mut block_func_prefix = vec![0; blocks];
        let mut chunk_newlines = vec![0; chunks];
        let mut chunk_safe = vec![0; chunks];
        let mut chunk_safe_prefix = vec![0; chunks];
        let mut chunk_first = vec![0; chunks];
        let mut chunk_region_start = vec![0; chunks];
        let mut chunk_tokens = vec![0; chunks];
        let mut block_safe_max = vec![0; blocks];
        let mut block_safe_prefix = vec![0; blocks];
        let mut block_first = vec![0; blocks];
        let mut block_tokens = vec![0; blocks];
        let mut block_token_prefix = vec![0; blocks];
        let mut file_exit = vec![0; self.files as usize];
        let mut counters = [0; 2];
        self.scratch.file_exit.download_prefix(&mut file_exit)?;
        self.scratch.chunk_func.download_prefix(&mut chunk_func)?;
        self.scratch.chunk_func_prefix.download_prefix(&mut chunk_func_prefix)?;
        self.scratch.block_func.download_prefix(&mut block_func)?;
        self.scratch.block_func_prefix.download_prefix(&mut block_func_prefix)?;
        self.scratch.chunk_newlines.download_prefix(&mut chunk_newlines)?;
        self.scratch.chunk_safe.download_prefix(&mut chunk_safe)?;
        self.scratch.chunk_safe_prefix.download_prefix(&mut chunk_safe_prefix)?;
        self.scratch.chunk_first.download_prefix(&mut chunk_first)?;
        self.scratch.chunk_tokens.download_prefix(&mut chunk_tokens)?;
        self.scratch.chunk_region_start.download_prefix(&mut chunk_region_start)?;
        self.scratch.block_safe_max.download_prefix(&mut block_safe_max)?;
        self.scratch.block_safe_prefix.download_prefix(&mut block_safe_prefix)?;
        self.scratch.block_first.download_prefix(&mut block_first)?;
        self.scratch.block_tokens.download_prefix(&mut block_tokens)?;
        self.scratch.block_token_prefix.download_prefix(&mut block_token_prefix)?;
        self.scratch.counters.download(&mut counters)?;
        Ok(StageDiagnostics {
            chunk_func,
            chunk_func_prefix,
            block_func,
            block_func_prefix,
            chunk_newlines,
            chunk_safe,
            chunk_safe_prefix,
            chunk_first,
            chunk_region_start,
            chunk_tokens,
            block_safe_max,
            block_safe_prefix,
            block_first,
            block_tokens,
            block_token_prefix,
            file_exit,
            counters,
        })
    }

    /// Installs `hook`, which is then called with a stage name before every upload,
    /// kernel launch, download and allocation. Tools use it to report progress and to
    /// bound the time a stage may take.
    pub fn set_stage_hook(&mut self, hook: impl FnMut(&'static str) + Send + 'static) {
        self.stage = Some(Box::new(hook));
    }

    fn stage(&mut self, name: &'static str) {
        report(&mut self.stage, name);
    }

    /// Largest input the lexer accepts.
    pub const fn max_input() -> usize {
        (u32::MAX - LEX_CHUNK) as usize
    }

    /// Tokenizes `src` once, synchronising between the counting and emitting kernels
    /// so that the token buffer is sized exactly.
    pub fn lex(&mut self, src: &[u8]) -> Result<LexOutput> {
        self.lex_slab(&Slab::new(&[src])?)
    }

    /// Tokenizes the files, laid out as one slab, in one run of the kernels.
    pub fn lex_slab(&mut self, slab: &Slab) -> Result<LexOutput> {
        let LexCount { tokens, warnings, timing } = self.lex_slab_counted(slab)?;
        let download_start = Instant::now();
        self.stage("download tokens");
        let tokens = self.download_tokens(tokens)?;
        let mut timing = timing;
        timing.download += download_start.elapsed();
        timing.locked += self.scratch.host_tokens.locked();
        timing.total += download_start.elapsed();
        Ok(LexOutput { tokens, slab: slab.clone(), warnings, timing })
    }

    /// Tokenizes the files as [`Self::lex_slab`] does, leaving the tokens on the
    /// device: how many there are is all a later pass needs from the host. The
    /// tokens stay readable on the device until the next lexing.
    pub fn lex_slab_counted(&mut self, slab: &Slab) -> Result<LexCount> {
        let start = Instant::now();
        self.stage("prepare");
        let len = self.prepare(slab)?;
        self.count_and_emit(len, start, start.elapsed())
    }

    /// As [`Self::lex_slab_counted`], with the files laid out in `staging` instead of
    /// in a [`Slab`]: each is written at its start in the page-locked buffer, the
    /// newlines of its padding around it, and the whole is uploaded from there. The
    /// host copies each byte once; a slab copies it twice, once into itself and once
    /// into the buffer.
    pub fn lex_laid_out_counted(
        &mut self,
        files: &[&[u8]],
        staging: &Staging<u8>,
        starts: &[u32],
        total: usize,
    ) -> Result<LexCount> {
        let start = Instant::now();
        self.stage("prepare");
        let len = self.prepare_sized(total, starts)?;
        if len != 0 {
            let mut parts = Vec::with_capacity(files.len());
            for (file, &at) in files.iter().zip(starts) {
                parts.push((*file, at as usize));
            }
            staging.upload_parts(&self.context, b'\n', total, &parts, &self.scratch.source)?;
        }
        self.count_and_emit(len, start, start.elapsed())
    }

    /// The kernels of a lexing over an input of `len` bytes the scratch is prepared
    /// for, with the timing the lexing reports.
    fn count_and_emit(&mut self, len: u32, start: Instant, upload: Duration) -> Result<LexCount> {
        let kernel_start = Instant::now();
        self.run_count(len)?;
        self.stage("download counters");
        let mut counters = [0u32; 2];
        self.scratch.counters.download(&mut counters)?;
        self.stage("allocate tokens");
        self.scratch.ensure_tokens(&self.context, counters[0], self.capacity_limit)?;
        self.token_capacity = self
            .capacity_limit
            .map_or(self.scratch.tokens.len() as u32, |cap| (self.scratch.tokens.len() as u32).min(cap));
        self.run_emit(len)?;
        self.stage("synchronise");
        self.context.synchronize()?;
        let kernels = kernel_start.elapsed();

        let download_start = Instant::now();
        self.stage("download counters");
        let status = self.download_status()?;
        check_status(status, counters[0], self.token_capacity)?;
        let warnings = self.file_warnings()?;
        let download = download_start.elapsed();
        let total = start.elapsed();
        Ok(LexCount {
            tokens: counters[0],
            warnings,
            timing: Timing {
                upload,
                lex: Duration::ZERO,
                decode: Duration::ZERO,
                decode_kernels: Duration::ZERO,
                decode_download: Duration::ZERO,
                plan: Duration::ZERO,
                tables: Duration::ZERO,
                collected: Duration::ZERO,
                slab: Duration::ZERO,
                slab_copy: upload,
                lexed: Duration::ZERO,
                marks: Duration::ZERO,
                kernels,
                download,
                locked: self.scratch.host_source.locked(),
                total,
            },
        })
    }

    /// The files whose last lexical state is not the normal one.
    fn file_warnings(&self) -> Result<Vec<LexWarning>> {
        let mut states = vec![0u32; self.files as usize];
        self.scratch.file_exit.download_prefix(&mut states)?;
        Ok(states
            .iter()
            .enumerate()
            .filter(|(_, state)| hearth_abi::lex_state::BLOCK_COMMENT_FAMILY.contains(state))
            .map(|(file, _)| LexWarning::UnterminatedComment { file })
            .collect())
    }

    /// Loads the device with the stage for at least `warmup`, so that the timed
    /// iterations run in the sustained clock state rather than during the clock's
    /// ramp-up. Returns the number of runs.
    fn warm_up(&mut self, len: u32, warmup: Duration) -> Result<u32> {
        let started = Instant::now();
        let mut runs = 0;
        loop {
            self.run_count(len)?;
            self.run_emit(len)?;
            self.context.synchronize()?;
            runs += 1;
            if started.elapsed() >= warmup {
                return Ok(runs);
            }
        }
    }

    /// Runs the stage `iterations` times over `src` with warm scratch buffers and
    /// returns the kernel time of every iteration together with the final token
    /// stream. The first run sizes the token buffer, a warm-up of `warmup` brings the
    /// device into its sustained state, and the timed iterations reuse the buffers.
    pub fn bench(&mut self, src: &[u8], iterations: u32, warmup: Duration) -> Result<BenchRun> {
        self.bench_slab(&Slab::new(&[src])?, iterations, warmup)
    }

    /// As [`Self::bench`], over the files laid out as one slab.
    pub fn bench_slab(&mut self, slab: &Slab, iterations: u32, warmup: Duration) -> Result<BenchRun> {
        let len = self.prepare(slab)?;
        self.run_count(len)?;
        let mut counters = [0u32; 2];
        self.scratch.counters.download(&mut counters)?;
        self.scratch.ensure_tokens(&self.context, counters[0], self.capacity_limit)?;
        self.token_capacity = self
            .capacity_limit
            .map_or(self.scratch.tokens.len() as u32, |cap| (self.scratch.tokens.len() as u32).min(cap));

        let warmup_iterations = self.warm_up(len, warmup)?;
        let mut samples = Vec::with_capacity(iterations as usize);
        let mut wall_ms = Vec::with_capacity(iterations as usize);
        let mut kernel_samples = Vec::with_capacity(iterations as usize);
        self.marks = Some(Vec::new());
        for _ in 0..iterations {
            self.scratch.counters.upload(&[0u32; 2])?;
            self.context.synchronize()?;
            if let Some(marks) = &mut self.marks {
                marks.clear();
            }
            let first = self.context.event()?;
            first.record()?;
            let start = Instant::now();
            wall_ms.push(epoch_millis()?);
            self.run_count(len)?;
            self.run_emit(len)?;
            self.context.synchronize()?;
            samples.push(start.elapsed());
            let marks = self.marks.as_deref().unwrap_or_default();
            let mut row = [Duration::ZERO; KERNEL_NAMES.len()];
            let mut previous = &first;
            for (slot, mark) in marks.iter().enumerate() {
                row[slot] = mark.elapsed_since(previous)?;
                previous = mark;
            }
            kernel_samples.push(row);
        }
        self.marks = None;
        self.scratch.counters.download(&mut counters)?;
        let status = self.download_status()?;
        let tokens = self.download_tokens(counters[0])?;
        check_status(status, counters[0], self.token_capacity)?;
        Ok(BenchRun { tokens, samples, wall_ms, warmup_iterations, kernel_samples, token_count: counters[0] })
    }

    fn prepare(&mut self, slab: &Slab) -> Result<u32> {
        let len = self.prepare_sized(slab.bytes.len(), &slab.starts)?;
        if len != 0 {
            self.scratch.host_source.upload_from(&self.context, &slab.bytes, &self.scratch.source)?;
        }
        Ok(len)
    }

    /// Sizes the scratch for an input of `len` bytes in `starts.len()` files and
    /// resets its counters: what a lexing needs before its source is uploaded.
    fn prepare_sized(&mut self, len: usize, starts: &[u32]) -> Result<u32> {
        if len > Self::max_input() {
            return Err(Error::InputTooLarge { len, limit: Self::max_input() });
        }
        let len = len as u32;
        let chunks = len.div_ceil(LEX_CHUNK);
        let blocks = LexParams::block_count(chunks);
        self.scratch.ensure(&self.context, len as usize, chunks.max(1), blocks.max(1), starts.len())?;
        self.scratch.counters.upload(&[0u32; 2])?;
        self.scratch.file_starts.upload_prefix(starts)?;
        self.files = starts.len() as u32;
        Ok(len)
    }

    /// Parameters for the counting kernels. They only report the total, so nothing is
    /// limited during counting; the capacity applies when tokens are written.
    fn count_params(&self, len: u32) -> LexParams {
        let chunks = len.div_ceil(LEX_CHUNK);
        self.scratch.params(len, u32::MAX, chunks, self.files)
    }

    fn emit_params(&self, len: u32) -> LexParams {
        let chunks = len.div_ceil(LEX_CHUNK);
        self.scratch.params(len, self.token_capacity, chunks, self.files)
    }

    /// Kernels up to and including the token count.
    fn run_count(&mut self, len: u32) -> Result<()> {
        let blocks = LexParams::block_count(len.div_ceil(LEX_CHUNK));
        if blocks == 0 {
            return Ok(());
        }
        let params = self.count_params(len);
        self.chunks = len.div_ceil(LEX_CHUNK).max(1);
        let GpuLexer { kernels, stage, marks, context, .. } = self;
        let launches = [
            Launch { function: &kernels.scan_chunks, stage: "scan_chunks", grid: blocks },
            Launch { function: &kernels.scan_blocks, stage: "scan_blocks", grid: 1 },
            Launch { function: &kernels.safe_points, stage: "safe_points", grid: blocks },
            Launch { function: &kernels.safe_blocks, stage: "safe_blocks", grid: 1 },
            Launch { function: &kernels.count_tokens, stage: "count_tokens", grid: blocks },
            Launch { function: &kernels.scan_counts, stage: "scan_counts", grid: 1 },
        ];
        for launch in launches {
            fire(context, marks, stage, launch, &params)?;
        }
        Ok(())
    }

    fn run_emit(&mut self, len: u32) -> Result<()> {
        let blocks = LexParams::block_count(len.div_ceil(LEX_CHUNK));
        if blocks == 0 {
            return Ok(());
        }
        let params = self.emit_params(len);
        let GpuLexer { kernels, stage, marks, context, .. } = self;
        fire(
            context,
            marks,
            stage,
            Launch { function: &kernels.emit_tokens, stage: "emit_tokens", grid: blocks },
            &params,
        )?;
        Ok(())
    }

    /// Downloads at most as many tokens as the buffer holds; when the buffer is too
    /// small the status carries the overflow and the caller reports it.
    /// Downloads the tokens of the last lexing: `count` of them, as far as the
    /// buffer holds.
    /// The tokens of the input lexed last, as one transfer from the device into the
    /// lexer's page-locked memory: at most `count`, which the status check has made
    /// the token count.
    fn download_tokens(&self, count: u32) -> Result<PinnedSlice<Token>> {
        let available = self.scratch.tokens.len().min(count as usize);
        Ok(self.scratch.host_tokens.receive(&self.context, &self.scratch.tokens, available)?)
    }

    /// The status word of the last lexing's kernels.
    fn download_status(&self) -> Result<u32> {
        let mut counters = [0u32; 2];
        self.scratch.counters.download(&mut counters)?;
        Ok(counters[1])
    }
}

/// One kernel launch of the stage sequence.
struct Launch<'a> {
    function: &'a Function,
    stage: &'static str,
    grid: u32,
}

/// Reports the stage, launches, and records a timing mark when kernel timing is on.
fn fire(
    context: &Arc<Context>,
    marks: &mut Option<Vec<Event>>,
    hook: &mut Option<StageHook>,
    launch: Launch<'_>,
    params: &LexParams,
) -> Result<()> {
    report(hook, launch.stage);
    unsafe { launch.function.launch(launch.grid, LEX_BLOCK, 0, params)? };
    if let Some(marks) = marks {
        let mark = context.event()?;
        mark.record()?;
        marks.push(mark);
    }
    Ok(())
}

fn report(stage: &mut Option<StageHook>, name: &'static str) {
    if let Some(hook) = stage.as_mut() {
        hook(name);
    }
}

/// First position at which the two token streams differ, if any.
pub fn first_mismatch<'a>(
    expected: &'a [Token],
    actual: &'a [Token],
) -> Option<(usize, Option<&'a Token>, Option<&'a Token>)> {
    let index = expected
        .iter()
        .zip(actual)
        .position(|(e, a)| e != a)
        .or_else(|| (expected.len() != actual.len()).then_some(expected.len().min(actual.len())));
    index.map(|i| (i, expected.get(i), actual.get(i)))
}

#[cfg(test)]
mod tests {
    use super::{KERNEL_NAMES, KERNEL_SYMBOLS, PROBE_NAMES, PROBE_SYMBOLS, first_mismatch};
    use hearth_abi::{Token, TokenKind};

    fn token(off: u32, kind: TokenKind) -> Token {
        Token { off, len: 1, line: 1, kind, flags: 0 }
    }

    #[test]
    fn mismatch_reports_first_difference() {
        let a = [token(0, TokenKind::Int), token(1, TokenKind::Identifier)];
        let b = [token(0, TokenKind::Int), token(1, TokenKind::If)];
        let (index, expected, actual) = first_mismatch(&a, &b).expect("streams differ");
        assert_eq!(index, 1);
        assert_eq!(expected.map(|t| t.kind), Some(TokenKind::Identifier));
        assert_eq!(actual.map(|t| t.kind), Some(TokenKind::If));
    }

    #[test]
    fn equal_streams_match() {
        let a = [token(0, TokenKind::Int)];
        assert!(first_mismatch(&a, &a).is_none());
    }

    #[test]
    fn length_difference_is_a_mismatch() {
        let a = [token(0, TokenKind::Int)];
        assert!(first_mismatch(&a, &[]).is_some());
        assert!(first_mismatch(&[], &a).is_some());
    }

    #[test]
    fn reported_names_match_the_entry_symbols() {
        for (name, symbol) in KERNEL_NAMES.iter().zip(&KERNEL_SYMBOLS) {
            assert_eq!(symbol.to_str(), Ok(*name));
        }
        for (name, symbol) in PROBE_NAMES.iter().zip(&PROBE_SYMBOLS) {
            assert_eq!(symbol.to_str(), Ok(*name));
        }
    }
}
