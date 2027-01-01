//! The preprocessor's passes on the GPU. The first pass decodes the directives of a
//! translation unit's files (decision record `docs/adr/0005-preprocessor-structure.md`);
//! the kernels are in `crates/hearth-device/src/pp.rs`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use hearth_abi::Token;
use hearth_abi::pp::MAX_PARAMS;
use hearth_abi::pp::directive::DirectiveRecord;
use hearth_abi::pp::expand::{NO_HIDE, PpToken, SPELLING_ARENA, name_hash};
use hearth_abi::pp::worker::{EventKind, EventRecord, NameEntry, SegmentRecord, Span, Task, WorkerResult, name_slot};
use hearth_gpu::{Context, DeviceBuffer, Function, Module};

use crate::lex::{Error, GpuLexer, Slab, Timing};

/// Entry names of the directive pass, in launch order.
pub const DECODE_KERNEL_NAMES: [&str; 3] =
    ["hearth_pp_mark_directives", "hearth_pp_scan_dir_blocks", "hearth_pp_decode_directives"];

const BLOCK: u32 = 256;

struct Kernels {
    mark: Function,
    scan_blocks: Function,
    decode: Function,
    expand: Function,
}

impl Kernels {
    fn load(module: &Arc<Module>) -> hearth_gpu::Result<Self> {
        Ok(Self {
            mark: module.function(c"hearth_pp_mark_directives")?,
            scan_blocks: module.function(c"hearth_pp_scan_dir_blocks")?,
            decode: module.function(c"hearth_pp_decode_directives")?,
            expand: module.function(c"hearth_pp_expand")?,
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
    /// The expansion workers' arrays, allocated with the first expansion.
    workers: Option<WorkerScratch>,
}

/// The directive pass over one slab.
#[derive(Debug)]
pub struct Decoded {
    pub slab: Slab,
    /// The unit's tokens, in slab order.
    pub tokens: Vec<hearth_abi::Token>,
    /// The directives, in source order, with token indices into `tokens`; a
    /// `#define`'s parameter names lie in `params` at `directive * MAX_PARAMS`.
    pub directives: Vec<DirectiveRecord>,
    pub params: Vec<hearth_abi::Token>,
    /// The first directive token indices as the kernels listed them, for diagnosis.
    pub hashes_head: Vec<u32>,
    /// The directives per block of tokens, for diagnosis.
    pub block_counts: Vec<u32>,
    pub timing: Timing,
}

impl GpuPreprocessor {
    pub fn new(context: &Arc<Context>, module: &Arc<Module>) -> Result<Self> {
        Ok(Self {
            context: Arc::clone(context),
            kernels: Kernels::load(module)?,
            scratch: Scratch::new(context)?,
            lexer: GpuLexer::new(context, module)?,
            workers: None,
        })
    }

    /// Lexes the files as one slab and decodes their directives.
    pub fn decode(&mut self, sources: &[&[u8]]) -> Result<Decoded> {
        let started = std::time::Instant::now();
        let lexed = self.lexer.lex_slab(&Slab::new(sources)?)?;
        let lex = started.elapsed();
        let tokens = lexed.tokens.len();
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
        let mut count = [0u32; 1];
        self.scratch.dir_count.download(&mut count)?;
        self.scratch.ensure_params(&self.context, count[0])?;
        params.dir_params = self.scratch.dir_params.as_ptr();
        unsafe { self.kernels.decode.launch(count[0].div_ceil(BLOCK).max(1), BLOCK, 0, &params)? };
        self.context.synchronize()?;
        let decode = decode_started.elapsed();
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
            slab: lexed.slab,
            tokens: lexed.tokens,
            directives,
            params: params_out,
            hashes_head,
            block_counts,
            timing: Timing {
                upload: lex,
                kernels: decode,
                download: download_started.elapsed(),
                total: started.elapsed(),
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

/// The expansion workers' view of the unit, built from the host walk's records.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct WorkerData {
    /// The spellings every worker reads: the builtins' names, then the file names
    /// and the names of `#line` mappings.
    pub shared: Vec<u8>,
    pub file_names: Vec<Span>,
    pub segments: Vec<SegmentRecord>,
    pub events: Vec<EventRecord>,
    /// The name table: `name_slots` entries with the slot of each name found by
    /// [`name_slot`] and linear probing.
    pub names: Vec<NameEntry>,
    /// The parameter names of every `#define`, as tokens; an event's `parameters`
    /// range lies after the unit's tokens.
    pub params: Vec<Token>,
    pub supported: Vec<u64>,
    /// One task per range of `range_len` tokens of every segment.
    pub tasks: Vec<Task>,
    pub base_file: Span,
    pub counter_name: u64,
    pub has_include_name: u64,
}

/// Builds the workers' data from the walk: `unit_tokens` is the number of tokens the
/// lexer produced for the unit's files in the walk's order, which is the index space
/// of the device; the walk's own indices count each file's parameter names too and
/// are moved into it.
fn worker_data(
    walk: &crate::pp::HostContext,
    unit_tokens: u32,
    range_len: u32,
    file_starts: &[u32],
) -> std::result::Result<WorkerData, ExpandError> {
    let mut data = WorkerData { shared: walk.arena()[..walk.shared_len() as usize].to_vec(), ..WorkerData::default() };
    let mut push = |bytes: &[u8]| {
        let span = Span { off: data.shared.len() as u32, len: bytes.len() as u32 };
        data.shared.extend_from_slice(bytes);
        span
    };
    data.file_names = walk.file_names().iter().map(|name| push(name.as_bytes())).collect();
    data.base_file = push(walk.base_file_name().as_bytes());
    data.segments = walk
        .segments()
        .iter()
        .map(|segment| {
            let (line_from, line_to, name) = match &segment.line_map {
                Some(map) => {
                    (map.from, map.to, map.name.as_ref().map_or(Span { off: 0, len: 0 }, |name| push(name.as_bytes())))
                }
                None => (u32::MAX, 0, Span { off: 0, len: 0 }),
            };
            SegmentRecord {
                tokens: [segment.tokens.start(), segment.tokens.start() + segment.tokens.len()],
                file: segment.file as u32,
                position: segment.position,
                depth: segment.depth,
                line_from,
                line_to,
                name: [name.off, name.len],
            }
        })
        .collect();
    // The walk's token indices include every earlier file's parameter names.
    let param_counts = walk.file_param_counts();
    let mut params_before = Vec::with_capacity(param_counts.len());
    let mut running = 0u32;
    for count in &param_counts {
        running += *count;
        params_before.push(running);
    }
    let to_unit = |index: u32| {
        let file = walk.file_starts_of(index);
        index - file.checked_sub(1).map_or(0, |previous| params_before[previous])
    };
    for event in walk.events() {
        let mut record = EventRecord {
            name: event.name,
            position: event.position,
            kind: EventKind::Undef as u8,
            function_like: 0,
            variadic: hearth_abi::pp::directive::VARIADIC_NONE,
            builtin: 0,
            name_token: NO_TOKEN,
            parameters: [0; 2],
            body: [0; 2],
        };
        if event.name == 0 {
            return Err(ExpandError::ZeroNameHash);
        }
        match event.kind {
            crate::pp::EventKind::Undef => {}
            crate::pp::EventKind::Define(macro_) => {
                // The walk's tokens count from their own file's start; the device's
                // slab holds every file, so the names move by the file's start there.
                let file = walk.file_starts_of(macro_.parameters.start());
                let first = data.params.len() as u32;
                data.params.extend(
                    walk.tokens()[macro_.parameters.start() as usize
                        ..(macro_.parameters.start() + macro_.parameters.len()) as usize]
                        .iter()
                        .map(|&token| Token { off: token.off + file_starts[file], ..token }),
                );
                record.kind = EventKind::Define as u8;
                record.function_like = u8::from(macro_.function_like);
                record.variadic = macro_.variadic.map_or(hearth_abi::pp::directive::VARIADIC_NONE, |index| index as u8);
                record.name_token = macro_.name;
                record.parameters = [unit_tokens + first, unit_tokens + first + macro_.parameters.len()];
                record.body = [to_unit(macro_.body.start()), to_unit(macro_.body.start() + macro_.body.len())];
            }
            crate::pp::EventKind::Builtin(macro_) => {
                record.kind = EventKind::Builtin as u8;
                record.function_like = u8::from(macro_.function_like);
                record.builtin = macro_.builtin.map_or(0, |builtin| builtin.code());
                record.name_token = macro_.name;
            }
        }
        data.events.push(record);
    }
    data.supported = walk.supported().to_vec();
    // The workers find a name's events through the table, so the events are grouped
    // by name, each group in position order.
    let mut order: Vec<(u64, u32)> =
        data.events.iter().enumerate().map(|(index, event)| (event.name, index as u32)).collect();
    order.sort_unstable();
    let grouped: Vec<EventRecord> = order.iter().map(|(_, index)| data.events[*index as usize]).collect();
    data.events = grouped;
    let mut groups: Vec<NameEntry> = Vec::new();
    for (index, (name, _)) in order.iter().enumerate() {
        match groups.last_mut() {
            Some(last) if last.name == *name => last.count += 1,
            _ => groups.push(NameEntry { name: *name, first: index as u32, count: 1 }),
        }
    }
    let name_slots = ((2 * groups.len()).max(1).next_power_of_two()) as u32;
    data.names = vec![NameEntry { name: 0, first: 0, count: 0 }; name_slots as usize];
    for group in groups {
        let mut slot = name_slot(group.name, name_slots);
        while data.names[slot as usize].name != 0 {
            slot = (slot + 1) % name_slots;
        }
        data.names[slot as usize] = group;
    }
    data.tasks = Vec::new();
    for (segment, record) in data.segments.iter().enumerate() {
        let (start, end) = (record.tokens[0], record.tokens[1]);
        let mut start = start;
        while start < end {
            let limit = (start / range_len + 1) * range_len;
            data.tasks.push(Task { segment: segment as u32, start, limit: limit.min(end) });
            start = limit.min(end);
        }
    }
    data.counter_name = name_hash(b"__COUNTER__");
    data.has_include_name = name_hash(b"__has_include");
    Ok(data)
}

/// A token of no spelling, for fields an event does not use and for the download
/// buffers of the workers' output.
pub const NO_TOKEN: PpToken = PpToken { off: 0, len: 0, line: 0, kind: 0, file: 0, hide: NO_HIDE, space: false };

/// Storage of one worker, in tokens and bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerCapacity {
    pub work: u32,
    pub output: u32,
    pub arguments: u32,
    pub hides: u32,
    pub arena: u32,
}

impl Default for WorkerCapacity {
    fn default() -> Self {
        Self { work: 8192, output: 16384, arguments: 8192, hides: 8192, arena: 64 * 1024 }
    }
}

/// The workers whose storage the device holds at once: the tasks run in waves of that
/// many, in the order the host lists them.
pub const WORKERS: usize = 256;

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
            self.buffer = context.alloc::<T>(len)?;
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
    events: Grown<EventRecord>,
    names: Grown<NameEntry>,
    params: Grown<Token>,
    supported: Grown<u64>,
    tasks: Grown<Task>,
    results: Grown<WorkerResult>,
    work: Grown<PpToken>,
    output: Grown<PpToken>,
    arguments: Grown<PpToken>,
    hides: Grown<u64>,
    arena: Grown<u8>,
}

impl WorkerScratch {
    fn new(context: &Arc<Context>, capacity: WorkerCapacity) -> hearth_gpu::Result<Self> {
        Ok(Self {
            capacity,
            shared: Grown::new(context)?,
            file_names: Grown::new(context)?,
            segments: Grown::new(context)?,
            events: Grown::new(context)?,
            names: Grown::new(context)?,
            params: Grown::new(context)?,
            supported: Grown::new(context)?,
            tasks: Grown::new(context)?,
            results: Grown::new(context)?,
            work: Grown::new(context)?,
            output: Grown::new(context)?,
            arguments: Grown::new(context)?,
            hides: Grown::new(context)?,
            arena: Grown::new(context)?,
        })
    }

    fn ensure_workers(&mut self, context: &Arc<Context>, workers: usize) -> hearth_gpu::Result<()> {
        let c = self.capacity;
        self.work.ensure(context, workers * c.work as usize)?;
        self.output.ensure(context, workers * c.output as usize)?;
        self.arguments.ensure(context, workers * c.arguments as usize)?;
        self.hides.ensure(context, workers * 2 * c.hides as usize)?;
        self.arena.ensure(context, workers * (c.arena as usize + 16))?;
        self.tasks.ensure(context, workers)?;
        self.results.ensure(context, workers)?;
        Ok(())
    }
}

/// What became of one task's run.
#[derive(Debug, Clone)]
struct Run {
    /// The start the task was run from: its own, or where the worker before it
    /// stopped reading.
    start: u32,
    consumed: u32,
    tokens: Vec<PpToken>,
    arena: Vec<u8>,
}

/// One accepted task's output with the spellings its tokens refer to.
#[derive(Debug, Clone)]
pub struct TaskOutput {
    pub tokens: Vec<PpToken>,
    /// The worker's arena: a token of the spelling arena with an offset at or past
    /// the shared spellings' length reads from here.
    pub arena: Vec<u8>,
}

/// The device workers' expansion of a unit.
#[derive(Debug)]
pub struct DeviceExpansion {
    /// Per segment, its accepted tasks in order.
    pub segments: Vec<Vec<TaskOutput>>,
    /// The shared spellings the workers read.
    pub shared: Vec<u8>,
    /// How many waves of tasks ran.
    pub rounds: usize,
    pub timing: Timing,
}

/// Why the device workers did not finish a unit.
#[derive(Debug, thiserror::Error)]
pub enum ExpandError {
    #[error("the worker of task {task} (segment {segment}, tokens {start}..{limit}) stopped with status {status:#x}")]
    WorkerStopped { task: usize, segment: u32, start: u32, limit: u32, status: u32 },
    #[error("the tasks did not settle after {rounds} waves")]
    NotSettled { rounds: usize },
    #[error("a task's range has no tokens")]
    EmptyRange,
    /// The name table marks free slots by a zero hash, so a name hashing to zero
    /// would vanish from it; the lookup is changed rather than the unit.
    #[error("a macro name hashed to zero, which the name table reserves for free slots")]
    ZeroNameHash,
    #[error(transparent)]
    Lex(#[from] crate::lex::Error),
    #[error(transparent)]
    Gpu(#[from] hearth_gpu::Error),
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
        let decoded = self.decode(&sources)?;
        let data = worker_data(walk, decoded.tokens.len() as u32, range_len, &decoded.slab.starts)?;
        let context = Arc::clone(&self.context);
        let scratch = match &mut self.workers {
            Some(scratch) => scratch,
            slot @ None => slot.insert(WorkerScratch::new(&context, WorkerCapacity::default())?),
        };
        let (params, capacity) = {
            scratch.shared.upload(&context, &data.shared)?;
            scratch.file_names.upload(&context, &data.file_names)?;
            scratch.segments.upload(&context, &data.segments)?;
            scratch.events.upload(&context, &data.events)?;
            scratch.names.upload(&context, &data.names)?;
            scratch.params.upload(&context, &data.params)?;
            scratch.supported.upload(&context, &data.supported)?;
            scratch.ensure_workers(&context, WORKERS)?;
            (
                hearth_abi::pp::worker::WorkerParams {
                    src: self.lexer.device_source(),
                    tokens: self.lexer.device_tokens(),
                    token_count: decoded.tokens.len() as u32,
                    params: scratch.params.as_ptr(),
                    params_count: data.params.len() as u32,
                    file_starts: self.lexer.device_file_starts(),
                    file_count: sources.len() as u32,
                    file_names: scratch.file_names.as_ptr(),
                    shared: scratch.shared.as_ptr(),
                    shared_len: data.shared.len() as u32,
                    supported: scratch.supported.as_ptr(),
                    supported_count: data.supported.len() as u32,
                    segments: scratch.segments.as_ptr(),
                    events: scratch.events.as_ptr(),
                    names: scratch.names.as_ptr(),
                    name_slots: data.names.len() as u32,
                    base_file: data.base_file,
                    tasks: scratch.tasks.as_ptr(),
                    task_count: 0,
                    results: scratch.results.as_ptr(),
                    work: scratch.work.as_ptr(),
                    output: scratch.output.as_ptr(),
                    arguments: scratch.arguments.as_ptr(),
                    hides: scratch.hides.as_ptr(),
                    arena: scratch.arena.as_ptr(),
                    work_capacity: scratch.capacity.work,
                    output_capacity: scratch.capacity.output,
                    arguments_capacity: scratch.capacity.arguments,
                    hides_capacity: scratch.capacity.hides,
                    arena_capacity: scratch.capacity.arena,
                    counter_name: data.counter_name,
                    has_include_name: data.has_include_name,
                },
                scratch.capacity,
            )
        };
        let uploaded = started.elapsed();
        let mut kernels = Duration::ZERO;
        let mut downloads = Duration::ZERO;
        let kernel = &self.kernels.expand;
        let mut runs: Vec<Option<Run>> = vec![None; data.tasks.len()];
        let mut pending: Vec<(usize, Task)> =
            data.tasks.iter().enumerate().map(|(index, &task)| (index, task)).collect();
        let mut rounds = 0;
        while !pending.is_empty() {
            rounds += 1;
            if rounds > MAX_ROUNDS {
                return Err(ExpandError::NotSettled { rounds });
            }
            for chunk in pending.chunks(WORKERS) {
                let tasks: Vec<Task> = chunk.iter().map(|(_, task)| *task).collect();
                scratch.tasks.upload(&context, &tasks)?;
                let mut params = params;
                params.task_count = tasks.len() as u32;
                let launched = Instant::now();
                unsafe { kernel.launch(tasks.len().div_ceil(BLOCK as usize).max(1) as u32, BLOCK, 0, &params)? };
                self.context.synchronize()?;
                kernels += launched.elapsed();
                let downloading = Instant::now();
                let mut results = vec![WorkerResult::PENDING; tasks.len()];
                scratch.results.buffer.download_prefix(&mut results)?;
                for (slot, ((index, task), result)) in chunk.iter().zip(&results).enumerate() {
                    if result.status != 0 {
                        return Err(ExpandError::WorkerStopped {
                            task: *index,
                            segment: task.segment,
                            start: task.start,
                            limit: task.limit,
                            status: result.status,
                        });
                    }
                    let mut tokens = vec![NO_TOKEN; result.output as usize];
                    scratch.output.buffer.download_prefix_at(&mut tokens, slot * capacity.output as usize)?;
                    let mut arena = vec![0u8; result.arena as usize];
                    scratch.arena.buffer.download_prefix_at(&mut arena, slot * (capacity.arena as usize + 16))?;
                    runs[*index] = Some(Run { start: task.start, consumed: result.consumed, tokens, arena });
                }
                downloads += downloading.elapsed();
            }
            pending = unsettled(&data, &runs);
        }
        let segments = accepted(&data, &runs);
        Ok(DeviceExpansion {
            segments,
            shared: data.shared,
            rounds,
            timing: Timing { upload: uploaded, kernels, download: downloads, total: started.elapsed() },
        })
    }
}

/// Waves after which the tasks are declared unsettled. A unit settles in as many waves
/// as a chain of invocations crosses task boundaries, far below this for any range.
const MAX_ROUNDS: usize = 1000;

/// The tasks whose run does not stand after a wave, each with the start it must be
/// run from. A task's run stands when it started where the accepted task before it
/// stopped reading; a task the reading passed over entirely produces nothing; and
/// the tasks after the first unsettled one of a segment wait for its run.
fn unsettled(data: &WorkerData, runs: &[Option<Run>]) -> Vec<(usize, Task)> {
    let mut pending = Vec::new();
    for (segment, record) in data.segments.iter().enumerate() {
        let mut expected = record.tokens[0];
        for (index, task) in data.tasks.iter().enumerate().filter(|(_, task)| task.segment as usize == segment) {
            if expected >= task.limit {
                continue;
            }
            match &runs[index] {
                Some(run) if run.start == expected => expected = run.consumed,
                _ => {
                    pending.push((index, Task { start: expected, ..*task }));
                    break;
                }
            }
        }
    }
    pending
}

/// The accepted tasks' outputs, segment by segment, in order. A task that ran but
/// was passed over has no output in `runs`, as one that never stood.
fn accepted(data: &WorkerData, runs: &[Option<Run>]) -> Vec<Vec<TaskOutput>> {
    let mut segments = vec![Vec::new(); data.segments.len()];
    for (index, run) in runs.iter().enumerate() {
        if let Some(run) = run {
            segments[data.tasks[index].segment as usize]
                .push(TaskOutput { tokens: run.tokens.clone(), arena: run.arena.clone() });
        }
    }
    segments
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

/// The spelling of an expansion's token: from the spelling arena, whose first
/// `shared.len()` bytes are shared and whose rest lies in `arena`, or from the file.
fn spelling_of(token: PpToken, slabs: &[Vec<u8>], shared: &[u8], arena: &[u8]) -> Vec<u8> {
    if token.file == SPELLING_ARENA {
        let start = token.off as usize;
        let (bytes, start) = if start < shared.len() { (shared, start) } else { (arena, start - shared.len()) };
        return bytes[start..start + token.len as usize].to_vec();
    }
    crate::pp::spelling_bytes(&slabs[token.file as usize], token.off, token.len)
}

fn shape(token: PpToken, spelling: Vec<u8>) -> Shape {
    Shape { kind: token.kind, spelling, line: token.line, file: token.file, space: token.space }
}

/// The shapes of the device expansion, segment by segment and task by task.
pub fn device_shapes(expansion: &DeviceExpansion, slabs: &[Vec<u8>]) -> Vec<Shape> {
    let shared = &expansion.shared[..];
    expansion
        .segments
        .iter()
        .flatten()
        .flat_map(|task| {
            task.tokens.iter().map(move |&token| shape(token, spelling_of(token, slabs, shared, &task.arena)))
        })
        .collect()
}

/// The shapes of the walk's output; the walk's arena begins with the shared spellings.
pub fn walk_shapes(output: &[PpToken], arena: &[u8], shared_len: u32, slabs: &[Vec<u8>]) -> Vec<Shape> {
    let shared = &arena[..shared_len as usize];
    output.iter().map(|&token| shape(token, spelling_of(token, slabs, shared, arena))).collect()
}
