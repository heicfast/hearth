//! The preprocessor's passes on the GPU. The first pass decodes the directives of a
//! translation unit's files (decision record `docs/adr/0005-preprocessor-structure.md`);
//! the kernels are in `crates/hearth-device/src/pp.rs`.

use std::sync::Arc;

use hearth_abi::pp::MAX_PARAMS;
use hearth_abi::pp::directive::DirectiveRecord;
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
}

impl Kernels {
    fn load(module: &Arc<Module>) -> hearth_gpu::Result<Self> {
        Ok(Self {
            mark: module.function(c"hearth_pp_mark_directives")?,
            scan_blocks: module.function(c"hearth_pp_scan_dir_blocks")?,
            decode: module.function(c"hearth_pp_decode_directives")?,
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
    dir_params: DeviceBuffer<hearth_abi::Token>,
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
            self.dir_params = context.alloc::<hearth_abi::Token>(slots.max(1))?;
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
