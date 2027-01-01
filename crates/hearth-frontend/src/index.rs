//! Stage 3, the structural index of a preprocessed translation unit: the host's model
//! of it, the device's kernels over the same tokens, and the comparison of the two.
//! The rules are in `hearth_abi::index`.

use std::ffi::CStr;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use hearth_abi::TokenKind;
use hearth_abi::index::{
    Declaration, INDEX_BAD_DECLARATION, INDEX_TOO_DEEP, INDEX_UNMATCHED_CLOSE, INDEX_UNMATCHED_OPEN, IndexParams,
    NO_TOKEN,
};
use hearth_abi::pp::expand::PpToken;
use hearth_gpu::{Context, DeviceBuffer, Function, Module};

/// The threads of a block of the index's kernels; the device's `index::BLOCK`.
pub const BLOCK: u32 = 256;

/// The kernels of the index, in the order [`GpuIndexer::index`] launches them.
pub const KERNELS: [&CStr; 11] = [
    c"hearth_index_scan",
    c"hearth_index_blocks",
    c"hearth_index_place",
    c"hearth_index_candidate_blocks",
    c"hearth_index_candidates",
    c"hearth_index_starts",
    c"hearth_index_declarations",
    c"hearth_index_open_table",
    c"hearth_index_braces",
    c"hearth_index_unmatched",
    c"hearth_index_bodies",
];

/// An index of a unit's tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Index {
    /// Per token: the nesting before it.
    pub depth: Vec<u32>,
    /// Per token: the partner of a brace, else [`NO_TOKEN`].
    pub partner: Vec<u32>,
    /// The external declarations in order.
    pub declarations: Vec<Declaration>,
    /// The errors found, as the `INDEX_` flags; zero for a unit the index accounts for.
    pub status: u32,
}

impl Index {
    /// The names of the flags in `status`.
    pub fn errors(status: u32) -> Vec<&'static str> {
        let mut names = Vec::new();
        for (flag, name) in [
            (INDEX_UNMATCHED_CLOSE, "a `}` without a `{`"),
            (INDEX_UNMATCHED_OPEN, "a `{` without a `}`"),
            (INDEX_TOO_DEEP, "braces nested deeper than the index resolves"),
            (INDEX_BAD_DECLARATION, "tokens outside every declaration"),
        ] {
            if status & flag != 0 {
                names.push(name);
            }
        }
        names
    }
}

fn kind_of(tokens: &[PpToken], at: u32) -> TokenKind {
    TokenKind::from_raw(tokens[at as usize].kind).unwrap_or(TokenKind::Identifier)
}

/// Whether what follows the candidate `at` can begin an external declaration, or is
/// nothing, past any attribute list or assembler name: then a `}` ends the
/// declaration it closes. A `;` after it ends the declaration itself.
fn followed_by_declaration(tokens: &[PpToken], at: u32) -> bool {
    let count = tokens.len() as u32;
    let mut after = at + 1;
    while after + 1 < count
        && kind_of(tokens, after) == TokenKind::Identifier
        && kind_of(tokens, after + 1) == TokenKind::LParen
    {
        let mut level = 0u32;
        while after < count {
            match kind_of(tokens, after) {
                TokenKind::LParen => level += 1,
                TokenKind::RParen => {
                    level -= 1;
                    if level == 0 {
                        break;
                    }
                }
                _ => {}
            }
            after += 1;
        }
        after += 1;
    }
    if after >= count {
        return true;
    }
    match kind_of(tokens, after) {
        TokenKind::Identifier => {
            after + 1 < count
                && !matches!(
                    kind_of(tokens, after + 1),
                    TokenKind::Semicolon
                        | TokenKind::Comma
                        | TokenKind::Assign
                        | TokenKind::LBracket
                        | TokenKind::Colon
                )
        }
        TokenKind::Semicolon
        | TokenKind::Comma
        | TokenKind::Assign
        | TokenKind::Star
        | TokenKind::LBracket
        | TokenKind::LParen
        | TokenKind::RParen
        | TokenKind::LBrace
        | TokenKind::RBrace => false,
        _ => true,
    }
}

/// The host's model of the index: one pass with a stack of open braces, the
/// candidates noted as it goes, and the declarations cut at the candidates that
/// close one.
pub fn model(tokens: &[PpToken]) -> Index {
    let count = tokens.len() as u32;
    let mut out = Index {
        depth: vec![0; count as usize],
        partner: vec![NO_TOKEN; count as usize],
        declarations: Vec::new(),
        status: 0,
    };
    let (mut open, mut candidates) = (Vec::<u32>::new(), Vec::<u32>::new());
    for at in 0..count {
        out.depth[at as usize] = open.len() as u32;
        match kind_of(tokens, at) {
            TokenKind::LBrace => {
                if open.len() >= hearth_abi::index::MAX_NESTING as usize {
                    out.status |= INDEX_TOO_DEEP;
                }
                open.push(at);
            }
            TokenKind::RBrace => match open.pop() {
                Some(opener) => {
                    out.partner[at as usize] = opener;
                    out.partner[opener as usize] = at;
                }
                None => out.status |= INDEX_UNMATCHED_CLOSE,
            },
            _ => {}
        }
        if hearth_abi::index::candidate_end(kind_of(tokens, at), out.depth[at as usize]) {
            candidates.push(at);
        }
    }
    if !open.is_empty() {
        out.status |= INDEX_UNMATCHED_OPEN;
    }
    let closes = |at: u32| match kind_of(tokens, at) {
        TokenKind::Semicolon => true,
        TokenKind::RBrace => followed_by_declaration(tokens, at),
        _ => false,
    };
    let mut start = 0u32;
    for &at in &candidates {
        if !closes(at) {
            continue;
        }
        if !(kind_of(tokens, at) == TokenKind::Semicolon && at == start) {
            let body = hearth_abi::index::function_body(start, at + 1, |at| kind_of(tokens, at));
            out.declarations.push(Declaration { start, end: at + 1, body });
        }
        start = at + 1;
    }
    if start < count {
        out.status |= INDEX_BAD_DECLARATION;
    }
    out
}

/// Differences between the device's index and the model's, at most a few of each kind.
pub fn differences(device: &Index, model: &Index) -> Vec<String> {
    let mut found = Vec::new();
    if device.status != model.status {
        found.push(format!(
            "status {:?} against the model's {:?}",
            Index::errors(device.status),
            Index::errors(model.status)
        ));
    }
    if device.depth.len() != model.depth.len() {
        found.push(format!("{} tokens against the model's {}", device.depth.len(), model.depth.len()));
        return found;
    }
    for (name, mine, wanted) in [("nesting", &device.depth, &model.depth), ("partner", &device.partner, &model.partner)]
    {
        let wrong: Vec<String> = mine
            .iter()
            .zip(wanted)
            .enumerate()
            .filter(|(_, (mine, wanted))| mine != wanted)
            .take(8)
            .map(|(at, (mine, wanted))| format!("{name}[{at}] = {mine}, the model's {wanted}"))
            .collect();
        if !wrong.is_empty() {
            found.push(format!(
                "{} {name} differences, the first ones: {}",
                mine.iter().zip(wanted).filter(|(mine, wanted)| mine != wanted).count(),
                wrong.join("; ")
            ));
        }
    }
    let first = device.declarations.iter().zip(&model.declarations).position(|(mine, wanted)| mine != wanted);
    if first.is_some() || device.declarations.len() != model.declarations.len() {
        found.push(format!(
            "{} declarations against the model's {}, the first difference at {:?}",
            device.declarations.len(),
            model.declarations.len(),
            first.map(|at| format!("{:?}", device.declarations.get(at)))
        ));
    }
    found
}

/// The error of [`GpuIndexer::index`].
#[derive(Debug)]
pub enum IndexError {
    Gpu(hearth_gpu::Error),
    /// The kernels found the unit malformed in the ways the index sees.
    Status(u32),
}

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IndexError::Gpu(error) => write!(f, "{error}"),
            IndexError::Status(status) => write!(f, "the unit's structure: {}", Index::errors(*status).join(", ")),
        }
    }
}

impl std::error::Error for IndexError {}

/// What one indexing cost the host, in nanoseconds: the upload of the tokens, each
/// kernel with the wait for it, and the download of the index.
#[derive(Debug, Clone, Copy, Default)]
pub struct Timing {
    pub upload_ns: u128,
    pub kernel_ns: [u128; KERNELS.len()],
    pub download_ns: u128,
    pub total_ns: u128,
}

/// The device's arrays of the index. Buffers only grow.
struct Scratch {
    tokens: usize,
    depth: DeviceBuffer<u32>,
    partner: DeviceBuffer<u32>,
    candidates: DeviceBuffer<u32>,
    candidate_count: DeviceBuffer<u32>,
    starts: DeviceBuffer<u32>,
    declarations: DeviceBuffer<Declaration>,
    declaration_count: DeviceBuffer<u32>,
    covered: DeviceBuffer<u32>,
    block_depth: DeviceBuffer<u32>,
    block_candidates: DeviceBuffer<u32>,
    open_table: DeviceBuffer<u32>,
    status: DeviceBuffer<u32>,
}

impl Scratch {
    fn new(context: &Arc<Context>) -> hearth_gpu::Result<Self> {
        let one = |count: usize| context.alloc::<u32>(count);
        Ok(Self {
            tokens: 0,
            depth: one(1)?,
            partner: one(1)?,
            candidates: one(1)?,
            candidate_count: one(1)?,
            starts: one(1)?,
            declarations: context.alloc::<Declaration>(1)?,
            declaration_count: one(1)?,
            covered: one(1)?,
            block_depth: one(1)?,
            block_candidates: one(1)?,
            open_table: one(1)?,
            status: one(1)?,
        })
    }

    fn ensure(&mut self, context: &Arc<Context>, tokens: u32) -> hearth_gpu::Result<()> {
        if tokens as usize > self.tokens {
            let (t, b) = (tokens as usize, tokens.div_ceil(BLOCK).max(1) as usize);
            self.tokens = t;
            self.depth = context.alloc::<u32>(t)?;
            self.partner = context.alloc::<u32>(t)?;
            self.candidates = context.alloc::<u32>(t)?;
            self.starts = context.alloc::<u32>(t)?;
            self.declarations = context.alloc::<Declaration>(t)?;
            self.block_depth = context.alloc::<u32>(b)?;
            self.block_candidates = context.alloc::<u32>(b)?;
            self.open_table = context.alloc::<u32>(b * hearth_abi::index::MAX_NESTING as usize)?;
        }
        Ok(())
    }
}

/// Runs the index's kernels.
pub struct GpuIndexer {
    context: Arc<Context>,
    kernels: [Function; KERNELS.len()],
    scratch: Scratch,
    tokens: DeviceBuffer<PpToken>,
}

impl GpuIndexer {
    pub fn new(context: &Arc<Context>, module: &Arc<Module>) -> hearth_gpu::Result<Self> {
        let load = |name: &CStr| module.function(name);
        let [
            scan,
            blocks,
            place,
            candidate_blocks,
            candidates,
            starts,
            declarations,
            open_table,
            braces,
            unmatched,
            bodies,
        ] = KERNELS;
        let kernels = [
            load(scan)?,
            load(blocks)?,
            load(place)?,
            load(candidate_blocks)?,
            load(candidates)?,
            load(starts)?,
            load(declarations)?,
            load(open_table)?,
            load(braces)?,
            load(unmatched)?,
            load(bodies)?,
        ];
        Ok(Self {
            context: Arc::clone(context),
            kernels,
            scratch: Scratch::new(context)?,
            tokens: context.alloc::<PpToken>(1)?,
        })
    }

    /// Launches the kernels in order, each with its grid of blocks and each followed
    /// by the wait for it, recording what each took in nanoseconds at its index.
    fn run(
        &self,
        params: &IndexParams,
        launches: &[(usize, u32)],
        kernel_ns: &mut [u128; KERNELS.len()],
    ) -> hearth_gpu::Result<()> {
        for &(which, grid) in launches {
            let part = Instant::now();
            unsafe { self.kernels[which].launch(grid, BLOCK, 0, params)? };
            self.context.synchronize()?;
            kernel_ns[which] = part.elapsed().as_nanos();
        }
        Ok(())
    }

    /// Indexes `tokens` on the device and returns the index with its timing. The
    /// unit must be one the index accounts for; a malformed one is
    /// [`IndexError::Status`].
    pub fn index(&mut self, tokens: &[PpToken]) -> Result<(Index, Timing), IndexError> {
        let started = Instant::now();
        let gpu = IndexError::Gpu;
        if tokens.len() > u32::MAX as usize {
            return Err(gpu(hearth_gpu::Error::SizeOverflow { requested: tokens.len() as u128 }));
        }
        let count = tokens.len() as u32;
        self.scratch.ensure(&self.context, count).map_err(gpu)?;
        if tokens.len() > self.tokens.len() {
            self.tokens = self.context.alloc::<PpToken>(tokens.len().max(1)).map_err(gpu)?;
        }
        self.tokens.upload_prefix(tokens).map_err(gpu)?;
        self.scratch.status.upload(&[0]).map_err(gpu)?;
        self.scratch.covered.upload(&[0]).map_err(gpu)?;
        let upload = started.elapsed();
        let blocks = count.div_ceil(BLOCK).max(1);
        let params = IndexParams {
            tokens: self.tokens.as_ptr(),
            token_count: count,
            depth: self.scratch.depth.as_ptr(),
            partner: self.scratch.partner.as_ptr(),
            candidates: self.scratch.candidates.as_ptr(),
            candidate_count: self.scratch.candidate_count.as_ptr(),
            starts: self.scratch.starts.as_ptr(),
            declarations: self.scratch.declarations.as_ptr(),
            declaration_count: self.scratch.declaration_count.as_ptr(),
            covered: self.scratch.covered.as_ptr(),
            block_depth: self.scratch.block_depth.as_ptr(),
            block_candidates: self.scratch.block_candidates.as_ptr(),
            open_table: self.scratch.open_table.as_ptr(),
            status: self.scratch.status.as_ptr(),
        };
        let mut timing = Timing { upload_ns: upload.as_nanos(), ..Timing::default() };
        // The passes over the candidates and the declarations run on the counts the
        // passes before them wrote, which the host reads between the groups of launches.
        let (mut candidate_count, mut declaration_count) = ([0u32; 1], [0u32; 1]);
        self.run(&params, &[(0, blocks), (1, 1), (2, blocks), (3, 1)], &mut timing.kernel_ns).map_err(gpu)?;
        self.scratch.candidate_count.download(&mut candidate_count).map_err(gpu)?;
        let candidate_blocks = candidate_count[0].div_ceil(BLOCK).max(1);
        // One thread a token compacts the candidates; one a candidate finds its start.
        self.run(&params, &[(4, blocks), (5, candidate_blocks), (6, 1)], &mut timing.kernel_ns).map_err(gpu)?;
        self.scratch.declaration_count.download(&mut declaration_count).map_err(gpu)?;
        // Every brace's partner from the nesting and the block tables, then the bodies.
        self.run(&params, &[(7, blocks), (8, blocks), (9, blocks)], &mut timing.kernel_ns).map_err(gpu)?;
        let body_blocks = (declaration_count[0] + 1).div_ceil(BLOCK).max(1);
        self.run(&params, &[(10, body_blocks)], &mut timing.kernel_ns).map_err(gpu)?;
        let downloading = Instant::now();
        let mut status = [0u32; 1];
        self.scratch.status.download(&mut status).map_err(gpu)?;
        let (mut depth, mut partner) = (vec![0u32; count as usize], vec![NO_TOKEN; count as usize]);
        let mut declarations = vec![Declaration { start: 0, end: 0, body: NO_TOKEN }; declaration_count[0] as usize];
        self.scratch.depth.download(&mut depth).map_err(gpu)?;
        if status[0] & INDEX_UNMATCHED_CLOSE == 0 {
            self.scratch.partner.download(&mut partner).map_err(gpu)?;
        }
        self.scratch.declarations.download_prefix(&mut declarations).map_err(gpu)?;
        timing.download_ns = downloading.elapsed().as_nanos();
        timing.total_ns = started.elapsed().as_nanos();
        if status[0] != 0 {
            return Err(IndexError::Status(status[0]));
        }
        Ok((Index { depth, partner, declarations, status: status[0] }, timing))
    }
}
