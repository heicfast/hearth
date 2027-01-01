//! Function bodies read on the device by `hearth_device::body`'s kernel, and the
//! comparison of what it read with what the host's grammar read. The rules are in
//! `hearth_abi::body`; the device's typedef names are given to the kernel, the unit's.

use std::ffi::CStr;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use hearth_abi::body::{Body, BodyParams, Layout, READ, RECORDS, Records, Status};
use hearth_abi::declare::{Slab, Table};
use hearth_abi::pp::expand::PpToken;
use hearth_gpu::{Context, DeviceBuffer, Function, Module};

use crate::declare::{Declarations, Unit};
use crate::index::Index;

/// The threads of a block of the body kernel; the device's `body::BLOCK`.
pub const BLOCK: u32 = 64;

/// The kernel of the body pass.
pub const KERNEL: &CStr = c"hearth_body_read";

/// The per-thread stack the kernel needs: the body grammar recurses over statements
/// nested to its limit of 256 and the expression grammar over operands nested to its
/// limit of 256, with frames of at most 720 bytes as `ptxas -v` reports for sm_75; a
/// quarter of a megabyte holds the limits one within the other with margin. The
/// driver's default is a sixteenth of that.
pub const BODY_STACK: usize = 256 * 1024;

/// What went wrong reading the bodies on the device.
#[derive(Debug)]
pub enum BodyGpuError {
    Gpu(hearth_gpu::Error),
}

impl fmt::Display for BodyGpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BodyGpuError::Gpu(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for BodyGpuError {}

impl From<hearth_gpu::Error> for BodyGpuError {
    fn from(error: hearth_gpu::Error) -> Self {
        BodyGpuError::Gpu(error)
    }
}

/// What one reading of the bodies cost the host, in nanoseconds.
#[derive(Debug, Clone, Copy, Default)]
pub struct Timing {
    pub upload_ns: u128,
    pub kernel_ns: u128,
    pub download_ns: u128,
    pub total_ns: u128,
}

/// The host's tables of one body, by their ranges in the unit's tables.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ranges {
    pub statements: (u32, u32),
    pub expressions: (u32, u32),
    pub arguments: (u32, u32),
    pub blocks: (u32, u32),
    pub records: [(u32, u32); RECORDS],
}

/// The lengths of the unit's tables.
/// The ranges of the records a body adds to the unit's tables: opened before the body
/// is read ([`opened`]), closed after it ([`closed`]).
fn opened(unit: &Unit<'_>) -> Ranges {
    let at = |len: usize| (len as u32, len as u32);
    let lens = lengths_of(&unit.records);
    Ranges {
        statements: at(unit.stmts.len()),
        expressions: at(unit.exprs.len()),
        arguments: at(unit.args.len()),
        blocks: at(unit.body_declarations.len()),
        records: lens.map(|len| (len, len)),
    }
}

/// The declaration grammar's tables.
pub const TABLES: [Table; hearth_abi::declare::TABLES] = [
    Table::Specifiers,
    Table::Layers,
    Table::Pointers,
    Table::Suffixes,
    Table::Declarators,
    Table::Members,
    Table::Enumerators,
    Table::Params,
    Table::Initializers,
    Table::InitDeclarators,
    Table::Attributes,
];

/// The lengths of a declaration's tables.
fn lengths_of(records: &Declarations) -> [u32; RECORDS] {
    let mut lens = [0u32; RECORDS];
    for table in TABLES {
        lens[Layout::table(table) as usize] = match table {
            Table::Specifiers => records.specifiers.len(),
            Table::Layers => records.layers.len(),
            Table::Pointers => records.pointers.len(),
            Table::Suffixes => records.suffixes.len(),
            Table::Declarators => records.declarators.len(),
            Table::Members => records.members.len(),
            Table::Enumerators => records.enumerators.len(),
            Table::Params => records.params.len(),
            Table::Initializers => records.initializers.len(),
            Table::InitDeclarators => records.init_declarators.len(),
            Table::Attributes => records.attributes.len(),
        } as u32;
    }
    lens
}

/// Closes the ranges at the tables' current lengths.
fn closed(mut ranges: Ranges, unit: &Unit<'_>) -> Ranges {
    ranges.statements.1 = unit.stmts.len() as u32;
    ranges.expressions.1 = unit.exprs.len() as u32;
    ranges.arguments.1 = unit.args.len() as u32;
    ranges.blocks.1 = unit.body_declarations.len() as u32;
    let lens = lengths_of(&unit.records);
    for table in TABLES {
        let at = Layout::table(table) as usize;
        ranges.records[at].1 = lens[at];
    }
    ranges
}

/// The bodies of the unit as the host reads them: their tokens, and the ranges of
/// their records in the unit's tables.
pub fn host_bodies(unit: &mut Unit<'_>, index: &Index) -> Vec<(hearth_abi::declare::Span, Ranges)> {
    let mut bodies = Vec::new();
    for which in 0..index.declarations.len() {
        let open = index.declarations[which].body;
        if open == hearth_abi::index::NO_TOKEN {
            continue;
        }
        let close = index.partner[open as usize];
        let before = opened(unit);
        unit.read_body(open, close).unwrap_or_else(|error| panic!("body {which}: {error:?}"));
        bodies.push((hearth_abi::declare::Span { start: open, end: close + 1 }, closed(before, unit)));
    }
    bodies
}

/// The bodies of a unit as the device read them: each body's region of memory, the
/// lengths of its tables and what reading it came to.
pub struct Bodies {
    pub spans: Vec<hearth_abi::declare::Span>,
    pub regions: Vec<u8>,
    pub lens: Vec<u32>,
    pub statuses: Vec<Status>,
}

impl Bodies {
    /// The body `which`'s region.
    pub fn region(&self, which: usize) -> &[u8] {
        let at: usize = self.spans[..which].iter().map(|span| Layout::of(span.end - span.start).bytes as usize).sum();
        &self.regions[at..at + Layout::of(self.spans[which].end - self.spans[which].start).bytes as usize]
    }

    /// The bodies that did not read, with their errors.
    pub fn errors(&self) -> Vec<(usize, hearth_abi::body::BodyError)> {
        self.statuses
            .iter()
            .enumerate()
            .filter(|(_, status)| status.read != READ)
            .filter_map(|(which, status)| {
                hearth_abi::body::BodyError::from_code(status.kind, status.nested, status.at)
                    .map(|error| (which, error))
            })
            .collect()
    }
}

/// Grows `buffer` to hold `count` records when it holds fewer; buffers only grow.
fn grow<T>(context: &Arc<Context>, buffer: &mut DeviceBuffer<T>, count: usize) -> hearth_gpu::Result<()> {
    if count > buffer.len() {
        *buffer = context.alloc(count)?;
    }
    Ok(())
}

/// Reads the bodies of a unit on the device.
pub struct GpuBodyReader {
    context: Arc<Context>,
    kernel: Function,
    tokens: DeviceBuffer<PpToken>,
    slab: DeviceBuffer<u8>,
    starts: DeviceBuffer<u32>,
    arena: DeviceBuffer<u8>,
    typedefs: DeviceBuffer<u64>,
    bodies: DeviceBuffer<Body>,
    regions: DeviceBuffer<u8>,
    lens: DeviceBuffer<u32>,
    statuses: DeviceBuffer<Status>,
    taken: DeviceBuffer<u32>,
}

impl GpuBodyReader {
    pub fn new(context: &Arc<Context>, module: &Arc<Module>) -> hearth_gpu::Result<Self> {
        context.set_stack_size(BODY_STACK)?;
        let one = context.alloc::<PpToken>(1)?;
        Ok(Self {
            context: Arc::clone(context),
            kernel: module.function(KERNEL)?,
            tokens: one,
            slab: context.alloc::<u8>(1)?,
            starts: context.alloc::<u32>(1)?,
            arena: context.alloc::<u8>(1)?,
            typedefs: context.alloc::<u64>(1)?,
            bodies: context.alloc::<Body>(1)?,
            regions: context.alloc::<u8>(1)?,
            lens: context.alloc::<u32>(1)?,
            statuses: context.alloc::<Status>(1)?,
            taken: context.alloc::<u32>(1)?,
        })
    }

    /// Reads the bodies `bodies` of the unit in `tokens`, whose spellings lie in
    /// `sources` by file and in `arena`, with the typedef names `typedefs`, and returns
    /// what was read with its timing.
    pub fn read(
        &mut self,
        tokens: &[PpToken],
        sources: &[&[u8]],
        arena: &[u8],
        typedefs: &[u64],
        bodies: &[(hearth_abi::declare::Span, Ranges)],
    ) -> Result<(Bodies, Timing), BodyGpuError> {
        let started = Instant::now();
        let gpu = BodyGpuError::Gpu;
        let (bytes, mut starts) =
            (sources.iter().map(|source| source.len()).sum::<usize>(), Vec::with_capacity(sources.len()));
        let mut offset = 0usize;
        for source in sources {
            starts.push(offset as u32);
            offset += source.len();
        }
        let spans: Vec<Body> = {
            let mut region = 0u32;
            bodies
                .iter()
                .map(|(span, _)| {
                    let found = Body { start: span.start, end: span.end, region };
                    region += Layout::of(span.end - span.start).bytes;
                    found
                })
                .collect()
        };
        let regions_bytes =
            spans.last().map_or(0, |body| body.region + Layout::of(body.end - body.start).bytes) as usize;
        grow(&self.context, &mut self.tokens, tokens.len()).map_err(gpu)?;
        grow(&self.context, &mut self.slab, bytes).map_err(gpu)?;
        grow(&self.context, &mut self.starts, starts.len()).map_err(gpu)?;
        grow(&self.context, &mut self.arena, arena.len()).map_err(gpu)?;
        let capacity = (2 * typedefs.len() + 64).next_power_of_two();
        grow(&self.context, &mut self.typedefs, capacity).map_err(gpu)?;
        grow(&self.context, &mut self.bodies, spans.len()).map_err(gpu)?;
        grow(&self.context, &mut self.regions, regions_bytes).map_err(gpu)?;
        grow(&self.context, &mut self.lens, spans.len() * RECORDS).map_err(gpu)?;
        grow(&self.context, &mut self.statuses, spans.len().max(1)).map_err(gpu)?;
        self.tokens.upload_prefix(tokens).map_err(gpu)?;
        let mut slab = Vec::with_capacity(bytes);
        for source in sources {
            slab.extend_from_slice(source);
        }
        self.slab.upload_prefix(&slab).map_err(gpu)?;
        self.starts.upload_prefix(&starts).map_err(gpu)?;
        self.arena.upload_prefix(arena).map_err(gpu)?;
        // The typedef names, placed as the device places them: at the first free slot
        // from their hash.
        let mut names = vec![0u64; capacity];
        let mask = capacity as u64 - 1;
        for &name in typedefs {
            let mut slot = name & mask;
            while names[slot as usize] != 0 && names[slot as usize] != name {
                slot = (slot + 1) & mask;
            }
            names[slot as usize] = name;
        }
        self.typedefs.upload(&names).map_err(gpu)?;
        self.bodies.upload_prefix(&spans).map_err(gpu)?;
        self.taken.upload(&[0u32]).map_err(gpu)?;
        let params = BodyParams {
            tokens: self.tokens.as_ptr(),
            token_count: tokens.len() as u32,
            slab: Slab { bytes: self.slab.as_ptr(), starts: self.starts.as_ptr() },
            arena: self.arena.as_ptr(),
            bodies: self.bodies.as_ptr(),
            body_count: spans.len() as u32,
            typedefs: self.typedefs.as_ptr(),
            typedef_capacity: capacity as u32,
            regions: self.regions.as_ptr(),
            lens: self.lens.as_ptr(),
            statuses: self.statuses.as_ptr(),
            taken: self.taken.as_ptr(),
        };
        let upload = started.elapsed();

        let launched = Instant::now();
        // SAFETY: the buffers hold what the parameters name for the kernel's duration.
        unsafe { self.kernel.launch(spans.len().div_ceil(BLOCK as usize).max(1) as u32, BLOCK, 0, &params)? }
        self.context.synchronize().map_err(gpu)?;
        let kernel = launched.elapsed();

        let downloading = Instant::now();
        let mut found = Bodies {
            spans: bodies.iter().map(|(span, _)| *span).collect(),
            regions: vec![0u8; regions_bytes],
            lens: vec![0u32; spans.len() * RECORDS],
            statuses: vec![Status { read: 0, kind: 0, nested: 0, at: 0 }; spans.len().max(1)],
        };
        self.lens.download_prefix(&mut found.lens).map_err(gpu)?;
        self.statuses.download_prefix(&mut found.statuses).map_err(gpu)?;
        self.regions.download_prefix(&mut found.regions).map_err(gpu)?;
        let download = downloading.elapsed();
        let timing = Timing {
            upload_ns: upload.as_nanos(),
            kernel_ns: kernel.as_nanos(),
            download_ns: download.as_nanos(),
            total_ns: started.elapsed().as_nanos(),
        };
        Ok((found, timing))
    }
}

/// A body's table from its region.
pub fn table<T: Copy>(region: &[u8], layout: &Layout, records: Records, len: u32) -> Vec<T> {
    let at = layout.offsets[records as usize] as usize;
    let size = core::mem::size_of::<T>();
    (0..len as usize).map(|index| unsafe { (region.as_ptr().add(at + index * size) as *const T).read() }).collect()
}

/// Where the host's tables of a body begin in the unit's: the device's tables are the
/// body's own, so the host's records are brought to the body before they are compared.
#[derive(Debug, Clone, Copy)]
struct Base {
    records: [u32; RECORDS],
}

impl Base {
    fn of(ranges: &Ranges) -> Self {
        let mut records = ranges.records.map(|range| range.0);
        records[Records::Statements as usize] = ranges.statements.0;
        records[Records::Expressions as usize] = ranges.expressions.0;
        records[Records::Arguments as usize] = ranges.arguments.0;
        records[Records::Blocks as usize] = ranges.blocks.0;
        Base { records }
    }

    fn index(&self, table: Records, index: u32) -> u32 {
        if index == u32::MAX { index } else { index - self.records[table as usize] }
    }

    fn span(&self, table: Records, span: hearth_abi::declare::Span) -> hearth_abi::declare::Span {
        if span.start == u32::MAX {
            span
        } else {
            hearth_abi::declare::Span { start: self.index(table, span.start), end: self.index(table, span.end) }
        }
    }

    fn stmt(&self, at: u32) -> u32 {
        self.index(Records::Statements, at)
    }

    fn expr(&self, at: u32) -> u32 {
        self.index(Records::Expressions, at)
    }

    fn arg(&self, at: u32) -> u32 {
        self.index(Records::Arguments, at)
    }

    fn stmt_record(&self, found: hearth_abi::body::Stmt) -> hearth_abi::body::Stmt {
        use hearth_abi::body::{ForInit, Stmt};
        match found {
            Stmt::Compound { first, tokens } => Stmt::Compound { first: self.stmt(first), tokens },
            Stmt::Expr { root, tokens } => Stmt::Expr { root: self.expr(root), tokens },
            Stmt::Decl { declaration, tokens } => {
                Stmt::Decl { declaration: self.index(Records::Blocks, declaration), tokens }
            }
            Stmt::If { cond, then, otherwise, tokens } => Stmt::If {
                cond: self.expr(cond),
                then: self.stmt(then),
                otherwise: otherwise.map(|at| self.stmt(at)),
                tokens,
            },
            Stmt::While { cond, body, tokens } => Stmt::While { cond: self.expr(cond), body: self.stmt(body), tokens },
            Stmt::DoWhile { body, cond, tokens } => {
                Stmt::DoWhile { body: self.stmt(body), cond: self.expr(cond), tokens }
            }
            Stmt::For { init, cond, step, body, tokens } => Stmt::For {
                init: init.map(|init| match init {
                    ForInit::Decl { declaration, tokens } => {
                        ForInit::Decl { declaration: self.index(Records::Blocks, declaration), tokens }
                    }
                    ForInit::Expr(root) => ForInit::Expr(self.expr(root)),
                }),
                cond: cond.map(|at| self.expr(at)),
                step: step.map(|at| self.expr(at)),
                body: self.stmt(body),
                tokens,
            },
            Stmt::Switch { cond, body, tokens } => {
                Stmt::Switch { cond: self.expr(cond), body: self.stmt(body), tokens }
            }
            Stmt::Case { value, body, tokens } => Stmt::Case { value: self.expr(value), body: self.stmt(body), tokens },
            Stmt::Default { body, tokens } => Stmt::Default { body: self.stmt(body), tokens },
            Stmt::Return { value, tokens } => Stmt::Return { value: value.map(|at| self.expr(at)), tokens },
            Stmt::Label(name, labeled, tokens) => Stmt::Label(name, self.stmt(labeled), tokens),
            found => found,
        }
    }

    fn expr_record(&self, found: hearth_abi::expr::Expr) -> hearth_abi::expr::Expr {
        use hearth_abi::expr::{Args, Expr};
        match found {
            Expr::Unary(op, operand) => Expr::Unary(op, self.expr(operand)),
            Expr::Binary(op, left, right) => Expr::Binary(op, self.expr(left), self.expr(right)),
            Expr::Assign(kind, left, right) => Expr::Assign(kind, self.expr(left), self.expr(right)),
            Expr::Cond(condition, then, otherwise) => {
                Expr::Cond(self.expr(condition), self.expr(then), self.expr(otherwise))
            }
            Expr::Call(callee, Args { first, count }) => {
                Expr::Call(self.expr(callee), Args { first: self.arg(first), count })
            }
            Expr::Convert(kind, operand) => Expr::Convert(kind, self.expr(operand)),
            Expr::Index(object, index) => Expr::Index(self.expr(object), self.expr(index)),
            Expr::Member(object, name, arrow) => Expr::Member(self.expr(object), name, arrow),
            Expr::Cast(specs, declarator, operand) => Expr::Cast(
                self.index(Records::Specifiers, specs),
                self.index(Records::Declarators, declarator),
                self.expr(operand),
            ),
            Expr::SizeofType(specs, declarator) => {
                Expr::SizeofType(self.index(Records::Specifiers, specs), self.index(Records::Declarators, declarator))
            }
            Expr::AlignofType(specs, declarator) => {
                Expr::AlignofType(self.index(Records::Specifiers, specs), self.index(Records::Declarators, declarator))
            }
            Expr::Offsetof(specs, declarator, designator) => Expr::Offsetof(
                self.index(Records::Specifiers, specs),
                self.index(Records::Declarators, declarator),
                designator,
            ),
            Expr::SizeofExpr(operand) => Expr::SizeofExpr(self.expr(operand)),
            Expr::AlignofExpr(operand) => Expr::AlignofExpr(self.expr(operand)),
            Expr::Compound(first, last, tokens) => Expr::Compound(self.stmt(first), self.stmt(last), tokens),
            Expr::VaArg(ap, specs, declarator) => Expr::VaArg(
                self.expr(ap),
                self.index(Records::Specifiers, specs),
                self.index(Records::Declarators, declarator),
            ),
            found => found,
        }
    }
}

/// What differs between the device's reading of a body and the host's.
fn body_differences(
    which: usize,
    region: &[u8],
    lens: &[u32],
    tokens: u32,
    unit: &Unit<'_>,
    ranges: Ranges,
) -> Vec<String> {
    let layout = Layout::of(tokens);
    let mut found = Vec::new();
    let len = |records: Records| lens[records as usize];
    let between = |range: (u32, u32)| range.0 as usize..range.1 as usize;
    let base = Base::of(&ranges);
    let statements: Vec<hearth_abi::body::Stmt> = table(region, &layout, Records::Statements, len(Records::Statements));
    let host: Vec<hearth_abi::body::Stmt> =
        unit.stmts[between(ranges.statements)].iter().map(|found| base.stmt_record(*found)).collect();
    if statements != host {
        let first = statements.iter().zip(&host).position(|(a, b)| a != b).unwrap_or(statements.len().min(host.len()));
        let from = first.saturating_sub(1);
        found.push(format!(
            "body {which}: statements differ from {first}: {:?} against the host's {:?}",
            &statements[from..],
            &host[from..]
        ));
    }
    let next: Vec<u32> = table(region, &layout, Records::Next, len(Records::Next));
    let host: Vec<u32> = unit.next_stmt[between(ranges.statements)].iter().map(|&at| base.stmt(at)).collect();
    if next != host {
        found.push(format!("body {which}: the statements' links {next:?} against the host's {host:?}"));
    }
    let expressions: Vec<hearth_abi::expr::Expr> =
        table(region, &layout, Records::Expressions, len(Records::Expressions));
    let host: Vec<hearth_abi::expr::Expr> =
        unit.exprs[between(ranges.expressions)].iter().map(|found| base.expr_record(*found)).collect();
    if expressions != host {
        let spans: Vec<_> = unit.exprs[between(ranges.expressions)][..8.min(host.len())]
            .iter()
            .zip(&unit.expr_spans[between(ranges.expressions)])
            .map(|(found, span)| {
                (format!("{found:?}"), String::from_utf8_lossy(unit.spelling(span.start)).into_owned(), span.start)
            })
            .collect();
        found.push(format!(
            "body {which}: expressions {:?} against the host's {:?}; the host's first tokens {:?}",
            &expressions[..8.min(expressions.len())],
            &host[..8.min(host.len())],
            spans
        ));
    }
    let spans: Vec<hearth_abi::declare::Span> = table(region, &layout, Records::Spans, len(Records::Spans));
    let host = &unit.expr_spans[between(ranges.expressions)];
    if spans != host {
        found.push(format!("body {which}: the expressions' tokens {spans:?} against the host's {host:?}"));
    }
    let arguments: Vec<hearth_abi::expr::Arg> = table(region, &layout, Records::Arguments, len(Records::Arguments));
    let host: Vec<hearth_abi::expr::Arg> = unit.args[between(ranges.arguments)]
        .iter()
        .map(|found| hearth_abi::expr::Arg { expr: base.expr(found.expr), next: base.arg(found.next) })
        .collect();
    if arguments != host {
        found.push(format!("body {which}: arguments {arguments:?} against the host's {host:?}"));
    }
    let blocks: Vec<hearth_abi::declare::Declaration> = table(region, &layout, Records::Blocks, len(Records::Blocks));
    let host: Vec<hearth_abi::declare::Declaration> = unit.body_declarations[between(ranges.blocks)]
        .iter()
        .map(|found| hearth_abi::declare::Declaration {
            specs: base.index(Records::Specifiers, found.specs),
            declarators: base.span(Records::InitDeclarators, found.declarators),
            attributes: base.index(Records::Attributes, found.attributes),
            ..*found
        })
        .collect();
    if blocks != host {
        let common = blocks.len().min(host.len());
        found.push(format!(
            "body {which}: block declarations {:?} against the host's {:?}",
            &blocks[common..],
            &host[common..]
        ));
    }
    // The declaration grammar's records of the body's declarations.
    macro_rules! same {
        ($records:ident, $record:ty, $host:expr, $lower:expr) => {{
            let device: Vec<$record> = table(region, &layout, Records::$records, len(Records::$records));
            let range = ranges.records[Records::$records as usize];
            let host: Vec<$record> =
                $host[range.0 as usize..range.1 as usize].iter().map(|found| $lower(&base, *found)).collect();
            if device != host {
                let common = device.len().min(host.len());
                found.push(format!(
                    "body {which}: the {} records {:?} differ from the host's {:?}",
                    stringify!($records),
                    &device[common..],
                    &host[common..]
                ));
            }
        }};
    }
    use hearth_abi::declare as d;
    let host = &unit.records;
    let id = |_: &Base, found: d::EnumeratorDecl| found;
    let initializer = |_: &Base, found: d::Initializer| found;
    let raw = |_: &Base, found: u32| found;
    let init = |base: &Base, found: d::InitDeclarator| d::InitDeclarator {
        declarator: base.index(Records::Declarators, found.declarator),
        initializer: base.index(Records::Initializers, found.initializer),
    };
    let attribute =
        |base: &Base, found: d::Attribute| d::Attribute { next: base.index(Records::Attributes, found.next), ..found };
    let layer = |base: &Base, found: d::Layer| d::Layer {
        pointers: base.span(Records::Pointers, found.pointers),
        suffixes: base.span(Records::Suffixes, found.suffixes),
        ..found
    };
    let declarator = |base: &Base, found: d::Declarator| d::Declarator {
        layers: base.span(Records::Layers, found.layers),
        attributes: base.index(Records::Attributes, found.attributes),
        ..found
    };
    let suffix =
        |base: &Base, found: d::Suffix| d::Suffix { params: base.span(Records::Params, found.params), ..found };
    let param = |base: &Base, found: d::ParamDecl| d::ParamDecl {
        specs: base.index(Records::Specifiers, found.specs),
        declarator: base.index(Records::Declarators, found.declarator),
        ..found
    };
    let member = |base: &Base, found: d::MemberDecl| d::MemberDecl {
        specs: base.index(Records::Specifiers, found.specs),
        declarator: base.index(Records::Declarators, found.declarator),
        ..found
    };
    let specs = |base: &Base, found: d::Specifiers| d::Specifiers {
        record: base.span(Records::Members, found.record),
        attributes: base.index(Records::Attributes, found.attributes),
        ..found
    };
    same!(Specifiers, d::Specifiers, host.specifiers, specs);
    same!(Layers, d::Layer, host.layers, layer);
    same!(Pointers, u32, host.pointers, raw);
    same!(Suffixes, d::Suffix, host.suffixes, suffix);
    same!(Declarators, d::Declarator, host.declarators, declarator);
    same!(Members, d::MemberDecl, host.members, member);
    same!(Enumerators, d::EnumeratorDecl, host.enumerators, id);
    same!(Params, d::ParamDecl, host.params, param);
    same!(Initializers, d::Initializer, host.initializers, initializer);
    same!(InitDeclarators, d::InitDeclarator, host.init_declarators, init);
    same!(Attributes, d::Attribute, host.attributes, attribute);
    found
}

/// What differs between the device's reading of every body and the host's: each
/// body's records are brought to the body's own indices, as the device's are.
pub fn differences(found: &Bodies, unit: &Unit<'_>, host: &[(hearth_abi::declare::Span, Ranges)]) -> Vec<String> {
    let mut all = Vec::new();
    for (which, ((span, ranges), status)) in host.iter().zip(&found.statuses).enumerate() {
        if status.read != READ {
            let error = hearth_abi::body::BodyError::from_code(status.kind, status.nested, status.at);
            all.push(format!("body {which} did not read on the device: {error:?}"));
            continue;
        }
        let tokens = span.end - span.start;
        all.extend(body_differences(
            which,
            found.region(which),
            &found.lens[which * RECORDS..(which + 1) * RECORDS],
            tokens,
            unit,
            *ranges,
        ));
    }
    all
}
