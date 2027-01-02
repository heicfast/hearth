//! Function bodies read and typed on the device by `hearth_device::body`'s kernel, and
//! the comparison of what it wrote with what the host's grammar and semantic pass wrote.
//! The rules are in `hearth_abi::body` and `hearth_abi::sema`; the unit's bound tables
//! are given to the kernel whole.

use std::ffi::CStr;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use hearth_abi::bind::Slot;
use hearth_abi::body::{
    Body, BodyParams, Layout, PackParams, READ, READ_ERROR, RECORDS, Records, Static, Status, TYPE_ERROR, TYPED,
};
use hearth_abi::declare::{Slab, Span, Table};
use hearth_abi::expr::{self, Arg, Value};
use hearth_abi::pp::expand::PpToken;
use hearth_abi::sema::{Operands, Typed, UnitTables};
use hearth_abi::types::{NO_TYPE, TypeId};
use hearth_gpu::{Context, DeviceBuffer, Function, Module};

use crate::declare::{Declarations, Unit};
use crate::index::Index;

/// The threads of a block of the body kernel; the device's `body::BLOCK`.
pub const BLOCK: u32 = 64;

/// The kernel of the body pass.
pub const KERNEL: &CStr = c"hearth_body_read";
/// The kernel that packs each body's records as its lengths say, for the download.
pub const PACK_KERNEL: &CStr = c"hearth_body_pack";

/// The per-thread stack the kernel is designed for. The body grammar recurses over
/// statements nested to its limit of 256 and the expression grammar over operands
/// nested to its limit of 256, with frames of at most 720 bytes as `ptxas -v` reports
/// for sm_75. The semantic pass recurses over statements and expressions nested to
/// [`TYPE_DEPTH`], where a level takes at most as much as a block declaration's binding
/// does, 7.9 KB: half a megabyte holds the pass's depth with the initializer writer's
/// 7.5 KB of frames and a margin. The driver keeps the room of the limit across every
/// thread the device holds at once, so a reading sets the limit to the most that leaves
/// its buffers their room ([`Context::stack_limit`]), and its depth follows from it
/// ([`GpuBodyReader::typing_depth`]). The driver's default on a T4 is a thirty-second
/// of this.
pub const BODY_STACK: usize = 512 * 1024;

/// The stack a level of the semantic pass's nesting takes at most, as `ptxas -v`
/// reports the kernel's frames for sm_75: a block declaration's binding (7.9 KB) within
/// a statement's (432 bytes) and an expression's (720 bytes).
const LEVEL_STACK: usize = 10_240;

/// The stack kept from the levels' for the initializer writer's frames, the reading's
/// frames at the root and a margin.
const ROOT_STACK: usize = 32 * 1024;

/// The most statements and expressions nested in one another a thread with `stack`
/// bytes of stack types on the device
/// ([`hearth_abi::sema::Context::depth_limit`]): the stack less [`ROOT_STACK`], over
/// the [`LEVEL_STACK`] a level takes. A body nested deeper is reported `TooDeep` on the
/// device, and the host types it again; the amalgamation's bodies nest at most 24.
pub const fn typing_depth(stack: usize) -> u32 {
    (stack.saturating_sub(ROOT_STACK) / LEVEL_STACK) as u32
}

/// The typing depth of a thread given the whole of [`BODY_STACK`].
pub const TYPE_DEPTH: u32 = typing_depth(BODY_STACK);

/// The device's memory a reading leaves free besides its buffers, for the module and
/// the launches.
pub const READING_MARGIN: usize = 256 * 1024 * 1024;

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

/// The type of each body's function, in the order of the bodies ([`host_bodies`]'s).
pub fn function_types(unit: &Unit<'_>, index: &Index) -> Vec<TypeId> {
    let mut found = Vec::new();
    for (which, declaration) in index.declarations.iter().enumerate() {
        if declaration.body == hearth_abi::index::NO_TOKEN {
            continue;
        }
        let record = unit.records.declarations[which];
        let init = unit.records.init_declarators[record.declarators.start as usize];
        let name = unit.records.declarators[init.declarator as usize].name;
        let ty = hearth_abi::bind::Tables::symbol(unit, name)
            .map(|symbol| symbol.ty)
            .expect("a function definition is bound");
        found.push(ty);
    }
    found
}

/// What a body's reading or typing came to on the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedError {
    Read(hearth_abi::body::BodyError),
    Typed(hearth_abi::sema::SemaError),
}

/// A body as the host read and typed it: its tokens, its records' ranges in the unit's
/// tables after the typing, the typed tables the typing wrote for this body alone, the
/// static objects it declares with their numbers, and what typing it came to.
///
/// The typed tables are copied as each body is typed, for the host's typing of the next
/// body writes over them; their indices are the body's own from zero, as the device's
/// are. A type, a member, a parameter or an enumerator the typing added is one of the
/// `types`, `members`, `parameters` or `enumerators`, after the unit's own in the index
/// space, as on the device.
#[derive(Debug)]
pub struct TypedBody {
    pub span: Span,
    pub ranges: Ranges,
    pub typed: Vec<Typed>,
    pub typed_from: Vec<u32>,
    pub typed_args: Vec<Arg>,
    /// The typed operands of each of the body's statements, by statement.
    pub operands: Vec<Operands>,
    /// The typed arguments of the body's initializers, by the initializer's index from
    /// the body's first; the arguments of one not typed are none.
    pub initializer_types: Vec<expr::Args>,
    /// The type each init-declarator of the body declares, by init-declarator.
    pub declarator_types: Vec<TypeId>,
    pub types: Vec<hearth_abi::types::Type>,
    pub members: Vec<hearth_abi::types::Member>,
    pub params: Vec<hearth_abi::types::Param>,
    pub enumerators: Vec<hearth_abi::types::Enumerator>,
    /// The `static` objects the body declares, in order of declaration, each with its
    /// place among the body's in the order of first use; the unit's numbering restarts
    /// at each body here, as the device's does.
    pub statics: Vec<crate::init::BlockStatic>,
    pub error: Option<TypedError>,
}

/// The bodies of the unit as the host reads and types them, one at a time, each from
/// the unit's own tables (`counts`): the types, members, parameters and enumerators a
/// body's typing adds are dropped before the next body's, as each body on the device
/// starts from the unit's.
pub fn host_typed_bodies(unit: &mut Unit<'_>, index: &Index, counts: &UnitCounts) -> Vec<TypedBody> {
    let (types, members, params, enumerators) =
        (counts.types as usize, counts.members as usize, counts.params as usize, counts.enumerators as usize);
    let mut bodies = Vec::new();
    for which in 0..index.declarations.len() {
        let open = index.declarations[which].body;
        if open == hearth_abi::index::NO_TOKEN {
            continue;
        }
        let record = unit.records.declarations[which];
        let init = unit.records.init_declarators[record.declarators.start as usize];
        let name = unit.records.declarators[init.declarator as usize].name;
        let function =
            hearth_abi::bind::Tables::symbol(&*unit, name).map(|symbol| symbol.ty).expect("the function is bound");
        let before = opened(unit);
        let statics_before = unit.block_statics.len();
        unit.typing = which as u32;
        let span = Span { start: open, end: index.partner[open as usize] + 1 };
        let error = match unit.read_body(open, index.partner[open as usize]) {
            Err(found) => Some(TypedError::Read(found)),
            Ok(body) => unit.type_body(function, body).err().map(TypedError::Typed),
        };
        let ranges = closed(before, unit);
        // The typed arguments of the initializers, from the body's first initializer.
        let none = expr::Args { first: expr::NO_ARG, count: 0 };
        let initializer_types = (0..ranges.records[Records::Initializers as usize].1
            - before.records[Records::Initializers as usize].0)
            .map(|at| {
                unit.initializer_types
                    .get(before.records[Records::Initializers as usize].0 as usize + at as usize)
                    .copied()
                    .unwrap_or(none)
            })
            .collect();
        // The types of the body's init-declarators, from the body's first.
        let declarator_types = (0..ranges.records[Records::InitDeclarators as usize].1
            - before.records[Records::InitDeclarators as usize].0)
            .map(|at| {
                unit.declarator_types
                    .get(before.records[Records::InitDeclarators as usize].0 as usize + at as usize)
                    .copied()
                    .unwrap_or(NO_TYPE)
            })
            .collect();
        let body = TypedBody {
            span,
            ranges,
            typed: unit.typed.clone(),
            typed_from: unit.typed_from.clone(),
            typed_args: unit.typed_args.clone(),
            operands: unit.operands[ranges.statements.0 as usize..ranges.statements.1 as usize].to_vec(),
            initializer_types,
            declarator_types,
            types: unit.types[types..].to_vec(),
            members: unit.members[members..].to_vec(),
            params: unit.params[params..].to_vec(),
            enumerators: unit.enumerators[enumerators..].to_vec(),
            statics: unit.block_statics.split_off(statics_before),
            error,
        };
        unit.static_order.clear();
        unit.types.truncate(types);
        unit.type_ids.retain(|_, id| (*id as usize) < types);
        unit.members.truncate(members);
        unit.params.truncate(params);
        unit.enumerators.truncate(enumerators);
        bodies.push(body);
    }
    bodies
}

/// The unit's names in the device's form: its maps as open-addressed tables
/// ([`hearth_abi::bind::Names`]), which the device probes as the host's maps answer.
#[derive(Debug, Default)]
pub struct Names {
    pub typedef_types: Vec<Slot<TypeId>>,
    pub tags: Vec<Slot<TypeId>>,
    pub constants: Vec<Slot<Value>>,
    pub symbol_at: Vec<Slot<u32>>,
}

impl Names {
    /// The unit's names, each table with room for twice the names it holds.
    pub fn of(unit: &Unit<'_>) -> Self {
        let mut names = Names {
            typedef_types: vec![Slot { name: 0, value: 0 }; Names::capacity_of(unit.typedef_types.len())],
            tags: vec![Slot { name: 0, value: 0 }; Names::capacity_of(unit.tags.len())],
            constants: vec![
                Slot { name: 0, value: Value { bits: 0, kind: 0 } };
                Names::capacity_of(unit.constants.len())
            ],
            symbol_at: vec![Slot { name: 0, value: 0 }; Names::capacity_of(unit.symbol_at.len())],
        };
        let filled = [
            hearth_abi::bind::Names::fill(
                &mut names.typedef_types,
                unit.typedef_types.iter().map(|(name, ty)| (*name, *ty)),
            ),
            hearth_abi::bind::Names::fill(&mut names.tags, unit.tags.iter().map(|(name, ty)| (*name, *ty))),
            hearth_abi::bind::Names::fill(
                &mut names.constants,
                unit.constants.iter().map(|(name, value)| (*name, *value)),
            ),
            hearth_abi::bind::Names::fill(&mut names.symbol_at, unit.symbol_at.iter().map(|(name, at)| (*name, *at))),
        ];
        assert!(filled.iter().all(|&filled| filled), "a name of the unit has no slot");
        names
    }

    fn capacity_of(count: usize) -> usize {
        hearth_abi::bind::Names::<u32>::capacity_for(count) as usize
    }
}

/// The unit's own records, before any body's join its tables: a body's records follow
/// them in every index on the host as on the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitCounts {
    pub declarations: u32,
    pub specifiers: u32,
    pub layers: u32,
    pub pointers: u32,
    pub suffixes: u32,
    pub declarators: u32,
    pub member_decls: u32,
    pub enumerator_decls: u32,
    pub param_decls: u32,
    pub initializers: u32,
    pub init_declarators: u32,
    pub attributes: u32,
    pub types: u32,
    pub members: u32,
    pub params: u32,
    pub enumerators: u32,
}

/// The unit's counts, to be taken before its bodies are read or typed into it.
pub fn unit_counts(unit: &Unit<'_>) -> UnitCounts {
    let r = &unit.records;
    UnitCounts {
        declarations: r.declarations.len() as u32,
        specifiers: r.specifiers.len() as u32,
        layers: r.layers.len() as u32,
        pointers: r.pointers.len() as u32,
        suffixes: r.suffixes.len() as u32,
        declarators: r.declarators.len() as u32,
        member_decls: r.members.len() as u32,
        enumerator_decls: r.enumerators.len() as u32,
        param_decls: r.params.len() as u32,
        initializers: r.initializers.len() as u32,
        init_declarators: r.init_declarators.len() as u32,
        attributes: r.attributes.len() as u32,
        types: unit.types.len() as u32,
        members: unit.members.len() as u32,
        params: unit.params.len() as u32,
        enumerators: unit.enumerators.len() as u32,
    }
}

/// The unit's bound tables as the device reads them over the host's own arrays and the
/// names `names`: the arrays are the device's to read for as long as the tables are,
/// and their first `counts` records are the unit's.
pub fn unit_tables(unit: &Unit<'_>, counts: &UnitCounts, names: &Names) -> UnitTables {
    let (r, t) = (&unit.records, &unit);
    let table = |slots: &[Slot<u32>]| hearth_abi::bind::Names::<u32> {
        slots: slots.as_ptr() as *mut Slot<u32>,
        capacity: slots.len() as u32,
    };
    UnitTables {
        declarations: r.declarations.as_ptr(),
        declaration_count: counts.declarations,
        specifiers: r.specifiers.as_ptr(),
        specifier_count: counts.specifiers,
        layers: r.layers.as_ptr(),
        layer_count: counts.layers,
        pointers: r.pointers.as_ptr(),
        pointer_count: counts.pointers,
        suffixes: r.suffixes.as_ptr(),
        suffix_count: counts.suffixes,
        declarators: r.declarators.as_ptr(),
        declarator_count: counts.declarators,
        member_decls: r.members.as_ptr(),
        member_decl_count: counts.member_decls,
        enumerator_decls: r.enumerators.as_ptr(),
        enumerator_decl_count: counts.enumerator_decls,
        param_decls: r.params.as_ptr(),
        param_decl_count: counts.param_decls,
        initializers: r.initializers.as_ptr(),
        initializer_count: counts.initializers,
        init_declarators: r.init_declarators.as_ptr(),
        init_declarator_count: counts.init_declarators,
        attributes: r.attributes.as_ptr(),
        attribute_count: counts.attributes,
        types: t.types.as_ptr(),
        type_count: counts.types,
        members: t.members.as_ptr(),
        member_count: counts.members,
        params: t.params.as_ptr(),
        param_count: counts.params,
        enumerators: t.enumerators.as_ptr(),
        enumerator_count: counts.enumerators,
        symbols: t.symbols.as_ptr(),
        typedef_types: hearth_abi::bind::Names::<TypeId> {
            slots: names.typedef_types.as_ptr() as *mut _,
            capacity: names.typedef_types.len() as u32,
        },
        tags: hearth_abi::bind::Names::<TypeId> {
            slots: names.tags.as_ptr() as *mut _,
            capacity: names.tags.len() as u32,
        },
        constants: hearth_abi::bind::Names::<Value> {
            slots: names.constants.as_ptr() as *mut _,
            capacity: names.constants.len() as u32,
        },
        symbol_at: table(&names.symbol_at),
    }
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

/// The bodies of a unit as the device wrote them: the lengths of their tables, what
/// each came to, and their records, either in the regions the kernel wrote or packed
/// by [`hearth_device::body::pack_thread`] as the lengths say.
pub struct Bodies {
    pub spans: Vec<hearth_abi::declare::Span>,
    pub storage: Storage,
    pub lens: Vec<u32>,
    pub statuses: Vec<Status>,
}

/// Where a body's records are.
pub enum Storage {
    /// The regions as the kernel laid them out, every table at its capacity.
    Regions(Vec<u8>),
    /// The records each table holds, one table after another per body, the bodies one
    /// after another; `at` is where each body's begin.
    Packed { bytes: Vec<u8>, at: Vec<u32> },
}

impl Bodies {
    /// The bytes the records take.
    pub fn bytes(&self) -> usize {
        match &self.storage {
            Storage::Regions(bytes) => bytes.len(),
            Storage::Packed { bytes, .. } => bytes.len(),
        }
    }

    /// The records the table `records` of the body `which` holds.
    pub fn table<T: Copy>(&self, which: usize, records: Records) -> Vec<T> {
        let len = self.lens[which * RECORDS + records as usize];
        let (at, bytes) = match &self.storage {
            Storage::Regions(regions) => {
                let start: usize =
                    self.spans[..which].iter().map(|span| Layout::of(span.end - span.start).bytes as usize).sum();
                let layout = Layout::of(self.spans[which].end - self.spans[which].start);
                (start + layout.offsets[records as usize] as usize, regions)
            }
            Storage::Packed { bytes, at } => {
                let lens: Vec<u32> = self.lens[which * RECORDS..(which + 1) * RECORDS].to_vec();
                let mut packed = [0u32; RECORDS];
                packed.copy_from_slice(&lens);
                (at[which] as usize + Layout::packed_offsets(&packed)[records as usize] as usize, bytes)
            }
        };
        let size = core::mem::size_of::<T>();
        (0..len as usize).map(|index| unsafe { (bytes.as_ptr().add(at + index * size) as *const T).read() }).collect()
    }

    /// The bodies that did not read, with their errors.
    pub fn reading_errors(&self) -> Vec<(usize, hearth_abi::body::BodyError)> {
        self.statuses
            .iter()
            .enumerate()
            .filter(|(_, status)| status.state == READ_ERROR)
            .filter_map(|(which, status)| {
                hearth_abi::body::BodyError::from_code(status.kind, status.nested, status.at)
                    .map(|error| (which, error))
            })
            .collect()
    }

    /// The bodies the typing of which failed, with the token each failed at.
    pub fn typing_errors(&self) -> Vec<(usize, u32)> {
        self.statuses
            .iter()
            .enumerate()
            .filter(|(_, status)| status.state == TYPE_ERROR)
            .map(|(which, status)| (which, status.at))
            .collect()
    }
}

/// Copies `records` to the device; an empty table is one record's room, for a pointer.
fn copied<T: Copy>(context: &Arc<Context>, records: &[T]) -> hearth_gpu::Result<DeviceBuffer<T>> {
    let buffer = context.alloc(records.len().max(1))?;
    buffer.upload_prefix(records)?;
    Ok(buffer)
}

/// The unit's bound tables on the device, as [`UnitTables`] names them.
pub struct GpuUnit {
    declarations: DeviceBuffer<hearth_abi::declare::Declaration>,
    specifiers: DeviceBuffer<hearth_abi::declare::Specifiers>,
    layers: DeviceBuffer<hearth_abi::declare::Layer>,
    pointers: DeviceBuffer<u32>,
    suffixes: DeviceBuffer<hearth_abi::declare::Suffix>,
    declarators: DeviceBuffer<hearth_abi::declare::Declarator>,
    member_decls: DeviceBuffer<hearth_abi::declare::MemberDecl>,
    enumerator_decls: DeviceBuffer<hearth_abi::declare::EnumeratorDecl>,
    param_decls: DeviceBuffer<hearth_abi::declare::ParamDecl>,
    initializers: DeviceBuffer<hearth_abi::declare::Initializer>,
    init_declarators: DeviceBuffer<hearth_abi::declare::InitDeclarator>,
    attributes: DeviceBuffer<hearth_abi::declare::Attribute>,
    types: DeviceBuffer<hearth_abi::types::Type>,
    members: DeviceBuffer<hearth_abi::types::Member>,
    params: DeviceBuffer<hearth_abi::types::Param>,
    enumerators: DeviceBuffer<hearth_abi::types::Enumerator>,
    symbols: DeviceBuffer<hearth_abi::bind::Symbol>,
    typedef_types: DeviceBuffer<Slot<TypeId>>,
    tags: DeviceBuffer<Slot<TypeId>>,
    constants: DeviceBuffer<Slot<Value>>,
    symbol_at: DeviceBuffer<Slot<u32>>,
    tables: UnitTables,
}

impl GpuUnit {
    /// Uploads the unit's tables and names, its own `counts` records of each; a reading
    /// then names them.
    pub fn upload(context: &Arc<Context>, unit: &Unit<'_>, counts: &UnitCounts) -> hearth_gpu::Result<Self> {
        let names = Names::of(unit);
        let (r, t) = (&unit.records, &unit);
        let mut tables = unit_tables(unit, counts, &names);
        let found = Self {
            declarations: copied(context, &r.declarations[..counts.declarations as usize])?,
            specifiers: copied(context, &r.specifiers[..counts.specifiers as usize])?,
            layers: copied(context, &r.layers[..counts.layers as usize])?,
            pointers: copied(context, &r.pointers[..counts.pointers as usize])?,
            suffixes: copied(context, &r.suffixes[..counts.suffixes as usize])?,
            declarators: copied(context, &r.declarators[..counts.declarators as usize])?,
            member_decls: copied(context, &r.members[..counts.member_decls as usize])?,
            enumerator_decls: copied(context, &r.enumerators[..counts.enumerator_decls as usize])?,
            param_decls: copied(context, &r.params[..counts.param_decls as usize])?,
            initializers: copied(context, &r.initializers[..counts.initializers as usize])?,
            init_declarators: copied(context, &r.init_declarators[..counts.init_declarators as usize])?,
            attributes: copied(context, &r.attributes[..counts.attributes as usize])?,
            types: copied(context, &t.types[..counts.types as usize])?,
            members: copied(context, &t.members[..counts.members as usize])?,
            params: copied(context, &t.params[..counts.params as usize])?,
            enumerators: copied(context, &t.enumerators[..counts.enumerators as usize])?,
            symbols: copied(context, &t.symbols)?,
            typedef_types: copied(context, &names.typedef_types)?,
            tags: copied(context, &names.tags)?,
            constants: copied(context, &names.constants)?,
            symbol_at: copied(context, &names.symbol_at)?,
            tables: unit_tables(unit, counts, &names),
        };
        tables.declarations = found.declarations.as_ptr();
        tables.specifiers = found.specifiers.as_ptr();
        tables.layers = found.layers.as_ptr();
        tables.pointers = found.pointers.as_ptr();
        tables.suffixes = found.suffixes.as_ptr();
        tables.declarators = found.declarators.as_ptr();
        tables.member_decls = found.member_decls.as_ptr();
        tables.enumerator_decls = found.enumerator_decls.as_ptr();
        tables.param_decls = found.param_decls.as_ptr();
        tables.initializers = found.initializers.as_ptr();
        tables.init_declarators = found.init_declarators.as_ptr();
        tables.attributes = found.attributes.as_ptr();
        tables.types = found.types.as_ptr();
        tables.members = found.members.as_ptr();
        tables.params = found.params.as_ptr();
        tables.enumerators = found.enumerators.as_ptr();
        tables.symbols = found.symbols.as_ptr();
        tables.typedef_types.slots = found.typedef_types.as_ptr();
        tables.tags.slots = found.tags.as_ptr();
        tables.constants.slots = found.constants.as_ptr();
        tables.symbol_at.slots = found.symbol_at.as_ptr();
        Ok(Self { tables, ..found })
    }

    /// The tables as the kernel's parameters name them.
    pub fn tables(&self) -> UnitTables {
        self.tables
    }
}

/// Grows `buffer` to hold `count` records when it holds fewer; buffers only grow.
fn grow<T>(context: &Arc<Context>, buffer: &mut DeviceBuffer<T>, count: usize) -> hearth_gpu::Result<()> {
    if count > buffer.len() {
        *buffer = context.alloc(count)?;
    }
    Ok(())
}

/// What a run of the body kernel reads: the unit's tokens with their spellings, the
/// unit's tables on the device, the type of each body's function when the threads type
/// the bodies, and whether they do (`hearth_abi::body::TYPE` or
/// `hearth_abi::body::READ_ONLY`).
pub struct UnitInput<'a> {
    pub tokens: &'a [PpToken],
    pub sources: &'a [&'a [u8]],
    pub arena: &'a [u8],
    pub unit: &'a GpuUnit,
    /// The type of each body's function, in the order of the bodies ([`function_types`]).
    pub functions: &'a [TypeId],
    pub typing: u32,
}

/// Reads the bodies of a unit on the device.
pub struct GpuBodyReader {
    context: Arc<Context>,
    kernel: Function,
    tokens: DeviceBuffer<PpToken>,
    slab: DeviceBuffer<u8>,
    starts: DeviceBuffer<u32>,
    arena: DeviceBuffer<u8>,
    bodies: DeviceBuffer<Body>,
    functions: DeviceBuffer<TypeId>,
    regions: DeviceBuffer<u8>,
    lens: DeviceBuffer<u32>,
    statuses: DeviceBuffer<Status>,
    taken: DeviceBuffer<u32>,
    pack: Function,
    packed_at: DeviceBuffer<u32>,
    packed: DeviceBuffer<u8>,
    /// The per-thread stack the last reading set for the kernel, in bytes: the most
    /// that leaves the reading's buffers their room, of [`BODY_STACK`]. None before a
    /// reading.
    stack: Option<usize>,
    /// The depth a thread types to with that stack.
    max_depth: u32,
}

impl GpuBodyReader {
    pub fn new(context: &Arc<Context>, module: &Arc<Module>) -> hearth_gpu::Result<Self> {
        let one = context.alloc::<PpToken>(1)?;
        Ok(Self {
            context: Arc::clone(context),
            stack: None,
            max_depth: 0,
            kernel: module.function(KERNEL)?,
            tokens: one,
            slab: context.alloc::<u8>(1)?,
            starts: context.alloc::<u32>(1)?,
            arena: context.alloc::<u8>(1)?,
            bodies: context.alloc::<Body>(1)?,
            functions: context.alloc::<TypeId>(1)?,
            regions: context.alloc::<u8>(1)?,
            lens: context.alloc::<u32>(1)?,
            statuses: context.alloc::<Status>(1)?,
            taken: context.alloc::<u32>(1)?,
            pack: module.function(PACK_KERNEL)?,
            packed_at: context.alloc::<u32>(1)?,
            packed: context.alloc::<u8>(1)?,
        })
    }

    /// The per-thread stack the last reading set for the kernel, in bytes; none
    /// before a reading.
    pub fn stack(&self) -> Option<usize> {
        self.stack
    }

    /// The depth a thread types to with the stack the driver gave.
    pub fn typing_depth(&self) -> u32 {
        self.max_depth
    }

    /// Reads the bodies `bodies` of the unit `input` names and returns what was
    /// written with its timing.
    pub fn read(
        &mut self,
        UnitInput { tokens, sources, arena, unit, functions, typing }: UnitInput<'_>,
        bodies: &[(Span, Ranges)],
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
        // The driver takes the room of the stack limit as the limit is set, across every
        // thread the device holds at once: the limit is set to what leaves the reading's
        // buffers their room before they are asked for, and the depth follows it.
        let keep = regions_bytes
            + size_of_val(tokens)
            + bytes
            + arena.len()
            + spans.len() * (size_of::<Body>() + RECORDS * 4 + size_of::<Status>() + 16)
            + READING_MARGIN;
        let stack = self.context.stack_limit(BODY_STACK, keep).map_err(gpu)?;
        if self.stack != Some(stack) {
            self.stack = Some(stack);
            self.max_depth = typing_depth(stack);
        }
        grow(&self.context, &mut self.tokens, tokens.len()).map_err(gpu)?;
        grow(&self.context, &mut self.slab, bytes).map_err(gpu)?;
        grow(&self.context, &mut self.starts, starts.len()).map_err(gpu)?;
        grow(&self.context, &mut self.arena, arena.len()).map_err(gpu)?;
        grow(&self.context, &mut self.bodies, spans.len()).map_err(gpu)?;
        grow(&self.context, &mut self.functions, functions.len()).map_err(gpu)?;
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
        self.bodies.upload_prefix(&spans).map_err(gpu)?;
        self.functions.upload_prefix(functions).map_err(gpu)?;
        self.taken.upload(&[0u32]).map_err(gpu)?;
        let params = BodyParams {
            tokens: self.tokens.as_ptr(),
            token_count: tokens.len() as u32,
            slab: Slab { bytes: self.slab.as_ptr(), starts: self.starts.as_ptr() },
            arena: self.arena.as_ptr(),
            bodies: self.bodies.as_ptr(),
            body_count: spans.len() as u32,
            unit: &unit.tables(),
            functions: self.functions.as_ptr(),
            max_depth: self.max_depth,
            typing,
            regions: self.regions.as_ptr(),
            lens: self.lens.as_ptr(),
            statuses: self.statuses.as_ptr(),
            taken: self.taken.as_ptr(),
        };
        let upload = started.elapsed();

        // The lengths come first: the packed records are laid out by them.
        let launched = Instant::now();
        // SAFETY: the buffers hold what the parameters name for the kernel's duration.
        unsafe { self.kernel.launch(spans.len().div_ceil(BLOCK as usize).max(1) as u32, BLOCK, 0, &params)? }
        self.context.synchronize().map_err(gpu)?;
        let lens = vec![0u32; spans.len() * RECORDS];
        let mut found = Bodies {
            spans: bodies.iter().map(|(span, _)| *span).collect(),
            storage: Storage::Packed { bytes: Vec::new(), at: Vec::new() },
            lens,
            statuses: vec![Status { state: 0, kind: 0, nested: 0, at: 0 }; spans.len().max(1)],
        };
        self.lens.download_prefix(&mut found.lens).map_err(gpu)?;
        self.statuses.download_prefix(&mut found.statuses).map_err(gpu)?;
        let mut at = Vec::with_capacity(spans.len() + 1);
        let mut packed_bytes = 0u64;
        for which in 0..spans.len() {
            at.push(packed_bytes as u32);
            let mut lens = [0u32; RECORDS];
            lens.copy_from_slice(&found.lens[which * RECORDS..(which + 1) * RECORDS]);
            packed_bytes += u64::from(Layout::packed_bytes(&lens));
        }
        grow(&self.context, &mut self.packed_at, spans.len()).map_err(gpu)?;
        grow(&self.context, &mut self.packed, packed_bytes as usize).map_err(gpu)?;
        self.packed_at.upload_prefix(&at).map_err(gpu)?;
        let packing = PackParams {
            bodies: self.bodies.as_ptr(),
            body_count: spans.len() as u32,
            regions: self.regions.as_ptr(),
            lens: self.lens.as_ptr(),
            packed_at: self.packed_at.as_ptr(),
            packed: self.packed.as_ptr(),
        };
        // SAFETY: as the reading kernel's; the packed buffer holds what the lengths name.
        unsafe { self.pack.launch(spans.len().max(1) as u32, BLOCK, 0, &packing)? }
        self.context.synchronize().map_err(gpu)?;
        let kernel = launched.elapsed();

        let downloading = Instant::now();
        let mut packed = vec![0u8; packed_bytes as usize];
        self.packed.download_prefix(&mut packed).map_err(gpu)?;
        found.storage = Storage::Packed { bytes: packed, at };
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

/// Where the host's tables of a body begin in the unit's: the device's tables are the
/// body's own, so the host's records are brought to the body before they are compared.
#[derive(Debug, Clone, Copy)]
struct Base {
    /// Per table, where the host's records of the body begin in the unit's tables.
    records: [u32; RECORDS],
    /// Per table with a unit's part, how many records of the unit's come before the
    /// body's on the device.
    unit: [u32; RECORDS],
}

impl Base {
    fn of(ranges: &Ranges, counts: &UnitCounts) -> Self {
        let mut records = ranges.records.map(|range| range.0);
        records[Records::Statements as usize] = ranges.statements.0;
        records[Records::Expressions as usize] = ranges.expressions.0;
        records[Records::Arguments as usize] = ranges.arguments.0;
        records[Records::Blocks as usize] = ranges.blocks.0;
        let mut unit = [0; RECORDS];
        for table in TABLES {
            let at = Layout::table(table) as usize;
            unit[at] = match table {
                Table::Specifiers => counts.specifiers,
                Table::Layers => counts.layers,
                Table::Pointers => counts.pointers,
                Table::Suffixes => counts.suffixes,
                Table::Declarators => counts.declarators,
                Table::Members => counts.member_decls,
                Table::Enumerators => counts.enumerator_decls,
                Table::Params => counts.param_decls,
                Table::Initializers => counts.initializers,
                Table::InitDeclarators => counts.init_declarators,
                Table::Attributes => counts.attributes,
            };
        }
        Base { records, unit }
    }

    /// A typed node brought to the device's indices: its kind's operands are typed
    /// nodes, which both number from zero; its casts' records are the declaration
    /// grammar's and a statement expression's block the statement table's.
    fn typed_record(&self, found: Typed) -> Typed {
        use hearth_abi::expr::Expr;
        let node = match found.node {
            Expr::Cast(specs, declarator, operand) => Expr::Cast(
                self.index(Records::Specifiers, specs),
                self.index(Records::Declarators, declarator),
                operand,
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
            Expr::Compound(specs, declarator, list) => Expr::Compound(
                self.index(Records::Specifiers, specs),
                self.index(Records::Declarators, declarator),
                list,
            ),
            Expr::VaArg(ap, specs, declarator) => {
                Expr::VaArg(ap, self.index(Records::Specifiers, specs), self.index(Records::Declarators, declarator))
            }
            // An asm operand's expression is a typed node's index, the body's own as
            // the host's, as every operand of a typed node is.
            found => found,
        };
        Typed { node, block: self.stmt(found.block), binding: self.binding(found.binding, node), ..found }
    }

    /// The binding of an identifier as the host numbers it: a body object's
    /// init-declarator and a block's enumerator are records of the body's tables; a
    /// parameter's number and a symbol's name are the same to both, as are the byte
    /// offset of an `offsetof` and the size or the alignment a `sizeof` of a type
    /// keeps, which are values and not indices.
    fn binding(&self, binding: u32, node: hearth_abi::expr::Expr) -> u32 {
        use hearth_abi::expr::Expr;
        use hearth_abi::sema::{
            BINDING_FLAGS, ENUMERATOR, FUNCTION_NAME, INITIALIZER, NO_BINDING, PARAMETER, STATIC_OBJECT,
        };
        let value = matches!(node, Expr::Offsetof(..) | Expr::SizeofType(..) | Expr::AlignofType(..));
        // A string constant's index is the unit's own numbering.
        if binding == NO_BINDING || binding & PARAMETER != 0 || binding & FUNCTION_NAME != 0 || value {
            return binding;
        }
        let (table, tag) = if binding & ENUMERATOR != 0 {
            (Records::Enumerators, ENUMERATOR)
        } else if binding & INITIALIZER != 0 {
            (Records::Initializers, INITIALIZER)
        } else {
            (Records::InitDeclarators, 0)
        };
        // A body's static object keeps its flag over its init-declarator's index.
        self.index(table, binding & !BINDING_FLAGS) | tag | (binding & STATIC_OBJECT)
    }

    /// The index as the device numbers it: the unit's records, then the body's own.
    fn index(&self, table: Records, index: u32) -> u32 {
        if index == u32::MAX {
            return index;
        }
        assert!(
            index >= self.records[table as usize],
            "{table:?}: {index} below the body's {}",
            self.records[table as usize]
        );
        index - self.records[table as usize] + self.unit[table as usize]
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
            Stmt::Asm { template, outputs, inputs, clobbers, labels, qualifiers, tokens } => Stmt::Asm {
                template,
                outputs: self.args(outputs),
                inputs: self.args(inputs),
                clobbers,
                labels,
                qualifiers,
                tokens,
            },
            found => found,
        }
    }

    fn args(&self, list: hearth_abi::expr::Args) -> hearth_abi::expr::Args {
        hearth_abi::expr::Args { first: self.arg(list.first), count: list.count }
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
            Expr::Compound(specs, declarator, list) => Expr::Compound(
                self.index(Records::Specifiers, specs),
                self.index(Records::Declarators, declarator),
                list,
            ),
            Expr::VaArg(ap, specs, declarator) => Expr::VaArg(
                self.expr(ap),
                self.index(Records::Specifiers, specs),
                self.index(Records::Declarators, declarator),
            ),
            Expr::AsmOperand { name, constraint, expression } => {
                Expr::AsmOperand { name, constraint, expression: self.expr(expression) }
            }
            found => found,
        }
    }
}

/// What differs between the device's reading of a body and the host's.
fn body_differences(
    which: usize,
    records: &Bodies,
    unit: &Unit<'_>,
    ranges: Ranges,
    counts: &UnitCounts,
) -> Vec<String> {
    let mut found = Vec::new();
    let between = |range: (u32, u32)| range.0 as usize..range.1 as usize;
    let base = Base::of(&ranges, counts);
    let statements: Vec<hearth_abi::body::Stmt> = records.table(which, Records::Statements);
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
    let next: Vec<u32> = records.table(which, Records::Next);
    let host: Vec<u32> = unit.next_stmt[between(ranges.statements)].iter().map(|&at| base.stmt(at)).collect();
    if next != host {
        found.push(format!("body {which}: the statements' links {next:?} against the host's {host:?}"));
    }
    let expressions: Vec<hearth_abi::expr::Expr> = records.table(which, Records::Expressions);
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
    let spans: Vec<hearth_abi::declare::Span> = records.table(which, Records::Spans);
    let host = &unit.expr_spans[between(ranges.expressions)];
    if spans != host {
        found.push(format!("body {which}: the expressions' tokens {spans:?} against the host's {host:?}"));
    }
    let arguments: Vec<hearth_abi::expr::Arg> = records.table(which, Records::Arguments);
    let host: Vec<hearth_abi::expr::Arg> = unit.args[between(ranges.arguments)]
        .iter()
        .map(|found| hearth_abi::expr::Arg { expr: base.expr(found.expr), next: base.arg(found.next) })
        .collect();
    if arguments != host {
        found.push(format!("body {which}: arguments {arguments:?} against the host's {host:?}"));
    }
    let blocks: Vec<hearth_abi::declare::Declaration> = records.table(which, Records::Blocks);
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
            let device: Vec<$record> = records.table(which, Records::$records);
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
    // A record's span is in the members table or, of an enumeration's, the enumerators'.
    let specs = |base: &Base, found: d::Specifiers| d::Specifiers {
        record: if found.kind == d::SpecKind::Enum {
            base.span(Records::Enumerators, found.record)
        } else {
            base.span(Records::Members, found.record)
        },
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
pub fn differences(
    found: &Bodies,
    unit: &Unit<'_>,
    host: &[(hearth_abi::declare::Span, Ranges)],
    counts: &UnitCounts,
) -> Vec<String> {
    let mut all = Vec::new();
    for (which, (ranges, status)) in host.iter().zip(&found.statuses).enumerate() {
        if status.state != READ && status.state != TYPED {
            let error = hearth_abi::body::BodyError::from_code(status.kind, status.nested, status.at);
            all.push(format!("body {which} did not read on the device: {error:?}"));
            continue;
        }
        all.extend(body_differences(which, found, unit, ranges.1, counts));
    }
    all
}

/// What differs between the device's typing of every body and the host's: the typed
/// trees, their arguments, the statements' operands, the types and records the typing
/// bound, the static objects and their numbers, and what typing each body came to.
pub fn typed_differences(found: &Bodies, unit: &Unit<'_>, host: &[TypedBody], counts: &UnitCounts) -> Vec<String> {
    let mut all = Vec::new();
    for (which, (body, status)) in host.iter().zip(&found.statuses).enumerate() {
        let device_error = match status.state {
            TYPE_ERROR => Some((status.at, String::from_utf8_lossy(unit.spelling(status.at)).into_owned())),
            READ_ERROR => hearth_abi::body::BodyError::from_code(status.kind, status.nested, status.at)
                .map(|error| (error.at, format!("{error:?}"))),
            _ => None,
        };
        let host_error = body.error.as_ref().map(|error| match error {
            TypedError::Typed(error) => (error.at, format!("{error:?}")),
            TypedError::Read(error) => (error.at, format!("{error:?}")),
        });
        // A body nested deeper than the device's limit is the host's to type.
        let too_deep = status.state == TYPE_ERROR && status.kind == hearth_abi::sema::SemaErrorKind::TooDeep.code();
        let agrees = match (&body.error, status.state) {
            (None, TYPED) => true,
            (None, TYPE_ERROR) if too_deep => true,
            (Some(TypedError::Typed(error)), TYPE_ERROR) => error.at == status.at,
            (Some(TypedError::Read(error)), READ_ERROR) => {
                hearth_abi::body::BodyError::from_code(status.kind, status.nested, status.at) == Some(*error)
            }
            _ => false,
        };
        if !agrees {
            all.push(format!(
                "body {which}: the device's typing came to {device_error:?} against the host's {host_error:?}"
            ));
            continue;
        }
        if body.error.is_some() || too_deep {
            continue;
        }
        let base = Base::of(&body.ranges, counts);
        macro_rules! same {
            ($records:ident, $record:ty, $host:expr, $lower:expr, $what:expr) => {{
                let device: Vec<$record> = found.table(which, Records::$records);
                let host: Vec<$record> = $host.iter().map(|found| $lower(&base, *found)).collect();
                if device != host {
                    let common = device.len().min(host.len());
                    let first = device.iter().zip(&host).position(|(a, b)| a != b).unwrap_or(common);
                    let until = (first + 4).min(common);
                    all.push(format!(
                        "body {which}: {} {:?} ({} of them) differ from the host's {:?} ({} of them) from {first}",
                        $what,
                        &device[first..until],
                        device.len(),
                        &host[first..until],
                        host.len()
                    ));
                }
            }};
        }
        same!(Typed, Typed, body.typed, Base::typed_record, "the typed nodes");
        // The parse nodes the typed nodes were read from: the device's from the body's
        // first, the host's in the unit's table.
        let from = |base: &Base, found: u32| base.index(Records::Expressions, found);
        same!(TypedFrom, u32, body.typed_from, from, "the typed nodes' parse nodes");
        macro_rules! as_written {
            ($records:ident, $record:ty, $host:expr, $what:expr) => {
                same!($records, $record, $host, |_: &Base, found: $record| found, $what);
            };
        }
        as_written!(TypedArgs, Arg, body.typed_args, "the typed arguments");
        as_written!(Operands, Operands, body.operands, "the statements' operands");
        as_written!(Types, hearth_abi::types::Type, body.types, "the types");
        as_written!(TypeMembers, hearth_abi::types::Member, body.members, "the members");
        as_written!(TypeParams, hearth_abi::types::Param, body.params, "the parameters");
        as_written!(TypeEnumerators, hearth_abi::types::Enumerator, body.enumerators, "the enumerators");
        // The typed arguments of the initializers, by the initializer's index in the body.
        let initializer_types: Vec<expr::Args> = found.table(which, Records::InitializerTypes);
        if initializer_types != body.initializer_types {
            let common = initializer_types.len().min(body.initializer_types.len());
            let first =
                initializer_types.iter().zip(&body.initializer_types).position(|(a, b)| a != b).unwrap_or(common);
            all.push(format!(
                "body {which}: the initializers' typed arguments {initializer_types:?} ({} of them) differ from the host's {:?} ({} of them) from {first}",
                initializer_types.len(),
                body.initializer_types,
                body.initializer_types.len()
            ));
        }
        // The types the init-declarators declare: the same types, numbered alike.
        let declarator_types: Vec<TypeId> = found.table(which, Records::DeclaratorTypes);
        if declarator_types != body.declarator_types {
            let common = declarator_types.len().min(body.declarator_types.len());
            if let Some(first) =
                declarator_types.iter().zip(&body.declarator_types).position(|(a, b)| a != b).filter(|_| common > 0)
            {
                all.push(format!(
                    "body {which}: the init-declarators' types {declarator_types:?} ({} of them) differ from the host's {:?} ({} of them) from {first}",
                    declarator_types.len(),
                    body.declarator_types,
                    body.declarator_types.len()
                ));
            }
        }
        // The static objects: the host's records in the device's indices.
        let statics: Vec<Static> = found.table(which, Records::Statics);
        let host: Vec<Static> = body
            .statics
            .iter()
            .map(|found| Static {
                name: found.name,
                declarator: base.index(Records::InitDeclarators, found.declarator),
                ty: found.ty,
                initializer: base.index(Records::Initializers, found.initializer),
                used: found.used,
                block: 0,
            })
            .collect();
        let device: Vec<Static> = statics.iter().copied().map(|found| Static { block: 0, ..found }).collect();
        if device != host {
            all.push(format!("body {which}: the static objects {device:?} differ from the host's {host:?}"));
        }
        // The parse tables as the typing left them, with the statements a statement
        // expression added.
        all.extend(body_differences(which, found, unit, body.ranges, counts));
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_typing_depth_follows_the_stack() {
        assert_eq!(typing_depth(BODY_STACK), TYPE_DEPTH);
        assert_eq!(typing_depth(256 * 1024), 22);
        assert_eq!(typing_depth(ROOT_STACK), 0);
        assert_eq!(typing_depth(0), 0);
        // A level's stack more is a level more.
        assert_eq!(typing_depth(BODY_STACK + LEVEL_STACK), TYPE_DEPTH + 1);
    }
}
