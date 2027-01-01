//! Stage 4 on the device: the declarations of a unit read by `hearth_device::declare`'s
//! kernels, and the comparison of what they read with what the host's grammar read.
//! The rules are in `hearth_abi::declare`; the device's typedef names are the unit's,
//! found before any other declaration is read.

use std::ffi::CStr;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use hearth_abi::declare::{
    Attribute, DeclareError, DeclareParams, EnumeratorDecl, InitDeclarator, Initializer, Layer, MemberDecl, ParamDecl,
    Slab, Specifiers, Suffix, TABLES,
};
use hearth_abi::index::Declaration;
use hearth_abi::pp::expand::PpToken;
use hearth_gpu::{Context, DeviceBuffer, Function, Module};

use crate::declare::{Declarations, GCC_TYPEDEFS};
use crate::index::Index;

/// The threads of a block of the declaration kernels; the device's `declare::BLOCK`.
pub const BLOCK: u32 = 64;

/// The kernels of the declaration pass. The first is launched again and again until
/// the typedef names stop growing.
pub const KERNELS: [&CStr; 3] = [c"hearth_declare_typedefs", c"hearth_declare_count", c"hearth_declare_write"];

/// The most times the typedef kernel is launched before its names are taken not to
/// settle: a typedef of a typedef needs a launch more, and no unit nests them so deep.
pub const MOST_TYPEDEF_LAUNCHES: u32 = 32;

/// The per-thread stack the kernels need: the grammar's working storage and the
/// typedef kernel's kept records come to 16 KB of stack frame, as `ptxas -v` reports
/// for sm_75; the driver's default is a quarter of that.
pub const DECLARE_STACK: usize = 48 * 1024;

/// What went wrong reading the declarations on the device.
#[derive(Debug)]
pub enum DeclareGpuError {
    Gpu(hearth_gpu::Error),
    /// The typedef names kept growing after [`MOST_TYPEDEF_LAUNCHES`] launches.
    TypedefsDidNotSettle,
    /// A declaration's typedef names did not enter the table: the table holds no free
    /// slot on the name's probe path, or the declaration holds more records than the
    /// kernel keeps. The declaration, its error, the names the table holds and its
    /// capacity are named.
    TypedefsDidNotEnter {
        declaration: usize,
        error: DeclareError,
        names: usize,
        capacity: u32,
    },
}

impl fmt::Display for DeclareGpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeclareGpuError::Gpu(error) => write!(f, "{error}"),
            DeclareGpuError::TypedefsDidNotSettle => {
                write!(f, "the typedef names did not settle in {MOST_TYPEDEF_LAUNCHES} launches")
            }
            DeclareGpuError::TypedefsDidNotEnter { declaration, error, names, capacity } => write!(
                f,
                "declaration {declaration}'s typedef names did not enter the table: {error:?}; the table holds {names} of {capacity}"
            ),
        }
    }
}

impl std::error::Error for DeclareGpuError {}

/// What one reading of the declarations cost the host, in nanoseconds: the upload, the
/// launches that find the typedef names with the waits for them, the counting, the
/// writing, and the download.
#[derive(Debug, Clone, Copy, Default)]
pub struct Timing {
    pub upload_ns: u128,
    pub typedef_ns: u128,
    /// The launches that found the typedef names, and the names they found.
    pub typedef_launches: u32,
    pub typedef_names: usize,
    pub count_ns: u128,
    pub write_ns: u128,
    pub download_ns: u128,
    pub total_ns: u128,
}

/// `count` records of a table, zeroed, to receive what the device wrote: a record is
/// integers and flags, which the download overwrites.
fn zeroed<T>(count: usize) -> Vec<T> {
    let mut found = Vec::with_capacity(count);
    found.resize_with(count, || unsafe { std::mem::zeroed() });
    found
}

/// The device's tables, each of one record type. Buffers only grow.
struct Tables {
    specifiers: DeviceBuffer<Specifiers>,
    layers: DeviceBuffer<Layer>,
    pointers: DeviceBuffer<u32>,
    suffixes: DeviceBuffer<Suffix>,
    declarators: DeviceBuffer<hearth_abi::declare::Declarator>,
    members: DeviceBuffer<MemberDecl>,
    enumerators: DeviceBuffer<EnumeratorDecl>,
    params: DeviceBuffer<ParamDecl>,
    initializers: DeviceBuffer<Initializer>,
    init_declarators: DeviceBuffer<InitDeclarator>,
    attributes: DeviceBuffer<Attribute>,
}

impl Tables {
    fn new(context: &Arc<Context>) -> hearth_gpu::Result<Self> {
        macro_rules! one {
            ($($field:ident: $record:ty),*) => { Ok(Self { $( $field: context.alloc::<$record>(1)?, )* }) };
        }
        one! {
            specifiers: Specifiers, layers: Layer, pointers: u32, suffixes: Suffix,
            declarators: hearth_abi::declare::Declarator, members: MemberDecl, enumerators: EnumeratorDecl,
            params: ParamDecl, initializers: Initializer, init_declarators: InitDeclarator, attributes: Attribute
        }
    }

    /// Grows the tables to hold `totals` records, a count per table.
    fn ensure(&mut self, context: &Arc<Context>, totals: &[u32; TABLES]) -> hearth_gpu::Result<()> {
        macro_rules! grow {
            ($($field:ident),*) => {
                let [$($field),*] = totals;
                $(if *$field as usize > self.$field.len() {
                    self.$field = context.alloc(*$field as usize)?;
                })*
            };
        }
        grow!(
            specifiers,
            layers,
            pointers,
            suffixes,
            declarators,
            members,
            enumerators,
            params,
            initializers,
            init_declarators,
            attributes
        );
        Ok(())
    }

    fn pointers(&self) -> DeclareTables {
        DeclareTables {
            specifiers: self.specifiers.as_ptr(),
            layers: self.layers.as_ptr(),
            pointers: self.pointers.as_ptr(),
            suffixes: self.suffixes.as_ptr(),
            declarators: self.declarators.as_ptr(),
            members: self.members.as_ptr(),
            enumerators: self.enumerators.as_ptr(),
            params: self.params.as_ptr(),
            initializers: self.initializers.as_ptr(),
            init_declarators: self.init_declarators.as_ptr(),
            attributes: self.attributes.as_ptr(),
        }
    }

    /// The tables' records, the first `totals` of each.
    fn download(&self, totals: &[u32; TABLES]) -> hearth_gpu::Result<Declarations> {
        macro_rules! take {
            ($($field:ident),*) => {
                let [$($field),*] = totals;
                $(let mut $field = zeroed::<_>(*$field as usize);
                  self.$field.download_prefix(&mut $field)?;)*
            };
        }
        take!(
            specifiers,
            layers,
            pointers,
            suffixes,
            declarators,
            members,
            enumerators,
            params,
            initializers,
            init_declarators,
            attributes
        );
        Ok(Declarations {
            declarations: Vec::new(),
            specifiers,
            layers,
            pointers,
            suffixes,
            declarators,
            members,
            enumerators,
            params,
            initializers,
            init_declarators,
            attributes,
            typedefs: Vec::new(),
            errors: Vec::new(),
        })
    }
}

/// The tables' pointers, as the kernels take them.
struct DeclareTables {
    specifiers: *mut Specifiers,
    layers: *mut Layer,
    pointers: *mut u32,
    suffixes: *mut Suffix,
    declarators: *mut hearth_abi::declare::Declarator,
    members: *mut MemberDecl,
    enumerators: *mut EnumeratorDecl,
    params: *mut ParamDecl,
    initializers: *mut Initializer,
    init_declarators: *mut InitDeclarator,
    attributes: *mut Attribute,
}

/// The device's arrays of the declaration pass. Buffers only grow.
struct Scratch {
    tokens: usize,
    declarations: usize,
    bytes: usize,
    arena: usize,
    typedef_capacity: u32,
    tokens_buffer: DeviceBuffer<PpToken>,
    declarations_buffer: DeviceBuffer<Declaration>,
    slab: DeviceBuffer<u8>,
    starts: DeviceBuffer<u32>,
    arena_buffer: DeviceBuffer<u8>,
    typedefs: DeviceBuffer<u64>,
    counts: DeviceBuffer<u32>,
    bases: DeviceBuffer<u32>,
    errors: DeviceBuffer<u32>,
    found: DeviceBuffer<hearth_abi::declare::Declaration>,
    tables: Tables,
}

impl Scratch {
    fn new(context: &Arc<Context>) -> hearth_gpu::Result<Self> {
        macro_rules! one {
            ($($field:ident: $item:ty),* $(,)?) => { $( let $field = context.alloc::<$item>(1)?; )* };
        }
        one! {
            tokens_buffer: PpToken, declarations_buffer: Declaration, slab: u8, starts: u32, arena_buffer: u8,
            typedefs: u64, counts: u32, bases: u32, errors: u32, found: hearth_abi::declare::Declaration,
        }
        Ok(Self {
            tokens: 0,
            declarations: 0,
            bytes: 0,
            arena: 0,
            typedef_capacity: 0,
            tokens_buffer,
            declarations_buffer,
            slab,
            starts,
            arena_buffer,
            typedefs,
            counts,
            bases,
            errors,
            found,
            tables: Tables::new(context)?,
        })
    }

    /// Sizes the buffers for a unit of `tokens` tokens, `declarations` external
    /// declarations, `bytes` of files in `files`, and an arena of `arena` bytes.
    fn ensure(
        &mut self,
        context: &Arc<Context>,
        tokens: usize,
        declarations: usize,
        files: usize,
        bytes: usize,
        arena: usize,
    ) -> hearth_gpu::Result<()> {
        fn grown<T>(
            context: &Arc<Context>,
            buffer: &mut DeviceBuffer<T>,
            need: usize,
            have: &mut usize,
        ) -> hearth_gpu::Result<()> {
            if need > *have {
                *buffer = context.alloc(need.max(1))?;
                *have = need;
            }
            Ok(())
        }
        grown(context, &mut self.tokens_buffer, tokens, &mut self.tokens)?;
        grown(context, &mut self.declarations_buffer, declarations, &mut self.declarations)?;
        grown(context, &mut self.slab, bytes, &mut self.bytes)?;
        grown(context, &mut self.arena_buffer, arena, &mut self.arena)?;
        self.starts = context.alloc(files.max(1))?;
        // The typedef table holds every typedef's name with room to spare, in a
        // power-of-two capacity.
        let wanted = (2 * declarations + 4 * GCC_TYPEDEFS.len() + 64).next_power_of_two() as u32;
        if wanted > self.typedef_capacity {
            self.typedefs = context.alloc(wanted as usize)?;
            self.typedef_capacity = wanted;
        }
        self.counts = context.alloc(declarations.max(1) * TABLES)?;
        self.bases = context.alloc(declarations.max(1) * TABLES)?;
        self.errors = context.alloc(declarations.max(1))?;
        self.found = context.alloc(declarations.max(1))?;
        Ok(())
    }
}

/// Reads the declarations of a unit on the device.
pub struct GpuDeclarer {
    context: Arc<Context>,
    kernels: [Function; KERNELS.len()],
    scratch: Scratch,
}

impl GpuDeclarer {
    pub fn new(context: &Arc<Context>, module: &Arc<Module>) -> hearth_gpu::Result<Self> {
        context.set_stack_size(DECLARE_STACK)?;
        let load = |name: &CStr| module.function(name);
        let [typedefs, count, write] = KERNELS;
        let kernels = [load(typedefs)?, load(count)?, load(write)?];
        Ok(Self { context: Arc::clone(context), kernels, scratch: Scratch::new(context)? })
    }

    fn launch(&self, which: usize, params: &DeclareParams, blocks: u32) -> hearth_gpu::Result<u128> {
        let started = Instant::now();
        unsafe { self.kernels[which].launch(blocks, BLOCK, 0, params)? };
        self.context.synchronize()?;
        Ok(started.elapsed().as_nanos())
    }

    /// Reads the declarations the `index` found in `tokens`, whose spellings lie in
    /// `sources` by file and in `arena`, and returns what was read with its timing.
    pub fn declare(
        &mut self,
        tokens: &[PpToken],
        index: &Index,
        sources: &[&[u8]],
        arena: &[u8],
    ) -> Result<(Declarations, Timing), DeclareGpuError> {
        let started = Instant::now();
        let gpu = DeclareGpuError::Gpu;
        let (tokens_count, declarations) = (tokens.len(), index.declarations.len());
        let (bytes, mut starts) =
            (sources.iter().map(|source| source.len()).sum::<usize>(), Vec::with_capacity(sources.len()));
        let mut offset = 0usize;
        for source in sources {
            starts.push(offset as u32);
            offset += source.len();
        }
        self.scratch
            .ensure(&self.context, tokens_count, declarations, sources.len(), bytes, arena.len())
            .map_err(gpu)?;
        self.scratch.tokens_buffer.upload_prefix(tokens).map_err(gpu)?;
        self.scratch.declarations_buffer.upload_prefix(&index.declarations).map_err(gpu)?;
        let mut slab = Vec::with_capacity(bytes);
        for source in sources {
            slab.extend_from_slice(source);
        }
        self.scratch.slab.upload_prefix(&slab).map_err(gpu)?;
        self.scratch.starts.upload_prefix(&starts).map_err(gpu)?;
        self.scratch.arena_buffer.upload_prefix(arena).map_err(gpu)?;
        let upload = started.elapsed();

        let blocks = (declarations as u32).div_ceil(BLOCK).max(1);
        let mut params = DeclareParams {
            tokens: self.scratch.tokens_buffer.as_ptr(),
            token_count: tokens_count as u32,
            declarations: self.scratch.declarations_buffer.as_ptr(),
            declaration_count: declarations as u32,
            slab: Slab { bytes: self.scratch.slab.as_ptr(), starts: self.scratch.starts.as_ptr() },
            arena: self.scratch.arena_buffer.as_ptr(),
            arena_len: arena.len() as u32,
            typedefs: self.scratch.typedefs.as_ptr(),
            typedef_capacity: self.scratch.typedef_capacity,
            counts: self.scratch.counts.as_ptr(),
            bases: self.scratch.bases.as_ptr(),
            specifiers: std::ptr::null_mut(),
            layers: std::ptr::null_mut(),
            pointers: std::ptr::null_mut(),
            suffixes: std::ptr::null_mut(),
            declarators: std::ptr::null_mut(),
            members: std::ptr::null_mut(),
            enumerators: std::ptr::null_mut(),
            params: std::ptr::null_mut(),
            initializers: std::ptr::null_mut(),
            init_declarators: std::ptr::null_mut(),
            attributes: std::ptr::null_mut(),
            errors: self.scratch.errors.as_ptr(),
            found: self.scratch.found.as_ptr(),
        };
        // The predefined typedefs first, then the unit's, until the names settle.
        // The predefined names, placed as the device places them: at the first free
        // slot from their hash.
        let mut names: Vec<u64> = vec![0; self.scratch.typedef_capacity as usize];
        for name in GCC_TYPEDEFS {
            let hash = hearth_abi::pp::expand::name_hash(name.as_bytes());
            let mask = u64::from(self.scratch.typedef_capacity) - 1;
            let mut slot = hash & mask;
            while names[slot as usize] != 0 && names[slot as usize] != hash {
                slot = (slot + 1) & mask;
            }
            names[slot as usize] = hash;
        }
        self.scratch.typedefs.upload(&names).map_err(gpu)?;
        let mut typedef_ns = 0u128;
        let mut launches = 0u32;
        let mut known = names.iter().filter(|&&name| name != 0).count();
        // The error words start clear: a kernel writes one only for a declaration that
        // does not read, and a word of the reading before must not be read again.
        self.scratch.errors.upload(&vec![0u32; declarations]).map_err(gpu)?;
        loop {
            typedef_ns += self.launch(0, &params, blocks).map_err(gpu)?;
            launches += 1;
            self.scratch.typedefs.download(&mut names).map_err(gpu)?;
            let mut errors = vec![0u32; declarations];
            self.scratch.errors.download_prefix(&mut errors).map_err(gpu)?;
            if let Some((declaration, error)) = errors
                .iter()
                .zip(0..)
                .filter_map(|(&word, declaration)| DeclareParams::unpack(word).map(|error| (declaration, error)))
                .next()
            {
                let names = names.iter().filter(|&&name| name != 0).count();
                return Err(DeclareGpuError::TypedefsDidNotEnter {
                    declaration,
                    error,
                    names,
                    capacity: self.scratch.typedef_capacity,
                });
            }
            let found = names.iter().filter(|&&name| name != 0).count();
            if found == known {
                break;
            }
            known = found;
            if launches == MOST_TYPEDEF_LAUNCHES {
                return Err(DeclareGpuError::TypedefsDidNotSettle);
            }
        }
        let mut timing = Timing {
            upload_ns: upload.as_nanos(),
            typedef_ns,
            typedef_launches: launches,
            typedef_names: known,
            ..Timing::default()
        };

        // The counts, laid out into bases by a sum over the declarations.
        timing.count_ns = self.launch(1, &params, blocks).map_err(gpu)?;
        let mut counts = vec![0u32; declarations * TABLES];
        self.scratch.counts.download(&mut counts).map_err(gpu)?;
        let mut bases = vec![0u32; declarations * TABLES];
        let mut totals = [0u32; TABLES];
        for declaration in 0..declarations {
            for table in 0..TABLES {
                bases[declaration * TABLES + table] = totals[table];
                totals[table] += counts[declaration * TABLES + table];
            }
        }
        self.scratch.bases.upload(&bases).map_err(gpu)?;
        self.scratch.tables.ensure(&self.context, &totals).map_err(gpu)?;
        let tables = self.scratch.tables.pointers();
        params.specifiers = tables.specifiers;
        params.layers = tables.layers;
        params.pointers = tables.pointers;
        params.suffixes = tables.suffixes;
        params.declarators = tables.declarators;
        params.members = tables.members;
        params.enumerators = tables.enumerators;
        params.params = tables.params;
        params.initializers = tables.initializers;
        params.init_declarators = tables.init_declarators;
        params.attributes = tables.attributes;

        timing.write_ns = self.launch(2, &params, blocks).map_err(gpu)?;
        let downloading = Instant::now();
        let mut found = self.scratch.tables.download(&totals).map_err(gpu)?;
        found.declarations = zeroed(declarations);
        self.scratch.found.download_prefix(&mut found.declarations).map_err(gpu)?;
        let mut errors = vec![0u32; declarations];
        self.scratch.errors.download_prefix(&mut errors).map_err(gpu)?;
        found.errors = errors
            .iter()
            .zip(0..)
            .filter_map(|(&word, declaration)| DeclareParams::unpack(word).map(|error| (declaration, error)))
            .collect();
        timing.download_ns = downloading.elapsed().as_nanos();
        timing.total_ns = started.elapsed().as_nanos();
        Ok((found, timing))
    }
}

/// Differences between what the device read and what the host did, a few of each kind.
pub fn differences(device: &Declarations, host: &Declarations) -> Vec<String> {
    let mut found = Vec::new();
    macro_rules! table {
        ($($field:ident),*) => {
            $(if device.$field.len() != host.$field.len() {
                found.push(format!("{} records in `{}`: device {}, host {}", stringify!($field), stringify!($field), device.$field.len(), host.$field.len()));
            } else if let Some(at) = (0..device.$field.len()).find(|&at| device.$field[at] != host.$field[at]) {
                found.push(format!("record {at} of `{}`: device {:?}, host {:?}", stringify!($field), device.$field[at], host.$field[at]));
            })*
        };
    }
    table!(
        specifiers,
        layers,
        pointers,
        suffixes,
        declarators,
        members,
        enumerators,
        params,
        initializers,
        init_declarators,
        attributes
    );
    found.truncate(16);
    if device.errors != host.errors {
        found.push(format!("errors: device {:?}, host {:?}", device.errors.first(), host.errors.first()));
    }
    found
}
