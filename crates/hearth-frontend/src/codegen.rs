//! A unit's object file: every function body typed, lowered and emitted through
//! `hearth-codegen`, and every object of static storage duration placed with its
//! initializer — the path a translation unit takes to the bytes `ld` links, on the
//! host. The unit is the emitter's oracle: its types, its symbols, its strings.

use std::collections::{BTreeMap, HashMap, HashSet};

use hearth_abi::bind::{SymbolKind, Tables, unqualified};
use hearth_abi::index::NO_TOKEN;
use hearth_abi::init::Target;
use hearth_abi::ir::{Ir, IrArg, IrAsm, Op};
use hearth_abi::pp::expand::SPELLING_ARENA;
use hearth_abi::types::{Member, NO_TYPE, Param, Type, TypeId};
use hearth_codegen::{Codegen, EmitError, Function, Static, StaticRelocation, StaticTarget, Symbol, Unit as CodeUnit};
use hearth_elf::Object;

use crate::bind::Bound;
use crate::declare::Unit;
use crate::init;
use hearth_emit::data;

/// Why a unit has no object.
#[derive(Debug, thiserror::Error)]
pub enum ObjectError {
    /// A body could not be read: the function's name, the error, and the token it is
    /// at, as text.
    #[error("the body of `{0}` could not be read: {1:?} at `{2}`")]
    Body(String, hearth_abi::body::BodyError, String),
    /// A body could not be typed: the function's declaration, by position, and the error.
    #[error("the body of the function declared at {0} could not be typed: {1:?}")]
    Typed(u32, hearth_abi::sema::SemaError),
    /// A body could not be lowered: the function's name, and the error.
    #[error("the body of `{0}` could not be lowered: {1:?}")]
    Lowered(String, hearth_abi::lower::LowerError),
    /// The initializers that could not be written, with their errors.
    #[error("{0} initializers could not be written; the first, of `{1}`, {2:?} at `{3}`")]
    Initialized(usize, String, hearth_abi::init::InitError, String),
    /// The emitter refused something in the function `0`.
    #[error("the function `{0}`: {1}")]
    Function(String, #[source] EmitError),
    /// The emitter refused something outside a function's body.
    #[error(transparent)]
    Emitted(#[from] EmitError),
}

/// The unit's objects of static storage duration as the data writer takes them: the
/// initialized ones, the objects defined without an initializer, and those its bodies
/// declare, each with the addresses its image holds.
pub fn statics(unit: &Unit<'_>, initializers: &init::Initializers, block: &[init::Object]) -> Vec<data::Object> {
    let spelled = |name: u64| String::from_utf8_lossy(unit.text(name)).into_owned();
    let addresses = |relocations: &[init::Relocation], strings: &[Vec<u8>]| -> Vec<data::Address> {
        relocations
            .iter()
            .map(|relocation| data::Address {
                offset: relocation.offset,
                addend: relocation.addend,
                target: match relocation.target {
                    Target::Symbol(name) => data::Target::Symbol(spelled(name)),
                    Target::String(at) => data::Target::String(strings[at as usize].clone()),
                },
            })
            .collect()
    };
    let mut objects = Vec::new();
    for object in &initializers.objects {
        let symbol = unit.symbol(object.name).expect("an initialized object is a symbol of the unit");
        objects.push(data::Object {
            name: spelled(object.name),
            global: symbol.storage & hearth_abi::declare::STATIC == 0,
            ty: symbol.ty,
            image: Some(object.image.clone()),
            addresses: addresses(&object.relocations, &initializers.strings),
        });
    }
    for symbol in &unit.symbols {
        if symbol.kind != SymbolKind::Object
            || !symbol.definition
            || initializers.objects.iter().any(|object| object.name == symbol.name)
            // A body's object of the same name as a unit's is another object: the
            // declaration tells them apart.
            || block.iter().any(|object| object.name == symbol.name && object.declaration == symbol.declaration)
        {
            continue;
        }
        objects.push(data::Object {
            name: spelled(symbol.name),
            global: symbol.storage & hearth_abi::declare::STATIC == 0,
            ty: symbol.ty,
            image: None,
            addresses: Vec::new(),
        });
    }
    for object in block {
        // Bodies may each hold a static object of one name: the init-declarator that
        // declares the object tells them apart.
        let ty = unit
            .block_statics
            .iter()
            .find(|found| found.name == object.name && found.declarator == object.declarator)
            .expect("the body's object")
            .ty;
        objects.push(data::Object {
            name: object.label.clone().expect("a body's object is named"),
            global: false,
            ty,
            image: Some(object.image.clone()),
            addresses: addresses(&object.relocations, &unit.static_data.strings),
        });
    }
    objects
}

/// A function body read, typed and lowered, waiting for its registers.
struct Lowered {
    name: String,
    ty: TypeId,
    /// Whether the function has external linkage: a `static` one is a local symbol of
    /// its unit, whatever another unit defines under the name.
    global: bool,
    ir: Vec<Ir>,
    args: Vec<IrArg>,
    asm: Vec<IrAsm>,
}

/// Why a unit has no object through the emitter that allocates registers.
#[derive(Debug, thiserror::Error)]
pub enum AllocatedError {
    /// A body could not be read: the declaration, by position, and the error.
    #[error("the body of declaration {0} could not be read: {1:?}")]
    Body(u32, hearth_abi::body::BodyError),
    /// A body could not be typed: the declaration, by position, and the error.
    #[error("the body of declaration {0} could not be typed: {1:?}")]
    Typed(u32, hearth_abi::sema::SemaError),
    /// A body could not be lowered.
    #[error("a body could not be lowered: {0:?}")]
    Lowered(hearth_abi::lower::LowerError),
    /// The initializers that could not be written, with their errors.
    #[error("{0} initializers could not be written; the first: {1:?}")]
    Initialized(usize, (u64, hearth_abi::init::InitError)),
    /// The allocation refused something of the function.
    #[error("{0}: the allocation: {1:?}")]
    Allocated(String, hearth_emit::regalloc::Error),
    /// The emitter refused something of the function.
    #[error("{0}: the emission: {1}")]
    Emitted(String, hearth_emit::text::Error),
    /// The encoder refused something of the function, an `asm` statement among it.
    #[error("{0}: the encoding: {1}")]
    Encoded(String, hearth_emit::bytes::Error),
    /// The object writer refused something.
    #[error(transparent)]
    Object(#[from] hearth_emit::object::Error),
}

/// A function through the emitter that allocates registers: its records, its bytes
/// when it has no `asm` statement, and the symbols its records name.
struct Allocated {
    name: String,
    /// Whether the function has external linkage: a `static` one is the unit's own.
    global: bool,
    pieces: Vec<hearth_emit::inst::Piece>,
    symbols: Vec<String>,
    code: Option<hearth_emit::bytes::Code>,
    strings: Vec<Vec<u8>>,
}

/// The `static` functions declared `inline` that no other body names, by the hash of
/// each name: as GCC's units have none, their code is not written. A body's own
/// reference to itself — a recursive function nothing else calls — does not count.
fn inline_unreferenced(unit: &Unit<'_>, bodies: &[(&str, &[Ir])]) -> HashSet<u64> {
    let mut named: HashMap<u64, usize> = HashMap::new();
    let mut own: HashMap<u64, usize> = HashMap::new();
    for (name, ir) in bodies {
        let hash = hearth_abi::pp::expand::name_hash(name.as_bytes());
        for record in *ir {
            if record.op == Op::Symbol {
                *named.entry(record.bits).or_default() += 1;
                if record.bits == hash {
                    *own.entry(hash).or_default() += 1;
                }
            }
        }
    }
    bodies
        .iter()
        .map(|(name, _)| hearth_abi::pp::expand::name_hash(name.as_bytes()))
        .filter(|hash| {
            unit.symbol(*hash).is_some_and(|symbol| {
                symbol.storage & hearth_abi::declare::STATIC != 0 && symbol.flags & hearth_abi::bind::INLINE != 0
            }) && named.get(hash).copied().unwrap_or(0) == own.get(hash).copied().unwrap_or(0)
        })
        .collect()
}

/// The unit's bodies lowered, in the order of the declarations.
fn lowered(unit: &mut Unit<'_>, index: &crate::index::Index) -> Result<Vec<Lowered>, AllocatedError> {
    let mut bodies = Vec::new();
    for which in 0..index.declarations.len() {
        let open = index.declarations[which].body;
        if open == NO_TOKEN {
            continue;
        }
        let close = index.partner[open as usize];
        let record = unit.records.declarations[which];
        let init = unit.records.init_declarators[record.declarators.start as usize];
        let name = unit.records.declarators[init.declarator as usize].name;
        let function = unit.symbol(name).map(|symbol| symbol.ty).unwrap_or(NO_TYPE);
        let global = unit.symbol(name).is_none_or(|symbol| symbol.storage & hearth_abi::declare::STATIC == 0);
        let body = unit.read_body(open, close).map_err(|error| AllocatedError::Body(which as u32, error))?;
        unit.typing = which as u32;
        unit.type_body(function, body).map_err(|error| AllocatedError::Typed(which as u32, error))?;
        unit.ir.clear();
        unit.ir_args.clear();
        unit.asm.clear();
        hearth_abi::lower::lower(unit, body).map_err(AllocatedError::Lowered)?;
        bodies.push(Lowered {
            name: spelled(unit, name),
            ty: function,
            global,
            ir: std::mem::take(&mut unit.ir),
            args: std::mem::take(&mut unit.ir_args),
            asm: std::mem::take(&mut unit.asm),
        });
    }
    Ok(bodies)
}

/// The unit through the emitter that allocates registers: every body lowered, its
/// registers allocated and its instructions chosen, the unit's objects of static
/// storage duration taken. The objects are the caller's to place.
fn allocated(
    unit: &mut Unit<'_>,
    bound: &Bound,
    index: &crate::index::Index,
    optimize: u8,
) -> Result<(Vec<Allocated>, Vec<data::Object>), AllocatedError> {
    let initializers = init::initialize(unit, bound);
    if let Some(first) = initializers.errors.first() {
        return Err(AllocatedError::Initialized(initializers.errors.len(), *first));
    }
    // `HEARTH_PROFILE` prints the time of each phase of the emitter over the unit:
    // the lowering, the allocation, the selection and the encoding.
    let profile = std::env::var_os("HEARTH_PROFILE").is_some();
    let started = std::time::Instant::now();
    let mut bodies = lowered(unit, index)?;
    let (mut allocating, mut selecting, mut encoding) = (0.0f64, 0.0f64, 0.0f64);
    if profile {
        eprintln!("lowered {} bodies in {:.2}s", bodies.len(), started.elapsed().as_secs_f64());
    }
    if optimize >= 1 {
        // A call to a small function of the unit takes that function's records, again
        // until no call does: a function whose calls were taken may then be taken
        // itself. A function is never taken into itself, so this ends.
        let types = unit.types.clone();
        let type_of = |ty| types[ty as usize];
        let params = unit.params.clone();
        loop {
            let functions: Vec<(u64, TypeId, Vec<Ir>)> = bodies
                .iter()
                .map(|body| (hearth_abi::pp::expand::name_hash(body.name.as_bytes()), body.ty, body.ir.clone()))
                .collect();
            let callees: Vec<hearth_emit::inline::Inlinee<'_>> = functions
                .iter()
                .map(|(name, ty, ir)| hearth_emit::inline::Inlinee { name: *name, ty: *ty, params: &params, ir })
                .collect();
            let mut taken = 0;
            for body in &mut bodies {
                taken += hearth_emit::inline::inline(&mut body.ir, &body.args, &callees, &type_of);
            }
            if taken == 0 {
                break;
            }
        }
    }
    let unreferenced = inline_unreferenced(
        unit,
        &bodies.iter().map(|body| (body.name.as_str(), body.ir.as_slice())).collect::<Vec<_>>(),
    );
    bodies.retain(|body| !unreferenced.contains(&hearth_abi::pp::expand::name_hash(body.name.as_bytes())));
    let block = init::block_objects(unit);
    let types = unit.types.clone();
    let type_of = move |ty| types[ty as usize];
    let members = unit.members.clone();
    let params = unit.params.clone();
    let strings = unit.strings.clone();
    let labels: BTreeMap<u32, &str> = block
        .iter()
        .map(|object| (object.declarator, object.label.as_deref().expect("a body's object is named")))
        .collect();
    let mut functions = Vec::new();
    for body in bodies {
        let phase = std::time::Instant::now();
        let allocation = hearth_emit::regalloc::allocate(&body.ir, &body.args, &body.asm, &type_of)
            .map_err(|error| AllocatedError::Allocated(body.name.clone(), error))?;
        let frame = hearth_emit::frame::layout(&body.ir, body.ty, &allocation, &type_of, &body.args);
        if profile {
            allocating += phase.elapsed().as_secs_f64();
        }
        let phase = std::time::Instant::now();
        let name = body.name.as_str();
        // A symbol of the unit by the hash of its name; an object of a body by the
        // declarator declaring it, under the private name the object file gives it.
        let symbol = |hash: u64, declarator: u32| {
            if declarator != hearth_abi::ir::NO_REG {
                return labels.get(&declarator).map(|label| hearth_emit::text::Symbol {
                    name: label,
                    function: false,
                    defined: true,
                });
            }
            unit.symbol(hash).map(|found| hearth_emit::text::Symbol {
                name: std::str::from_utf8(unit.text(hash)).unwrap_or(""),
                function: found.kind == SymbolKind::Function,
                defined: found.definition,
            })
        };
        let function = hearth_emit::text::Function {
            name,
            global: body.global,
            ty: body.ty,
            ir: &body.ir,
            args: &body.args,
            asm: &body.asm,
            strings: &strings,
            members: &members,
            params: &params,
            symbol: &symbol,
        };
        let (pieces, symbols) = hearth_emit::text::pieces(&function, &type_of, &allocation, &frame)
            .map_err(|error| AllocatedError::Emitted(body.name.clone(), error))?;
        if profile {
            selecting += phase.elapsed().as_secs_f64();
        }
        let phase = std::time::Instant::now();
        // An `asm` statement is the assembler's to read: the encoder refuses it, and the
        // object has no bytes for the function; the assembly does. Any other refusal of
        // the encoder is the function's error, named as that.
        let code = match hearth_emit::bytes::encode(&pieces) {
            Ok(code) => Some(code),
            Err(hearth_emit::bytes::Error::Asm) => None,
            Err(error) => return Err(AllocatedError::Encoded(body.name.clone(), error)),
        };
        if profile {
            encoding += phase.elapsed().as_secs_f64();
        }
        functions.push(Allocated {
            name: body.name,
            global: body.global,
            pieces,
            symbols,
            code,
            strings: strings.clone(),
        });
    }
    if profile {
        eprintln!(
            "allocating {allocating:.2}s selecting {selecting:.2}s encoding {encoding:.2}s total {:.2}s",
            started.elapsed().as_secs_f64()
        );
    }
    Ok((functions, statics(unit, &initializers, &block)))
}

/// The unit's object through the emitter that allocates registers: the functions'
/// bytes through `hearth-x86`, written through `hearth-elf` with the unit's objects.
/// A function with an `asm` statement has no bytes: the error names it.
pub fn allocated_object(
    unit: &mut Unit<'_>,
    bound: &Bound,
    index: &crate::index::Index,
) -> Result<Vec<u8>, AllocatedError> {
    allocated_object_at(unit, bound, index, 0)
}

/// As [`allocated_object`], with the optimizer tier `optimize`: 1 takes the place of
/// calls to small functions of the unit with their records.
pub fn allocated_object_at(
    unit: &mut Unit<'_>,
    bound: &Bound,
    index: &crate::index::Index,
    optimize: u8,
) -> Result<Vec<u8>, AllocatedError> {
    let (functions, objects) = allocated(unit, bound, index, optimize)?;
    let types = unit.types.clone();
    let type_of = move |ty| types[ty as usize];
    let symbols: Vec<Vec<hearth_emit::text::Symbol>> = functions
        .iter()
        .map(|function| {
            function
                .symbols
                .iter()
                .map(|name| {
                    let found = unit.symbol(hearth_abi::pp::expand::name_hash(name.as_bytes()));
                    hearth_emit::text::Symbol {
                        name: name.as_str(),
                        function: found.is_some_and(|found| found.kind == SymbolKind::Function),
                        defined: found.is_some_and(|found| found.definition),
                    }
                })
                .collect()
        })
        .collect();
    let mut encoded: Vec<hearth_emit::object::Function<'_>> = Vec::new();
    for (function, symbols) in functions.iter().zip(&symbols) {
        // An `asm` statement is the assembler's to read: the encoder refuses it.
        let Some(code) = function.code.as_ref() else {
            return Err(AllocatedError::Encoded(function.name.clone(), hearth_emit::bytes::Error::Asm));
        };
        encoded.push(hearth_emit::object::Function {
            name: &function.name,
            global: function.global,
            code,
            strings: &function.strings,
            symbols,
        });
    }
    hearth_emit::object::object(&encoded, &objects, &type_of).map_err(AllocatedError::Object)
}

/// The unit's allocated code as the AT&T assembly GNU `as` takes: every function's
/// records rendered, with the unit's objects of static storage duration.
pub fn allocated_assembly(
    unit: &mut Unit<'_>,
    bound: &Bound,
    index: &crate::index::Index,
) -> Result<String, AllocatedError> {
    allocated_assembly_at(unit, bound, index, 0)
}

/// As [`allocated_assembly`], with the optimizer tier `optimize`, as
/// [`allocated_object_at`] takes it.
pub fn allocated_assembly_at(
    unit: &mut Unit<'_>,
    bound: &Bound,
    index: &crate::index::Index,
    optimize: u8,
) -> Result<String, AllocatedError> {
    let (functions, objects) = allocated(unit, bound, index, optimize)?;
    let types = unit.types.clone();
    let type_of = move |ty| types[ty as usize];
    let mut text = String::new();
    for function in &functions {
        let spelled = |at: u32| function.symbols[at as usize].as_str();
        text.push_str(&hearth_emit::inst::text(
            &function.pieces,
            &function.name,
            function.global,
            &spelled,
            &function.strings,
        ));
    }
    let mut data = hearth_emit::data::Data::new();
    for object in &objects {
        data.place(object, &type_of).map_err(|error| AllocatedError::Emitted(object.name.clone(), error))?;
    }
    text.push_str(&data.finish());
    Ok(text)
}

/// The unit as the emitter's oracle, with the private names of the static objects its
/// bodies declare, which the object file gives them, by the declarator that declares
/// each: two bodies may declare static objects of one name.
struct Oracle<'u> {
    unit: &'u Unit<'u>,
    labels: BTreeMap<u32, &'u str>,
}

impl hearth_codegen::Layout for Oracle<'_> {
    fn ty(&self, id: TypeId) -> Type {
        self.unit.ty(unqualified(self.unit, id))
    }

    fn members(&self, of: TypeId) -> &[Member] {
        let ty = self.unit.ty(of);
        &self.unit.members[ty.record as usize..(ty.record + ty.record_len) as usize]
    }
}

impl Oracle<'_> {
    /// The private name the object file gives the body's static object its
    /// init-declarator `declarator` declares.
    fn label(&self, declarator: u32) -> Option<&'_ str> {
        self.labels.get(&declarator).copied()
    }
}

impl CodeUnit for Oracle<'_> {
    fn params(&self, of: TypeId) -> &[Param] {
        let ty = self.unit.ty(of);
        &self.unit.params[ty.record as usize..(ty.record + ty.record_len) as usize]
    }

    fn symbol(&self, name: u64) -> Option<Symbol<'_>> {
        match self.unit.symbol(name) {
            Some(symbol) => Some(Symbol {
                name: self.unit.text(name),
                kind: symbol.kind,
                storage: symbol.storage,
                defined: symbol.definition,
            }),
            // What the unit's scope does not hold: a library function a builtin
            // stands for, which the unit may not declare; or a static object of a
            // body an initializer names by its identifier, which the object file
            // gives its private name — found only when the name is the one object's,
            // as an initializer's address does not say which body's it is.
            None => {
                if let Some(function) = hearth_abi::builtins::library_of(name) {
                    return Some(Symbol {
                        name: function.as_bytes(),
                        kind: SymbolKind::Function,
                        storage: 0,
                        defined: false,
                    });
                }
                let mut objects = self.unit.block_statics.iter().filter(|found| found.name == name);
                let object = objects.next()?;
                if objects.next().is_some() {
                    return None;
                }
                let label = self.label(object.declarator).map(str::as_bytes)?;
                Some(Symbol {
                    name: label,
                    kind: SymbolKind::Object,
                    storage: hearth_abi::declare::STATIC,
                    defined: true,
                })
            }
        }
    }

    fn body_static(&self, declarator: u32) -> Option<Symbol<'_>> {
        let label = self.label(declarator).map(str::as_bytes)?;
        Some(Symbol { name: label, kind: SymbolKind::Object, storage: hearth_abi::declare::STATIC, defined: true })
    }

    fn string(&self, constant: u32) -> Option<&[u8]> {
        self.unit.strings.get(constant as usize).map(|bytes| bytes.as_slice())
    }
}

/// The relocatable object of the unit `unit`, whose names the binding pass bound in
/// `bound`: every function body emitted, the unit's objects of static storage
/// duration and those of its bodies placed with their initializers, and the string
/// constants they use.
///
/// The bodies are typed and lowered here, in the order of the declarations; a body
/// that could not be typed or lowered is the error, and nothing is written.
pub fn object(unit: &mut Unit<'_>, bound: &Bound, index: &crate::index::Index) -> Result<Vec<u8>, ObjectError> {
    // The unit's initialized objects are written before the bodies are typed: the
    // bodies append the strings of their own static objects to the same data.
    let initializers = init::initialize(unit, bound);
    if let Some(first) = initializers.errors.first() {
        let token = (first.1.at.saturating_sub(6)..=first.1.at + 6)
            .map(|at| expansion_token(unit, at))
            .collect::<Vec<_>>()
            .join(" ");
        return Err(ObjectError::Initialized(initializers.errors.len(), spelled(unit, first.0), first.1, token));
    }
    let mut functions: Vec<(String, TypeId, Vec<Ir>, Vec<IrArg>)> = Vec::new();
    for which in 0..index.declarations.len() {
        if index.declarations[which].body == NO_TOKEN {
            continue;
        }
        let open = index.declarations[which].body;
        let close = index.partner[open as usize];
        let record = unit.records.declarations[which];
        let init = unit.records.init_declarators[record.declarators.start as usize];
        let name = unit.records.declarators[init.declarator as usize].name;
        let function = unit.symbol(name).map(|symbol| symbol.ty).unwrap_or(NO_TYPE);
        let body = unit.read_body(open, close).map_err(|error| {
            let token = (error.at.saturating_sub(8)..=error.at + 8)
                .map(|at| expansion_token(unit, at))
                .collect::<Vec<_>>()
                .join(" ");
            ObjectError::Body(String::from_utf8_lossy(unit.text(name)).into_owned(), error, token)
        })?;
        unit.typing = which as u32;
        unit.type_body(function, body).map_err(|error| ObjectError::Typed(which as u32, error))?;
        unit.ir.clear();
        unit.ir_args.clear();
        unit.asm.clear();
        let spelled = String::from_utf8_lossy(unit.text(name)).into_owned();
        hearth_abi::lower::lower(unit, body).map_err(|error| ObjectError::Lowered(spelled.clone(), error))?;
        let ir = std::mem::take(&mut unit.ir);
        let args = std::mem::take(&mut unit.ir_args);
        functions.push((spelled, function, ir, args));
    }
    let unreferenced = inline_unreferenced(
        unit,
        &functions.iter().map(|(name, _, ir, _)| (name.as_str(), ir.as_slice())).collect::<Vec<_>>(),
    );
    functions.retain(|(name, ..)| !unreferenced.contains(&hearth_abi::pp::expand::name_hash(name.as_bytes())));
    // The bodies' static objects, named as GCC names them once every body is typed.
    let block = init::block_objects(unit);
    let labels: BTreeMap<u32, &str> = block
        .iter()
        .map(|object| (object.declarator, object.label.as_deref().expect("a body's object is named")))
        .collect();
    let oracle = Oracle { unit, labels };
    let mut object = Object::new();
    let sections = Codegen::sections(&mut object);
    let mut codegen = Codegen::new(&mut object, sections);
    // The records of every body, for looking at a function the emitter refuses; of
    // the bodies whose name the variable names, when it names one.
    if let Some(wanted) = std::env::var_os("HEARTH_DUMP_IR") {
        for (name, _, ir, _) in &functions {
            if !wanted.is_empty() && wanted != name.as_str() {
                continue;
            }
            eprintln!("== {name}");
            for (at, record) in ir.iter().enumerate() {
                eprintln!("{at} {record:?}");
            }
        }
    }
    for (name, ty, ir, args) in &functions {
        codegen
            .function(&oracle, &Function { name, ty: *ty, ir, args })
            .map_err(|error| ObjectError::Function(name.clone(), error))?;
    }
    // The unit's objects with their initializers; those without, in `.bss`; then the
    // bodies', whose image that is all zeros without an address in it is `.bss` too,
    // as GCC places it.
    let mut statics: Vec<Placed<'_>> = Vec::new();
    for object in &initializers.objects {
        let relocations = relocations_of(object, &initializers.strings);
        let at = unit
            .records
            .init_declarators
            .iter()
            .position(|d| unit.records.declarators[d.declarator as usize].name == object.name)
            .expect("the object's declarator");
        statics.push(Placed::new(
            spelled(unit, object.name),
            bound.declared[at],
            Some(object.image.clone()),
            relocations,
            hearth_codegen::NO_DECLARATOR,
        ));
    }
    for symbol in &unit.symbols {
        if symbol.kind != SymbolKind::Object
            || !symbol.definition
            || initializers.objects.iter().any(|object| object.name == symbol.name)
            // A body's object of the same name as a unit's is another object: the
            // declaration tells them apart.
            || block.iter().any(|object| object.name == symbol.name && object.declaration == symbol.declaration)
        {
            continue;
        }
        statics.push(Placed::new(
            spelled(unit, symbol.name),
            symbol.ty,
            None,
            Vec::new(),
            hearth_codegen::NO_DECLARATOR,
        ));
    }
    for object in &block {
        let ty = unit
            .block_statics
            .iter()
            .find(|found| found.declarator == object.declarator)
            .expect("the body's object")
            .ty;
        let relocations = relocations_of(object, &unit.static_data.strings);
        let zero = object.image.iter().all(|byte| *byte == 0) && relocations.is_empty();
        statics.push(Placed::new(
            spelled(unit, object.name),
            ty,
            (!zero).then(|| object.image.clone()),
            relocations,
            object.declarator,
        ));
    }
    for placed in &statics {
        let placed = Static {
            name: &placed.name,
            declarator: placed.declarator,
            ty: placed.ty,
            image: placed.image.as_deref(),
            relocations: &placed.relocations,
        };
        codegen.static_object(&oracle, &placed)?;
    }
    Ok(object.write().map_err(EmitError::Object)?)
}

/// An object of static storage duration to place: its name in the unit, its type, its
/// image ([`None`] for `.bss`]) and the addresses in the image.
struct Placed<'a> {
    name: String,
    /// The init-declarator of a body's object, which names it in the object file;
    /// [`hearth_codegen::NO_DECLARATOR`] for an object of the unit.
    declarator: u32,
    ty: TypeId,
    image: Option<Vec<u8>>,
    relocations: Vec<StaticRelocation<'a>>,
}

impl<'a> Placed<'a> {
    fn new(
        name: String,
        ty: TypeId,
        image: Option<Vec<u8>>,
        relocations: Vec<StaticRelocation<'a>>,
        declarator: u32,
    ) -> Self {
        Placed { name, declarator, ty, image, relocations }
    }
}

/// The addresses an object's image holds, as the emitter takes them.
fn relocations_of<'a>(object: &'a init::Object, strings: &'a [Vec<u8>]) -> Vec<StaticRelocation<'a>> {
    object
        .relocations
        .iter()
        .map(|relocation| StaticRelocation {
            offset: relocation.offset,
            target: match relocation.target {
                hearth_abi::init::Target::Symbol(name) => StaticTarget::Symbol(name),
                hearth_abi::init::Target::String(at) => StaticTarget::String(&strings[at as usize]),
            },
            addend: relocation.addend,
        })
        .collect()
}

/// The text of the token `at`, as the unit's sources spell it.
fn expansion_token(unit: &Unit<'_>, at: u32) -> String {
    let Some(token) = unit.tokens.get(at as usize) else {
        return "the end".into();
    };
    let source = if token.file == SPELLING_ARENA { unit.arena } else { unit.sources[token.file as usize] };
    let end = (token.off + token.len) as usize;
    String::from_utf8_lossy(&source[token.off as usize..end]).into_owned()
}

/// The symbol's spelling.
fn spelled(unit: &Unit<'_>, name: u64) -> String {
    String::from_utf8_lossy(unit.text(name)).into_owned()
}
