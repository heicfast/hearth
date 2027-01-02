//! A unit's object file: every function body typed, lowered and emitted through
//! `hearth-codegen`, and every object of static storage duration placed with its
//! initializer — the path a translation unit takes to the bytes `ld` links, on the
//! host. The unit is the emitter's oracle: its types, its symbols, its strings.

use std::collections::BTreeMap;

use hearth_abi::bind::{SymbolKind, Tables, unqualified};
use hearth_abi::index::NO_TOKEN;
use hearth_abi::ir::{Ir, IrArg};
use hearth_abi::types::{Member, NO_TYPE, Param, Type, TypeId};
use hearth_codegen::{Codegen, EmitError, Function, Static, StaticRelocation, StaticTarget, Symbol, Unit as CodeUnit};
use hearth_elf::Object;

use crate::bind::Bound;
use crate::declare::Unit;
use crate::init;

/// Why a unit has no object.
#[derive(Debug, thiserror::Error)]
pub enum ObjectError {
    /// A body could not be read.
    #[error("a body could not be read: {0:?}")]
    Body(hearth_abi::body::BodyError),
    /// A body could not be typed: the function's declaration, by position, and the error.
    #[error("the body of declaration {0} could not be typed: {1:?}")]
    Typed(u32, hearth_abi::sema::SemaError),
    /// A body could not be lowered.
    #[error("a body could not be lowered: {0:?}")]
    Lowered(hearth_abi::lower::LowerError),
    /// The initializers that could not be written, with their errors.
    #[error("{0} initializers could not be written; the first: {1:?}")]
    Initialized(usize, (u64, hearth_abi::init::InitError)),
    /// The emitter refused something.
    #[error(transparent)]
    Emitted(#[from] EmitError),
}

/// The unit as the emitter's oracle, with the private names of the static objects its
/// bodies declare, which the object file gives them.
struct Oracle<'u> {
    unit: &'u Unit<'u>,
    labels: BTreeMap<u64, &'u str>,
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

impl CodeUnit for Oracle<'_> {
    fn params(&self, of: TypeId) -> &[Param] {
        let ty = self.unit.ty(of);
        &self.unit.params[ty.record as usize..(ty.record + ty.record_len) as usize]
    }

    fn symbol(&self, name: u64) -> Option<Symbol<'_>> {
        match self.unit.symbol(name) {
            Some(symbol) => {
                let spelled =
                    self.labels.get(&name).copied().map(str::as_bytes).unwrap_or_else(|| self.unit.text(name));
                Some(Symbol { name: spelled, kind: symbol.kind, storage: symbol.storage, defined: symbol.definition })
            }
            // A body's static object is not a symbol of the unit's scope: it is an object
            // of the file under the private name the unit gives it, which its
            // expressions name by their identifier.
            None => {
                self.unit.block_statics.iter().find(|found| found.name == name)?;
                let label = self.labels.get(&name).copied().map(str::as_bytes)?;
                Some(Symbol {
                    name: label,
                    kind: SymbolKind::Object,
                    storage: hearth_abi::declare::STATIC,
                    defined: true,
                })
            }
        }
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
        return Err(ObjectError::Initialized(initializers.errors.len(), *first));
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
        let body = unit.read_body(open, close).map_err(ObjectError::Body)?;
        unit.typing = which as u32;
        unit.type_body(function, body).map_err(|error| ObjectError::Typed(which as u32, error))?;
        unit.ir.clear();
        unit.ir_args.clear();
        unit.asm.clear();
        hearth_abi::lower::lower(unit, body).map_err(ObjectError::Lowered)?;
        let ir = std::mem::take(&mut unit.ir);
        let args = std::mem::take(&mut unit.ir_args);
        let spelled = String::from_utf8_lossy(unit.text(name)).into_owned();
        functions.push((spelled, function, ir, args));
    }
    // The bodies' static objects, named as GCC names them once every body is typed.
    let block = init::block_objects(unit);
    let labels: BTreeMap<u64, &str> =
        block.iter().map(|object| (object.name, object.label.as_deref().expect("a body's object is named"))).collect();
    let oracle = Oracle { unit, labels };
    let mut object = Object::new();
    let sections = Codegen::sections(&mut object);
    let mut codegen = Codegen::new(&mut object, sections);
    for (name, ty, ir, args) in &functions {
        codegen.function(&oracle, &Function { name, ty: *ty, ir, args })?;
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
        ));
    }
    for symbol in &unit.symbols {
        if symbol.kind != SymbolKind::Object
            || !symbol.definition
            || initializers.objects.iter().any(|object| object.name == symbol.name)
            || block.iter().any(|object| object.name == symbol.name)
        {
            continue;
        }
        statics.push(Placed::new(spelled(unit, symbol.name), symbol.ty, None, Vec::new()));
    }
    for object in &block {
        let ty = unit.block_statics.iter().find(|found| found.name == object.name).expect("the body's object").ty;
        let relocations = relocations_of(object, &unit.static_data.strings);
        let zero = object.image.iter().all(|byte| *byte == 0) && relocations.is_empty();
        statics.push(Placed::new(spelled(unit, object.name), ty, (!zero).then(|| object.image.clone()), relocations));
    }
    for placed in &statics {
        let placed = Static {
            name: &placed.name,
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
    ty: TypeId,
    image: Option<Vec<u8>>,
    relocations: Vec<StaticRelocation<'a>>,
}

impl<'a> Placed<'a> {
    fn new(name: String, ty: TypeId, image: Option<Vec<u8>>, relocations: Vec<StaticRelocation<'a>>) -> Self {
        Placed { name, ty, image, relocations }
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

/// The symbol's spelling.
fn spelled(unit: &Unit<'_>, name: u64) -> String {
    String::from_utf8_lossy(unit.text(name)).into_owned()
}
