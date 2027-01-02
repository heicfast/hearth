//! Static initializers on the host: the objects a [`Unit`] defines with an initializer,
//! written as their images by `hearth_abi::init`, with the strings and the relocations
//! their addresses need.

use hearth_abi::bind::{SymbolKind, Tables};
use hearth_abi::declare::NO_NODE;
use hearth_abi::init;
use hearth_abi::init::Target;
use hearth_abi::types::NO_TYPE;

use crate::bind::Bound;
use crate::declare::Unit;

/// An address an object's image holds: the word at `offset` holds the address of
/// `target` plus `addend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Relocation {
    pub offset: u64,
    pub target: Target,
    pub addend: i64,
}

/// An object of static storage duration with its initializer written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Object {
    pub name: u64,
    /// The declaration, by number of position: the object's own, or the function's
    /// for an object of a function body.
    pub declaration: u32,
    /// The init-declarator that declares the object: what tells a body's objects of
    /// the same name apart.
    pub declarator: u32,
    /// The object's bytes, the words an address goes in left zero.
    pub image: Vec<u8>,
    pub relocations: Vec<Relocation>,
    /// The private symbol of an object of a function body, `name.N` as GCC names it;
    /// [`None`] for an object of the unit, whose symbol is its name.
    pub label: Option<String>,
}

/// The strings the initialized objects hold the addresses of, each with its
/// terminator, by index; and the relocations recorded since the last
/// [`Data::relocations_taken`].
#[derive(Debug, Default)]
pub struct Data {
    pub strings: Vec<Vec<u8>>,
    relocations: Vec<Relocation>,
}

impl Data {
    /// An empty record of strings and relocations.
    pub fn new() -> Data {
        Data::default()
    }

    /// The relocations recorded since the last call, removed from the data.
    pub fn relocations_taken(&mut self) -> Vec<Relocation> {
        std::mem::take(&mut self.relocations)
    }
}

impl init::Data for Data {
    fn add_string(&mut self) -> Option<u32> {
        let index = self.strings.len() as u32;
        self.strings.push(Vec::new());
        Some(index)
    }

    fn string_bytes(&mut self, index: u32, bytes: &[u8]) {
        self.strings[index as usize].extend_from_slice(bytes);
    }

    fn add_relocation(&mut self, offset: u64, target: Target, addend: i64) -> Option<()> {
        self.relocations.push(Relocation { offset, target, addend });
        Some(())
    }
}

/// What the writer produced for a unit bound without an error.
#[derive(Debug, Default)]
pub struct Initializers {
    pub objects: Vec<Object>,
    /// The strings the objects hold the addresses of, by index.
    pub strings: Vec<Vec<u8>>,
    /// The objects whose initializer the writer could not read, in order of position.
    pub errors: Vec<(u64, init::InitError)>,
}

/// Writes the initializer of every object the unit defines with one, in order of
/// position, over the types the binding pass bound ([`crate::bind::bind`]).
pub fn initialize(unit: &mut Unit<'_>, bound: &Bound) -> Initializers {
    let mut found = Initializers::default();
    // The strings and relocations of the unit's objects, the bodies' included, which
    // the bodies append as they are typed.
    unit.static_data = Data::new();
    let mut declarator_at = 0usize;
    for which in 0..unit.records.declarations.len() as u32 {
        let declaration = unit.declaration(which);
        for at in declaration.declarators.start..declaration.declarators.end {
            let init_declarator = unit.init_declarator(at);
            let ty = bound.declared[declarator_at];
            declarator_at += 1;
            if init_declarator.initializer == NO_NODE || ty == NO_TYPE {
                continue;
            }
            let name = unit.declarator(init_declarator.declarator).name;
            let Some(symbol) = unit.symbol(name) else { continue };
            if symbol.kind != SymbolKind::Object || !symbol.definition {
                continue;
            }
            let mut object = Object {
                name,
                declaration: which,
                declarator: init_declarator.declarator,
                image: vec![0; unit.ty(ty).size as usize],
                relocations: Vec::new(),
                label: None,
            };
            let initializer = unit.initializer(init_declarator.initializer);
            let mut data = std::mem::take(&mut unit.static_data);
            let written = init::initialize(unit, &mut data, ty, initializer, &mut object.image);
            unit.static_data = data;
            // The relocations of an object the writer could not finish are none of an
            // object's.
            let relocations = unit.static_data.relocations_taken();
            if let Err(error) = written {
                found.errors.push((name, error));
                continue;
            }
            object.relocations = relocations;
            found.objects.push(object);
        }
    }
    found.strings = unit.static_data.strings.clone();
    found
}

/// The objects of static storage duration that function bodies declare with an
/// initializer, named as GCC names them once every body is typed: `name.N`, numbered
/// from zero in reverse order of declaration over the unit, every `static` object of
/// a body counted whether or not it has an initializer.
/// The use index of a static object of a body as long as no expression reads it.
pub const UNUSED: u32 = u32::MAX;

/// The static objects declared in one block of a body, by their init-declarators, and
/// those of the blocks nested in it. A block with neither is not kept: nearly every
/// block has none.
#[derive(Debug, Default)]
pub struct Statics {
    pub own: Vec<u32>,
    pub children: Vec<Statics>,
}

impl Statics {
    pub fn is_empty(&self) -> bool {
        self.own.is_empty() && self.children.is_empty()
    }
}

/// A `static` object declared in a function body.
#[derive(Debug)]
pub struct BlockStatic {
    pub name: u64,
    /// The init-declarator that declares it.
    pub declarator: u32,
    /// Its initializer's record, [`NO_NODE`] for none.
    pub initializer: u32,
    /// Its type in the unit's tables.
    pub ty: hearth_abi::types::TypeId,
    /// Its index in [`Unit::static_order`], [`UNUSED`] when no expression reads it.
    pub used: u32,
}

/// The static objects of the unit's bodies, labelled as GCC labels them: `name.N`. GCC
/// numbers the private name of a symbol when it builds its symbol table's name index,
/// which walks the symbols of a unit newest first. The static objects of bodies enter
/// the table as the functions are compiled, in the order of the source, each as an
/// expression reading it is gimplified, and those of a body no expression reads enter
/// it when the body is compiled, after the ones read. The numbers thus count down from
/// the first object the first function reads to the last object the last function
/// reads or declares.
pub fn block_objects(unit: &mut Unit<'_>) -> Vec<Object> {
    let unread = unit.block_statics.iter().filter(|found| found.used == UNUSED).count();
    let labels: Vec<String> = unit
        .block_statics
        .iter()
        .scan(0usize, |before, found| {
            let number = match found.used {
                UNUSED => {
                    let number = *before;
                    *before += 1;
                    number
                }
                used => unread + (unit.static_order.len() - 1 - used as usize),
            };
            Some(format!("{}.{}", String::from_utf8_lossy(unit.text(found.name)), number))
        })
        .collect();
    // The objects follow the declared ones in order.
    std::mem::take(&mut unit.block_objects)
        .into_iter()
        .zip(labels)
        .map(|(mut object, label)| {
            object.label = Some(label);
            object
        })
        .collect()
}
