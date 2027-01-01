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
    /// The declaration, by number of position.
    pub declaration: u32,
    /// The object's bytes, the words an address goes in left zero.
    pub image: Vec<u8>,
    pub relocations: Vec<Relocation>,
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
    /// The relocations recorded since the last call, removed from the data.
    fn relocations_taken(&mut self) -> Vec<Relocation> {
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
    let mut data = Data::default();
    let mut declarator_at = 0usize;
    for which in 0..unit.declaration_count() {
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
            let mut object =
                Object { name, declaration: which, image: vec![0; unit.ty(ty).size as usize], relocations: Vec::new() };
            let initializer = unit.initializer(init_declarator.initializer);
            let written = init::initialize(unit, &mut data, ty, initializer, &mut object.image);
            // The relocations of an object the writer could not finish are none of an
            // object's.
            let relocations = data.relocations_taken();
            if let Err(error) = written {
                found.errors.push((name, error));
                continue;
            }
            object.relocations = relocations;
            found.objects.push(object);
        }
    }
    found.strings = data.strings;
    found
}
