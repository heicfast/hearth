//! A unit's object file through `hearth-elf`: the functions' bytes in `.text` with the
//! relocations their fields name, their string constants in `.rodata`, and the unit's
//! objects of static storage duration in `.data` or `.bss`. The bytes are the
//! encoder's, which the emission test checks against the assembler's byte for byte, so
//! the object is what `ld` links of the allocated code.

use std::collections::HashMap;

use hearth_abi::types::{Type, TypeId, VARIABLE_SIZE};
use hearth_elf::{
    Binding, Object as Elf, Reloc, RelocKind, Section, SectionKind, Symbol as ElfSymbol, SymbolIndex, SymbolKind,
};

use crate::bytes::{Code, Relocation, Target};
use crate::data::{Object, Target as DataTarget};
use crate::text::Symbol;

/// Why a unit has no object.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The object writer refused a section, a symbol or a relocation.
    #[error("the object writer refused: {0}")]
    Object(#[from] hearth_elf::Invalid),
    /// A field names a symbol by an index the unit's table has not.
    #[error("a field names the symbol of index {0}, which the unit's table has not")]
    Symbol(u32),
    /// An object's image names a symbol the unit neither defines nor names.
    #[error("an object's image names the symbol {0}, which the unit has not")]
    Named(String),
    /// A field names a string constant the function has not.
    #[error("a field of {0} names the string constant {1}, which the function has not")]
    String(String, u32),
    /// An object of static storage duration of a variably modified type.
    #[error("an object of static storage duration of a variably modified type")]
    Variable(String),
}

/// A function of the unit, encoded.
pub struct Function<'a> {
    /// The function's symbol.
    pub name: &'a str,
    /// Whether the object exports it.
    pub global: bool,
    /// Its bytes and the fields that name addresses.
    pub code: &'a Code,
    /// Its string constants by number, each ending in its zero.
    pub strings: &'a [Vec<u8>],
    /// The symbols of the unit its bytes name, by the index the records use.
    pub symbols: &'a [Symbol<'a>],
}

/// The sections a unit's object holds.
struct Sections {
    text: hearth_elf::SectionIndex,
    rodata: hearth_elf::SectionIndex,
    data: hearth_elf::SectionIndex,
    bss: hearth_elf::SectionIndex,
}

/// The symbols of the object as they are defined: by name, the defined ones.
type Table<'a> = HashMap<&'a str, SymbolIndex>;

/// Writes the object of a unit: `functions` in `.text`, each with the symbols its bytes
/// name — defined where a function or an object of the unit has the name, undefined
/// else — and `objects`, the unit's objects of static storage duration.
pub fn object(
    functions: &[Function<'_>],
    objects: &[Object],
    type_of: &dyn Fn(TypeId) -> Type,
) -> Result<Vec<u8>, Error> {
    let mut elf = Elf::new();
    let sections = Sections {
        text: elf.add_section(Section {
            name: ".text".into(),
            kind: SectionKind::Text,
            alignment: 16,
            data: Vec::new(),
        }),
        rodata: elf.add_section(Section {
            name: ".rodata".into(),
            kind: SectionKind::ReadOnly,
            alignment: 1,
            data: Vec::new(),
        }),
        data: elf.add_section(Section {
            name: ".data".into(),
            kind: SectionKind::Data,
            alignment: 1,
            data: Vec::new(),
        }),
        bss: elf.add_section(Section {
            name: ".bss".into(),
            kind: SectionKind::ZeroInit,
            alignment: 1,
            data: Vec::new(),
        }),
    };
    // The symbols the unit defines, by name: the functions', then the objects'.
    let mut table: Table<'_> = HashMap::new();
    for function in functions {
        let index = elf.define(ElfSymbol {
            name: function.name.to_string(),
            binding: if function.global { Binding::Global } else { Binding::Local },
            kind: SymbolKind::Func,
            section: None,
            value: 0,
            size: 0,
        })?;
        table.insert(function.name, index);
    }
    for object in objects {
        let index = elf.define(ElfSymbol {
            name: object.name.to_string(),
            binding: if object.global { Binding::Global } else { Binding::Local },
            kind: SymbolKind::Object,
            section: None,
            value: 0,
            size: 0,
        })?;
        table.insert(object.name.as_str(), index);
    }
    // The symbols the functions' bytes name by index, each function's by its own
    // table: a defined one's index, or an undefined symbol's, defined once by name.
    let mut named: Vec<Vec<SymbolIndex>> = Vec::new();
    for function in functions {
        let mut indices = Vec::with_capacity(function.symbols.len());
        for symbol in function.symbols {
            let index = match table.get(symbol.name) {
                Some(found) => *found,
                None => {
                    let index = elf.define(ElfSymbol {
                        name: symbol.name.to_string(),
                        binding: Binding::Global,
                        kind: if symbol.function { SymbolKind::Func } else { SymbolKind::Object },
                        section: None,
                        value: 0,
                        size: 0,
                    })?;
                    table.insert(symbol.name, index);
                    index
                }
            };
            indices.push(index);
        }
        named.push(indices);
    }
    let mut strings: HashMap<(usize, u32), SymbolIndex> = HashMap::new();
    for (which, function) in functions.iter().enumerate() {
        elf.align(sections.text, 16)?;
        let at = elf.append(sections.text, &function.code.bytes)?;
        let mut constants: Vec<u32> = Vec::new();
        for fixup in &function.code.fixups {
            let Target::String(constant) = fixup.target else { continue };
            if !constants.contains(&constant) {
                constants.push(constant);
            }
        }
        for constant in constants {
            let bytes =
                function.strings.get(constant as usize).ok_or(Error::String(function.name.to_string(), constant))?;
            let where_ = elf.append(sections.rodata, bytes)?;
            let index = elf.define(ElfSymbol {
                name: format!(".LC{}_{constant}", function.name),
                binding: Binding::Local,
                kind: SymbolKind::Object,
                section: Some(sections.rodata),
                value: where_,
                size: bytes.len() as u64,
            })?;
            strings.insert((which, constant), index);
        }
        for fixup in &function.code.fixups {
            let symbol = match fixup.target {
                Target::Symbol(at) => *named[which].get(at as usize).ok_or(Error::Symbol(at))?,
                Target::String(constant) => {
                    *strings.get(&(which, constant)).ok_or(Error::String(function.name.to_string(), constant))?
                }
            };
            let kind = match fixup.relocation {
                Relocation::Plt32 => RelocKind::Plt32,
                Relocation::GotPcRelX => RelocKind::GotPcRelX,
                Relocation::Pc32 => RelocKind::Pc32,
            };
            elf.relocate(sections.text, Reloc { offset: at + fixup.at as u64, kind, symbol, addend: fixup.addend })?;
        }
        let index = table.get(function.name).copied().ok_or(Error::Symbol(which as u32))?;
        elf.place(index, sections.text, at, function.code.bytes.len() as u64)?;
    }
    for object in objects {
        let ty = type_of(object.ty);
        if ty.size == VARIABLE_SIZE {
            return Err(Error::Variable(object.name.to_string()));
        }
        let image = object.image.as_deref().unwrap_or_default();
        let zero = object.holds_only_zero();
        let section = if zero { sections.bss } else { sections.data };
        elf.align(section, ty.align.max(1).into())?;
        let bytes = if zero { vec![0; ty.size as usize] } else { image.to_vec() };
        let at = elf.append(section, &bytes)?;
        for address in &object.addresses {
            let (symbol, addend) = match &address.target {
                DataTarget::Symbol(name) => {
                    (*table.get(name.as_str()).ok_or_else(|| Error::Named(name.clone()))?, address.addend)
                }
                DataTarget::String(bytes) => {
                    // The string the image holds the address of, placed once.
                    let where_ = elf.append(sections.rodata, bytes)?;
                    let symbol = elf.define(ElfSymbol {
                        name: format!(".LS{}", strings.len() + 1),
                        binding: Binding::Local,
                        kind: SymbolKind::Object,
                        section: Some(sections.rodata),
                        value: where_,
                        size: bytes.len() as u64,
                    })?;
                    (symbol, address.addend)
                }
            };
            elf.relocate(section, Reloc { offset: at + address.offset, kind: RelocKind::Abs64, symbol, addend })?;
        }
        let index = table.get(object.name.as_str()).copied().ok_or_else(|| Error::Named(object.name.clone()))?;
        elf.place(index, section, at, ty.size)?;
    }
    Ok(elf.write()?)
}
