//! The ELF64 relocatable object writer of Hearth (decision record
//! `docs/adr/0009-elf64-objects.md`): the file GNU `ld` links, from sections,
//! symbols and relocations.
//!
//! The writer knows the format and nothing else. The emitter gives it the bytes of a
//! function for `.text`, a static object's initial bytes for `.data` or `.rodata`, its
//! size for `.bss`, the symbols the unit defines and uses, and the relocations that
//! tie them — the fixups of `hearth-x86` resolved to symbols. The file is written
//! for the x86-64 System V ABI, as `gcc -c` writes it, and is checked against the
//! binutils in the crate's tests: `ld` links it, `readelf` reads it, and a program
//! made of a Hearth object and a GCC object runs.

#![no_std]

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// A section's index in the object: its place in the section header table, the null
/// section being 0.
pub type SectionIndex = u16;

/// A symbol's index in the symbol table, the null symbol being 0.
pub type SymbolIndex = u32;

/// The sections of the object as the emitter fills them, and the symbols and the
/// relocations over them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Object {
    sections: Vec<Section>,
    symbols: Vec<Symbol>,
    relocations: Vec<(SectionIndex, Reloc)>,
}

/// A section: its name, its kind, its alignment and its bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    pub kind: SectionKind,
    pub alignment: u64,
    pub data: Vec<u8>,
}

/// What a section holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionKind {
    /// Instructions, loadable and executable: `.text`.
    Text,
    /// Initialised data, loadable and writable: `.data`.
    Data,
    /// Constant data, loadable: `.rodata`, and the string constants.
    ReadOnly,
    /// Data without initial bytes, loadable and writable, of the section's size:
    /// `.bss`.
    ZeroInit,
    /// Data that is not loaded: a string literal section, a note.
    NonLoadable,
}

impl SectionKind {
    /// The `sh_type` of the kind.
    fn sh_type(self) -> u32 {
        match self {
            SectionKind::ZeroInit => SHT_NOBITS,
            _ => SHT_PROGBITS,
        }
    }

    /// The `sh_flags` of the kind.
    fn sh_flags(self) -> u64 {
        match self {
            SectionKind::Text => SHF_ALLOC | SHF_EXECINSTR,
            SectionKind::Data | SectionKind::ZeroInit => SHF_ALLOC | SHF_WRITE,
            SectionKind::ReadOnly => SHF_ALLOC,
            SectionKind::NonLoadable => 0,
        }
    }
}

/// A symbol: a function, an object or a label the unit defines, or one it uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symbol {
    pub name: String,
    pub binding: Binding,
    pub kind: SymbolKind,
    /// The section the symbol is defined in, or [`None`] for a symbol the unit uses
    /// and another defines.
    pub section: Option<SectionIndex>,
    /// The symbol's address within its section.
    pub value: u64,
    /// The bytes the symbol spans: a function's or an object's size.
    pub size: u64,
}

/// How a symbol may be defined elsewhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Binding {
    /// Defined in this object and not seen from another.
    Local = 0,
    /// Defined here, or here and nowhere else, and seen from other objects.
    Global = 1,
    /// Defined here unless another object defines it.
    Weak = 2,
}

/// What a symbol names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SymbolKind {
    /// Nothing in particular: a label, an assembly-time symbol.
    Notype = 0,
    /// A static object: data.
    Object = 1,
    /// A function: instructions.
    Func = 2,
}

/// A relocation: how a field of a section's bytes names a symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reloc {
    /// The offset of the field in the section's bytes.
    pub offset: u64,
    pub kind: RelocKind,
    /// The symbol the field names.
    pub symbol: SymbolIndex,
    /// The value added to the symbol's address: the field's own bytes in the
    /// instruction, and the distance of a rip-relative operand from the instruction's
    /// end is carried by the relocation's own arithmetic, not the addend.
    pub addend: i64,
}

/// The x86-64 relocation types, by their numbers in the System V ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RelocKind {
    /// `S + A`: a 64-bit address, in a `MOV r64, imm64`.
    Abs64 = 1,
    /// `S + A - P`: a 32-bit distance, in a branch, a jump or a `lea`.
    Pc32 = 2,
    /// `S + A - P`, to the PLT entry when the linker makes one: a call.
    Plt32 = 4,
    /// `G + GOT + A - P`: an address loaded from the global offset table, in a
    /// position-independent `mov r64, [rip + sym@GOTPCREL]`.
    GotPcRel = 9,
    /// `G + GOT + A - P`, as the above for a `mov r64, [rip + sym@GOTPCREL]` the linker
    /// may relax to a `lea` of the symbol's own address when the link resolves it: what
    /// the assembler writes for that instruction.
    GotPcRelX = 42,
    /// `S + A`: a 32-bit address, zero-extended, in a build that is not
    /// position-independent.
    Abs32 = 10,
    /// `S + A`: a 32-bit address, sign-extended, as the above for a 64-bit operand.
    Abs32S = 11,
}

/// The ELF header's constants.
pub const ET_REL: u16 = 1;
pub const EM_X86_64: u16 = 62;
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EV_CURRENT: u32 = 1;

/// Section header types.
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;

/// Section flags.
const SHF_WRITE: u64 = 1;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;

const SHN_UNDEF: u16 = 0;
const ELF_HEADER_SIZE: u64 = 64;
const SECTION_HEADER_SIZE: u64 = 64;
const SYMBOL_SIZE: u64 = 24;
const RELOC_SIZE: u64 = 24;

/// An object the writer cannot produce: an index that names nothing, or a relocation
/// into a section that is not written. The emitter reports it as a typed error; it
/// is a fault of the emitter, never of the program compiled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invalid(pub String);

impl core::fmt::Display for Invalid {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "no object: {}", self.0)
    }
}

impl core::error::Error for Invalid {}

type Valid = Result<(), Invalid>;

impl Object {
    /// An object with the null section and the null symbol, and nothing else.
    pub fn new() -> Self {
        Object {
            sections: vec![Section {
                name: String::new(),
                kind: SectionKind::NonLoadable,
                alignment: 0,
                data: Vec::new(),
            }],
            symbols: vec![Symbol {
                name: String::new(),
                binding: Binding::Local,
                kind: SymbolKind::Notype,
                section: None,
                value: 0,
                size: 0,
            }],
            relocations: Vec::new(),
        }
    }

    /// Adds a section and returns its index.
    pub fn add_section(&mut self, section: Section) -> SectionIndex {
        let index = self.sections.len() as SectionIndex;
        self.sections.push(section);
        index
    }

    /// The index of the first section of `name`, if there is one.
    pub fn section_index(&self, name: &str) -> Option<SectionIndex> {
        self.sections.iter().position(|section| section.name == name).map(|position| position as SectionIndex)
    }

    /// The symbol of `index`.
    pub fn symbol(&self, index: SymbolIndex) -> Option<&Symbol> {
        self.symbols.get(index as usize)
    }

    /// The section of `index`, or an error naming it.
    pub fn section(&self, index: SectionIndex) -> Result<&Section, Invalid> {
        self.sections.get(index as usize).ok_or_else(|| Invalid(format!("section {index} is not defined")))
    }

    /// Appends `bytes` to the section of `index` and returns the offset of the first
    /// byte appended, the address the emitter gives a label or a relocation.
    pub fn append(&mut self, index: SectionIndex, bytes: &[u8]) -> Result<u64, Invalid> {
        if index == SHN_UNDEF {
            return Err(Invalid("the null section holds no bytes".into()));
        }
        let section =
            self.sections.get_mut(index as usize).ok_or_else(|| Invalid(format!("section {index} is not defined")))?;
        let offset = section.data.len() as u64;
        section.data.extend_from_slice(bytes);
        Ok(offset)
    }

    /// Pads the section of `index` with zeros to `alignment` and returns the offset
    /// after the padding.
    pub fn align(&mut self, index: SectionIndex, alignment: u64) -> Result<u64, Invalid> {
        if index == SHN_UNDEF {
            return Err(Invalid("the null section holds no bytes".into()));
        }
        if !alignment.is_power_of_two() || alignment == 0 {
            return Err(Invalid(format!("an alignment of {alignment} is not a power of two")));
        }
        let section =
            self.sections.get_mut(index as usize).ok_or_else(|| Invalid(format!("section {index} is not defined")))?;
        while section.data.len() % alignment as usize != 0 {
            section.data.push(0);
        }
        Ok(section.data.len() as u64)
    }

    /// Defines a symbol and returns its index. A symbol defined in the object names
    /// its section; a symbol the object uses names none.
    pub fn define(&mut self, symbol: Symbol) -> Result<SymbolIndex, Invalid> {
        if let Some(section) = symbol.section
            && (section == SHN_UNDEF || section as usize >= self.sections.len())
        {
            return Err(Invalid(format!("symbol {} names section {section}, which is not defined", symbol.name)));
        }
        let index = self.symbols.len() as SymbolIndex;
        self.symbols.push(symbol);
        Ok(index)
    }

    /// Places the symbol `index` in the section `section` at `value`, spanning `size`
    /// bytes: a symbol defined before its place was known, as a function's is before
    /// its bytes are written.
    pub fn place(&mut self, index: SymbolIndex, section: SectionIndex, value: u64, size: u64) -> Valid {
        let symbol =
            self.symbols.get_mut(index as usize).ok_or_else(|| Invalid(format!("symbol {index} is not defined")))?;
        symbol.section = Some(section);
        symbol.value = value;
        symbol.size = size;
        Ok(())
    }

    /// Sets the size of the symbol `index`: the bytes it spans, which the emitter of a
    /// function knows once it has written it.
    pub fn resize(&mut self, index: SymbolIndex, size: u64) -> Valid {
        let symbol =
            self.symbols.get_mut(index as usize).ok_or_else(|| Invalid(format!("symbol {index} is not defined")))?;
        symbol.size = size;
        Ok(())
    }

    /// Records that the `offset` field of the section of `index` names `symbol` as
    /// `kind` says, with `addend`.
    pub fn relocate(&mut self, index: SectionIndex, reloc: Reloc) -> Valid {
        if index == SHN_UNDEF || index as usize >= self.sections.len() {
            return Err(Invalid(format!("a relocation names section {index}, which is not defined")));
        }
        if reloc.symbol as usize >= self.symbols.len() {
            return Err(Invalid(format!("a relocation names symbol {}, which is not defined", reloc.symbol)));
        }
        let size = match reloc.kind {
            RelocKind::Abs64 => 8,
            _ => 4,
        };
        let end = reloc.offset.saturating_add(size);
        if end > self.sections[index as usize].data.len() as u64 {
            return Err(Invalid(format!(
                "the relocation at {index}:{offset} runs past the section's end",
                offset = reloc.offset
            )));
        }
        self.relocations.push((index, reloc));
        Ok(())
    }

    /// The symbol table: the null symbol, the local symbols, then the global and the
    /// weak ones, as the ABI orders them; its string table; the number of symbols
    /// before the first global one; and for each symbol the emitter defined, its
    /// index in the table.
    fn symbol_table(&self) -> (Vec<u8>, Vec<u8>, usize, Vec<SymbolIndex>) {
        let mut order: Vec<SymbolIndex> = (1..self.symbols.len() as SymbolIndex).collect();
        order.sort_by_key(|&index| u8::from(self.symbols[index as usize].binding != Binding::Local));
        let mut placed = vec![0; self.symbols.len()];
        for (place, &index) in order.iter().enumerate() {
            placed[index as usize] = place as SymbolIndex + 1;
        }
        // The table's place of the first global symbol, the null symbol's index 0 included.
        let first_global = order
            .iter()
            .position(|&index| self.symbols[index as usize].binding != Binding::Local)
            .map_or(order.len(), |place| place + 1);
        let mut strings = StringTable::new();
        let mut bytes = Vec::with_capacity(self.symbols.len() * SYMBOL_SIZE as usize);
        bytes.extend_from_slice(&[0; SYMBOL_SIZE as usize]);
        for &index in &order {
            let symbol = &self.symbols[index as usize];
            let name = strings.intern(&symbol.name);
            let info = (symbol.binding as u8) << 4 | symbol.kind as u8;
            let section = symbol.section.unwrap_or(SHN_UNDEF);
            bytes.extend_from_slice(&name.to_le_bytes());
            bytes.push(info);
            bytes.push(0);
            bytes.extend_from_slice(&section.to_le_bytes());
            bytes.extend_from_slice(&symbol.value.to_le_bytes());
            bytes.extend_from_slice(&symbol.size.to_le_bytes());
        }
        (bytes, strings.bytes, first_global, placed)
    }

    /// The object file.
    pub fn write(&self) -> Result<Vec<u8>, Invalid> {
        // The sections of the file: the emitter's, then `.note.GNU-stack` (so that
        // the linked program's stack is not executable), the symbol table and its
        // strings, a relocation table for each section that has relocations, and the
        // section names.
        let (symbols, strings, first_global, placed) = self.symbol_table();
        let mut headers: Vec<Header> = Vec::new();
        let mut contents: Vec<Vec<u8>> = Vec::new();
        let mut sizes: Vec<u64> = Vec::new();
        for section in &self.sections {
            headers.push(Header::new(
                &section.name,
                section.kind.sh_type(),
                section.kind.sh_flags(),
                section.alignment,
            ));
            contents.push(section.data.clone());
            sizes.push(section.data.len() as u64);
        }
        headers.push(Header::new(".note.GNU-stack", SHT_PROGBITS, 0, 1));
        contents.push(Vec::new());
        sizes.push(0);
        let strtab = headers.len() as u32;
        headers.push(Header::new(".strtab", SHT_STRTAB, 0, 1));
        contents.push(strings);
        sizes.push(contents.last().map_or(0, |c| c.len() as u64));
        let symtab = headers.len() as u32;
        let mut header = Header::new(".symtab", SHT_SYMTAB, 0, 8);
        header.link = strtab;
        header.info = first_global as u32;
        header.entry_size = SYMBOL_SIZE;
        headers.push(header);
        contents.push(symbols);
        sizes.push(contents.last().map_or(0, |c| c.len() as u64));
        // One relocation table per section that has relocations, in section order.
        let mut table_of: Vec<Option<u32>> = vec![None; self.sections.len()];
        let mut offset_of: Vec<usize> = vec![0; self.sections.len()];
        let mut sorted: Vec<&(SectionIndex, Reloc)> = self.relocations.iter().collect();
        sorted.sort_by_key(|(index, reloc)| (*index, reloc.offset));
        for (index, reloc) in sorted {
            let index = *index as usize;
            if table_of[index].is_none() {
                table_of[index] = Some(headers.len() as u32);
                offset_of[index] = contents.len();
                let mut header = Header::new(&format!(".rela{}", self.sections[index].name), SHT_RELA, 0, 8);
                header.link = symtab;
                header.info = index as u32;
                header.entry_size = RELOC_SIZE;
                headers.push(header);
                contents.push(Vec::new());
                sizes.push(0);
            }
            let content = &mut contents[offset_of[index]];
            let symbol = placed[reloc.symbol as usize];
            let info = (symbol as u64) << 32 | reloc.kind as u64;
            content.extend_from_slice(&reloc.offset.to_le_bytes());
            content.extend_from_slice(&info.to_le_bytes());
            content.extend_from_slice(&reloc.addend.to_le_bytes());
            sizes[offset_of[index]] = content.len() as u64;
        }
        let shstrtab = headers.len() as u16;
        headers.push(Header::new(".shstrtab", SHT_STRTAB, 0, 1));
        let mut names = StringTable::new();
        let name_offsets: Vec<u32> = headers.iter().map(|header| names.intern(&header.name)).collect();
        contents.push(names.bytes);
        sizes.push(contents.last().map_or(0, |c| c.len() as u64));

        // The layout: the header, then each section's bytes at its alignment, then the
        // section header table at a multiple of 8.
        let mut out = vec![0; ELF_HEADER_SIZE as usize];
        let mut offsets = Vec::with_capacity(headers.len());
        for (position, header) in headers.iter().enumerate() {
            let alignment = if header.sh_type == SHT_NOBITS { 1 } else { header.alignment.max(1) };
            while !(out.len() as u64).is_multiple_of(alignment) {
                out.push(0);
            }
            offsets.push(out.len() as u64);
            if header.sh_type != SHT_NOBITS {
                out.extend_from_slice(&contents[position]);
            }
        }
        while out.len() % 8 != 0 {
            out.push(0);
        }
        let shoff = out.len() as u64;
        for (position, header) in headers.iter().enumerate() {
            out.extend_from_slice(&name_offsets[position].to_le_bytes());
            out.extend_from_slice(&header.sh_type.to_le_bytes());
            out.extend_from_slice(&header.flags.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
            out.extend_from_slice(&offsets[position].to_le_bytes());
            out.extend_from_slice(&sizes[position].to_le_bytes());
            out.extend_from_slice(&header.link.to_le_bytes());
            out.extend_from_slice(&header.info.to_le_bytes());
            out.extend_from_slice(&header.alignment.to_le_bytes());
            out.extend_from_slice(&header.entry_size.to_le_bytes());
        }
        // The header: a 64-bit little-endian relocatable x86-64 object.
        out[0..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
        out[4] = ELFCLASS64;
        out[5] = ELFDATA2LSB;
        out[6] = EV_CURRENT as u8;
        out[16..18].copy_from_slice(&ET_REL.to_le_bytes());
        out[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
        out[20..24].copy_from_slice(&EV_CURRENT.to_le_bytes());
        out[40..48].copy_from_slice(&shoff.to_le_bytes());
        out[52..54].copy_from_slice(&(ELF_HEADER_SIZE as u16).to_le_bytes());
        out[58..60].copy_from_slice(&(SECTION_HEADER_SIZE as u16).to_le_bytes());
        out[60..62].copy_from_slice(&(headers.len() as u16).to_le_bytes());
        out[62..64].copy_from_slice(&shstrtab.to_le_bytes());
        Ok(out)
    }
}

/// A section header's fields the emitter's sections do not carry.
struct Header {
    name: String,
    sh_type: u32,
    flags: u64,
    /// The section header this one's entries refer to: the strings of a symbol table,
    /// the symbols of a relocation table.
    link: u32,
    /// The first global symbol of a symbol table; the section a relocation table is for.
    info: u32,
    alignment: u64,
    entry_size: u64,
}

impl Header {
    fn new(name: &str, sh_type: u32, flags: u64, alignment: u64) -> Self {
        Header { name: name.into(), sh_type, flags, link: 0, info: 0, alignment, entry_size: 0 }
    }
}

/// A string table: names are appended once and their offsets returned.
struct StringTable {
    bytes: Vec<u8>,
}

impl StringTable {
    fn new() -> Self {
        StringTable { bytes: vec![0] }
    }

    fn intern(&mut self, name: &str) -> u32 {
        if name.is_empty() {
            return 0;
        }
        if let Some(at) = find(&self.bytes, name) {
            return at as u32;
        }
        let offset = self.bytes.len() as u32;
        self.bytes.extend_from_slice(name.as_bytes());
        self.bytes.push(0);
        offset
    }
}

/// The offset of the NUL-terminated `name` in `bytes`, if it is there as a whole
/// entry: a zero before it (or the table's start) and one after it.
fn find(bytes: &[u8], name: &str) -> Option<usize> {
    let name = name.as_bytes();
    (1..bytes.len().saturating_sub(name.len()))
        .filter(|&at| bytes[at - 1] == 0)
        .find(|&at| &bytes[at..at + name.len()] == name && bytes[at + name.len()] == 0)
}

impl Default for Object {
    fn default() -> Self {
        Self::new()
    }
}
