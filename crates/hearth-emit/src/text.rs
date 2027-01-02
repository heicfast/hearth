//! The emission of a function's IR as x86-64 code by the System V AMD64 ABI: every
//! object in its frame slot, every value in the register the allocation gave it or in a
//! slot, every call with its arguments in the ABI's registers and stack, a variably
//! modified object's storage taken from the stack under its scope and given back at its
//! block's end, a variadic function's register save area for `va_start`, and `asm`
//! statements with their operands in the registers their constraints name.
//!
//! The emitter decides; it does not write. Its decisions are records of instructions
//! ([`inst`]), which the text writer renders as the AT&T assembly GNU `as` takes, and a
//! byte writer encodes through `hearth-x86`; the two forms of one selection are then
//! compared by the bytes `as` makes and the encoder makes.
//!
//! A register holds a narrow value in its low bytes; an instruction that reads it names
//! its width by its type, so that the bytes above never count. A structure's, a union's
//! and an array's value is the address of its bytes — a temporary's or an object's — and
//! the instructions that pass one, return one or copy one address it.
//!
//! The labels of a function's statements and of its string constants are named in the
//! function's own name space, so that the functions of a unit assemble together.

use std::collections::{HashMap, HashSet};

use hearth_abi::expr::{Binary, Unary};
use hearth_abi::ir::{Ir, IrArg, IrAsm, NO_REG, Op, VReg};
use hearth_abi::pp::expand::name_hash;
use hearth_abi::types::{Member, NO_TYPE, Param, Type, TypeId, TypeKind, VARIADIC};
use hearth_x86::operand::{Cond, Reg, Size};
use hearth_x86::sse::Precision;

use crate::frame::{Frame, Key, Slot};
use crate::inst::{self, Inst, Label, Operand, Piece};
use crate::regalloc::{self, Allocation, Place, SPILLED, reg};

/// What the emission refuses.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// A construct the emitter does not write.
    #[error("{0}")]
    Unsupported(&'static str),
    /// A register without a place.
    #[error("the register {0} has no place in the allocation")]
    Unplaced(VReg),
    /// A register the body reads and never defines.
    #[error("the register {0} is read and never defined")]
    Undefined(VReg),
    /// A static object whose initializer is longer than its type.
    #[error("the object {name}'s image of {image} bytes is longer than its type's {size}")]
    Image { name: String, image: usize, size: usize },
}

/// A symbol the IR names: its spelling, whether it is a function, and whether the
/// unit defines it — an object the unit defines is addressed relative to the
/// instruction, as the code of an executable may, where another's is read from the
/// global offset table.
#[derive(Debug, Clone, Copy)]
pub struct Symbol<'a> {
    pub name: &'a str,
    pub function: bool,
    pub defined: bool,
}

/// The function to emit.
pub struct Function<'a> {
    /// The identifier's name, which the object exports when `global`.
    pub name: &'a str,
    pub global: bool,
    /// The function's type.
    pub ty: TypeId,
    pub ir: &'a [Ir],
    pub args: &'a [IrArg],
    pub asm: &'a [IrAsm],
    /// The string constants by number, each ending in its zero.
    pub strings: &'a [Vec<u8>],
    /// The members of every structure and union, as a type's record indexes them.
    pub members: &'a [Member],
    /// The parameters of every function, as a function type's record indexes them.
    pub params: &'a [Param],
    /// The symbols by the hash of their names: an object of a function body by the
    /// init-declarator declaring it, which tells two bodies' objects of one name apart,
    /// and a symbol of the unit by [`NO_REG`].
    pub symbol: &'a dyn Fn(u64, u32) -> Option<Symbol<'a>>,
}

/// The ABI's integer argument registers, in order, and the floating ones.
const ARGUMENTS: [u8; 6] = [reg::RDI, reg::RSI, reg::RDX, reg::RCX, reg::R8, reg::R9];
const FLOAT_ARGUMENTS: [u8; 8] = [
    reg::XMM0,
    reg::XMM0 + 1,
    reg::XMM0 + 2,
    reg::XMM0 + 3,
    reg::XMM0 + 4,
    reg::XMM0 + 5,
    reg::XMM0 + 6,
    reg::XMM0 + 7,
];
/// The registers a value returns in.
const RETURNS: [u8; 2] = [reg::RAX, reg::RDX];
const FLOAT_RETURNS: [u8; 2] = [reg::XMM0, reg::XMM0 + 1];
/// The registers a call leaves as it found them, the frame pointer apart; the
/// prologue saves those the function uses and the epilogue restores them.
const CALLEE_SAVED: [u8; 5] = [reg::RBX, reg::R12, reg::R13, reg::R14, reg::R15];

/// The bytes below the stack pointer the System V ABI leaves to a function that
/// calls nothing: its frame may live there.
const RED_ZONE: u64 = 128;
/// The integer registers an `asm` operand may take, in the order the emitter offers
/// them: the caller's first, so that the statement saves a callee's register only when
/// every other is taken.
const ASM_REGISTERS: [u8; 14] = [
    reg::RAX,
    reg::RCX,
    reg::RDX,
    reg::RSI,
    reg::RDI,
    reg::R8,
    reg::R9,
    reg::R10,
    reg::R11,
    reg::RBX,
    reg::R12,
    reg::R13,
    reg::R14,
    reg::R15,
];
/// The functions of the ABI the emitter writes itself, which have no address.
const UNADDRESSED: [&str; 2] = ["__builtin_va_start", "__builtin_va_end"];

/// The registers an `asm` statement may clobber without the emitter's saving
/// anything: the condition codes, the memory, and the stack pointer, which the
/// statement must leave as it found it.
const ASM_NOTHING: [&[u8]; 5] = [b"cc", b"flags", b"memory", b"rsp", b"esp"];

/// The class of an eightbyte of a value as the ABI passes it: in an integer register,
/// in a floating one, or in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    Sse,
    Integer,
    Memory,
}

/// How a value passes or returns: by the classes of its eightbytes, one
/// [`Class::Memory`] for a value that passes in memory.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Passing {
    classes: Vec<Class>,
}

impl Passing {
    /// How a value of the type `ty` passes.
    fn of(ty: Type, members: &[Member], type_of: &dyn Fn(TypeId) -> Type) -> Passing {
        Passing { classes: classify(ty, members, type_of) }
    }

    /// Whether the value passes in memory.
    fn in_memory(&self) -> bool {
        self.classes == [Class::Memory]
    }

    /// The integer and the floating registers the value takes.
    fn registers(&self) -> (usize, usize) {
        let integers = self.classes.iter().filter(|class| **class == Class::Integer).count();
        let floats = self.classes.iter().filter(|class| **class == Class::Sse).count();
        (integers, floats)
    }
}

/// The class of every eightbyte of a value of the type `ty`, by the ABI's algorithm:
/// a value wider than sixteen bytes is memory; otherwise each eightbyte's class is the
/// worst of the classes of the fields overlapping it — an array's being its element's,
/// for each element — and a structure's or a union's its members'.
fn classify(ty: Type, members: &[Member], type_of: &dyn Fn(TypeId) -> Type) -> Vec<Class> {
    if !held_in_memory(ty) {
        return vec![match ty.kind {
            TypeKind::Float | TypeKind::Double => Class::Sse,
            TypeKind::LongDouble
            | TypeKind::Float128
            | TypeKind::Float32x
            | TypeKind::Float64x
            | TypeKind::Int128
            | TypeKind::UInt128 => Class::Memory,
            _ => Class::Integer,
        }];
    }
    if ty.size > 16 || ty.size == 0 {
        return vec![Class::Memory];
    }
    let mut classes = vec![Class::Sse; ty.size.div_ceil(8) as usize];
    let merge = |at: u64, field: Vec<Class>, classes: &mut [Class]| {
        for (index, class) in field.into_iter().enumerate() {
            if let Some(found) = classes.get_mut(at as usize / 8 + index) {
                *found = (*found).max(class);
            }
        }
    };
    if ty.kind == TypeKind::Array {
        let element = type_of(ty.target);
        let mut at = 0;
        while at < ty.size {
            merge(at, classify(element, members, type_of), &mut classes);
            at += element.size.max(1);
        }
    } else {
        for member in members[ty.record as usize..(ty.record + ty.record_len) as usize].iter() {
            merge(u64::from(member.offset), classify(type_of(member.ty), members, type_of), &mut classes);
        }
    }
    classes
}

/// Whether a value of the type is held in memory in the IR, a register holding its
/// address: a structure's, a union's or an array's.
fn held_in_memory(ty: Type) -> bool {
    matches!(ty.kind, TypeKind::Struct | TypeKind::Union | TypeKind::Array)
}

/// The bytes an operand of the type takes: at most eight, a wider value being addressed.
/// The bits of a constant of `width` bytes as the immediate an instruction of that
/// width takes: thirty-two bits as they are, sixty-four sign-extended from thirty-two.
fn immediate_of(bits: u64, width: u64) -> i64 {
    match width {
        4 => (bits & u32::MAX as u64) as i32 as i64,
        _ => bits as i64,
    }
}

/// Whether an instruction of `width` bytes takes the bits as an immediate: thirty-two
/// bits always, sixty-four when a sign-extended thirty-two-bit immediate spells them.
fn immediate_holds(bits: u64, width: u64) -> bool {
    match width {
        4 => true,
        8 => bits <= i32::MAX as u64 || bits >= i32::MIN as i64 as u64,
        _ => false,
    }
}

fn width(ty: Type) -> u64 {
    if address_type(ty) { 8 } else { ty.size.max(1) }
}

/// Whether the integer type reads its value signed.
fn signed(ty: Type) -> bool {
    matches!(
        ty.kind,
        TypeKind::Bool
            | TypeKind::Char
            | TypeKind::SChar
            | TypeKind::Short
            | TypeKind::Int
            | TypeKind::Long
            | TypeKind::LongLong
            | TypeKind::Enum
    )
}

/// Whether the type's values are in floating registers.
fn floating_type(ty: Type) -> bool {
    matches!(ty.kind, TypeKind::Float | TypeKind::Double)
}

/// Whether the type's values are addresses: a structure's, a union's, an array's, a
/// function's or a pointer's.
fn address_type(ty: Type) -> bool {
    matches!(ty.kind, TypeKind::Struct | TypeKind::Union | TypeKind::Array | TypeKind::Function | TypeKind::Pointer)
}

/// How many of the eightbytes before `eightbyte` of a passing take a register of
/// `class`: the index of this eightbyte's register among those of its class.
fn count_before(passing: &Passing, eightbyte: usize, class: Class) -> usize {
    passing.classes[..eightbyte].iter().filter(|found| **found == class).count()
}

/// Where an `asm` statement's operand is for it: in a register the emitter gave it, at
/// its object in memory, or as an immediate.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Bound {
    /// The register, an integer's or a floating one.
    Register(u8),
    /// The object's memory, at the address the operand's register holds.
    Memory,
    /// The constant, with its dollar.
    Immediate(String),
}

/// What an `asm` operand's constraint asks for the operand: a register of a class, a
/// memory operand, or an immediate.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Ask {
    /// One of the registers, in the order the emitter offers them.
    Register(Vec<u8>),
    /// The operand's object, addressed.
    Memory,
    /// An integer constant: the value of the operand's register, which the emitter
    /// finds when the register is a constant's.
    Immediate,
}

/// What the letter `letter` of a constraint asks, when the emitter knows it.
fn ask(letter: u8) -> Option<Ask> {
    Some(match letter {
        b'r' | b'p' => Ask::Register(ASM_REGISTERS.to_vec()),
        b'q' => Ask::Register(vec![reg::RAX, reg::RCX, reg::RDX, reg::RBX]),
        b'a' => Ask::Register(vec![reg::RAX]),
        b'b' => Ask::Register(vec![reg::RBX]),
        b'c' => Ask::Register(vec![reg::RCX]),
        b'd' => Ask::Register(vec![reg::RDX]),
        b'S' => Ask::Register(vec![reg::RSI]),
        b'D' => Ask::Register(vec![reg::RDI]),
        b'x' => Ask::Register((reg::XMM0..reg::XMM0 + 15).collect()),
        // The address of the object, in a register or in memory, is the value's.
        b'm' | b'o' | b'V' => Ask::Memory,
        // The immediate ranges are the emitter's trust: the IR's constants are checked
        // where the lowering reads them.
        b'i' | b'n' | b'I' | b'J' | b'K' | b'L' | b'M' | b'e' | b'Z' | b'E' | b'F' => Ask::Immediate,
        _ => return None,
    })
}

/// The alternatives of a constraint, each the letters of one; the modifiers `=`, `+`,
/// `%` and `&` are not letters.
fn alternatives(constraint: &[u8]) -> Vec<Vec<u8>> {
    constraint
        .split(|byte| *byte == b',')
        .map(|alternative| {
            alternative.iter().copied().filter(|byte| !matches!(byte, b'=' | b'+' | b'%' | b'&')).collect()
        })
        .collect()
}

/// Whether every alternative of the constraint names memory alone, as the typing pass
/// read it: such an operand's register holds its object's address.
fn memory_only(constraint: &[u8]) -> bool {
    let alternatives = alternatives(constraint);
    !alternatives.is_empty()
        && alternatives.iter().all(|alternative| {
            !alternative.is_empty() && alternative.iter().all(|byte| matches!(byte, b'm' | b'o' | b'V' | b'<' | b'>'))
        })
}

/// The entry of `entries` a template names at `at`, which is at the bracket of its
/// `[name]` or at its number: the entry's index, and how many characters the reference
/// takes.
fn referenced(template: &[char], entries: &[IrAsm], at: usize) -> Result<(usize, usize), Error> {
    if template.get(at) == Some(&'[') {
        let end = template[at + 1..]
            .iter()
            .position(|found| *found == ']')
            .ok_or(Error::Unsupported("an asm template reference without its bracket"))?;
        let name: String = template[at + 1..at + 1 + end].iter().collect();
        let hash = name_hash(name.as_bytes());
        let found = entries
            .iter()
            .position(|entry| entry.name == hash)
            .ok_or(Error::Unsupported("an asm template reference to an entry the statement has not"))?;
        return Ok((found, end + 2));
    }
    match template.get(at) {
        Some(found) if found.is_ascii_digit() => {
            let found = usize::from(*found as u8 - b'0');
            match entries.get(found) {
                Some(_) => Ok((found, 1)),
                None => Err(Error::Unsupported("an asm template reference to an entry the statement has not")),
            }
        }
        _ => Err(Error::Unsupported("an asm template reference without a name or a number")),
    }
}

/// The register a clobber names, [`None`] for one the emitter need not save.
fn clobbered(name: &[u8]) -> Result<Option<u8>, Error> {
    for (index, found) in reg::NAMES.iter().enumerate() {
        if name == found.as_bytes() {
            return Ok(Some(index as u8));
        }
    }
    for register in Reg::ALL {
        if name == register.name(Size::Dword).as_bytes() {
            return Ok(Some(register.number()));
        }
    }
    for (index, found) in reg::FLOAT_NAMES.iter().enumerate() {
        if name == found.as_bytes() {
            return Ok(Some(reg::XMM0 + index as u8));
        }
    }
    // The MMX registers hold nothing of the IR's.
    if ASM_NOTHING.contains(&name) || (name.len() == 3 && &name[..2] == b"mm" && name[2].is_ascii_digit()) {
        return Ok(None);
    }
    Err(Error::Unsupported("an asm clobber the emitter has not"))
}

/// An address the emitter folds into the operands that read and write through it.
/// The instructions that only compute a value: written for nothing when nothing
/// reads the value.
const PURE: &[Op] = &[
    Op::Const,
    Op::Local,
    Op::Temp,
    Op::Symbol,
    Op::String,
    Op::Bin,
    Op::Fbin,
    Op::Cmp,
    Op::Un,
    Op::Convert,
    Op::Copy,
];

#[derive(Debug, Clone, Copy)]
enum Folded {
    /// A slot of the frame, by its offset in the frame's own: the saved registers'
    /// shift is taken as the operand is formed, as the set is decided after the fold.
    Frame(i64),
    /// A string constant of the function, by number.
    String(u32),
    /// An object or a function the unit defines, by its index in the symbol table, and
    /// the bytes past its start.
    Symbol(u32, i64),
    /// The bits of an integer constant and the width of its type: an operand of
    /// every instruction that reads it, when its own width is read.
    Immediate { bits: u64, width: u64 },
}

/// The emitter of one function: its decisions are records of instructions
/// ([`Piece`]), which the text writer renders and the byte writer encodes.
struct Emitter<'f, 'a> {
    function: &'f Function<'a>,
    type_of: &'f dyn Fn(TypeId) -> Type,
    allocation: &'f Allocation,
    frame: &'f Frame,
    /// The function's code, as it is chosen.
    code: Vec<Piece>,
    /// The symbols of the unit the code names, by their index, each as the IR's symbol
    /// table spells it.
    symbols: Vec<String>,
    /// The callee-saved integer registers the function uses, which the prologue pushes.
    saved: Vec<u8>,
    /// The registers live into each instruction.
    live: Vec<Vec<VReg>>,
    /// The scopes whose stack pointer an emitted alloca saved.
    saved_scopes: HashSet<u64>,
    /// The addresses folded into the operands that read and write through them, by the
    /// register that would have held each.
    folded: HashMap<VReg, Folded>,
    /// The registers more than one record defines: a value both arms of a branch
    /// define, as `a || b` and `c ? x : y` do. No record of one is folded or left
    /// unwritten, as the others' would be taken for it.
    merged: HashSet<VReg>,
    /// The registers of sums and differences of an address in a register and a
    /// constant, which nothing reads as a value: the instructions reading through
    /// them take the constant into their operand's displacement, and the sum is not
    /// written — `movl 24(%rax), %edx` for `movq $24, %rdx; addq %rdx, %rax`.
    displaced: HashSet<VReg>,
    /// The registers whose value a load read from a place a reader takes them from:
    /// a pointer among them is read from its place, where an address-holder's place
    /// is the address itself.
    loaded: HashSet<VReg>,
    /// The registers of comparisons one branch alone reads: the branch compares the
    /// operands itself, and the comparison's record is not written.
    branched: HashSet<VReg>,
    /// The position in the records of the first record that defines each register,
    /// by register; [`None`] where none does.
    defined: Vec<Option<usize>>,
    /// The positions of every record defining each register, by register.
    definers: Vec<Vec<usize>>,
    /// The registers of the instructions that compute a value nothing reads: the
    /// instructions are not written, as they have no effect besides.
    dead: HashSet<VReg>,
    /// The objects the unit defines, by the register holding each one's address.
    objects: HashMap<VReg, Folded>,
    /// The temporaries a call fills in the object a copy would have moved the value
    /// to, by the temporary's register: the copy's destination's address register.
    /// The copies are not written.
    direct: HashMap<VReg, VReg>,
    /// Whether the function keeps its frame in the red zone: the stack pointer stays
    /// at the frame pointer, and the epilogue pops the frame pointer alone.
    red_zone: bool,
    /// The number of the emitter's next label of its own.
    marks: u32,
    /// The bytes between the saved frame pointer and the frame's slots: the callee's
    /// registers the prologue pushed, and the padding that keeps the frame's
    /// sixteen-byte alignment where a slot aligned so expects it.
    shift: i64,
}

impl<'f, 'a> Emitter<'f, 'a> {
    /// Adds an instruction.
    fn push(&mut self, op: inst::Op, operands: impl IntoIterator<Item = Operand>) {
        self.code.push(Piece::Instruction(Inst::new(op, operands)));
    }

    /// A label of the emitter's own, not yet placed.
    fn mark(&mut self) -> Label {
        self.marks += 1;
        Label::Mark(self.marks)
    }

    /// Places `label` where the code stands.
    fn place(&mut self, label: Label) {
        self.code.push(Piece::Label(label));
    }

    /// The label of the statement `label` of the body.
    fn statement_label(&self, label: u32) -> Label {
        Label::Statement(label)
    }

    /// The index of the symbol `name` in the code's symbol table.
    fn symbol(&mut self, name: &str) -> u32 {
        if let Some(at) = self.symbols.iter().position(|found| found == name) {
            return at as u32;
        }
        self.symbols.push(name.to_string());
        (self.symbols.len() - 1) as u32
    }

    /// The offset of the slot from the frame pointer.
    fn at(&self, slot: Slot) -> i64 {
        slot.offset - self.shift
    }

    fn place_of(&self, register: VReg) -> Result<Place, Error> {
        self.allocation.places.get(register as usize).copied().ok_or(Error::Unplaced(register))
    }

    /// The type of the register `register`: its first definition's.
    /// The type `ty` through its qualifiers: a qualified type is classified, read and
    /// passed as the type it qualifies, which the table names as its target.
    fn plain(&self, ty: TypeId) -> Type {
        let mut found = (self.type_of)(ty);
        while found.kind == TypeKind::Qualified {
            found = (self.type_of)(found.target);
        }
        found
    }

    fn type_of_register(&self, register: VReg) -> Result<Type, Error> {
        let ty = self.defining(register)?.ty;
        Ok(self.plain(ty))
    }

    /// The first record that defines the register `register`.
    fn defining(&self, register: VReg) -> Result<Ir, Error> {
        self.defined
            .get(register as usize)
            .copied()
            .flatten()
            .map(|at| self.function.ir[at])
            .ok_or(Error::Unplaced(register))
    }

    /// The instruction that defines the register `register` with a constant or a
    /// symbol, when one does: through the copies that carry one to it.
    fn constant_of(&self, register: VReg) -> Option<Ir> {
        let mut definition = self.defining(register).ok()?;
        loop {
            match definition.op {
                Op::Const | Op::Symbol => return Some(definition),
                Op::Copy => definition = self.defining(definition.b).ok()?,
                _ => return None,
            }
        }
    }

    /// The slot of the temporary whose address the register `register` holds.
    fn temporary(&self, register: VReg) -> Result<Slot, Error> {
        let at = self
            .defined
            .get(register as usize)
            .copied()
            .flatten()
            .filter(|&at| self.function.ir[at].op == Op::Temp)
            .ok_or(Error::Unsupported("a value in memory without a temporary"))?;
        self.frame.slot(Key::Temp(at)).ok_or(Error::Unsupported("a temporary without a slot"))
    }

    /// The memory operand of a spilled register's slot, `width` bytes wide.
    fn spilled(&self, place: Place, width: u64) -> Result<Operand, Error> {
        let slot =
            self.frame.slot(Key::Spill(place.slot)).ok_or(Error::Unsupported("a spilled register without a slot"))?;
        Ok(Operand::at(reg::RBP, self.at(slot), width))
    }

    /// The memory operand of the object or temporary the instruction at `at` names.
    fn frame_operand(&self, record: Ir, at: usize) -> Result<Operand, Error> {
        Ok(Operand::at(reg::RBP, self.frame_offset(record, at)?, 8))
    }

    /// The operand an instruction reads the register's value through, `width` bytes
    /// wide: its register, or its slot.
    fn source(&self, register: VReg, width: u64) -> Result<Operand, Error> {
        if let Some(folded) = self.folded_address(register, width) {
            return Ok(folded);
        }
        let place = self.place_of(register)?;
        if place.register == SPILLED {
            return self.spilled(place, width);
        }
        Ok(Operand::register(place.register, width))
    }

    /// The value of `register`, `wide` bytes wide, in a register: a folded value or
    /// one in a spill slot is read into `scratch` first, where an instruction takes
    /// no memory operand — a store into memory, a staging slot, the stack.
    fn in_register(&mut self, register: VReg, wide: u64, scratch: u8) -> Result<Operand, Error> {
        let folded = self.folded.contains_key(&register);
        if !folded && self.place_of(register)?.register != SPILLED {
            return self.source(register, wide);
        }
        // A constant read wider than its type is read at its own width, which the
        // move zero-extends, as a load of it would.
        let own = width(self.type_of_register(register)?);
        let read = if self.folded_address(register, wide).is_some() { wide } else { own };
        let source = self.source(register, read)?;
        self.push(inst::Op::Mov, [Operand::register(scratch, read), source]);
        Ok(Operand::register(scratch, wide))
    }

    /// The operand a floating instruction reads the register's value through, of a
    /// value `width` bytes wide.
    fn float_source(&self, register: VReg, width: u64) -> Result<Operand, Error> {
        if let Some(folded) = self.folded_address(register, width) {
            return Ok(folded);
        }
        let place = self.place_of(register)?;
        if place.register == SPILLED {
            return self.spilled(place, width);
        }
        Ok(Operand::float(place.register))
    }

    /// The register holding the address the register `address` holds: its own, or
    /// the scratch `scratch` with the address loaded from its slot.
    /// The address the register `address` holds, in a register: one folded into its
    /// readers is loaded from its place's operand into `scratch`.
    fn base(&mut self, address: VReg, scratch: u8) -> Result<u8, Error> {
        if let Some(operand) = self.folded_address(address, 8) {
            self.push(inst::Op::Lea, [Operand::register(scratch, 8), operand]);
            return Ok(scratch);
        }
        if let Some((pointer, displacement)) = self.displacement(address) {
            // The whole address, where an instruction takes no displacement.
            let pointer = self.pointer(pointer, scratch)?;
            if displacement != 0 {
                self.push(inst::Op::Lea, [Operand::register(scratch, 8), Operand::at(pointer, displacement, 8)]);
            } else if pointer != scratch {
                self.push(inst::Op::Mov, [Operand::register(scratch, 8), Operand::register(pointer, 8)]);
            }
            return Ok(scratch);
        }
        let place = self.place_of(address)?;
        if place.register == SPILLED {
            let slot = self.spilled(place, 8)?;
            self.push(inst::Op::Mov, [Operand::register(scratch, 8), slot]);
            return Ok(scratch);
        }
        Ok(place.register)
    }

    /// The register holding the address a constant displaces to the one the register
    /// `address` holds, and the constant, when one does and nothing reads the
    /// address as a value.
    fn displacement(&self, address: VReg) -> Option<(VReg, i64)> {
        if !self.displaced.contains(&address) {
            return None;
        }
        let record = self.defining(address).ok()?;
        let by = |register: VReg| match self.folded.get(&register) {
            Some(Folded::Immediate { bits, width: 8 }) => Some(*bits as i64),
            _ => None,
        };
        match (record.operation(), by(record.c), by(record.b)) {
            (Some(Binary::Add), Some(by), _) => Some((record.b, by)),
            (Some(Binary::Add), _, Some(by)) => Some((record.c, by)),
            (Some(Binary::Sub), Some(by), _) => Some((record.b, -by)),
            _ => None,
        }
    }

    /// The value of the register `register`, a pointer, in the register `scratch`: its
    /// own, when it is in one; a value a load read from its place, or one in a spill
    /// slot, is read into `scratch` first.
    fn pointer(&mut self, register: VReg, scratch: u8) -> Result<u8, Error> {
        if self.loaded.contains(&register) {
            let value = self.folded_address(register, 8).ok_or(Error::Unplaced(register))?;
            self.push(inst::Op::Mov, [Operand::register(scratch, 8), value]);
            return Ok(scratch);
        }
        self.base(register, scratch)
    }

    /// Compares the operands of the comparison `record`, of integer types, as its
    /// operation reads them, and returns the condition that holds when it does.
    fn comparison(&mut self, record: Ir) -> Result<Cond, Error> {
        let left = self.type_of_register(record.b)?;
        let w = width(left);
        let signed = signed(left) && !address_type(left);
        let op = record.operation().ok_or(Error::Unsupported("a comparison without one"))?;
        // The first operand against the second; a constant first is the second's
        // operand, and the comparison reads the other way.
        let (first, second, reversed) = match self.immediate(record.b, w) {
            Some(value) => {
                let second = self.not_immediate(record.c, w, regalloc::SCRATCH[0])?;
                (second, Operand::immediate(value), true)
            }
            None if self.folded_address(record.b, w).is_some() && self.immediate(record.c, w).is_some() => (
                self.folded_address(record.b, w).expect("checked above"),
                Operand::immediate(self.immediate(record.c, w).expect("checked above")),
                false,
            ),
            None => {
                self.move_into(record.b, regalloc::SCRATCH[0], w)?;
                (Operand::register(regalloc::SCRATCH[0], w), self.source(record.c, w)?, false)
            }
        };
        self.push(inst::Op::Cmp, [first, second]);
        let cond = match (op, signed) {
            (Binary::Less, true) => Cond::Less,
            (Binary::Less, false) => Cond::Carry,
            (Binary::Greater, true) => Cond::Greater,
            (Binary::Greater, false) => Cond::Above,
            (Binary::LessEq, true) => Cond::LessOrEqual,
            (Binary::LessEq, false) => Cond::CarryOrZero,
            (Binary::GreaterEq, true) => Cond::GreaterOrEqual,
            (Binary::GreaterEq, false) => Cond::NoCarry,
            (Binary::Eq, _) => Cond::Zero,
            (Binary::NotEq, _) => Cond::NotZero,
            _ => return Err(Error::Unsupported("a comparison")),
        };
        Ok(match (cond, reversed) {
            (Cond::Less, true) => Cond::Greater,
            (Cond::Greater, true) => Cond::Less,
            (Cond::LessOrEqual, true) => Cond::GreaterOrEqual,
            (Cond::GreaterOrEqual, true) => Cond::LessOrEqual,
            (found, _) => found,
        })
    }

    /// The memory operand of the `width` bytes at the address the register `address`
    /// holds: folded, displaced, or at the register's address.
    fn placed(&mut self, address: VReg, width: u64) -> Result<Operand, Error> {
        if let Some(folded) = self.folded_address(address, width) {
            return Ok(folded);
        }
        if let Some((pointer, displacement)) = self.displacement(address) {
            let pointer = self.pointer(pointer, regalloc::SCRATCH[0])?;
            return Ok(Operand::at(pointer, displacement, width));
        }
        Ok(Operand::at(self.base(address, regalloc::SCRATCH[0])?, 0, width))
    }

    /// The memory operand of the `width` bytes at the address the register `address`
    /// holds.
    fn indirect(&mut self, address: VReg, width: u64) -> Result<Operand, Error> {
        self.placed(address, width)
    }

    /// The string constant `at` without its zero.
    fn text(&self, at: u32) -> Result<&'a [u8], Error> {
        let constant =
            self.function.strings.get(at as usize).ok_or(Error::Unsupported("a string constant the unit has not"))?;
        Ok(&constant[..constant.len().saturating_sub(1)])
    }

    /// Moves the register's value, `width` bytes wide, into the integer register `to`,
    /// unless it is there.
    fn move_into(&mut self, register: VReg, to: u8, width: u64) -> Result<(), Error> {
        let place = self.place_of(register)?;
        if place.register == to && !self.folded.contains_key(&register) {
            return Ok(());
        }
        let source = self.source(register, width)?;
        self.push(inst::Op::Mov, [Operand::register(to, width), source]);
        Ok(())
    }

    /// Moves the floating register's value into the floating register `to`.
    fn move_float_into(&mut self, register: VReg, to: u8, width: u64) -> Result<(), Error> {
        let place = self.place_of(register)?;
        if place.register == to && !self.folded.contains_key(&register) {
            return Ok(());
        }
        let source = self.float_source(register, width)?;
        self.push(inst::Op::MoveF(inst::precision(width)), [Operand::float(to), source]);
        Ok(())
    }

    /// Widens the value `from_w` bytes wide in the integer register `register` to
    /// sixty-four bits as the type `ty` reads it: sign-extended, zero-extended, or by a
    /// thirty-two-bit move of an unsigned value, which zero-extends the upper half.
    fn widen(&mut self, ty: Type, register: u8, from_w: u64) {
        // Four bytes unsigned are already the sixty-four bits of the value: every
        // write of a four-byte value here is four bytes wide, and a thirty-two-bit
        // write of a register zeroes its upper half.
        if from_w == 4 && !signed(ty) {
            return;
        }
        let narrow = Operand::register(register, from_w);
        let wide = Operand::register(register, 8);
        if from_w == 4 && register == reg::RAX && signed(ty) {
            // The one-byte form of the signed extension of `%eax`.
            self.push(inst::Op::Cltq, []);
        } else if from_w == 4 {
            self.push(
                if signed(ty) { inst::Op::Movsx } else { inst::Op::Mov },
                [if signed(ty) { wide } else { narrow }, narrow],
            );
        } else {
            self.push(if signed(ty) { inst::Op::Movsx } else { inst::Op::Movzx }, [wide, narrow]);
        }
    }

    /// Stores the value `to` holds, of the type `ty`, into the register's slot when the
    /// register has no register of its own.
    fn define(
        &mut self,
        register: VReg,
        ty: Type,
        compute: impl FnOnce(&mut Self, u8) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let place = self.place_of(register)?;
        let floating_value = floating_type(ty);
        let to = match place.register {
            SPILLED if floating_value => regalloc::FLOAT_SCRATCH,
            SPILLED => regalloc::SCRATCH[0],
            register => register,
        };
        compute(self, to)?;
        if place.register == SPILLED {
            let slot = self.spilled(place, width(ty))?;
            if floating_value {
                self.push(inst::Op::MoveF(inst::precision(width(ty))), [slot, Operand::float(to)]);
            } else {
                self.push(inst::Op::Mov, [slot, Operand::register(to, width(ty))]);
            }
        }
        Ok(())
    }

    /// Computes the address the register `register` holds, in the register `compute` is
    /// given, and stores it to its slot in that case.
    fn define_address(
        &mut self,
        register: VReg,
        compute: impl FnOnce(&mut Self, u8) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.define(register, Type::pointer(NO_TYPE), compute)
    }

    /// The offset from the frame pointer of the slot the instruction at `at` names.
    fn frame_offset(&self, record: Ir, at: usize) -> Result<i64, Error> {
        Ok(self.at(self.frame_slot(record, at)?))
    }

    /// The slot of the frame holding the object the record names.
    fn frame_slot(&self, record: Ir, at: usize) -> Result<Slot, Error> {
        let key = match record.op {
            Op::Local => Key::Local(record.bits as u32),
            Op::Temp => Key::Temp(at),
            _ => return Err(Error::Unsupported("an operation without a frame slot")),
        };
        self.frame.slot(key).ok_or(Error::Unsupported("a value without a slot"))
    }

    /// Finds the addresses every reader reads through: the address of a slot of the
    /// frame, of a string constant or of a symbol the unit defines, which no reader
    /// takes as a value. Such an address is written into each operand that reads or
    /// writes through it, and the instruction that would compute it is not written:
    /// `movl -8(%rbp), %eax` for `leaq -8(%rbp), %r9` and `movl (%r9), %eax`.
    fn fold(&mut self) -> Result<(), Error> {
        let records = self.function.ir;
        let mut taken: HashSet<VReg> = HashSet::new();
        let (mut uses, mut stored) = (HashMap::<VReg, usize>::new(), HashSet::<VReg>::new());
        let mut addresses: HashSet<VReg> = HashSet::new();
        // The registers that hold an address, each with the place it names: an object's
        // or a temporary's slot, a string constant's. A register whose value a load
        // read from a slot is not one, whatever place that value was read through.
        let mut frames: HashMap<VReg, i64> = HashMap::new();
        let mut constants: HashMap<VReg, Folded> = HashMap::new();
        // The copies, by the register each defines: a value moved from another, as an
        // array's address is when the array decays to a pointer.
        let mut copies: HashMap<VReg, VReg> = HashMap::new();
        let mut read_all: Vec<Vec<VReg>> = Vec::with_capacity(records.len());
        for &record in records {
            let (reads, _) = regalloc::operands(record, records, self.function.args, self.function.asm, self.type_of)
                .map_err(|error| match error {
                regalloc::Error::Undefined(register) => Error::Undefined(register),
                regalloc::Error::Unsupported(_) => Error::Unsupported("a value the allocation refuses"),
            })?;
            // A call to a function the records name directly does not read the register
            // its address would be in: the instruction names the function itself.
            let mut reads = reads;
            if record.op == Op::Call && matches!(self.constant_of(record.b), Some(callee) if callee.op == Op::Symbol) {
                reads.retain(|read| *read != record.b);
            }
            read_all.push(reads.clone());
            if record.op == Op::Copy {
                copies.insert(record.a, record.b);
            }
            for register in reads {
                let mut through = matches!(record.op, Op::Load | Op::Store) && record.b == register
                    || record.op == Op::Memcpy && (record.a == register || record.b == register);
                // An argument held in memory passes as its address: a use to read
                // the object through, not a value.
                if record.op == Op::Call {
                    let mut entry = record.c;
                    while entry != NO_REG {
                        let value = self.function.args[entry as usize].value;
                        if value == register && held_in_memory(self.type_of_register(value)?) {
                            through = true;
                        }
                        entry = self.function.args[entry as usize].next;
                    }
                }
                if !through {
                    taken.insert(register);
                }
                if through {
                    addresses.insert(register);
                } else {
                    *uses.entry(register).or_default() += 1;
                }
                if record.op == Op::Store && record.a == register {
                    stored.insert(register);
                }
            }
        }
        let mut definitions = vec![0u32; self.defined.len()];
        self.definers = vec![Vec::new(); self.defined.len()];
        for (at, &record) in records.iter().enumerate() {
            if let Some(register) = regalloc::defines(record) {
                definitions[register as usize] += 1;
                self.definers[register as usize].push(at);
            }
        }
        self.merged.extend(
            definitions.iter().enumerate().filter(|(_, count)| **count > 1).map(|(register, _)| register as VReg),
        );
        for (at, &record) in records.iter().enumerate() {
            if record.a == NO_REG {
                continue;
            }
            match record.op {
                Op::Local if self.plain(record.ty).size != hearth_abi::types::VARIABLE_SIZE => {
                    let offset = self.frame_slot(record, at)?.offset;
                    frames.insert(record.a, offset);
                    if !taken.contains(&record.a) && !self.merged.contains(&record.a) {
                        self.folded.insert(record.a, Folded::Frame(offset));
                    }
                }
                Op::Temp => {
                    let offset = self.frame_slot(record, at)?.offset;
                    frames.insert(record.a, offset);
                    if !taken.contains(&record.a) && !self.merged.contains(&record.a) {
                        self.folded.insert(record.a, Folded::Frame(offset));
                    }
                }
                Op::String => {
                    constants.insert(record.a, Folded::String(record.bits as u32));
                    if !taken.contains(&record.a) && !self.merged.contains(&record.a) {
                        self.folded.insert(record.a, Folded::String(record.bits as u32));
                    }
                }
                Op::Symbol if !taken.contains(&record.a) && !self.merged.contains(&record.a) => {
                    let symbol = self.symbol_of(record)?;
                    if symbol.defined && !UNADDRESSED.contains(&symbol.name) {
                        let index = self.symbol(symbol.name);
                        self.folded.insert(record.a, Folded::Symbol(index, 0));
                    }
                }
                _ => {}
            }
        }
        // A value loaded through a folded address, which one instruction reads as a
        // value and none as an address, and no store carries from memory to memory,
        // is read by that instruction from its place: `addl -12(%rbp), %eax` for
        // `movl -12(%rbp), %r9d` and `addl %r9d, %eax`.
        for &record in records {
            if record.op != Op::Load
                || uses.get(&record.a).copied() != Some(1)
                || addresses.contains(&record.a)
                || stored.contains(&record.a)
                || self.merged.contains(&record.a)
            {
                continue;
            }
            if let Some(folded) = self.folded.get(&record.b).copied() {
                self.folded.insert(record.a, folded);
                self.loaded.insert(record.a);
            }
        }
        // A comparison of integers that one branch reads, and nothing else, is the
        // branch's own: `cmpl %esi, %edi; jle` for `cmp; setle; movzbl; cmp $0; jne`.
        for (at, &record) in records.iter().enumerate() {
            if record.op != Op::Cmp
                || uses.get(&record.a).copied() != Some(1)
                || self.merged.contains(&record.a)
                || floating_type(self.type_of_register(record.b)?)
            {
                continue;
            }
            if records.iter().enumerate().any(|(other, reader)| {
                other != at && reader.op == Op::Br && reader.a == record.a && read_all[other].contains(&record.a)
            }) {
                self.branched.insert(record.a);
            }
        }
        // An integer constant is the immediate of every instruction that reads it,
        // unless one of them reads it as an address.
        for &record in records {
            if record.op != Op::Const || addresses.contains(&record.a) || self.merged.contains(&record.a) {
                continue;
            }
            let ty = self.plain(record.ty);
            if floating_type(ty) {
                continue;
            }
            if immediate_holds(record.bits, width(ty)) {
                self.folded.insert(record.a, Folded::Immediate { bits: record.bits, width: width(ty) });
            }
        }
        // The objects the unit defines, by the register holding each one's address.
        for &record in records {
            if record.op == Op::Symbol {
                let symbol = self.symbol_of(record)?;
                if symbol.defined && !UNADDRESSED.contains(&symbol.name) {
                    let index = self.symbol(symbol.name);
                    self.objects.insert(record.a, Folded::Symbol(index, 0));
                }
            }
        }
        // An address and a constant displacement, summed or subtracted, are the
        // address at the displacement, when nothing reads the result as a value:
        // `movl -16(%rbp), %eax` for `leaq -20(%rbp), %r9` and `addq $4, %r9`. The
        // address is read as a value by the sum, whose record goes unwritten with
        // the address's own.
        for &record in records {
            if record.op != Op::Bin || taken.contains(&record.a) || self.merged.contains(&record.a) {
                continue;
            }
            let address = |register: VReg| {
                // Through the copies of the value, to where it comes from.
                let mut register = register;
                while let Some(&from) = copies.get(&register) {
                    register = from;
                }
                constants
                    .get(&register)
                    .copied()
                    .or_else(|| frames.get(&register).map(|offset| Folded::Frame(*offset)))
                    .or_else(|| self.objects.get(&register).copied())
            };
            let constant = |folded: Option<Folded>| match folded {
                Some(Folded::Immediate { bits, width: 8 }) => Some(bits as i64),
                _ => None,
            };
            let (left, right) = (address(record.b), address(record.c));
            let summed = |at: i64, by: i64| Folded::Frame(at + by);
            let combined = match (record.operation(), left, right) {
                (Some(Binary::Add), Some(Folded::Frame(at)), found) => constant(found).map(|by| summed(at, by)),
                (Some(Binary::Add), found, Some(Folded::Frame(at))) => constant(found).map(|by| summed(at, by)),
                (Some(Binary::Add), Some(Folded::Symbol(at, past)), found) => {
                    constant(found).map(|by| Folded::Symbol(at, past + by))
                }
                (Some(Binary::Add), found, Some(Folded::Symbol(at, past))) => {
                    constant(found).map(|by| Folded::Symbol(at, past + by))
                }
                (Some(Binary::Sub), Some(Folded::Frame(at)), found) => constant(found).map(|by| Folded::Frame(at - by)),
                (Some(Binary::Sub), Some(Folded::Symbol(at, past)), found) => {
                    constant(found).map(|by| Folded::Symbol(at, past - by))
                }
                _ => None,
            };
            if let Some(folded) = combined {
                self.folded.insert(record.a, folded);
            } else if !taken.contains(&record.a) {
                // The address in a register: its readers fold the constant into the
                // displacement of their memory operand.
                let (left, right) =
                    (constant(self.folded.get(&record.c).copied()), constant(self.folded.get(&record.b).copied()));
                let by = match (record.operation(), left, right) {
                    (Some(Binary::Add), Some(by), _) | (Some(Binary::Add), _, Some(by)) => Some(by),
                    (Some(Binary::Sub), Some(by), _) => Some(-by),
                    _ => None,
                };
                if by.is_some_and(|by| by.abs() <= i64::from(i32::MAX)) {
                    self.displaced.insert(record.a);
                }
            }
        }
        // A value returned in memory, whose temporary one copy reads to the object it
        // is assigned to: the call writes the object itself, and the copy is not
        // written — `c = add(c, a)` without the round trip through the temporary.
        for (at, &record) in records.iter().enumerate() {
            if record.op != Op::Memcpy {
                continue;
            }
            let temporary = record.b;
            let Some(call) = records.iter().position(|found| found.op == Op::Call && found.a == temporary) else {
                continue;
            };
            let readers = (0..records.len())
                .filter(|other| *other != at && *other != call && read_all[*other].contains(&temporary))
                .count();
            if readers == 0 {
                self.direct.insert(temporary, record.a);
            }
        }
        // An instruction that only computes a value, which no instruction that is
        // written reads, is not written: the constants an operation folded away, the
        // address a displacement absorbed. As an instruction left unwritten reads
        // nothing, the instructions that fed it may be left unwritten too, until no
        // more go.
        // The records reading each register, by register.
        let mut readers: Vec<Vec<usize>> = vec![Vec::new(); self.defined.len()];
        for (at, reads) in read_all.iter().enumerate() {
            for register in reads {
                readers[*register as usize].push(at);
            }
        }
        // Every pure record is looked at once; a record found dead has the records
        // defining what it read looked at again, as they may be unread now. A
        // register's definitions share its readers: one found dead, the register is.
        let mut pending: Vec<usize> = (0..records.len()).filter(|at| PURE.contains(&records[*at].op)).collect();
        while let Some(at) = pending.pop() {
            let record = records[at];
            if self.dead.contains(&record.a) || self.unwritten(record) {
                continue;
            }
            let read = readers[record.a as usize].iter().any(|&other| !self.unwritten(records[other]));
            if !read {
                self.dead.insert(record.a);
                for register in &read_all[at] {
                    pending.extend(self.definers[*register as usize].iter().copied());
                }
            }
        }
        Ok(())
    }

    /// Whether an instruction that is written defines `register`.
    fn held(&self, register: VReg) -> bool {
        // A folded register holds nothing: its readers read through its place.
        if self.folded.contains_key(&register) || self.displaced.contains(&register) {
            return false;
        }
        let Some(first) = self.defined.get(register as usize).copied().flatten() else {
            return true;
        };
        if !self.unwritten(self.function.ir[first]) {
            return true;
        }
        self.function.ir[first..]
            .iter()
            .any(|record| regalloc::defines(*record) == Some(register) && !self.unwritten(*record))
    }

    /// Whether the instruction defining `register` is not written: its result is
    /// folded into the instructions reading it, or nothing reads it.
    fn unwritten(&self, record: Ir) -> bool {
        // Only a record whose `a` is the register it defines can be unwritten: an
        // `asm` record's `a` indexes its operands.
        let defines = PURE.contains(&record.op) || record.op == Op::Load;
        defines
            && !self.merged.contains(&record.a)
            && (self.folded.contains_key(&record.a) || self.dead.contains(&record.a))
    }

    /// The operand of `width` bytes at the address the register `register` holds,
    /// when that address is folded; none when the register is the address.
    fn folded_address(&self, register: VReg, width: u64) -> Option<Operand> {
        match self.folded.get(&register)? {
            Folded::Frame(offset) => Some(Operand::at(reg::RBP, offset - self.shift, width)),
            Folded::String(at) => Some(Operand::String(*at)),
            Folded::Symbol(at, displacement) => Some(Operand::rip_symbol_at(*at, *displacement, width)),
            Folded::Immediate { bits, width: own } => {
                // Narrower as the reading instruction is narrow; a wider read would
                // extend the bits as no immediate does.
                (width <= *own).then(|| Operand::immediate(immediate_of(*bits, *own)))
            }
        }
    }

    /// The immediate of the constant `register`, of the type `width` bytes wide, when
    /// the instruction reading it may take it directly.
    fn immediate(&self, register: VReg, width: u64) -> Option<i64> {
        match self.folded.get(&register)? {
            Folded::Immediate { bits, width: own } if width <= *own => Some(immediate_of(*bits, *own)),
            _ => None,
        }
    }

    /// Whether the folded operand of `register` is an immediate, which no instruction
    /// that extends a value or divides takes.
    fn is_immediate(&self, register: VReg) -> bool {
        matches!(self.folded.get(&register), Some(Folded::Immediate { .. }))
    }

    /// The value of `register` as an operand that is not an immediate: an immediate
    /// is read into `scratch` first.
    fn not_immediate(&mut self, register: VReg, width: u64, scratch: u8) -> Result<Operand, Error> {
        if !self.is_immediate(register) {
            return self.source(register, width);
        }
        self.in_register(register, width, scratch)
    }

    /// Emits the function.
    fn run(&mut self) -> Result<(), Error> {
        self.fold()?;
        // The registers the prologue saves: the callee's registers that an instruction
        // written holds a value in. A register whose every defining instruction is
        // unwritten holds nothing, and is not saved.
        let mut saved: Vec<u8> = CALLEE_SAVED
            .iter()
            .copied()
            .filter(|register| {
                self.allocation
                    .places
                    .iter()
                    .enumerate()
                    .any(|(value, place)| place.register == *register && self.held(value as VReg))
            })
            .collect();
        saved.sort_unstable();
        // An odd number of pushed registers leaves the frame eight bytes off its alignment.
        self.shift = 8 * saved.len() as i64 + if saved.len() % 2 == 1 { 8 } else { 0 };
        self.saved = saved;
        let function = self.plain(self.function.ty);
        let returns = self.plain(function.target);
        let memory_return =
            returns.kind != TypeKind::Void && Passing::of(returns, self.function.members, self.type_of).in_memory();
        self.push(inst::Op::Push, [Operand::register(reg::RBP, 8)]);
        self.push(inst::Op::Mov, [Operand::register(reg::RBP, 8), Operand::register(reg::RSP, 8)]);
        for index in 0..self.saved.len() {
            self.push(inst::Op::Push, [Operand::register(self.saved[index], 8)]);
        }
        // The stack is sixteen-byte aligned at every call: the bytes below the pushed
        // registers — the padding in the shift and the frame — make a multiple of
        // sixteen with them.
        let below = (self.shift - 8 * self.saved.len() as i64) as u64 + self.frame.size;
        // A function that calls nothing, runs no `asm` and takes no storage of a
        // variable size keeps its frame in the red zone, the 128 bytes below the stack
        // pointer the ABI leaves to a function: the stack pointer stays at the frame
        // pointer, as gcc's `-O0` does for a leaf.
        let leaf =
            !self.function.ir.iter().any(|record| matches!(record.op, Op::Call | Op::Asm | Op::Memcpy | Op::Alloca));
        self.red_zone = self.saved.is_empty() && leaf && below <= RED_ZONE;
        if below != 0 && !self.red_zone {
            self.push(inst::Op::Sub, [Operand::register(reg::RSP, 8), Operand::immediate(below as i64)]);
        }
        if function.count & VARIADIC != 0 {
            self.save_registers()?;
        }
        self.store_parameters(memory_return)?;
        if memory_return {
            let slot =
                self.frame.slot(Key::ReturnPointer).ok_or(Error::Unsupported("a return in memory without its slot"))?;
            // The hidden pointer to the caller's place is the first argument.
            self.push(inst::Op::Mov, [Operand::at(reg::RBP, self.at(slot), 8), Operand::register(reg::RDI, 8)]);
        }
        let records = self.function.ir;
        for (at, &record) in records.iter().enumerate() {
            if record.op == Op::Label {
                self.place(self.statement_label(record.label()));
            } else {
                self.instruction(record, at)?;
            }
        }
        // A function may fall off its end. After a `return` nothing does, and no
        // label follows that a branch could come to: the epilogue is written once.
        if !matches!(self.code.last(), Some(Piece::Instruction(inst)) if inst.op == inst::Op::Ret) {
            self.epilogue(None)
        } else {
            Ok(())
        }
    }

    /// Saves the argument registers a variadic function may have been given into its
    /// register save area.
    fn save_registers(&mut self) -> Result<(), Error> {
        let slot =
            self.frame.slot(Key::RegisterSave).ok_or(Error::Unsupported("a variadic function without a save area"))?;
        let skip = self.mark();
        self.push(inst::Op::Test, [Operand::register(reg::RAX, 1), Operand::register(reg::RAX, 1)]);
        self.code.push(Piece::Instruction(Inst::to(inst::Op::Jcc(Cond::Zero), skip)));
        for at in 0..8 {
            self.push(
                inst::Op::MoveAligned,
                [Operand::at(reg::RBP, self.at(slot) + 48 + 16 * at as i64, 16), Operand::float(reg::XMM0 + at as u8)],
            );
        }
        self.place(skip);
        for (at, register) in ARGUMENTS.iter().enumerate() {
            self.push(
                inst::Op::Mov,
                [Operand::at(reg::RBP, self.at(slot) + 8 * at as i64, 8), Operand::register(*register, 8)],
            );
        }
        Ok(())
    }

    /// Copies each parameter from where the ABI put it into its frame slot, and
    /// records where the named arguments end for `va_start`.
    fn store_parameters(&mut self, memory_return: bool) -> Result<(), Error> {
        let function = self.plain(self.function.ty);
        let (mut integers, mut floats, mut stack) = (usize::from(memory_return), 0usize, 0u64);
        for index in function.record..function.record + function.record_len {
            let ty = self.plain(self.function.params[index as usize].ty);
            let passing = Passing::of(ty, self.function.members, self.type_of);
            let (needed_integers, needed_floats) = passing.registers();
            let in_registers = !passing.in_memory() && integers + needed_integers <= 6 && floats + needed_floats <= 8;
            // A parameter's key keeps the flag the lowering gives its `Op::Local`.
            let slot = self.frame.slot(Key::Local(hearth_abi::sema::PARAMETER | index));
            if in_registers {
                // A parameter the body never names has no slot; its place still counts.
                if let Some(slot) = slot {
                    for (eightbyte, class) in passing.classes.iter().enumerate() {
                        let offset = self.at(slot) + 8 * eightbyte as i64;
                        let size = (ty.size - 8 * eightbyte as u64).clamp(1, 8);
                        match class {
                            Class::Integer => self.push(
                                inst::Op::Mov,
                                [
                                    Operand::at(reg::RBP, offset, size),
                                    Operand::register(
                                        ARGUMENTS[integers + count_before(&passing, eightbyte, Class::Integer)],
                                        size,
                                    ),
                                ],
                            ),
                            Class::Sse => self.push(
                                inst::Op::MoveF(inst::precision(size)),
                                [
                                    Operand::at(reg::RBP, offset, size),
                                    Operand::float(
                                        FLOAT_ARGUMENTS[floats + count_before(&passing, eightbyte, Class::Sse)],
                                    ),
                                ],
                            ),
                            Class::Memory => {}
                        }
                    }
                }
                integers += needed_integers;
                floats += needed_floats;
            } else {
                // On the stack where the caller laid it, past the return address and
                // the saved frame pointer.
                let bytes = ty.size.max(8).div_ceil(8) * 8;
                if let Some(slot) = slot {
                    for offset in (0..bytes).step_by(8) {
                        let size = (ty.size - offset).clamp(1, 8);
                        self.push(
                            inst::Op::Mov,
                            [
                                Operand::register(reg::R10, size),
                                Operand::at(reg::RBP, (16 + stack + offset) as i64, size),
                            ],
                        );
                        self.push(
                            inst::Op::Mov,
                            [
                                Operand::at(reg::RBP, self.at(slot) + offset as i64, size),
                                Operand::register(reg::R10, size),
                            ],
                        );
                    }
                }
                stack += bytes;
            }
        }
        if let Some(slot) = self.frame.slot(Key::VaStart) {
            // The list `va_start` writes: the offsets of the first unnamed argument,
            // past the registers the named ones took; the place on the stack past
            // theirs; and the register save area.
            let save = self
                .frame
                .slot(Key::RegisterSave)
                .ok_or(Error::Unsupported("a variadic function without a save area"))?;
            self.push(
                inst::Op::Mov,
                [Operand::at(reg::RBP, self.at(slot), 4), Operand::immediate(8 * integers as i64)],
            );
            self.push(
                inst::Op::Mov,
                [Operand::at(reg::RBP, self.at(slot) + 4, 4), Operand::immediate(48 + 16 * floats as i64)],
            );
            // The overflow area is an address: the first argument the caller laid on
            // the stack, past the return address and the saved frame pointer.
            self.push(inst::Op::Lea, [Operand::register(reg::RAX, 8), Operand::at(reg::RBP, 16 + stack as i64, 8)]);
            self.push(inst::Op::Mov, [Operand::at(reg::RBP, self.at(slot) + 8, 8), Operand::register(reg::RAX, 8)]);
            self.push(inst::Op::Lea, [Operand::register(reg::RAX, 8), Operand::at(reg::RBP, self.at(save), 8)]);
            self.push(inst::Op::Mov, [Operand::at(reg::RBP, self.at(slot) + 16, 8), Operand::register(reg::RAX, 8)]);
        }
        Ok(())
    }

    /// The epilogue at a return: the value in the ABI's registers, the callee's
    /// registers back, the frame pointer, the return.
    fn epilogue(&mut self, value: Option<VReg>) -> Result<(), Error> {
        if let Some(value) = value {
            self.return_value(value)?;
        }
        if self.red_zone {
            // The stack pointer never left the frame pointer.
            self.push(inst::Op::Pop, [Operand::register(reg::RBP, 8)]);
            self.push(inst::Op::Ret, []);
            return Ok(());
        }
        if self.saved.is_empty() {
            // The one-byte form of the move and the pop.
            self.push(inst::Op::Leave, []);
            self.push(inst::Op::Ret, []);
            return Ok(());
        } else {
            self.push(
                inst::Op::Lea,
                [Operand::register(reg::RSP, 8), Operand::at(reg::RBP, -(8 * self.saved.len() as i64), 8)],
            );
        }
        for index in (0..self.saved.len()).rev() {
            self.push(inst::Op::Pop, [Operand::register(self.saved[index], 8)]);
        }
        self.push(inst::Op::Pop, [Operand::register(reg::RBP, 8)]);
        self.push(inst::Op::Ret, []);
        Ok(())
    }

    /// Returns the value at the address the register `value` holds, or the value the
    /// register holds.
    fn return_value(&mut self, value: VReg) -> Result<(), Error> {
        let returns = self.plain(self.plain(self.function.ty).target);
        if returns.kind == TypeKind::Void {
            return Ok(());
        }
        let passing = Passing::of(returns, self.function.members, self.type_of);
        if held_in_memory(returns) {
            if passing.in_memory() {
                let slot = self
                    .frame
                    .slot(Key::ReturnPointer)
                    .ok_or(Error::Unsupported("a return in memory without its slot"))?;
                let base = self.source(value, 8)?;
                self.copy_memory(Operand::at(reg::RBP, self.at(slot), 8), base, returns.size)?;
                self.push(inst::Op::Mov, [Operand::register(reg::RAX, 8), Operand::at(reg::RBP, self.at(slot), 8)]);
                return Ok(());
            }
            let base = self.base(value, regalloc::SCRATCH[0])?;
            let (mut integers, mut floats) = (0, 0);
            for (eightbyte, class) in passing.classes.iter().enumerate() {
                let offset = 8 * eightbyte as u64;
                let size = (returns.size - offset).clamp(1, 8);
                let operand = Operand::at(base, offset as i64, size);
                match class {
                    Class::Integer => {
                        self.push(inst::Op::Mov, [Operand::register(RETURNS[integers], size), operand]);
                        integers += 1;
                    }
                    Class::Sse => {
                        self.push(
                            inst::Op::MoveF(inst::precision(size)),
                            [Operand::float(FLOAT_RETURNS[floats]), operand],
                        );
                        floats += 1;
                    }
                    Class::Memory => {}
                }
            }
            return Ok(());
        }
        // A scalar: its value in the first register of its class.
        let w = width(returns);
        if floating_type(returns) {
            let source = self.float_source(value, w)?;
            self.push(inst::Op::MoveF(inst::precision(w)), [Operand::float(FLOAT_RETURNS[0]), source]);
            return Ok(());
        }
        let source = self.not_immediate(value, w, regalloc::SCRATCH[0])?;
        // At the type's width: the ABI leaves the upper bits to the callee, and no
        // instruction of this scheme reads a narrower value wider than its type.
        self.push(inst::Op::Mov, [Operand::register(RETURNS[0], w), source]);
        Ok(())
    }

    /// Copies `size` bytes from the object at the address the operand `from` holds to
    /// the object at the address the memory operand `to` holds, by the library's copy.
    fn copy_memory(&mut self, to: Operand, from: Operand, size: u64) -> Result<(), Error> {
        self.push(inst::Op::Mov, [Operand::register(reg::RSI, 8), from]);
        self.push(inst::Op::Mov, [Operand::register(reg::RDI, 8), to]);
        self.push(inst::Op::Mov, [Operand::register(reg::RDX, 8), Operand::immediate(size as i64)]);
        let copy = self.symbol("memcpy");
        self.code.push(Piece::Instruction(Inst::call(copy)));
        Ok(())
    }

    /// The symbol the IR names by the hash of its name.
    fn symbol_of(&self, record: Ir) -> Result<Symbol<'a>, Error> {
        (self.function.symbol)(record.bits, record.c).ok_or(Error::Unsupported("a symbol the unit has not"))
    }

    /// The instruction at `at`.
    fn instruction(&mut self, record: Ir, at: usize) -> Result<(), Error> {
        if self.dead.contains(&record.a) {
            return Ok(());
        }
        match record.op {
            Op::Label => {}
            Op::Bin if self.folded.contains_key(&record.a) || self.displaced.contains(&record.a) => {}
            Op::Const if self.folded.contains_key(&record.a) => {}
            Op::Const => {
                let ty = self.plain(record.ty);
                let (bits, w) = (record.bits, width(ty));
                if floating_type(ty) {
                    self.define(record.a, ty, |this, to| {
                        // The bits of the value, through a scratch: thirty-two of them
                        // by a thirty-two-bit move, which zero-extends; sixty-four by the
                        // wide move, as no thirty-two-bit immediate holds them.
                        let scratch = Operand::register(regalloc::SCRATCH[0], w);
                        let bits = bits as i64;
                        if w == 4 || bits <= i32::MAX as i64 {
                            this.push(inst::Op::Mov, [scratch, Operand::immediate(bits)]);
                        } else {
                            this.push(inst::Op::Movabs, [scratch, Operand::immediate(bits)]);
                        }
                        this.push(inst::Op::IntToXmm, [Operand::float(to), scratch]);
                        Ok(())
                    })?;
                } else {
                    self.define(record.a, ty, |this, to| {
                        if w == 8 && bits > i32::MAX as u64 && bits <= u32::MAX as u64 {
                            // Thirty-two bits, zero-extended by a thirty-two-bit move.
                            this.push(
                                inst::Op::Mov,
                                [Operand::register(to, 4), Operand::immediate(bits as i32 as i64)],
                            );
                        } else if w == 8 && bits > u32::MAX as u64 {
                            this.push(inst::Op::Movabs, [Operand::register(to, 8), Operand::immediate(bits as i64)]);
                        } else if w == 8 {
                            this.push(inst::Op::Mov, [Operand::register(to, 8), Operand::immediate(bits as i64)]);
                        } else {
                            let mask = (1u64 << (8 * w)) - 1;
                            this.push(
                                inst::Op::Mov,
                                [Operand::register(to, w), Operand::immediate((bits & mask) as i64)],
                            );
                        }
                        Ok(())
                    })?;
                }
            }
            Op::Local if self.plain(record.ty).size == hearth_abi::types::VARIABLE_SIZE => {
                // An object of a variably modified type is the storage its alloca took,
                // whose address that instruction's register holds.
                let taken = self
                    .function
                    .ir
                    .iter()
                    .find(|ir| ir.op == Op::Alloca && ir.c == record.bits as u32)
                    .ok_or(Error::Unsupported("a variably modified object without its alloca"))?;
                let taken = taken.a;
                self.define_address(record.a, |this, to| this.move_into(taken, to, 8))?;
            }
            Op::Local | Op::Temp if self.folded.contains_key(&record.a) => {}
            Op::Local | Op::Temp => {
                let operand = self.frame_operand(record, at)?;
                self.define_address(record.a, |this, to| {
                    this.push(inst::Op::Lea, [Operand::register(to, 8), operand]);
                    Ok(())
                })?;
            }
            Op::Symbol if self.folded.contains_key(&record.a) => {}
            Op::Symbol => {
                let symbol = self.symbol_of(record)?;
                if UNADDRESSED.contains(&symbol.name) {
                    // The ABI's own functions have no address; the call that reads the
                    // register gives the statement its code.
                    return self.define_address(record.a, |this, to| {
                        let low = Operand::register(to, 4);
                        this.push(inst::Op::Xor, [low, low]);
                        Ok(())
                    });
                }
                // A symbol the unit defines is addressed relative to the instruction,
                // as the code of an executable may; another is read from the global
                // offset table, a position-independent object's only way to it.
                let index = self.symbol(symbol.name);
                let operand = if symbol.defined { Operand::rip_symbol(index, 8) } else { Operand::Got(index) };
                self.define_address(record.a, |this, to| {
                    if symbol.defined {
                        this.push(inst::Op::Lea, [Operand::register(to, 8), operand]);
                    } else {
                        this.push(inst::Op::Mov, [Operand::register(to, 8), operand]);
                    }
                    Ok(())
                })?;
            }
            Op::String if self.folded.contains_key(&record.a) => {}
            Op::String => {
                self.define_address(record.a, |this, to| {
                    this.push(inst::Op::Lea, [Operand::register(to, 8), Operand::String(record.bits as u32)]);
                    Ok(())
                })?;
            }
            Op::Load if self.folded.contains_key(&record.a) => {}
            Op::Object => {
                let from = record.b;
                self.define_address(record.a, |this, to| this.move_into(from, to, 8))?;
            }
            Op::Load => {
                let ty = self.plain(record.ty);
                let from = record.b;
                self.define(record.a, ty, |this, to| this.load(from, to, ty))?;
            }
            Op::Store => {
                let ty = self.plain(record.ty);
                self.store(record.a, record.b, ty)?;
            }
            Op::Copy => {
                let ty = self.plain(record.ty);
                let from = record.b;
                self.define(record.a, ty, |this, to| {
                    if floating_type(ty) {
                        this.move_float_into(from, to, width(ty))
                    } else {
                        this.move_into(from, to, width(ty))
                    }
                })?;
            }
            Op::Bin => self.binary(record)?,
            Op::Fbin => self.float_binary(record)?,
            Op::Cmp if self.branched.contains(&record.a) => {}
            Op::Cmp => self.compare(record)?,
            Op::Checked => self.checked(record)?,
            Op::Un => self.unary(record)?,
            Op::Machine => self.machine(record)?,
            Op::Convert => self.convert(record)?,
            Op::Reinterpret => self.reinterpret(record)?,
            Op::Br => {
                // A comparison's result the branch alone reads: the operands are
                // compared here, and the condition is the comparison's.
                let comparison = self
                    .branched
                    .contains(&record.a)
                    .then(|| self.function.ir.iter().copied().find(|found| regalloc::defines(*found) == Some(record.a)))
                    .flatten();
                let held = match comparison {
                    Some(comparison) => self.comparison(comparison)?,
                    None => {
                        let w = width(self.type_of_register(record.a)?);
                        let source = self.not_immediate(record.a, w, regalloc::SCRATCH[0])?;
                        self.push(inst::Op::Cmp, [source, Operand::immediate(0)]);
                        Cond::NotZero
                    }
                };
                // The arm placed next is fallen into: only the other is jumped to.
                let next = self.function.ir.get(at + 1).filter(|next| next.op == Op::Label).map(|next| next.label());
                if next == Some(record.otherwise()) {
                    self.code
                        .push(Piece::Instruction(Inst::to(inst::Op::Jcc(held), self.statement_label(record.label()))));
                } else {
                    self.code.push(Piece::Instruction(Inst::to(
                        inst::Op::Jcc(negated(held)),
                        self.statement_label(record.otherwise()),
                    )));
                    if next != Some(record.label()) {
                        self.code
                            .push(Piece::Instruction(Inst::to(inst::Op::Jmp, self.statement_label(record.label()))));
                    }
                }
            }
            Op::Jmp => {
                self.code.push(Piece::Instruction(Inst::to(inst::Op::Jmp, self.statement_label(record.label()))));
            }
            Op::Ret => return self.epilogue((record.a != NO_REG).then_some(record.a)),
            Op::Memcpy if self.direct.contains_key(&record.b) => {}
            Op::Memcpy => {
                // A small object is moved in eight-byte pieces: the call to the library
                // costs more than the moves. A word at folded addresses moves directly.
                let size = record.bits;
                if size == 8
                    && let (Some(from), Some(to)) = (self.folded_address(record.b, 8), self.folded_address(record.a, 8))
                {
                    self.push(inst::Op::Mov, [Operand::register(reg::RAX, 8), from]);
                    self.push(inst::Op::Mov, [to, Operand::register(reg::RAX, 8)]);
                    return Ok(());
                }
                if size <= 32 && size % 8 == 0 {
                    // Both addresses in the scratches before a word moves: a word
                    // moves through `%rax`, which may be an address's own register.
                    let from = self.base(record.b, reg::R10)?;
                    if from != reg::R10 {
                        self.push(inst::Op::Mov, [Operand::register(reg::R10, 8), Operand::register(from, 8)]);
                    }
                    let to = self.base(record.a, reg::R11)?;
                    if to != reg::R11 {
                        self.push(inst::Op::Mov, [Operand::register(reg::R11, 8), Operand::register(to, 8)]);
                    }
                    for offset in (0..size).step_by(8) {
                        self.push(
                            inst::Op::Mov,
                            [Operand::register(reg::RAX, 8), Operand::at(reg::R10, offset as i64, 8)],
                        );
                        self.push(
                            inst::Op::Mov,
                            [Operand::at(reg::R11, offset as i64, 8), Operand::register(reg::RAX, 8)],
                        );
                    }
                    return Ok(());
                }
                // The library copies: the operands are the addresses, the size constant.
                let from = self.base(record.b, reg::R10)?;
                if from != reg::R10 {
                    self.push(inst::Op::Mov, [Operand::register(reg::R10, 8), Operand::register(from, 8)]);
                }
                let to = self.base(record.a, reg::RDI)?;
                if to != reg::RDI {
                    self.push(inst::Op::Mov, [Operand::register(reg::RDI, 8), Operand::register(to, 8)]);
                }
                self.push(inst::Op::Mov, [Operand::register(reg::RSI, 8), Operand::register(reg::R10, 8)]);
                self.push(inst::Op::Mov, [Operand::register(reg::RDX, 8), Operand::immediate(record.bits as i64)]);
                let copy = self.symbol("memcpy");
                self.code.push(Piece::Instruction(Inst::call(copy)));
            }
            Op::Alloca => {
                // The scope's first alloca keeps the stack pointer for its frees.
                let scope = record.bits;
                if self.saved_scopes.insert(scope)
                    && let Some(slot) = self.frame.slot(Key::Scope(scope))
                {
                    self.push(inst::Op::Mov, [Operand::at(reg::RBP, self.at(slot), 8), Operand::register(reg::RSP, 8)]);
                }
                self.define_address(record.a, |this, to| {
                    this.move_into(record.b, to, 8)?;
                    let name = Operand::register(to, 8);
                    this.push(inst::Op::Add, [name, Operand::immediate(15)]);
                    this.push(inst::Op::And, [name, Operand::immediate(-16)]);
                    this.push(inst::Op::Sub, [Operand::register(reg::RSP, 8), name]);
                    this.push(inst::Op::Mov, [name, Operand::register(reg::RSP, 8)]);
                    Ok(())
                })?;
            }
            Op::Free => {
                if let Some(slot) = self.frame.slot(Key::Scope(record.bits)) {
                    self.push(inst::Op::Mov, [Operand::register(reg::RSP, 8), Operand::at(reg::RBP, self.at(slot), 8)]);
                }
            }
            Op::Call => self.call(record)?,
            Op::VaArg => self.va_arg(record)?,
            Op::Asm => self.assembly(record, at)?,
        }
        Ok(())
    }

    /// Loads the value of the type `ty` at the address the register `from` holds into
    /// the register `to`, extended as the type reads it. An address kept in a slot is
    /// read into a scratch first: the assembler takes no address within an address.
    fn load(&mut self, from: VReg, to: u8, ty: Type) -> Result<(), Error> {
        let w = width(ty);
        let address = self.placed(from, w)?;
        if floating_type(ty) {
            self.push(inst::Op::MoveF(inst::precision(w)), [Operand::float(to), address]);
        } else if address_type(ty) || w == 8 {
            self.push(inst::Op::Mov, [Operand::register(to, 8), address]);
        } else if w == 4 {
            self.push(inst::Op::Mov, [Operand::register(to, 4), address]);
        } else {
            self.push(if signed(ty) { inst::Op::Movsx } else { inst::Op::Movzx }, [Operand::register(to, 8), address]);
        }
        Ok(())
    }

    /// Stores the register `value`'s value of the type `ty` at the address the register
    /// `address` holds.
    fn store(&mut self, value: VReg, address: VReg, ty: Type) -> Result<(), Error> {
        let w = width(ty);
        let target = self.placed(address, w)?;
        if floating_type(ty) {
            let place = self.place_of(value)?;
            let source = if place.register == SPILLED {
                let slot = self.spilled(place, w)?;
                let scratch = Operand::float(regalloc::FLOAT_SCRATCH);
                self.push(inst::Op::MoveF(inst::precision(w)), [scratch, slot]);
                scratch
            } else {
                Operand::float(place.register)
            };
            self.push(inst::Op::MoveF(inst::precision(w)), [target, source]);
        } else {
            let source = self.source(value, w)?;
            self.push(inst::Op::Mov, [target, source]);
        }
        Ok(())
    }

    /// An integer operation `a = b op c`, a division, a shift or a comparison apart.
    fn binary(&mut self, record: Ir) -> Result<(), Error> {
        let ty = self.plain(record.ty);
        let op = record.operation().ok_or(Error::Unsupported("a binary operation without one"))?;
        let w = width(ty);
        let signed = signed(ty) || address_type(ty);
        match op {
            Binary::Div | Binary::Rem => self.divide(record, w, signed),
            Binary::Shl | Binary::Shr => {
                let (from, count) = (record.b, record.c);
                let (count_at, count_w) = (self.place_of(count)?, width(self.type_of_register(count)?));
                // The count is in `%rcx`; a result bound for `%rcx` is computed in the
                // other scratch and moved.
                let bound = self.place_of(record.a)?.register == reg::RCX;
                self.define(record.a, ty, |this, to| {
                    let to = if bound { regalloc::SCRATCH[1] } else { to };
                    this.move_into(from, to, w)?;
                    // A constant count is the instruction's immediate; otherwise the
                    // count is in `%rcx`, moved there unless its register already is.
                    let count_operand = match this.immediate(count, count_w) {
                        Some(value) => Operand::immediate(value),
                        None => {
                            if count_at.register != reg::RCX || this.folded.contains_key(&count) {
                                this.move_into(count, reg::RCX, count_w)?;
                            }
                            Operand::register(reg::RCX, 1)
                        }
                    };
                    let name = Operand::register(to, w);
                    this.push(
                        match op {
                            Binary::Shl => inst::Op::Shl,
                            Binary::Shr if signed => inst::Op::Sar,
                            _ => inst::Op::Shr,
                        },
                        [name, count_operand],
                    );
                    if bound {
                        this.push(inst::Op::Mov, [Operand::register(reg::RCX, w), name]);
                    }
                    Ok(())
                })
            }
            _ => {
                let (from, other) = (record.b, record.c);
                let op = match op {
                    Binary::Add => inst::Op::Add,
                    Binary::Sub => inst::Op::Sub,
                    Binary::Mul => inst::Op::Imul,
                    Binary::BitAnd => inst::Op::And,
                    Binary::BitOr => inst::Op::Or,
                    Binary::BitXor => inst::Op::Xor,
                    _ => return Err(Error::Unsupported("an operation as an integer instruction")),
                };
                self.define(record.a, ty, |this, to| {
                    this.move_into(from, to, w)?;
                    let source = this.source(other, w)?;
                    this.push(op, [Operand::register(to, w), source]);
                    Ok(())
                })
            }
        }
    }

    /// A division or a remainder: the dividend sign- or zero-extended into
    /// `%rdx:%rax`, the quotient in `%rax`, the remainder in `%rdx`. An operand in
    /// one of those registers is moved to a scratch first.
    fn divide(&mut self, record: Ir, w: u64, signed: bool) -> Result<(), Error> {
        let quotient = record.operation() == Some(Binary::Div);
        let changes =
            |place: Place| place.register != SPILLED && (place.register == reg::RAX || place.register == reg::RDX);
        let mut from = self.source(record.b, w)?;
        if changes(self.place_of(record.b)?) {
            let scratch = Operand::register(regalloc::SCRATCH[0], w);
            self.push(inst::Op::Mov, [scratch, from]);
            from = scratch;
        }
        let mut by = self.not_immediate(record.c, w, regalloc::SCRATCH[1])?;
        if changes(self.place_of(record.c)?) {
            let scratch = Operand::register(regalloc::SCRATCH[1], w);
            self.push(inst::Op::Mov, [scratch, by]);
            by = scratch;
        }
        let (to, wide) =
            if w == 8 { (Operand::register(reg::RAX, 8), true) } else { (Operand::register(reg::RAX, 4), false) };
        self.push(inst::Op::Mov, [to, from]);
        if signed {
            self.push(if wide { inst::Op::Cqo } else { inst::Op::Cdq }, []);
        } else {
            let edx = Operand::register(reg::RDX, 4);
            self.push(inst::Op::Xor, [edx, edx]);
        }
        self.push(if signed { inst::Op::Idiv } else { inst::Op::Div }, [by]);
        let result = if quotient { reg::RAX } else { reg::RDX };
        let place = self.place_of(record.a)?;
        let from = Operand::register(result, w);
        if place.register == SPILLED {
            let slot = self.spilled(place, w)?;
            self.push(inst::Op::Mov, [slot, from]);
        } else {
            self.push(inst::Op::Mov, [Operand::register(place.register, w), from]);
        }
        Ok(())
    }

    /// A floating operation `a = b op c`.
    fn float_binary(&mut self, record: Ir) -> Result<(), Error> {
        let ty = self.plain(record.ty);
        let op = match record.operation() {
            Some(Binary::Add) => inst::Op::AddF(inst::precision(width(ty))),
            Some(Binary::Sub) => inst::Op::SubF(inst::precision(width(ty))),
            Some(Binary::Mul) => inst::Op::MulF(inst::precision(width(ty))),
            Some(Binary::Div) => inst::Op::DivF(inst::precision(width(ty))),
            _ => return Err(Error::Unsupported("an operation as a floating instruction")),
        };
        let (from, other) = (record.b, record.c);
        self.define(record.a, ty, |this, to| {
            this.move_float_into(from, to, width(ty))?;
            let source = this.float_source(other, width(ty))?;
            this.push(op, [Operand::float(to), source]);
            Ok(())
        })
    }

    /// A comparison, of integers or of floating values; the result is 0 or 1.
    fn compare(&mut self, record: Ir) -> Result<(), Error> {
        let op = record.operation().ok_or(Error::Unsupported("a comparison without one"))?;
        let left = self.type_of_register(record.b)?;
        let result = self.plain(record.ty);
        if floating_type(left) {
            // `comisd second, first` compares first with second. `b < c` reads as
            // `c > b` (`seta`), which a NaN makes false, as the type's order does;
            // equality and inequality read the parity flag with the zero flag.
            let (first, second) = match op {
                Binary::Less | Binary::LessEq => (record.c, record.b),
                _ => (record.b, record.c),
            };
            let place = self.place_of(record.a)?;
            let to = match place.register {
                SPILLED => regalloc::SCRATCH[0],
                register => register,
            };
            let w = width(left);
            self.move_float_into(first, regalloc::FLOAT_SCRATCH, w)?;
            let second = self.float_source(second, w)?;
            self.push(
                inst::Op::CompareF { ordered: true, precision: inst::precision(w) },
                [Operand::float(regalloc::FLOAT_SCRATCH), second],
            );
            let low = Operand::register(to, 1);
            let other = Operand::register(regalloc::SCRATCH[1], 1);
            let (set, other_set, join) = match op {
                Binary::Less | Binary::Greater => (Cond::Above, None, None),
                Binary::LessEq | Binary::GreaterEq => (Cond::NoCarry, None, None),
                Binary::Eq => (Cond::Zero, Some(Cond::ParityOdd), Some(inst::Op::And)),
                Binary::NotEq => (Cond::NotZero, Some(Cond::ParityEven), Some(inst::Op::Or)),
                _ => return Err(Error::Unsupported("a comparison")),
            };
            self.push(inst::Op::Setcc(set), [low]);
            if let (Some(other_set), Some(join)) = (other_set, join) {
                self.push(inst::Op::Setcc(other_set), [other]);
                self.push(join, [low, other]);
            }
            self.push(inst::Op::Movzx, [Operand::register(to, 4), low]);
            if place.register == SPILLED {
                let slot = self.spilled(place, 4)?;
                self.push(inst::Op::Mov, [slot, Operand::register(to, 4)]);
            }
            return Ok(());
        }
        let signed = signed(left) && !address_type(left);
        let w = width(left);
        let cond = match (op, signed) {
            (Binary::Less, true) => Cond::Less,
            (Binary::Less, false) => Cond::Carry,
            (Binary::Greater, true) => Cond::Greater,
            (Binary::Greater, false) => Cond::Above,
            (Binary::LessEq, true) => Cond::LessOrEqual,
            (Binary::LessEq, false) => Cond::CarryOrZero,
            (Binary::GreaterEq, true) => Cond::GreaterOrEqual,
            (Binary::GreaterEq, false) => Cond::NoCarry,
            (Binary::Eq, _) => Cond::Zero,
            (Binary::NotEq, _) => Cond::NotZero,
            _ => return Err(Error::Unsupported("a comparison")),
        };
        self.define(record.a, result, |this, to| {
            // Compared with a constant, a value in its place is compared there:
            // `cmpl $-5, -8(%rbp)` for `movl -8(%rbp), %r9d` and `cmpl $-5, %r9d`.
            let in_place = match this.folded_address(record.b, w) {
                Some(
                    operand @ (Operand::Direct(hearth_x86::operand::Operand::Mem(_))
                    | Operand::String(_)
                    | Operand::Rip(..)),
                ) => this.immediate(record.c, w).map(|value| (operand, value)),
                _ => None,
            };
            if let Some((first, value)) = in_place {
                this.push(inst::Op::Cmp, [first, Operand::immediate(value)]);
            } else {
                this.move_into(record.b, to, w)?;
                let source = this.source(record.c, w)?;
                this.push(inst::Op::Cmp, [Operand::register(to, w), source]);
            }
            let low = Operand::register(to, 1);
            this.push(inst::Op::Setcc(cond), [low]);
            this.push(inst::Op::Movzx, [Operand::register(to, 4), low]);
            Ok(())
        })
    }

    /// A checked operation: whether the addition, subtraction or multiplication of
    /// `b` and `c`, of the type `ty`, overflows it. At eight bytes the operation's flag
    /// says — the overflow's for a signed type, the carry's for an unsigned one; below,
    /// the wide result against its own truncation to the width, extended back. The
    /// unsigned multiplication of eight bytes is the one-operand one's, whose high
    /// half sets the carry.
    fn checked(&mut self, record: Ir) -> Result<(), Error> {
        let ty = self.plain(record.ty);
        let op = record.operation().ok_or(Error::Unsupported("a checked operation without one"))?;
        let w = width(ty);
        let signed = signed(ty);
        if op == Binary::Mul && !signed && w == 8 {
            return self.checked_multiply(record);
        }
        self.define(record.a, ty, |this, to| {
            let operation = match op {
                Binary::Add => inst::Op::Add,
                Binary::Sub => inst::Op::Sub,
                Binary::Mul => inst::Op::Imul,
                _ => return Err(Error::Unsupported("a checked operation")),
            };
            if w == 8 {
                this.move_into(record.b, to, w)?;
                let source = this.source(record.c, w)?;
                this.push(operation, [Operand::register(to, w), source]);
                return this.checked_flag(to, signed);
            }
            // Both operands widened to sixty-four bits, where the operation cannot
            // overflow; the second operand in the second scratch, which is never a
            // result's register unless the first is taken — then the first.
            let other = if to == regalloc::SCRATCH[1] { regalloc::SCRATCH[0] } else { regalloc::SCRATCH[1] };
            this.move_into(record.b, to, w)?;
            this.widen(ty, to, w);
            this.move_into(record.c, other, w)?;
            this.widen(ty, other, w);
            this.push(operation, [Operand::register(to, 8), Operand::register(other, 8)]);
            this.checked_below(to, other, w, ty)
        })
    }

    /// The flag of the operation just done, set into the low byte of `to` and
    /// extended: the overflow's for a signed type, the carry's for an unsigned one.
    fn checked_flag(&mut self, to: u8, signed: bool) -> Result<(), Error> {
        self.checked_flag_low(to, if signed { Cond::Overflow } else { Cond::Carry })
    }

    /// Whether the wide result in `to` differs from its truncation to `w` bytes,
    /// extended back as the type `ty` reads it: the overflow of the type's width. The
    /// scratch `saved`, free again, keeps the wide result for the comparison.
    fn checked_below(&mut self, to: u8, saved: u8, w: u64, ty: Type) -> Result<(), Error> {
        let kept = Operand::register(saved, 8);
        self.push(inst::Op::Mov, [kept, Operand::register(to, 8)]);
        self.widen(ty, to, w);
        self.push(inst::Op::Cmp, [Operand::register(to, 8), kept]);
        self.checked_flag_low(to, Cond::NotZero)
    }

    /// The condition `cond` of the flags just set, into the low byte of `to` and
    /// extended.
    fn checked_flag_low(&mut self, to: u8, cond: Cond) -> Result<(), Error> {
        let low = Operand::register(to, 1);
        self.push(inst::Op::Setcc(cond), [low]);
        self.push(inst::Op::Movzx, [Operand::register(to, 4), low]);
        Ok(())
    }

    /// The unsigned multiplication of eight bytes: `%rax` times the operand, the
    /// carry set when the high half in `%rdx` is not zero. Both registers are the
    /// operation's, as the division's are its.
    fn checked_multiply(&mut self, record: Ir) -> Result<(), Error> {
        let changes =
            |place: Place| place.register != SPILLED && (place.register == reg::RAX || place.register == reg::RDX);
        let mut from = self.source(record.b, 8)?;
        if changes(self.place_of(record.b)?) {
            let scratch = Operand::register(regalloc::SCRATCH[0], 8);
            self.push(inst::Op::Mov, [scratch, from]);
            from = scratch;
        }
        let mut by = self.source(record.c, 8)?;
        if changes(self.place_of(record.c)?) {
            let scratch = Operand::register(regalloc::SCRATCH[1], 8);
            self.push(inst::Op::Mov, [scratch, by]);
            by = scratch;
        }
        self.push(inst::Op::Mov, [Operand::register(reg::RAX, 8), from]);
        self.push(inst::Op::Mul, [by]);
        let place = self.place_of(record.a)?;
        // The flag is read before another instruction touches the flags: into the
        // result's register, or into the first scratch when that is the
        // multiplication's own or the result is spilled.
        if place.register == SPILLED || changes(place) {
            let scratch = regalloc::SCRATCH[0];
            self.checked_flag_low(scratch, Cond::Carry)?;
            let from = Operand::register(scratch, 4);
            if place.register == SPILLED {
                let slot = self.spilled(place, 4)?;
                self.push(inst::Op::Mov, [slot, from]);
            } else {
                self.push(inst::Op::Mov, [Operand::register(place.register, 4), from]);
            }
            return Ok(());
        }
        self.checked_flag_low(place.register, Cond::Carry)
    }

    /// A unary operation: a negation, a logical not or a bitwise complement.
    /// A builtin's machine operation: the trap; a byte swap; a floating absolute value
    /// with the sign masked off; an integer absolute value, the leading and trailing bit
    /// counts by a scan and a branch for zero, and the count of ones by folds.
    fn machine(&mut self, record: Ir) -> Result<(), Error> {
        use hearth_abi::ir::Machine;
        let Some(op) = Machine::from_bits(record.bits) else {
            return Err(Error::Unsupported("an operation as a machine instruction"));
        };
        let ty = self.plain(record.ty);
        let from = record.b;
        if op == Machine::Trap {
            self.push(inst::Op::Ud2, []);
            return Ok(());
        }
        if op == Machine::Fence {
            self.push(inst::Op::Mfence, []);
            return Ok(());
        }
        let w = width(self.type_of_register(from)?);
        match op {
            Machine::Bswap => self.define(record.a, ty, |this, to| {
                this.move_into(from, to, w)?;
                match w {
                    // The two bytes of a sixteen-bit value trade places, rotated.
                    2 => this.push(inst::Op::Rol, [Operand::register(to, w), Operand::immediate(8)]),
                    _ => this.push(inst::Op::Bswap, [Operand::register(to, w)]),
                }
                Ok(())
            }),
            Machine::Fabs => self.define(record.a, ty, |this, to| {
                this.move_float_into(from, to, w)?;
                // Every bit but the sign: all ones shifted right by one, then anded.
                let scratch = Operand::float(regalloc::FLOAT_SCRATCH);
                let precision = inst::precision(w);
                this.push(inst::Op::AllOnes, [scratch, scratch]);
                let shift = if w == 4 { inst::Op::ShiftRightD } else { inst::Op::ShiftRightQ };
                this.push(shift, [scratch, Operand::immediate(1)]);
                this.push(inst::Op::AndF(precision), [Operand::float(to), scratch]);
                Ok(())
            }),
            Machine::Abs => self.define(record.a, ty, |this, to| {
                // The sign in every bit (`y`), exclusive or, and the negative added:
                // (x ^ y) - y is x for y zero and -x - 1 + 1 for y all ones.
                this.move_into(from, to, w)?;
                let value = Operand::register(to, w);
                let sign = Operand::register(regalloc::SCRATCH[0], w);
                this.push(inst::Op::Mov, [sign, value]);
                this.push(inst::Op::Sar, [sign, Operand::immediate(w as i64 * 8 - 1)]);
                this.push(inst::Op::Xor, [value, sign]);
                this.push(inst::Op::Neg, [sign]);
                this.push(inst::Op::Add, [value, sign]);
                Ok(())
            }),
            Machine::Clz | Machine::Ctz | Machine::Ffs => self.define(record.a, ty, |this, to| {
                // The bit a scan finds from the top or the bottom; the leading count is
                // the type's width less that one and a one. Zero has no bit: the width
                // of leading or trailing zeros, and no bit set for `ffs`.
                let bits = w * 8;
                let (zero, done) = (this.mark(), this.mark());
                this.move_into(from, to, w)?;
                let value = Operand::register(to, w);
                this.push(inst::Op::Test, [value, value]);
                this.code.push(Piece::Instruction(Inst::to(inst::Op::Jcc(Cond::Zero), zero)));
                let scan = if op == Machine::Clz { inst::Op::Bsr } else { inst::Op::Bsf };
                this.push(scan, [value, value]);
                match op {
                    Machine::Clz => this.push(inst::Op::Xor, [value, Operand::immediate(bits as i64 - 1)]),
                    Machine::Ffs => this.push(inst::Op::Add, [value, Operand::immediate(1)]),
                    _ => {}
                }
                this.code.push(Piece::Instruction(Inst::to(inst::Op::Jmp, done)));
                this.place(zero);
                if op == Machine::Ffs {
                    this.push(inst::Op::Xor, [value, value]);
                } else {
                    this.push(inst::Op::Mov, [value, Operand::immediate(bits as i64)]);
                }
                this.place(done);
                Ok(())
            }),
            Machine::Popcount | Machine::Parity => self.define(record.a, ty, |this, to| {
                this.move_into(from, to, w)?;
                if w == 4 {
                    // The upper half cleared, for the sixty-four-bit folds.
                    this.push(inst::Op::Mov, [Operand::register(to, 4), Operand::register(to, 4)]);
                }
                let value = Operand::register(to, 8);
                let (mask, rest) =
                    (Operand::register(regalloc::SCRATCH[0], 8), Operand::register(regalloc::SCRATCH[1], 8));
                // The count of ones in each pair of bits, then in each nibble, in each
                // byte, and the bytes' sum in the top one.
                for (constant, shift, pairs) in [
                    (0x5555_5555_5555_5555u64, 1, false),
                    (0x3333_3333_3333_3333, 2, true),
                    (0x0f0f_0f0f_0f0f_0f0f, 4, false),
                ] {
                    this.push(inst::Op::Movabs, [mask, Operand::immediate(constant as i64)]);
                    this.push(inst::Op::Mov, [rest, value]);
                    this.push(inst::Op::Shr, [rest, Operand::immediate(shift)]);
                    // The last fold adds the bytes' nibbles unmasked, and masks after.
                    if shift != 4 {
                        this.push(inst::Op::And, [rest, mask]);
                    }
                    if pairs {
                        this.push(inst::Op::And, [value, mask]);
                        this.push(inst::Op::Add, [value, rest]);
                    } else if shift == 1 {
                        this.push(inst::Op::Sub, [value, rest]);
                    } else {
                        this.push(inst::Op::Add, [value, rest]);
                        this.push(inst::Op::And, [value, mask]);
                    }
                }
                this.push(inst::Op::Movabs, [mask, Operand::immediate(0x0101_0101_0101_0101)]);
                this.push(inst::Op::Imul, [value, mask]);
                this.push(inst::Op::Shr, [value, Operand::immediate(56)]);
                if op == Machine::Parity {
                    this.push(inst::Op::And, [value, Operand::immediate(1)]);
                }
                Ok(())
            }),
            Machine::Trap | Machine::Fence => Ok(()),
        }
    }

    /// The bits of a floating value as an integer's, or of an integer's as a floating
    /// value's: a move between the registers of the two classes.
    fn reinterpret(&mut self, record: Ir) -> Result<(), Error> {
        let from = self.plain(record.from());
        let ty = self.plain(record.ty);
        let source = record.b;
        let w = width(from);
        self.define(record.a, ty, |this, to| {
            if floating_type(from) {
                let place = this.place_of(source)?;
                let xmm = if place.register == SPILLED {
                    let slot = this.spilled(place, w)?;
                    this.push(inst::Op::MoveF(inst::precision(w)), [Operand::float(regalloc::FLOAT_SCRATCH), slot]);
                    regalloc::FLOAT_SCRATCH
                } else {
                    place.register
                };
                this.push(inst::Op::XmmToInt, [Operand::register(to, w), Operand::float(xmm)]);
            } else {
                let operand = this.source(source, w)?;
                this.push(inst::Op::IntToXmm, [Operand::float(to), operand]);
            }
            Ok(())
        })
    }

    fn unary(&mut self, record: Ir) -> Result<(), Error> {
        let ty = self.plain(record.ty);
        let op = match record.bits {
            1 => Unary::Minus,
            2 => Unary::Not,
            3 => Unary::BitNot,
            _ => return Err(Error::Unsupported("an operation as a unary instruction")),
        };
        let from = record.b;
        let w = width(self.type_of_register(from)?);
        match (op, floating_type(ty)) {
            (Unary::Minus, true) => self.define(record.a, ty, |this, to| {
                this.move_float_into(from, to, w)?;
                // The sign bit alone, made without a constant: all ones shifted.
                let scratch = Operand::float(regalloc::FLOAT_SCRATCH);
                let precision = inst::precision(w);
                this.push(inst::Op::AllOnes, [scratch, scratch]);
                this.push(inst::Op::ShiftLeftD, [scratch, Operand::immediate(31)]);
                if w == 8 {
                    this.push(inst::Op::ShiftLeftQ, [scratch, Operand::immediate(32)]);
                }
                this.push(inst::Op::XorF(precision), [Operand::float(to), scratch]);
                Ok(())
            }),
            (Unary::Minus, false) => self.define(record.a, ty, |this, to| {
                this.move_into(from, to, w)?;
                this.push(inst::Op::Neg, [Operand::register(to, w)]);
                Ok(())
            }),
            (Unary::BitNot, _) => self.define(record.a, ty, |this, to| {
                this.move_into(from, to, w)?;
                this.push(inst::Op::Not, [Operand::register(to, w)]);
                Ok(())
            }),
            (Unary::Not, _) => self.define(record.a, ty, |this, to| {
                this.move_into(from, to, w)?;
                let name = Operand::register(to, w);
                let low = Operand::register(to, 1);
                this.push(inst::Op::Cmp, [name, Operand::immediate(0)]);
                this.push(inst::Op::Setcc(Cond::Zero), [low]);
                this.push(inst::Op::Movzx, [Operand::register(to, 4), low]);
                Ok(())
            }),
            _ => Err(Error::Unsupported("an operation as a unary instruction")),
        }
    }

    /// A conversion of the value `b` of the type in the record's high half to the
    /// type `ty`.
    fn convert(&mut self, record: Ir) -> Result<(), Error> {
        let to = self.plain(record.ty);
        let from = self.plain(record.from());
        let source = record.b;
        let (to_w, from_w) = (width(to), width(from));
        match (floating_type(from), floating_type(to)) {
            (false, false) if to.kind == TypeKind::Bool => self.define(record.a, to, |this, target| {
                this.move_into(source, target, from_w)?;
                let name = Operand::register(target, from_w);
                let low = Operand::register(target, 1);
                this.push(inst::Op::Cmp, [name, Operand::immediate(0)]);
                this.push(inst::Op::Setcc(Cond::NotZero), [low]);
                this.push(inst::Op::Movzx, [Operand::register(target, 4), low]);
                Ok(())
            }),
            (false, false) => self.define(record.a, to, |this, target| {
                this.move_into(source, target, from_w)?;
                if to_w > from_w && from_w < 8 {
                    // Narrower to wider: extended as the source type reads it.
                    this.widen(from, target, from_w);
                }
                Ok(())
            }),
            (true, false) if to.kind == TypeKind::Bool => self.define(record.a, to, |this, target| {
                this.move_float_into(source, regalloc::FLOAT_SCRATCH, from_w)?;
                let scratch = Operand::float(regalloc::FLOAT_SCRATCH);
                let precision = inst::precision(from_w);
                // Zero compared with the value: not equal, or unordered, is true.
                this.push(inst::Op::XorF(precision), [scratch, scratch]);
                this.push(inst::Op::CompareF { ordered: false, precision }, [scratch, scratch]);
                let low = Operand::register(target, 1);
                let other = Operand::register(regalloc::SCRATCH[1], 1);
                this.push(inst::Op::Setcc(Cond::NotZero), [low]);
                this.push(inst::Op::Setcc(Cond::ParityEven), [other]);
                this.push(inst::Op::Or, [low, other]);
                this.push(inst::Op::Movzx, [Operand::register(target, 4), low]);
                Ok(())
            }),
            (true, false) => self.define(record.a, to, |this, target| {
                // Truncated toward zero, as a floating value converts to an integer.
                this.move_float_into(source, regalloc::FLOAT_SCRATCH, from_w)?;
                let scratch = Operand::float(regalloc::FLOAT_SCRATCH);
                // To sixty-four bits whatever the integer's width: the value is in the low bytes.
                this.push(inst::Op::FloatToInt(inst::precision(from_w)), [Operand::register(target, 8), scratch]);
                if to_w < 4 {
                    this.widen(to, target, to_w);
                }
                Ok(())
            }),
            (false, true) if from_w == 8 && !signed(from) && !address_type(from) => {
                self.define(record.a, to, |this, target| {
                    // An unsigned sixty-four-bit integer to floating, in halves, as no
                    // instruction converts it whole.
                    this.move_into(source, regalloc::SCRATCH[0], 8)?;
                    let low = Operand::register(regalloc::SCRATCH[0], 8);
                    let low_d = Operand::register(regalloc::SCRATCH[0], 4);
                    let high = Operand::register(regalloc::SCRATCH[1], 8);
                    let precision = inst::precision(to_w);
                    let (negative, done) = (this.mark(), this.mark());
                    let name = Operand::float(target);
                    this.push(inst::Op::Test, [low, low]);
                    this.code.push(Piece::Instruction(Inst::to(inst::Op::Jcc(Cond::Sign), negative)));
                    this.push(inst::Op::IntToFloat(precision), [name, low]);
                    this.code.push(Piece::Instruction(Inst::to(inst::Op::Jmp, done)));
                    this.place(negative);
                    this.push(inst::Op::Mov, [high, low]);
                    this.push(inst::Op::And, [low_d, Operand::immediate(1)]);
                    this.push(inst::Op::Shr, [high, Operand::immediate(1)]);
                    this.push(inst::Op::Or, [high, low]);
                    this.push(inst::Op::IntToFloat(precision), [name, high]);
                    this.push(
                        match precision {
                            Precision::Single => inst::Op::AddF(Precision::Single),
                            Precision::Double => inst::Op::AddF(Precision::Double),
                        },
                        [name, name],
                    );
                    this.place(done);
                    Ok(())
                })
            }
            (false, true) => self.define(record.a, to, |this, target| {
                let name = Operand::float(target);
                let convert = inst::Op::IntToFloat(inst::precision(to_w));
                if from_w == 4 && signed(from) {
                    // A signed thirty-two-bit integer: the instruction converts it whole.
                    this.move_into(source, regalloc::SCRATCH[0], 4)?;
                    this.push(convert, [name, Operand::register(regalloc::SCRATCH[0], 4)]);
                } else {
                    // Otherwise extended to sixty-four bits as its type reads it.
                    this.move_into(source, regalloc::SCRATCH[0], from_w)?;
                    if from_w < 4 {
                        this.widen(from, regalloc::SCRATCH[0], from_w);
                    }
                    this.push(convert, [name, Operand::register(regalloc::SCRATCH[0], 8)]);
                }
                Ok(())
            }),
            (true, true) => self.define(record.a, to, |this, target| {
                this.move_float_into(source, target, from_w)?;
                let name = Operand::float(target);
                this.push(inst::Op::Convert(inst::precision(to_w)), [name, name]);
                Ok(())
            }),
        }
    }

    /// A call: the arguments in the ABI's registers and stack, the call, the result in
    /// its register or registers. An argument held in a register another argument
    /// takes is staged in the frame first, so that no value is lost as the registers
    /// are filled.
    fn call(&mut self, record: Ir) -> Result<(), Error> {
        let returns = self.plain(record.ty);
        let callee = record.b;
        let mut values = Vec::new();
        let mut entry = record.c;
        while entry != NO_REG {
            let arg = self.function.args[entry as usize];
            values.push(arg.value);
            entry = arg.next;
        }
        // `__builtin_va_start` and `__builtin_va_end` are the ABI's own, not calls.
        let name = match self.constant_of(callee) {
            Some(ir) if ir.op == Op::Symbol => Some(self.symbol_of(ir)?.name),
            _ => None,
        };
        match name {
            Some("__builtin_va_start") => return self.va_start(&values),
            Some("__builtin_va_end") => return Ok(()),
            _ => {}
        }
        let passing = Passing::of(returns, self.function.members, self.type_of);
        let aggregate = held_in_memory(returns);
        let memory_return = returns.kind != TypeKind::Void && passing.in_memory();
        if memory_return && !aggregate {
            return Err(Error::Unsupported("a value returned in memory that a register holds"));
        }
        let result_place = self.place_of(record.a)?;
        let result_slot = if aggregate { Some(self.temporary(record.a)?) } else { None };
        // Each argument's type, how it passes, whether in registers, its place on the
        // stack, and the first register of each kind it takes.
        let mut integers = usize::from(memory_return);
        let mut floats = 0;
        let mut stack = 0u64;
        let mut plan: Vec<(Type, Passing, bool, u64, usize, usize)> = Vec::new();
        for value in &values {
            let ty = self.type_of_register(*value)?;
            let passing = Passing::of(ty, self.function.members, self.type_of);
            let (needed_integers, needed_floats) = passing.registers();
            let in_registers = !passing.in_memory() && integers + needed_integers <= 6 && floats + needed_floats <= 8;
            // An argument aligned to sixteen bytes takes its place aligned so.
            if !in_registers && ty.align > 8 {
                stack = stack.div_ceil(16) * 16;
            }
            plan.push((ty, passing, in_registers, stack, integers, floats));
            if in_registers {
                integers += needed_integers;
                floats += needed_floats;
            } else {
                stack += ty.size.max(8).div_ceil(8) * 8;
            }
        }
        let stack = stack.div_ceil(16) * 16;
        if stack != 0 {
            self.push(inst::Op::Sub, [Operand::register(reg::RSP, 8), Operand::immediate(stack as i64)]);
        }
        // The arguments in memory: a value written, an object copied, to the stack area
        // at its offset.
        for (value, (ty, _, in_registers, at, ..)) in values.iter().zip(plan.iter()) {
            if *in_registers {
                continue;
            }
            if held_in_memory(*ty) {
                let base = self.base(*value, reg::R10)?;
                for offset in (0..ty.size.div_ceil(8) * 8).step_by(8) {
                    let size = (ty.size - offset).clamp(1, 8);
                    self.push(
                        inst::Op::Mov,
                        [Operand::register(reg::R11, size), Operand::at(base, offset as i64, size)],
                    );
                    self.push(
                        inst::Op::Mov,
                        [Operand::at(reg::RSP, (at + offset) as i64, size), Operand::register(reg::R11, size)],
                    );
                }
            } else if floating_type(*ty) {
                let source = self.in_register(*value, width(*ty), reg::R10)?;
                self.push(
                    inst::Op::MoveF(inst::precision(width(*ty))),
                    [Operand::at(reg::RSP, *at as i64, width(*ty)), source],
                );
            } else {
                let source = self.in_register(*value, width(*ty), reg::R10)?;
                self.push(inst::Op::Mov, [Operand::at(reg::RSP, *at as i64, width(*ty)), source]);
            }
        }
        // The registers the arguments are loaded into.
        let staging = self.frame.slot(Key::Staging).ok_or(Error::Unsupported("a call without its staging slot"))?;
        let mut targets: Vec<(usize, usize, u64, u8)> = Vec::new();
        for (index, (ty, passing, in_registers, _, integers_at, floats_at)) in plan.iter().enumerate() {
            if !in_registers {
                continue;
            }
            for (eightbyte, class) in passing.classes.iter().enumerate() {
                let size = (ty.size - 8 * eightbyte as u64).clamp(1, 8);
                let register = match class {
                    Class::Integer => ARGUMENTS[integers_at + count_before(passing, eightbyte, Class::Integer)],
                    Class::Sse => FLOAT_ARGUMENTS[floats_at + count_before(passing, eightbyte, Class::Sse)],
                    Class::Memory => continue,
                };
                targets.push((index, eightbyte, size, register));
            }
        }
        // An indirect callee leaves its register before the arguments' registers are filled.
        if name.is_none() {
            self.move_into(callee, reg::R10, 8)?;
        }
        // An argument whose register another argument takes is staged in the frame
        // first, as is the pointer of a return in memory.
        let mut staged = vec![false; values.len()];
        for (index, (value, (_, _, in_registers, ..))) in values.iter().zip(plan.iter()).enumerate() {
            if !in_registers {
                continue;
            }
            // A folded value is read from its place when its register is filled, so
            // no other argument's load can clobber it.
            if self.folded.contains_key(value) {
                continue;
            }
            let place = self.place_of(*value)?;
            if place.register != SPILLED && targets.iter().any(|(.., register)| *register == place.register) {
                // Staged at the value's width, a floating value by a floating move;
                // read back at the argument's, which is the same.
                let w = width(self.type_of_register(*value)?);
                let at = Operand::at(reg::RBP, self.at(staging) + 8 * index as i64, w);
                if reg::is_floating(place.register) {
                    let source = self.float_source(*value, w)?;
                    self.push(inst::Op::MoveF(inst::precision(w)), [at, source]);
                } else {
                    let source = self.in_register(*value, w, reg::R11)?;
                    self.push(inst::Op::Mov, [at, source]);
                }
                staged[index] = true;
            }
        }
        let hidden = self.at(staging) + staging.size as i64 - 8;
        if let Some(object) = self.direct.get(&record.a).copied() {
            // The object itself: the call returns its value where the copy would have
            // moved it.
            let pointer = self.base(object, reg::R11)?;
            self.push(inst::Op::Mov, [Operand::at(reg::RBP, hidden, 8), Operand::register(pointer, 8)]);
        } else if memory_return {
            // The pointer of the return in memory: the temporary's address, which the
            // call's registers do not hold yet.
            let pointer = self.base(record.a, reg::R11)?;
            self.push(inst::Op::Mov, [Operand::at(reg::RBP, hidden, 8), Operand::register(pointer, 8)]);
        }
        for (index, eightbyte, size, register) in targets {
            let (ty, value) = (plan[index].0, values[index]);
            let source = if held_in_memory(ty) {
                // The object's address: staged in the frame, or in its register or slot.
                if staged[index] {
                    let at = self.at(staging) + 8 * index as i64;
                    self.push(inst::Op::Mov, [Operand::register(reg::R11, 8), Operand::at(reg::RBP, at, 8)]);
                }
                let base = if staged[index] { reg::R11 } else { self.base(value, reg::R11)? };
                Operand::at(base, (8 * eightbyte) as i64, size)
            } else if staged[index] {
                // The eight bytes staged are read at the argument's width.
                Operand::at(reg::RBP, self.at(staging) + 8 * index as i64, size)
            } else if floating_type(ty) {
                self.float_source(value, width(ty))?
            } else {
                self.source(value, width(ty))?
            };
            if reg::is_floating(register) {
                self.push(inst::Op::MoveF(inst::precision(size)), [Operand::float(register), source]);
            } else {
                self.push(inst::Op::Mov, [Operand::register(register, size), source]);
            }
        }
        if memory_return {
            self.push(inst::Op::Mov, [Operand::register(reg::RDI, 8), Operand::at(reg::RBP, hidden, 8)]);
        }
        // A variadic callee reads the number of floating registers used from `%al`.
        if record.bits != 0 {
            self.push(inst::Op::Mov, [Operand::register(reg::RAX, 4), Operand::immediate(floats as i64)]);
        }
        match name {
            Some(name) => {
                let symbol = self.symbol(name);
                self.code.push(Piece::Instruction(Inst::call(symbol)));
            }
            None => self.push(inst::Op::Call, [Operand::register(reg::R10, 8)]),
        }
        if stack != 0 {
            self.push(inst::Op::Add, [Operand::register(reg::RSP, 8), Operand::immediate(stack as i64)]);
        }
        if returns.kind == TypeKind::Void {
            return Ok(());
        }
        if let Some(slot) = result_slot {
            // Where the returned value is written: the temporary's slot, or — when one
            // copy alone would read the temporary to its object — the object itself,
            // and that copy is not written.
            let (direct, base, at) = match self.direct.get(&record.a) {
                Some(object) => (true, self.base(*object, reg::R11)?, 0),
                None => (false, reg::RBP, self.at(slot)),
            };
            if !memory_return {
                // The registers the value returned in are stored there.
                let (mut integers, mut floats) = (0, 0);
                for (eightbyte, class) in passing.classes.iter().enumerate() {
                    let size = (returns.size - 8 * eightbyte as u64).clamp(1, 8);
                    let operand = Operand::at(base, at + 8 * eightbyte as i64, size);
                    match class {
                        Class::Integer => {
                            self.push(inst::Op::Mov, [operand, Operand::register(RETURNS[integers], size)]);
                            integers += 1;
                        }
                        Class::Sse => {
                            self.push(
                                inst::Op::MoveF(inst::precision(size)),
                                [operand, Operand::float(FLOAT_RETURNS[floats])],
                            );
                            floats += 1;
                        }
                        Class::Memory => {}
                    }
                }
            }
            if !direct {
                // The result is the temporary's address, which the call's registers no
                // longer hold.
                let address = Operand::at(reg::RBP, self.at(slot), 8);
                if self.folded.contains_key(&record.a) {
                    // Every reader reads the temporary through its folded address.
                } else if result_place.register != SPILLED {
                    self.push(inst::Op::Lea, [Operand::register(result_place.register, 8), address]);
                } else {
                    let spill = self.spilled(result_place, 8)?;
                    self.push(inst::Op::Lea, [Operand::register(reg::R10, 8), address]);
                    self.push(inst::Op::Mov, [spill, Operand::register(reg::R10, 8)]);
                }
            }
            return Ok(());
        }
        // A scalar's value in the first register of its class.
        let w = width(returns);
        let from =
            if floating_type(returns) { Operand::float(FLOAT_RETURNS[0]) } else { Operand::register(RETURNS[0], w) };
        if result_place.register == SPILLED {
            let slot = self.spilled(result_place, w)?;
            if floating_type(returns) {
                self.push(inst::Op::MoveF(inst::precision(w)), [slot, from]);
            } else {
                self.push(inst::Op::Mov, [slot, from]);
            }
        } else if floating_type(returns) {
            if result_place.register != FLOAT_RETURNS[0] {
                self.push(inst::Op::MoveF(inst::precision(w)), [Operand::float(result_place.register), from]);
            }
        } else if result_place.register != RETURNS[0] {
            self.push(inst::Op::Mov, [Operand::register(result_place.register, w), from]);
        }
        Ok(())
    }

    /// `va_start(ap)`: the list's four fields, which the prologue wrote for the named
    /// arguments into the frame, written to the list.
    fn va_start(&mut self, values: &[VReg]) -> Result<(), Error> {
        let list =
            self.base(*values.first().ok_or(Error::Unsupported("a va_start without its list"))?, regalloc::SCRATCH[1])?;
        let slot =
            self.frame.slot(Key::VaStart).ok_or(Error::Unsupported("va_start in a function that is not variadic"))?;
        for offset in [0, 8, 16] {
            self.push(
                inst::Op::Mov,
                [Operand::register(reg::R10, 8), Operand::at(reg::RBP, self.at(slot) + offset, 8)],
            );
            self.push(inst::Op::Mov, [Operand::at(list, offset, 8), Operand::register(reg::R10, 8)]);
        }
        Ok(())
    }

    /// `va_arg(ap, ty)`: the next argument's address by the list's offsets — in the
    /// register save area while the registers of its class last, then on the stack
    /// past the named arguments — and the list moved past it.
    fn va_arg(&mut self, record: Ir) -> Result<(), Error> {
        let ty = self.plain(record.ty);
        let passing = Passing::of(ty, self.function.members, self.type_of);
        let Some(class) = passing.classes.first().copied().filter(|_| passing.classes.len() == 1) else {
            return Err(Error::Unsupported("a va_arg of a value wider than a register"));
        };
        let list = self.source(record.b, 8)?;
        self.push(inst::Op::Mov, [Operand::register(reg::R11, 8), list]);
        let (overflow, done) = (self.mark(), self.mark());
        let (offset, limit, stride) = match class {
            Class::Integer => (0i64, 48i64, 8i64),
            Class::Sse => (4i64, 48 + 16 * 8, 16i64),
            Class::Memory => return Err(Error::Unsupported("a va_arg of a value passed in memory")),
        };
        let eax = Operand::register(reg::RAX, 4);
        self.push(inst::Op::Mov, [eax, Operand::at(reg::R11, offset, 4)]);
        self.push(inst::Op::Cmp, [eax, Operand::immediate(limit)]);
        self.code.push(Piece::Instruction(Inst::to(inst::Op::Jcc(Cond::NoCarry), overflow)));
        self.push(inst::Op::Mov, [Operand::register(reg::R10, 8), Operand::at(reg::R11, 16, 8)]);
        self.push(inst::Op::Add, [Operand::register(reg::R10, 8), Operand::register(reg::RAX, 8)]);
        self.push(inst::Op::Add, [Operand::at(reg::R11, offset, 4), Operand::immediate(stride)]);
        self.code.push(Piece::Instruction(Inst::to(inst::Op::Jmp, done)));
        self.place(overflow);
        self.push(inst::Op::Mov, [Operand::register(reg::R10, 8), Operand::at(reg::R11, 8, 8)]);
        self.push(inst::Op::Add, [Operand::at(reg::R11, 8, 8), Operand::immediate(stride)]);
        self.place(done);
        // The argument's value: loaded from its address, unless the type is held in
        // memory, whose value the address is.
        let address = reg::R10;
        if held_in_memory(ty) {
            self.define_address(record.a, |this, to| {
                this.push(inst::Op::Mov, [Operand::register(to, 8), Operand::register(address, 8)]);
                Ok(())
            })
        } else if floating_type(ty) {
            let w = width(ty);
            self.define(record.a, ty, |this, to| {
                this.push(inst::Op::MoveF(inst::precision(w)), [Operand::float(to), Operand::at(address, 0, w)]);
                Ok(())
            })
        } else {
            // Sixty-four bits whatever the width, the narrower extended as the type
            // reads them; a thirty-two-bit move zero-extends its own.
            let w = width(ty);
            let op = match w {
                8 => inst::Op::Mov,
                4 if signed(ty) => inst::Op::Movsx,
                4 => inst::Op::Mov,
                _ if signed(ty) => inst::Op::Movsx,
                _ => inst::Op::Movzx,
            };
            let to_width = if w == 4 && !signed(ty) { 4 } else { 8 };
            self.define(record.a, ty, |this, to| {
                this.push(op, [Operand::register(to, to_width), Operand::at(address, 0, w)]);
                Ok(())
            })
        }
    }

    /// An `asm` statement: its operands in the registers their constraints name, the
    /// template with each operand written where it is referred to, and the outputs
    /// stored back to their objects. The callee's registers the statement changes —
    /// those its clobbers name and those its operands take — are saved before it and
    /// restored after it.
    fn assembly(&mut self, record: Ir, at: usize) -> Result<(), Error> {
        // The statement's three lists: the operands, the clobbers, the labels.
        let mut operands: Vec<IrAsm> = Vec::new();
        let mut clobbers: Vec<&'a [u8]> = Vec::new();
        let mut labels: Vec<IrAsm> = Vec::new();
        let mut entry = record.a;
        while entry != NO_REG {
            operands.push(self.function.asm[entry as usize]);
            entry = self.function.asm[entry as usize].next;
        }
        let mut entry = record.b;
        while entry != NO_REG {
            let at = self.function.asm[entry as usize].constraint;
            clobbers.push(self.text(at)?);
            entry = self.function.asm[entry as usize].next;
        }
        let mut entry = record.c;
        while entry != NO_REG {
            labels.push(self.function.asm[entry as usize]);
            entry = self.function.asm[entry as usize].next;
        }
        // The registers no operand may take: those holding values live across the
        // statement, those its operands hold — an operand's value or the address of its
        // object, which the statement's loads and stores read — and those its clobbers
        // name. The callee's registers among the last are saved.
        let mut reserved: Vec<u8> = Vec::new();
        let mut saved: Vec<u8> = Vec::new();
        for register in &self.live[at] {
            let place = self.place_of(*register)?;
            if place.register != SPILLED {
                reserved.push(place.register);
            }
        }
        for operand in &operands {
            let place = self.place_of(operand.value)?;
            if place.register != SPILLED {
                reserved.push(place.register);
            }
        }
        for clobber in &clobbers {
            if let Some(register) = clobbered(clobber)? {
                reserved.push(register);
                if CALLEE_SAVED.contains(&register) {
                    saved.push(register);
                }
            }
        }
        // Where each operand is for the statement.
        let mut bounds: Vec<Option<Bound>> = vec![None; operands.len()];
        let mut used: Vec<u8> = Vec::new();
        let mut read: Vec<bool> = vec![false; operands.len()];
        let mut stores: Vec<(usize, u8)> = Vec::new();
        // The outputs come first in the operands, each with `=` or `+` at its constraint.
        let mut outputs = 0;
        while outputs < operands.len()
            && self.text(operands[outputs].constraint)?.first().is_some_and(|byte| *byte == b'=' || *byte == b'+')
        {
            outputs += 1;
        }
        // The operands naming one register take it first, so that a general one does not.
        let named = |index: usize| {
            self.text(operands[index].constraint).is_ok_and(|constraint| {
                alternatives(constraint)
                    .iter()
                    .any(|alternative| alternative.iter().any(|letter| matches!(letter, b'a'..=b'd' | b'S' | b'D')))
            })
        };
        let mut order: Vec<usize> = (0..operands.len()).collect();
        order.sort_by_key(|index| !named(*index));
        for index in order {
            let operand = operands[index];
            let ty = self.plain(operand.ty);
            let constraint = self.text(operand.constraint)?;
            let output = constraint.first().is_some_and(|byte| *byte == b'=' || *byte == b'+');
            // An output's register holds its object's address; an input's does when its
            // constraint takes memory alone, as the typing pass read it.
            let address_held = output || memory_only(constraint);
            let digits: Vec<u8> = constraint.iter().copied().filter(|byte| byte.is_ascii_digit()).collect();
            let bound = if let Some(digit) = digits.first() {
                // A matching constraint: the operand goes where that operand does.
                let digit = usize::from(digit - b'0');
                match bounds.get(digit) {
                    Some(Some(Bound::Register(register))) => Bound::Register(*register),
                    _ => return Err(Error::Unsupported("a matching constraint of an operand not in a register")),
                }
            } else {
                let mut chosen: Option<Bound> = None;
                'alternatives: for alternative in alternatives(constraint) {
                    for letter in alternative {
                        // A general operand is the object's memory when the register
                        // holds its address, a register's value otherwise.
                        let letter = match letter {
                            b'g' | b'X' if address_held => b'm',
                            b'g' | b'X' => b'r',
                            letter => letter,
                        };
                        match ask(letter) {
                            Some(Ask::Memory) if address_held => {
                                chosen = Some(Bound::Memory);
                                break 'alternatives;
                            }
                            Some(Ask::Memory) => continue,
                            Some(Ask::Immediate) => {
                                if let Some(bits) =
                                    self.constant_of(operand.value).filter(|ir| ir.op == Op::Const).map(|ir| ir.bits)
                                {
                                    chosen = Some(Bound::Immediate(immediate(bits, ty)?));
                                }
                            }
                            Some(Ask::Register(candidates)) if !held_in_memory(ty) => {
                                // A value's own register is its own to take; the register holding an
                                // object's address is not, as the statement's load and store read it.
                                let own = if address_held { SPILLED } else { self.place_of(operand.value)?.register };
                                let taken = candidates.into_iter().find(|register| {
                                    (!reserved.contains(register) || *register == own)
                                        && !used.contains(register)
                                        && reg::is_floating(*register) == floating_type(ty)
                                });
                                match taken {
                                    Some(register) => {
                                        used.push(register);
                                        if CALLEE_SAVED.contains(&register) {
                                            saved.push(register);
                                        }
                                        chosen = Some(Bound::Register(register));
                                        break 'alternatives;
                                    }
                                    None => return Err(Error::Unsupported("an asm operand without a free register")),
                                }
                            }
                            _ => {}
                        }
                    }
                }
                chosen.ok_or(Error::Unsupported("an asm constraint the emitter has not"))?
            };
            if output {
                if let Bound::Register(register) = bound {
                    stores.push((index, register));
                }
                read[index] = constraint.starts_with(b"+");
            }
            bounds[index] = Some(bound);
        }
        saved.sort_unstable();
        saved.dedup();
        for &register in &saved {
            self.push(inst::Op::Push, [Operand::register(register, 8)]);
        }
        // The operands the statement reads into registers: an output's object, when the
        // output reads and writes it, and the inputs' values.
        for (index, operand) in operands.iter().enumerate() {
            let ty = self.plain(operand.ty);
            let w = width(ty);
            // The outputs come first in the operands; an output reads its object when its
            // constraint says `+`, an input its value.
            if index < outputs && !read[index] {
                continue;
            }
            if let Some(Bound::Register(register)) = &bounds[index] {
                let target = if reg::is_floating(*register) {
                    Operand::float(*register)
                } else {
                    Operand::register(*register, w)
                };
                let op = if reg::is_floating(*register) { inst::Op::MoveF(inst::precision(w)) } else { inst::Op::Mov };
                let source = if index >= outputs {
                    if floating_type(ty) {
                        self.float_source(operand.value, w)?
                    } else {
                        self.source(operand.value, w)?
                    }
                } else {
                    self.indirect(operand.value, w)?
                };
                self.push(op, [target, source]);
            }
        }
        // The template, each operand written where it is referred to.
        let template = std::str::from_utf8(self.text(record.template())?)
            .map_err(|_| Error::Unsupported("an asm template that is not UTF-8 text"))?;
        let template: Vec<char> = template.chars().collect();
        let mut text = String::new();
        let mut at = 0;
        while at < template.len() {
            let found = template[at];
            if found != '%' {
                text.push(found);
                at += 1;
                continue;
            }
            at += 1;
            match template.get(at) {
                Some('%') => text.push('%'),
                Some('=') => {
                    self.marks += 1;
                    text.push_str(&self.marks.to_string());
                }
                Some('{') => text.push('('),
                Some('|') => text.push('|'),
                Some('}') => text.push(')'),
                Some('l') => {
                    // A label of an `asm goto`, by its name or by its number, which
                    // follows the operands'.
                    let (index, used) = if template.get(at + 1) == Some(&'[') {
                        referenced(&template, &labels, at + 1)?
                    } else {
                        match template.get(at + 1) {
                            Some(found) if found.is_ascii_digit() => {
                                let number = usize::from(*found as u8 - b'0');
                                let index = number
                                    .checked_sub(operands.len())
                                    .ok_or(Error::Unsupported("an asm label number the statement has not"))?;
                                (index, 1)
                            }
                            _ => return Err(Error::Unsupported("an asm label reference without a name or a number")),
                        }
                    };
                    let label = labels.get(index).ok_or(Error::Unsupported("an asm label the statement has not"))?;
                    text.push_str(&self.statement_label(label.value).name(self.function.name));
                    at += used;
                }
                Some(modifier @ ('w' | 'k' | 'q' | 'b' | 'h' | 'c' | 'n' | 'P')) => {
                    let (operand, used) = referenced(&template, &operands, at + 1)?;
                    let bound =
                        bounds[operand].as_ref().ok_or(Error::Unsupported("an asm operand without its place"))?;
                    text.push_str(&self.operand_text(operands[operand], bound, Some(*modifier))?);
                    at += used;
                }
                Some('[') | Some('0'..='9') => {
                    let (operand, used) = referenced(&template, &operands, at)?;
                    let bound =
                        bounds[operand].as_ref().ok_or(Error::Unsupported("an asm operand without its place"))?;
                    text.push_str(&self.operand_text(operands[operand], bound, None)?);
                    at += used - 1;
                }
                _ => return Err(Error::Unsupported("an asm template operand the emitter has not")),
            }
            at += 1;
        }
        self.code.push(Piece::Asm(text));
        // The outputs in registers, stored to their objects; then the callee's registers back.
        for (index, register) in &stores {
            let operand = operands[*index];
            let ty = self.plain(operand.ty);
            let w = width(ty);
            let address = self.indirect(operand.value, w)?;
            if floating_type(ty) {
                self.push(inst::Op::MoveF(inst::precision(w)), [address, Operand::float(*register)]);
            } else {
                self.push(inst::Op::Mov, [address, Operand::register(*register, w)]);
            }
        }
        for &register in saved.iter().rev() {
            self.push(inst::Op::Pop, [Operand::register(register, 8)]);
        }
        Ok(())
    }

    /// An operand of an `asm` statement as its template writes it: its register, by the
    /// width its type gives or the modifier's; its object's memory operand; or its
    /// constant, without the dollar by `c`, negated by `n`.
    fn operand_text(&mut self, operand: IrAsm, bound: &Bound, modifier: Option<char>) -> Result<String, Error> {
        let ty = self.plain(operand.ty);
        let spelled = |operand: &Operand| inst::spelled(operand, self.function.name, &(|_: u32| "" as &'static str));
        match bound {
            Bound::Register(register) => Ok(match modifier {
                Some('P') => inst::integer(*register).name(Size::Qword).to_string(),
                Some('h') => {
                    // The high byte of a general register exists for `ax`, `cx`, `dx`
                    // and `bx` alone.
                    if *register > 3 {
                        return Err(Error::Unsupported("the %h modifier names a register without a high byte"));
                    }
                    ["ah", "ch", "dh", "bh"][*register as usize].to_string()
                }
                Some(modifier) => spelled(&Operand::register(
                    *register,
                    match modifier {
                        'w' => 2,
                        'k' => 4,
                        'q' => 8,
                        _ => 1,
                    },
                )),
                None if floating_type(ty) => spelled(&Operand::float(*register)),
                None => spelled(&Operand::register(*register, width(ty))),
            }),
            Bound::Memory => Ok(inst::spelled(
                &self.indirect(operand.value, width(ty))?,
                self.function.name,
                &(|_: u32| "" as &'static str),
            )),
            Bound::Immediate(constant) => Ok(match modifier {
                Some('c') => constant.trim_start_matches('$').to_string(),
                Some('n') => {
                    let digits = constant.trim_start_matches('$');
                    match digits.strip_prefix('-') {
                        Some(digits) => format!("${digits}"),
                        None => format!("$-{digits}"),
                    }
                }
                _ => constant.clone(),
            }),
        }
    }
}
/// An integer or floating constant as an `asm` template writes it: an integer by the
/// signedness and the width of its type, a floating one by its bits, as the assembler's
/// `0f` and `0d` literals take them.
fn immediate(bits: u64, ty: Type) -> Result<String, Error> {
    if floating_type(ty) {
        return Ok(if width(ty) == 4 { format!("$0f{:08x}", bits as u32) } else { format!("$0d{bits:016x}") });
    }
    if !matches!(
        ty.kind,
        TypeKind::Bool
            | TypeKind::Char
            | TypeKind::SChar
            | TypeKind::UChar
            | TypeKind::Short
            | TypeKind::UShort
            | TypeKind::Int
            | TypeKind::UInt
            | TypeKind::Long
            | TypeKind::ULong
            | TypeKind::LongLong
            | TypeKind::ULongLong
            | TypeKind::Enum
    ) {
        return Err(Error::Unsupported("an immediate asm operand that is not an integer or a floating constant"));
    }
    let value = match (width(ty), signed(ty)) {
        (1, true) => i64::from(bits as u8 as i8),
        (1, false) => i64::from(bits as u8),
        (2, true) => i64::from(bits as u16 as i16),
        (2, false) => i64::from(bits as u16),
        (4, true) => i64::from(bits as u32 as i32),
        (4, false) => i64::from(bits as u32),
        (_, _) => bits as i64,
    };
    Ok(format!("${value}"))
}

/// The records of the function: every decision the emitter made, before any writer
/// writes it, and the spellings of the symbols of the unit the records name, by their
/// index.
pub fn pieces(
    function: &Function<'_>,
    type_of: &dyn Fn(TypeId) -> Type,
    allocation: &Allocation,
    frame: &Frame,
) -> Result<(Vec<Piece>, Vec<String>), Error> {
    let mut emitter = Emitter {
        function,
        type_of,
        allocation,
        frame,
        code: Vec::new(),
        symbols: Vec::new(),
        saved: Vec::new(),
        live: regalloc::live_in(function.ir, function.args, function.asm, type_of).map_err(|error| match error {
            regalloc::Error::Undefined(register) => Error::Undefined(register),
            regalloc::Error::Unsupported(_) => Error::Unsupported("a value the allocation refuses"),
        })?,
        saved_scopes: HashSet::new(),
        folded: HashMap::new(),
        merged: HashSet::new(),
        displaced: HashSet::new(),
        loaded: HashSet::new(),
        branched: HashSet::new(),
        defined: defined_index(function.ir),
        definers: Vec::new(),
        dead: HashSet::new(),
        objects: HashMap::new(),
        direct: HashMap::new(),
        marks: 0,
        shift: 0,
        red_zone: false,
    };
    emitter.run()?;
    Ok((emitter.code, emitter.symbols))
}

/// Emits the function as assembly: its string constants in `.rodata`, then the function
/// in `.text`, from the records the emitter chose.
pub fn emit(
    function: &Function<'_>,
    type_of: &dyn Fn(TypeId) -> Type,
    allocation: &Allocation,
    frame: &Frame,
) -> Result<String, Error> {
    let (code, symbols) = pieces(function, type_of, allocation, frame)?;
    let spell = |at: u32| symbols[at as usize].as_str();
    Ok(inst::text(&code, function.name, function.global, &spell, function.strings))
}

/// The condition that holds when `cond` does not.
fn negated(cond: Cond) -> Cond {
    match cond {
        Cond::Less => Cond::GreaterOrEqual,
        Cond::GreaterOrEqual => Cond::Less,
        Cond::LessOrEqual => Cond::Greater,
        Cond::Greater => Cond::LessOrEqual,
        Cond::Carry => Cond::NoCarry,
        Cond::NoCarry => Cond::Carry,
        Cond::CarryOrZero => Cond::Above,
        Cond::Above => Cond::CarryOrZero,
        Cond::Zero => Cond::NotZero,
        Cond::NotZero => Cond::Zero,
        Cond::Overflow => Cond::NoOverflow,
        Cond::NoOverflow => Cond::Overflow,
        Cond::Sign => Cond::NotSign,
        Cond::NotSign => Cond::Sign,
        Cond::ParityEven => Cond::ParityOdd,
        Cond::ParityOdd => Cond::ParityEven,
    }
}

/// The position of the first record defining each register, by register: a register
/// the records do not define has none.
fn defined_index(ir: &[Ir]) -> Vec<Option<usize>> {
    let count = ir
        .iter()
        .filter_map(|record| regalloc::defines(*record))
        .map(|register| register as usize + 1)
        .max()
        .unwrap_or(0);
    let mut defined = vec![None; count];
    for (at, &record) in ir.iter().enumerate() {
        if let Some(register) = regalloc::defines(record)
            && defined[register as usize].is_none()
        {
            defined[register as usize] = Some(at);
        }
    }
    defined
}
