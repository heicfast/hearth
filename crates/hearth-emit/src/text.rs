//! The emission of a function's IR as x86-64 assembly in the AT&T syntax GNU `as`
//! takes, by the System V AMD64 ABI: every object in its frame slot, every value in
//! the register the allocation gave it or in a slot, every call with its arguments in
//! the ABI's registers and stack, a variably modified object's storage taken from the
//! stack under its scope and given back at its block's end, a variadic function's
//! register save area for `va_start`, and `asm` statements with their operands in the
//! registers their constraints name.
//!
//! A register holds a narrow value in its low bytes; an instruction that reads it names
//! its width by its type, so that the bytes above never count. A structure's, a union's
//! and an array's value is the address of its bytes — a temporary's or an object's — and
//! the instructions that pass one, return one or copy one address it.
//!
//! The labels of a function's statements and of its string constants are named in the
//! function's own name space, so that the functions of a unit assemble together.

use std::collections::HashSet;

use hearth_abi::expr::{Binary, Unary};
use hearth_abi::ir::{Ir, IrArg, IrAsm, NO_REG, Op, VReg};
use hearth_abi::pp::expand::name_hash;
use hearth_abi::types::{Member, NO_TYPE, Param, Type, TypeId, TypeKind, VARIADIC};

use crate::frame::{Frame, Key, Slot};
use crate::regalloc::{self, Allocation, Place, SPILLED, reg};

/// What the emission refuses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A construct the emitter does not write.
    Unsupported(&'static str),
    /// A register without a place.
    Unplaced(VReg),
    /// A register the body reads and never defines.
    Undefined(VReg),
}

/// A symbol the IR names: its spelling and whether it is a function.
#[derive(Debug, Clone, Copy)]
pub struct Symbol<'a> {
    pub name: &'a str,
    pub function: bool,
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
    /// The symbols by the hash of their names.
    pub symbol: &'a dyn Fn(u64) -> Option<Symbol<'a>>,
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
fn width(ty: Type) -> u64 {
    if address_type(ty) { 8 } else { ty.size.max(1) }
}

const DWORDS: [&str; 16] = [
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d",
    "r15d",
];
const WORDS: [&str; 16] =
    ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w"];
const BYTES: [&str; 16] =
    ["al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b"];

/// The name of the integer register `register` as an operand `width` bytes wide takes
/// it, with its percent.
fn r(register: u8, width: u64) -> String {
    let at = register as usize;
    assert!(at < 16, "an integer register {register}");
    format!(
        "%{}",
        match width {
            8 => reg::NAMES[at],
            4 => DWORDS[at],
            2 => WORDS[at],
            _ => BYTES[at],
        }
    )
}

/// The name of the floating register `register`, with its percent.
fn floating(register: u8) -> String {
    assert!(reg::is_floating(register), "a floating register {register}");
    format!("%{}", reg::FLOAT_NAMES[(register - reg::XMM0) as usize])
}

/// The suffix of an instruction for an operand of `width` bytes.
fn suffix(width: u64) -> &'static str {
    match width {
        8 => "q",
        4 => "l",
        2 => "w",
        _ => "b",
    }
}

/// The suffix of a move or a convert to a sixty-four-bit integer from a value of
/// `width` bytes, extended as `signed` reads it.
fn extending(width: u64, signed: bool) -> &'static str {
    match (width, signed) {
        (1, true) => "movsbq",
        (1, false) => "movzbq",
        (2, true) => "movswq",
        (2, false) => "movzwq",
        (_, true) => "movslq",
        _ => "movl",
    }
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

/// The condition of an integer comparison as a `set` mnemonic's suffix.
fn condition(op: Binary, signed: bool) -> &'static str {
    match (op, signed) {
        (Binary::Less, true) => "l",
        (Binary::Less, false) => "b",
        (Binary::Greater, true) => "g",
        (Binary::Greater, false) => "a",
        (Binary::LessEq, true) => "le",
        (Binary::LessEq, false) => "be",
        (Binary::GreaterEq, true) => "ge",
        (Binary::GreaterEq, false) => "ae",
        (Binary::Eq, _) => "e",
        (Binary::NotEq, _) => "ne",
        _ => panic!("a comparison {op:?}"),
    }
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
    for (index, found) in DWORDS.iter().enumerate() {
        if name == found.as_bytes() {
            return Ok(Some(index as u8));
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

/// The emitter of one function.
struct Emitter<'a, 'o> {
    function: &'a Function<'a>,
    type_of: &'a dyn Fn(TypeId) -> Type,
    allocation: &'a Allocation,
    frame: &'a Frame,
    out: &'o mut String,
    /// The callee-saved integer registers the function uses, which the prologue pushes.
    saved: Vec<u8>,
    /// The registers live into each instruction.
    live: Vec<Vec<VReg>>,
    /// The scopes whose stack pointer an emitted alloca saved.
    saved_scopes: HashSet<u64>,
    /// The number of the emitter's next label of its own.
    label: u32,
    /// The bytes between the saved frame pointer and the frame's slots: the callee's
    /// registers the prologue pushed, and the padding that keeps the frame's
    /// sixteen-byte alignment where a slot aligned so expects it.
    shift: i64,
}

impl<'a, 'o> Emitter<'a, 'o> {
    fn line(&mut self, text: &str) {
        self.out.push('\t');
        self.out.push_str(text);
        self.out.push('\n');
    }

    /// A label of the emitter's own, in the function's name space.
    fn mark(&mut self) -> String {
        self.label += 1;
        format!(".L{}_v{}", self.function.name, self.label)
    }

    /// The label of the statement `label` of the body.
    fn statement_label(&self, label: u32) -> String {
        format!(".L{}_{}", self.function.name, label)
    }

    /// The label of the string constant `at`.
    fn string_label(&self, at: u32) -> String {
        format!(".LC{}_{}", self.function.name, at)
    }

    /// The offset of the slot from the frame pointer.
    fn at(&self, slot: Slot) -> i64 {
        slot.offset - self.shift
    }

    fn place(&self, register: VReg) -> Result<Place, Error> {
        self.allocation.places.get(register as usize).copied().ok_or(Error::Unplaced(register))
    }

    /// The type of the register `register`: its first definition's.
    fn type_of_register(&self, register: VReg) -> Result<Type, Error> {
        let ty = self
            .function
            .ir
            .iter()
            .find(|ir| regalloc::defines(**ir) == Some(register))
            .map(|ir| ir.ty)
            .ok_or(Error::Unplaced(register))?;
        Ok((self.type_of)(ty))
    }

    /// The instruction that defines the register `register` with a constant or a
    /// symbol, when one does.
    fn constant_of(&self, register: VReg) -> Option<Ir> {
        self.function
            .ir
            .iter()
            .copied()
            .find(|ir| matches!(ir.op, Op::Const | Op::Symbol) && regalloc::defines(*ir) == Some(register))
    }

    /// The slot of the temporary whose address the register `register` holds.
    fn temporary(&self, register: VReg) -> Result<Slot, Error> {
        let at = self
            .function
            .ir
            .iter()
            .position(|ir| ir.op == Op::Temp && ir.a == register)
            .ok_or(Error::Unsupported("a value in memory without a temporary"))?;
        self.frame.slot(Key::Temp(at)).ok_or(Error::Unsupported("a temporary without a slot"))
    }

    /// The memory operand of a spilled register's slot.
    fn spilled(&self, place: Place) -> Result<String, Error> {
        let slot =
            self.frame.slot(Key::Spill(place.slot)).ok_or(Error::Unsupported("a spilled register without a slot"))?;
        Ok(format!("{}(%rbp)", self.at(slot)))
    }

    /// The memory operand of the object or temporary the instruction at `at` names.
    fn frame_operand(&self, record: Ir, at: usize) -> Result<String, Error> {
        let key = match record.op {
            Op::Local => Key::Local(record.bits as u32),
            Op::Temp => Key::Temp(at),
            _ => return Err(Error::Unsupported("an operation without a frame slot")),
        };
        let slot = self.frame.slot(key).ok_or(Error::Unsupported("a value without a slot"))?;
        Ok(format!("{}(%rbp)", self.at(slot)))
    }

    /// The operand an instruction reads the register's value through, `width` bytes
    /// wide: its register, or its slot.
    fn source(&self, register: VReg, width: u64) -> Result<String, Error> {
        let place = self.place(register)?;
        if place.register == SPILLED {
            return self.spilled(place);
        }
        Ok(r(place.register, width))
    }

    /// The operand a floating instruction reads the register's value through.
    fn float_source(&self, register: VReg) -> Result<String, Error> {
        let place = self.place(register)?;
        if place.register == SPILLED {
            return self.spilled(place);
        }
        Ok(floating(place.register))
    }

    /// The register holding the address the register `address` holds: its own, or
    /// the scratch `scratch` with the address loaded from its slot.
    fn base(&mut self, address: VReg, scratch: u8) -> Result<String, Error> {
        let place = self.place(address)?;
        if place.register == SPILLED {
            let slot = self.spilled(place)?;
            self.line(&format!("movq {slot}, {}", r(scratch, 8)));
            return Ok(r(scratch, 8));
        }
        Ok(r(place.register, 8))
    }

    /// The memory operand of the object at the address the register `address` holds.
    fn indirect(&mut self, address: VReg) -> Result<String, Error> {
        let base = self.base(address, regalloc::SCRATCH[0])?;
        Ok(format!("({base})"))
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
        let place = self.place(register)?;
        if place.register == to {
            return Ok(());
        }
        let source = self.source(register, width)?;
        self.line(&format!("mov{} {source}, {}", suffix(width), r(to, width)));
        Ok(())
    }

    /// Moves the floating register's value into the floating register `to`.
    fn move_float_into(&mut self, register: VReg, to: u8, width: u64) -> Result<(), Error> {
        let place = self.place(register)?;
        if place.register == to {
            return Ok(());
        }
        let source = self.float_source(register)?;
        self.line(&format!("{} {source}, {}", if width == 4 { "movss" } else { "movsd" }, floating(to)));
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

    /// Computes the register `register`'s value, of the type `ty`, in the register
    /// `compute` is given — the register's own when it has one, a scratch otherwise —
    /// and stores it to its slot in that case.
    fn define(
        &mut self,
        register: VReg,
        ty: Type,
        compute: impl FnOnce(&mut Self, u8) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let place = self.place(register)?;
        let floating_value = floating_type(ty);
        let to = match place.register {
            SPILLED if floating_value => regalloc::FLOAT_SCRATCH,
            SPILLED => regalloc::SCRATCH[0],
            register => register,
        };
        compute(self, to)?;
        if place.register == SPILLED {
            let slot = self.spilled(place)?;
            if floating_value {
                let mnemonic = if width(ty) == 4 { "movss" } else { "movsd" };
                self.line(&format!("{mnemonic} {}, {slot}", floating(to)));
            } else {
                self.line(&format!("mov{} {}, {slot}", suffix(width(ty)), r(to, width(ty))));
            }
        }
        Ok(())
    }

    /// Emits the function.
    fn run(&mut self) -> Result<(), Error> {
        let function = (self.type_of)(self.function.ty);
        let returns = (self.type_of)(function.target);
        let memory_return =
            returns.kind != TypeKind::Void && Passing::of(returns, self.function.members, self.type_of).in_memory();
        if self.function.global {
            let text = format!("\t.globl {}\n\t.type {}, @function\n", self.function.name, self.function.name);
            self.out.push_str(&text);
        }
        let text = format!("{}:\n\tpushq %rbp\n\tmovq %rsp, %rbp\n", self.function.name);
        self.out.push_str(&text);
        for index in 0..self.saved.len() {
            let text = format!("pushq {}", r(self.saved[index], 8));
            self.line(&text);
        }
        // The stack is sixteen-byte aligned at every call: the bytes below the pushed
        // registers — the padding in the shift and the frame — make a multiple of
        // sixteen with them.
        let below = (self.shift - 8 * self.saved.len() as i64) as u64 + self.frame.size;
        if below != 0 {
            self.line(&format!("subq ${below}, %rsp"));
        }
        if function.count & VARIADIC != 0 {
            self.save_registers()?;
        }
        self.store_parameters(memory_return)?;
        if memory_return {
            let slot =
                self.frame.slot(Key::ReturnPointer).ok_or(Error::Unsupported("a return in memory without its slot"))?;
            // The hidden pointer to the caller's place is the first argument.
            self.line(&format!("movq %rdi, {}(%rbp)", self.at(slot)));
        }
        let records = self.function.ir;
        for (at, &record) in records.iter().enumerate() {
            if record.op == Op::Label {
                let text = format!("{}:\n", self.statement_label(record.label()));
                self.out.push_str(&text);
            } else {
                self.instruction(record, at)?;
            }
        }
        // A function may fall off its end.
        self.epilogue(None)
    }

    /// Saves the argument registers a variadic function may have been given into its
    /// register save area.
    fn save_registers(&mut self) -> Result<(), Error> {
        let slot =
            self.frame.slot(Key::RegisterSave).ok_or(Error::Unsupported("a variadic function without a save area"))?;
        let skip = self.mark();
        self.line("testb %al, %al");
        self.line(&format!("je {skip}"));
        for at in 0..8 {
            let text =
                format!("movaps {}, {}(%rbp)", floating(reg::XMM0 + at as u8), self.at(slot) + 48 + 16 * at as i64);
            self.line(&text);
        }
        let text = format!("{skip}:\n");
        self.out.push_str(&text);
        for (at, register) in ARGUMENTS.iter().enumerate() {
            let text = format!("movq {}, {}(%rbp)", r(*register, 8), self.at(slot) + 8 * at as i64);
            self.line(&text);
        }
        Ok(())
    }

    /// Copies each parameter from where the ABI put it into its frame slot, and
    /// records where the named arguments end for `va_start`.
    fn store_parameters(&mut self, memory_return: bool) -> Result<(), Error> {
        let function = (self.type_of)(self.function.ty);
        let (mut integers, mut floats, mut stack) = (usize::from(memory_return), 0usize, 0u64);
        for index in function.record..function.record + function.record_len {
            let ty = (self.type_of)(self.function.params[index as usize].ty);
            let passing = Passing::of(ty, self.function.members, self.type_of);
            let (needed_integers, needed_floats) = passing.registers();
            let in_registers = !passing.in_memory() && integers + needed_integers <= 6 && floats + needed_floats <= 8;
            let slot = self.frame.slot(Key::Local(index));
            if in_registers {
                // A parameter the body never names has no slot; its place still counts.
                if let Some(slot) = slot {
                    for (eightbyte, class) in passing.classes.iter().enumerate() {
                        let offset = self.at(slot) + 8 * eightbyte as i64;
                        let size = (ty.size - 8 * eightbyte as u64).clamp(1, 8);
                        let text = match class {
                            Class::Integer => format!(
                                "mov{} {}, {}(%rbp)",
                                suffix(size),
                                r(ARGUMENTS[integers + count_before(&passing, eightbyte, Class::Integer)], size),
                                offset
                            ),
                            Class::Sse => {
                                format!(
                                    "{} {}, {}(%rbp)",
                                    if size == 4 { "movss" } else { "movsd" },
                                    floating(FLOAT_ARGUMENTS[floats + count_before(&passing, eightbyte, Class::Sse)]),
                                    offset
                                )
                            }
                            Class::Memory => continue,
                        };
                        self.line(&text);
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
                        self.line(&format!("mov{} {}(%rbp), {}", suffix(size), 16 + stack + offset, r(reg::R10, size)));
                        self.line(&format!(
                            "mov{} {}, {}(%rbp)",
                            suffix(size),
                            r(reg::R10, size),
                            self.at(slot) + offset as i64
                        ));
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
            self.line(&format!("movl ${}, {}(%rbp)", 8 * integers, self.at(slot)));
            self.line(&format!("movl ${}, {}(%rbp)", 48 + 16 * floats, self.at(slot) + 4));
            self.line(&format!("movq ${}, {}(%rbp)", 16 + stack, self.at(slot) + 8));
            self.line(&format!("leaq {}(%rbp), %rax", self.at(save)));
            self.line(&format!("movq %rax, {}(%rbp)", self.at(slot) + 16));
        }
        Ok(())
    }

    /// The epilogue at a return: the value in the ABI's registers, the callee's
    /// registers back, the frame pointer, the return.
    fn epilogue(&mut self, value: Option<VReg>) -> Result<(), Error> {
        if let Some(value) = value {
            self.return_value(value)?;
        }
        if self.saved.is_empty() {
            self.line("movq %rbp, %rsp");
        } else {
            self.line(&format!("leaq -{}(%rbp), %rsp", 8 * self.saved.len()));
        }
        for index in (0..self.saved.len()).rev() {
            let text = format!("popq {}", r(self.saved[index], 8));
            self.line(&text);
        }
        self.out.push_str("\tpopq %rbp\n\tretq\n");
        Ok(())
    }

    /// Returns the value at the address the register `value` holds, or the value the
    /// register holds.
    fn return_value(&mut self, value: VReg) -> Result<(), Error> {
        let returns = (self.type_of)((self.type_of)(self.function.ty).target);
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
                self.copy_memory(format!("{}(%rbp)", self.at(slot)), base, returns.size)?;
                self.line(&format!("movq {}(%rbp), %rax", self.at(slot)));
                return Ok(());
            }
            let base = self.base(value, regalloc::SCRATCH[0])?;
            let (mut integers, mut floats) = (0, 0);
            for (eightbyte, class) in passing.classes.iter().enumerate() {
                let offset = 8 * eightbyte as u64;
                let size = (returns.size - offset).clamp(1, 8);
                let operand = if offset == 0 { format!("({base})") } else { format!("{offset}({base})") };
                let text = match class {
                    Class::Integer => {
                        let text = format!("mov{} {operand}, {}", suffix(size), r(RETURNS[integers], size));
                        integers += 1;
                        text
                    }
                    Class::Sse => {
                        let text = format!(
                            "{} {operand}, {}",
                            if size == 4 { "movss" } else { "movsd" },
                            floating(FLOAT_RETURNS[floats])
                        );
                        floats += 1;
                        text
                    }
                    Class::Memory => continue,
                };
                self.line(&text);
            }
            return Ok(());
        }
        // A scalar: its value in the first register of its class.
        let w = width(returns);
        if floating_type(returns) {
            let source = self.float_source(value)?;
            let text = format!("{} {source}, {}", if w == 4 { "movss" } else { "movsd" }, floating(FLOAT_RETURNS[0]));
            self.line(&text);
            return Ok(());
        }
        let source = self.source(value, w)?;
        let text = if w == 8 || !signed(returns) && w == 4 {
            format!("mov{suffix} {source}, {}", r(RETURNS[0], w), suffix = suffix(w))
        } else {
            // Narrower values are extended as the type reads them, so that a caller
            // reading the whole register reads the value.
            format!("{} {source}, {}", extending(w, signed(returns)), r(RETURNS[0], 8))
        };
        self.line(&text);
        Ok(())
    }

    /// Copies `size` bytes from the object at the address the operand `from` holds to
    /// the object at the address the memory operand `to` holds, by the library's copy.
    fn copy_memory(&mut self, to: String, from: String, size: u64) -> Result<(), Error> {
        self.line(&format!("movq {from}, %rsi"));
        self.line(&format!("movq {to}, %rdi"));
        self.line(&format!("movq ${size}, %rdx"));
        self.line("call memcpy@PLT");
        Ok(())
    }

    /// The symbol the IR names by the hash of its name.
    fn symbol_of(&self, hash: u64) -> Result<Symbol<'a>, Error> {
        (self.function.symbol)(hash).ok_or(Error::Unsupported("a symbol the unit has not"))
    }

    /// The instruction at `at`.
    fn instruction(&mut self, record: Ir, at: usize) -> Result<(), Error> {
        match record.op {
            Op::Label => {}
            Op::Const => {
                let ty = (self.type_of)(record.ty);
                let (bits, w) = (record.bits, width(ty));
                if floating_type(ty) {
                    self.define(record.a, ty, |this, to| {
                        let scratch = r(regalloc::SCRATCH[0], w);
                        this.line(&format!("mov{} ${bits}, {scratch}", suffix(w)));
                        this.line(&format!("mov{} {scratch}, {}", if w == 4 { "d" } else { "q" }, floating(to)));
                        Ok(())
                    })?;
                } else {
                    self.define(record.a, ty, |this, to| {
                        let name = r(to, w);
                        let text = if w == 8 && bits > i32::MAX as u64 && bits <= u32::MAX as u64 {
                            // Thirty-two bits, zero-extended by a thirty-two-bit move.
                            format!("movl ${bits}, {}", r(to, 4))
                        } else if w == 8 && bits > u32::MAX as u64 {
                            format!("movabsq ${bits}, {name}")
                        } else if w == 8 {
                            format!("movq ${bits}, {name}")
                        } else {
                            let mask = (1u64 << (8 * w)) - 1;
                            format!("mov{} ${}, {}", suffix(w), bits & mask, name)
                        };
                        this.line(&text);
                        Ok(())
                    })?;
                }
            }
            Op::Local if (self.type_of)(record.ty).size == hearth_abi::types::VARIABLE_SIZE => {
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
            Op::Local | Op::Temp => {
                let operand = self.frame_operand(record, at)?;
                self.define_address(record.a, |this, to| {
                    this.line(&format!("leaq {operand}, {}", r(to, 8)));
                    Ok(())
                })?;
            }
            Op::Symbol => {
                let symbol = self.symbol_of(record.bits)?;
                if UNADDRESSED.contains(&symbol.name) {
                    // The ABI's own functions have no address; the call that reads the
                    // register gives the statement its code.
                    return self.define_address(record.a, |this, to| {
                        this.line(&format!("xorl {low}, {low}", low = r(to, 4)));
                        Ok(())
                    });
                }
                // Through the global offset table, which the linker turns back into a
                // plain address where the unit defines the symbol: a position-independent
                // object may address no other way an external function.
                self.define_address(record.a, |this, to| {
                    this.line(&format!("movq {}@GOTPCREL(%rip), {}", symbol.name, r(to, 8)));
                    Ok(())
                })?;
            }
            Op::String => {
                let label = self.string_label(record.bits as u32);
                self.define_address(record.a, |this, to| {
                    this.line(&format!("leaq {label}(%rip), {}", r(to, 8)));
                    Ok(())
                })?;
            }
            Op::Load => {
                let ty = (self.type_of)(record.ty);
                let from = record.b;
                self.define(record.a, ty, |this, to| this.load(from, to, ty))?;
            }
            Op::Store => {
                let ty = (self.type_of)(record.ty);
                self.store(record.a, record.b, ty)?;
            }
            Op::Copy => {
                let ty = (self.type_of)(record.ty);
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
            Op::Cmp => self.compare(record)?,
            Op::Un => self.unary(record)?,
            Op::Convert => self.convert(record)?,
            Op::Br => {
                let w = width(self.type_of_register(record.a)?);
                let source = self.source(record.a, w)?;
                let (then, otherwise) =
                    (self.statement_label(record.label()), self.statement_label(record.otherwise()));
                self.line(&format!("cmp{} $0, {source}", suffix(w)));
                self.line(&format!("je {otherwise}"));
                self.line(&format!("jmp {then}"));
            }
            Op::Jmp => {
                let label = self.statement_label(record.label());
                self.line(&format!("jmp {label}"));
            }
            Op::Ret => return self.epilogue((record.a != NO_REG).then_some(record.a)),
            Op::Memcpy => {
                // The library copies: the operands are the addresses, the size constant.
                let from = self.source(record.b, 8)?;
                self.line(&format!("movq {from}, %r10"));
                let to = self.source(record.a, 8)?;
                self.line(&format!("movq {to}, %rdi"));
                self.line("movq %r10, %rsi");
                self.line(&format!("movq ${}, %rdx", record.bits));
                self.line("call memcpy@PLT");
            }
            Op::Alloca => {
                // The scope's first alloca keeps the stack pointer for its frees.
                let scope = record.bits;
                if self.saved_scopes.insert(scope)
                    && let Some(slot) = self.frame.slot(Key::Scope(scope))
                {
                    let text = format!("movq %rsp, {}(%rbp)", self.at(slot));
                    self.line(&text);
                }
                self.define_address(record.a, |this, to| {
                    this.move_into(record.b, to, 8)?;
                    let name = r(to, 8);
                    this.line(&format!("addq $15, {name}"));
                    this.line(&format!("andq $-16, {name}"));
                    this.line(&format!("subq {name}, %rsp"));
                    this.line(&format!("movq %rsp, {name}"));
                    Ok(())
                })?;
            }
            Op::Free => {
                if let Some(slot) = self.frame.slot(Key::Scope(record.bits)) {
                    self.line(&format!("movq {}(%rbp), %rsp", self.at(slot)));
                }
            }
            Op::Call => self.call(record)?,
            Op::VaArg => self.va_arg(record)?,
            Op::Asm => self.assembly(record, at)?,
        }
        Ok(())
    }

    /// Loads the value of the type `ty` at the address the register `from` holds into
    /// the register `to`, extended as the type reads it.
    fn load(&mut self, from: VReg, to: u8, ty: Type) -> Result<(), Error> {
        let address = self.source(from, 8)?;
        let w = width(ty);
        let text = if floating_type(ty) {
            format!("{} ({address}), {}", if w == 4 { "movss" } else { "movsd" }, floating(to))
        } else if address_type(ty) || w == 8 {
            format!("movq ({address}), {}", r(to, 8))
        } else if w == 4 {
            format!("movl ({address}), {}", r(to, 4))
        } else {
            format!("{} ({address}), {}", extending(w, signed(ty)), r(to, 8))
        };
        self.line(&text);
        Ok(())
    }

    /// Stores the register `value`'s value of the type `ty` at the address the register
    /// `address` holds.
    fn store(&mut self, value: VReg, address: VReg, ty: Type) -> Result<(), Error> {
        let target = self.source(address, 8)?;
        let w = width(ty);
        if floating_type(ty) {
            let mnemonic = if w == 4 { "movss" } else { "movsd" };
            let place = self.place(value)?;
            let source = if place.register == SPILLED {
                let slot = self.spilled(place)?;
                let scratch = floating(regalloc::FLOAT_SCRATCH);
                self.line(&format!("{mnemonic} {slot}, {scratch}"));
                scratch
            } else {
                floating(place.register)
            };
            self.line(&format!("{mnemonic} {source}, ({target})"));
        } else {
            let source = self.source(value, w)?;
            self.line(&format!("mov{} {source}, ({target})", suffix(w)));
        }
        Ok(())
    }

    /// An integer operation `a = b op c`, a division, a shift or a comparison apart.
    fn binary(&mut self, record: Ir) -> Result<(), Error> {
        let ty = (self.type_of)(record.ty);
        let op = record.operation().ok_or(Error::Unsupported("a binary operation without one"))?;
        let w = width(ty);
        let signed = signed(ty) || address_type(ty);
        match op {
            Binary::Div | Binary::Rem => self.divide(record, w, signed),
            Binary::Shl | Binary::Shr => {
                let (from, count) = (record.b, record.c);
                let (count_at, count_w) = (self.place(count)?, width(self.type_of_register(count)?));
                // The count is in `%rcx`; a result bound for `%rcx` is computed in the
                // other scratch and moved.
                let bound = self.place(record.a)?.register == reg::RCX;
                self.define(record.a, ty, |this, to| {
                    let to = if bound { regalloc::SCRATCH[1] } else { to };
                    this.move_into(from, to, w)?;
                    if count_at.register != reg::RCX {
                        this.move_into(count, reg::RCX, count_w)?;
                    }
                    let mnemonic = match op {
                        Binary::Shl => "sal",
                        Binary::Shr if signed => "sar",
                        _ => "shr",
                    };
                    this.line(&format!("{mnemonic} %cl, {}", r(to, w)));
                    if bound {
                        this.line(&format!("mov{} {}, {}", suffix(w), r(to, w), r(reg::RCX, w)));
                    }
                    Ok(())
                })
            }
            _ => {
                let (from, other) = (record.b, record.c);
                let mnemonic = match op {
                    Binary::Add => "add",
                    Binary::Sub => "sub",
                    Binary::Mul => "imul",
                    Binary::BitAnd => "and",
                    Binary::BitOr => "or",
                    Binary::BitXor => "xor",
                    _ => return Err(Error::Unsupported("an operation as an integer instruction")),
                };
                self.define(record.a, ty, |this, to| {
                    this.move_into(from, to, w)?;
                    let source = this.source(other, w)?;
                    this.line(&format!("{mnemonic}{suffix} {source}, {}", r(to, w), suffix = suffix(w)));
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
        if changes(self.place(record.b)?) {
            let scratch = r(regalloc::SCRATCH[0], w);
            self.line(&format!("mov{} {from}, {scratch}", suffix(w)));
            from = scratch;
        }
        let mut by = self.source(record.c, w)?;
        if changes(self.place(record.c)?) {
            let scratch = r(regalloc::SCRATCH[1], w);
            self.line(&format!("mov{} {by}, {scratch}", suffix(w)));
            by = scratch;
        }
        let (to, extended, divide) = match (w == 8, signed) {
            (true, true) => ("%rax", "cqto", "idivq"),
            (true, false) => ("%rax", "xorl %edx, %edx", "divq"),
            (false, true) => ("%eax", "cltd", "idivl"),
            (false, false) => ("%eax", "xorl %edx, %edx", "divl"),
        };
        self.line(&format!("mov{} {from}, {to}", suffix(w)));
        self.line(extended);
        self.line(&format!("{divide} {by}"));
        let result = if quotient { reg::RAX } else { reg::RDX };
        let place = self.place(record.a)?;
        let from = r(result, w);
        let text = if place.register == SPILLED {
            let slot = self.spilled(place)?;
            format!("mov{} {from}, {slot}", suffix(w))
        } else {
            format!("mov{} {from}, {}", suffix(w), r(place.register, w))
        };
        self.line(&text);
        Ok(())
    }

    /// A floating operation `a = b op c`.
    fn float_binary(&mut self, record: Ir) -> Result<(), Error> {
        let ty = (self.type_of)(record.ty);
        let single = ty.kind == TypeKind::Float;
        let mnemonic = match (record.operation(), single) {
            (Some(Binary::Add), true) => "addss",
            (Some(Binary::Add), false) => "addsd",
            (Some(Binary::Sub), true) => "subss",
            (Some(Binary::Sub), false) => "subsd",
            (Some(Binary::Mul), true) => "mulss",
            (Some(Binary::Mul), false) => "mulsd",
            (Some(Binary::Div), true) => "divss",
            (Some(Binary::Div), false) => "divsd",
            _ => return Err(Error::Unsupported("an operation as a floating instruction")),
        };
        let (from, other) = (record.b, record.c);
        self.define(record.a, ty, |this, to| {
            this.move_float_into(from, to, width(ty))?;
            let source = this.float_source(other)?;
            this.line(&format!("{mnemonic} {source}, {}", floating(to)));
            Ok(())
        })
    }

    /// A comparison, of integers or of floating values; the result is 0 or 1.
    fn compare(&mut self, record: Ir) -> Result<(), Error> {
        let op = record.operation().ok_or(Error::Unsupported("a comparison without one"))?;
        let left = self.type_of_register(record.b)?;
        let result = (self.type_of)(record.ty);
        if floating_type(left) {
            // `comisd second, first` compares first with second. `b < c` reads as
            // `c > b` (`seta`), which a NaN makes false, as the type's order does;
            // equality and inequality read the parity flag with the zero flag.
            let (first, second) = match op {
                Binary::Less | Binary::LessEq => (record.c, record.b),
                _ => (record.b, record.c),
            };
            let place = self.place(record.a)?;
            let to = match place.register {
                SPILLED => regalloc::SCRATCH[0],
                register => register,
            };
            self.move_float_into(first, regalloc::FLOAT_SCRATCH, width(left))?;
            let second = self.float_source(second)?;
            self.line(&format!(
                "{} {second}, {}",
                if left.kind == TypeKind::Float { "comiss" } else { "comisd" },
                floating(regalloc::FLOAT_SCRATCH)
            ));
            let (low, other) = (r(to, 1), r(regalloc::SCRATCH[1], 1));
            match op {
                Binary::Less | Binary::Greater => self.line(&format!("seta {low}")),
                Binary::LessEq | Binary::GreaterEq => self.line(&format!("setae {low}")),
                Binary::Eq => {
                    self.line(&format!("sete {low}"));
                    self.line(&format!("setnp {other}"));
                    self.line(&format!("andb {other}, {low}"));
                }
                Binary::NotEq => {
                    self.line(&format!("setne {low}"));
                    self.line(&format!("setp {other}"));
                    self.line(&format!("orb {other}, {low}"));
                }
                _ => return Err(Error::Unsupported("a comparison")),
            }
            self.line(&format!("movzbl {low}, {}", r(to, 4)));
            if place.register == SPILLED {
                let slot = self.spilled(place)?;
                self.line(&format!("movl {}, {slot}", r(to, 4)));
            }
            return Ok(());
        }
        let signed = signed(left) && !address_type(left);
        let w = width(left);
        self.define(record.a, result, |this, to| {
            this.move_into(record.b, to, w)?;
            let source = this.source(record.c, w)?;
            let name = r(to, w);
            this.line(&format!("cmp{} {source}, {name}", suffix(w)));
            let low = r(to, 1);
            this.line(&format!("set{} {low}", condition(op, signed)));
            this.line(&format!("movzbl {low}, {}", r(to, 4)));
            Ok(())
        })
    }

    /// A unary operation: a negation, a logical not or a bitwise complement.
    fn unary(&mut self, record: Ir) -> Result<(), Error> {
        let ty = (self.type_of)(record.ty);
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
                let scratch = floating(regalloc::FLOAT_SCRATCH);
                this.line(&format!("pcmpeqd {scratch}, {scratch}"));
                this.line(&format!("pslld $31, {scratch}"));
                if w == 8 {
                    this.line(&format!("psllq $32, {scratch}"));
                }
                this.line(&format!("xorps {scratch}, {}", floating(to)));
                Ok(())
            }),
            (Unary::Minus, false) => self.define(record.a, ty, |this, to| {
                this.move_into(from, to, w)?;
                this.line(&format!("neg{} {}", suffix(w), r(to, w)));
                Ok(())
            }),
            (Unary::BitNot, _) => self.define(record.a, ty, |this, to| {
                this.move_into(from, to, w)?;
                this.line(&format!("not{} {}", suffix(w), r(to, w)));
                Ok(())
            }),
            (Unary::Not, _) => self.define(record.a, ty, |this, to| {
                this.move_into(from, to, w)?;
                let name = r(to, w);
                this.line(&format!("cmp{} $0, {name}", suffix(w)));
                let low = r(to, 1);
                this.line(&format!("sete {low}"));
                this.line(&format!("movzbl {low}, {}", r(to, 4)));
                Ok(())
            }),
            _ => Err(Error::Unsupported("an operation as a unary instruction")),
        }
    }

    /// A conversion of the value `b` of the type in the record's high half to the
    /// type `ty`.
    fn convert(&mut self, record: Ir) -> Result<(), Error> {
        let to = (self.type_of)(record.ty);
        let from = (self.type_of)(record.from());
        let source = record.b;
        let (to_w, from_w) = (width(to), width(from));
        match (floating_type(from), floating_type(to)) {
            (false, false) if to.kind == TypeKind::Bool => self.define(record.a, to, |this, target| {
                this.move_into(source, target, from_w)?;
                let name = r(target, from_w);
                this.line(&format!("cmp{} $0, {name}", suffix(from_w)));
                let low = r(target, 1);
                this.line(&format!("setne {low}"));
                this.line(&format!("movzbl {low}, {}", r(target, 4)));
                Ok(())
            }),
            (false, false) => self.define(record.a, to, |this, target| {
                this.move_into(source, target, from_w)?;
                if to_w > from_w && from_w < 8 {
                    // Narrower to wider: extended as the source type reads it.
                    let (narrow, wide) = (r(target, from_w), r(target, 8));
                    this.line(&format!("{} {narrow}, {wide}", extending(from_w, signed(from))));
                }
                Ok(())
            }),
            (true, false) if to.kind == TypeKind::Bool => self.define(record.a, to, |this, target| {
                this.move_float_into(source, regalloc::FLOAT_SCRATCH, from_w)?;
                let scratch = floating(regalloc::FLOAT_SCRATCH);
                let single = from_w == 4;
                // Zero compared with the value: not equal, or unordered, is true.
                this.line(&format!("{} {scratch}, {scratch}", if single { "xorps" } else { "xorpd" }));
                this.line(&format!("{} {scratch}, {scratch}", if single { "ucomiss" } else { "ucomisd" }));
                let (low, other) = (r(target, 1), r(regalloc::SCRATCH[1], 1));
                this.line(&format!("setne {low}"));
                this.line(&format!("setp {other}"));
                this.line(&format!("orb {other}, {low}"));
                this.line(&format!("movzbl {low}, {}", r(target, 4)));
                Ok(())
            }),
            (true, false) => self.define(record.a, to, |this, target| {
                // Truncated toward zero, as a floating value converts to an integer.
                this.move_float_into(source, regalloc::FLOAT_SCRATCH, from_w)?;
                let scratch = floating(regalloc::FLOAT_SCRATCH);
                // To sixty-four bits whatever the integer's width: the value is in the low bytes.
                let mnemonic = if from_w == 4 { "cvttss2siq" } else { "cvttsd2siq" };
                this.line(&format!("{mnemonic} {scratch}, {}", r(target, 8)));
                if to_w < 4 {
                    let (narrow, wide) = (r(target, to_w), r(target, 8));
                    this.line(&format!("{} {narrow}, {wide}", extending(to_w, signed(to))));
                }
                Ok(())
            }),
            (false, true) if from_w == 8 && !signed(from) && !address_type(from) => {
                self.define(record.a, to, |this, target| {
                    // An unsigned sixty-four-bit integer to floating, in halves, as no
                    // instruction converts it whole.
                    this.move_into(source, regalloc::SCRATCH[0], 8)?;
                    let low = r(regalloc::SCRATCH[0], 8);
                    let low_d = r(regalloc::SCRATCH[0], 4);
                    let high = r(regalloc::SCRATCH[1], 8);
                    let (convert, add) = if to_w == 4 { ("cvtsi2ss", "addss") } else { ("cvtsi2sd", "addsd") };
                    let (negative, done) = (this.mark(), this.mark());
                    let name = floating(target);
                    this.line(&format!("testq {low}, {low}"));
                    this.line(&format!("js {negative}"));
                    this.line(&format!("{convert} {low}, {name}"));
                    this.line(&format!("jmp {done}"));
                    this.out.push_str(&format!("{negative}:\n"));
                    this.line(&format!("movq {low}, {high}"));
                    this.line(&format!("andl $1, {low_d}"));
                    this.line(&format!("shrq $1, {high}"));
                    this.line(&format!("orq {low}, {high}"));
                    this.line(&format!("{convert} {high}, {name}"));
                    this.line(&format!("{add} {name}, {name}"));
                    this.out.push_str(&format!("{done}:\n"));
                    Ok(())
                })
            }
            (false, true) => self.define(record.a, to, |this, target| {
                let name = floating(target);
                let convert = if to_w == 4 { "cvtsi2ss" } else { "cvtsi2sd" };
                if from_w == 4 && signed(from) {
                    // A signed thirty-two-bit integer: the instruction converts it whole.
                    this.move_into(source, regalloc::SCRATCH[0], 4)?;
                    this.line(&format!("{convert} {}, {name}", r(regalloc::SCRATCH[0], 4)));
                } else {
                    // Otherwise extended to sixty-four bits as its type reads it.
                    this.move_into(source, regalloc::SCRATCH[0], from_w)?;
                    if from_w < 4 {
                        let (narrow, wide) = (r(regalloc::SCRATCH[0], from_w), r(regalloc::SCRATCH[0], 8));
                        this.line(&format!("{} {narrow}, {wide}", extending(from_w, signed(from))));
                    }
                    this.line(&format!("{convert} {}, {name}", r(regalloc::SCRATCH[0], 8)));
                }
                Ok(())
            }),
            (true, true) => self.define(record.a, to, |this, target| {
                this.move_float_into(source, target, from_w)?;
                let name = floating(target);
                this.line(&format!("{} {name}, {name}", if to_w == 4 { "cvtsd2ss" } else { "cvtss2sd" }));
                Ok(())
            }),
        }
    }

    /// A call: the arguments in the ABI's registers and stack, the call, the result in
    /// its register or registers. An argument held in a register another argument
    /// takes is staged in the frame first, so that no value is lost as the registers
    /// are filled.
    fn call(&mut self, record: Ir) -> Result<(), Error> {
        let returns = (self.type_of)(record.ty);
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
            Some(ir) if ir.op == Op::Symbol => Some(self.symbol_of(ir.bits)?.name),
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
        let result_place = self.place(record.a)?;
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
            self.line(&format!("subq ${stack}, %rsp"));
        }
        // The arguments in memory: a value written, an object copied, to the stack area
        // at its offset.
        for (value, (ty, _, in_registers, at, ..)) in values.iter().zip(plan.iter()) {
            if *in_registers {
                continue;
            }
            if held_in_memory(*ty) {
                let base = self.base(*value, reg::R11)?;
                for offset in (0..ty.size.div_ceil(8) * 8).step_by(8) {
                    let size = (ty.size - offset).clamp(1, 8);
                    let operand = if offset == 0 { format!("({base})") } else { format!("{offset}({base})") };
                    self.line(&format!("mov{} {operand}, {}", suffix(size), r(reg::R11, size)));
                    self.line(&format!("mov{} {}, {}(%rsp)", suffix(size), r(reg::R11, size), at + offset));
                }
            } else {
                let text = if floating_type(*ty) {
                    let source = self.float_source(*value)?;
                    format!("{} {source}, {}(%rsp)", if width(*ty) == 4 { "movss" } else { "movsd" }, at)
                } else {
                    let source = self.source(*value, width(*ty))?;
                    format!("mov{} {source}, {}(%rsp)", suffix(width(*ty)), at)
                };
                self.line(&text);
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
            let place = self.place(*value)?;
            if place.register != SPILLED && targets.iter().any(|(.., register)| *register == place.register) {
                let source =
                    if reg::is_floating(place.register) { self.float_source(*value)? } else { self.source(*value, 8)? };
                self.line(&format!("movq {source}, {}(%rbp)", self.at(staging) + 8 * index as i64));
                staged[index] = true;
            }
        }
        let hidden = self.at(staging) + staging.size as i64 - 8;
        if memory_return {
            let pointer = self.source(record.a, 8)?;
            self.line(&format!("movq {pointer}, {hidden}(%rbp)"));
        }
        for (index, eightbyte, size, register) in targets {
            let (ty, value) = (plan[index].0, values[index]);
            let source = if held_in_memory(ty) {
                // The object's address: staged in the frame, or in its register or slot.
                if staged[index] {
                    let at = self.at(staging) + 8 * index as i64;
                    self.line(&format!("movq {at}(%rbp), %r11"));
                }
                let base = if staged[index] { r(reg::R11, 8) } else { self.base(value, reg::R11)? };
                if eightbyte == 0 { format!("({base})") } else { format!("{}({base})", 8 * eightbyte) }
            } else if staged[index] {
                format!("{}(%rbp)", self.at(staging) + 8 * index as i64)
            } else if floating_type(ty) {
                self.float_source(value)?
            } else {
                self.source(value, width(ty))?
            };
            let text = if reg::is_floating(register) {
                format!("{} {source}, {}", if size == 4 { "movss" } else { "movsd" }, floating(register))
            } else {
                format!("mov{} {source}, {}", suffix(size), r(register, size))
            };
            self.line(&text);
        }
        if memory_return {
            self.line(&format!("movq {hidden}(%rbp), %rdi"));
        }
        // A variadic callee reads the number of floating registers used from `%al`.
        if record.bits != 0 {
            self.line(&format!("movl ${floats}, %eax"));
        }
        match name {
            Some(name) => self.line(&format!("call {name}@PLT")),
            None => self.line("call *%r10"),
        }
        if stack != 0 {
            self.line(&format!("addq ${stack}, %rsp"));
        }
        if returns.kind == TypeKind::Void {
            return Ok(());
        }
        if let Some(slot) = result_slot {
            if !memory_return {
                // The registers the value returned in are stored into its temporary.
                let (mut integers, mut floats) = (0, 0);
                for (eightbyte, class) in passing.classes.iter().enumerate() {
                    let size = (returns.size - 8 * eightbyte as u64).clamp(1, 8);
                    let operand = format!("{}(%rbp)", self.at(slot) + 8 * eightbyte as i64);
                    let text = match class {
                        Class::Integer => {
                            integers += 1;
                            format!("mov{} {}, {}", suffix(size), r(RETURNS[integers - 1], size), operand)
                        }
                        Class::Sse => {
                            floats += 1;
                            format!(
                                "{} {}, {}",
                                if size == 4 { "movss" } else { "movsd" },
                                floating(FLOAT_RETURNS[floats - 1]),
                                operand
                            )
                        }
                        Class::Memory => continue,
                    };
                    self.line(&text);
                }
            }
            // The result is the temporary's address, which the call's registers no
            // longer hold.
            if result_place.register != SPILLED {
                self.line(&format!("leaq {}(%rbp), {}", self.at(slot), r(result_place.register, 8)));
            } else {
                let spill = self.spilled(result_place)?;
                self.line(&format!("leaq {}(%rbp), %r10", self.at(slot)));
                self.line(&format!("movq %r10, {spill}"));
            }
            return Ok(());
        }
        // A scalar's value in the first register of its class.
        if floating_type(returns) {
            let name = floating(FLOAT_RETURNS[0]);
            let mnemonic = if width(returns) == 4 { "movss" } else { "movsd" };
            if result_place.register == SPILLED {
                let slot = self.spilled(result_place)?;
                self.line(&format!("{mnemonic} {name}, {slot}"));
            } else {
                self.line(&format!("{mnemonic} {name}, {}", floating(result_place.register)));
            }
            return Ok(());
        }
        let from = r(RETURNS[0], width(returns));
        let text = if result_place.register == SPILLED {
            let slot = self.spilled(result_place)?;
            format!("mov{} {from}, {slot}", suffix(width(returns)))
        } else {
            format!("mov{} {from}, {}", suffix(width(returns)), r(result_place.register, width(returns)))
        };
        self.line(&text);
        Ok(())
    }

    /// `va_start(ap)`: the list's four fields, which the prologue wrote for the named
    /// arguments into the frame, written to the list.
    fn va_start(&mut self, values: &[VReg]) -> Result<(), Error> {
        let list = self.source(*values.first().ok_or(Error::Unsupported("a va_start without its list"))?, 8)?;
        let slot =
            self.frame.slot(Key::VaStart).ok_or(Error::Unsupported("va_start in a function that is not variadic"))?;
        for offset in [0, 8, 16] {
            self.line(&format!("movq {}(%rbp), %r10", self.at(slot) + offset));
            self.line(&format!("movq %r10, {offset}({list})"));
        }
        Ok(())
    }

    /// `va_arg(ap, ty)`: the next argument's address by the list's offsets — in the
    /// register save area while the registers of its class last, then on the stack
    /// past the named arguments — and the list moved past it.
    fn va_arg(&mut self, record: Ir) -> Result<(), Error> {
        let ty = (self.type_of)(record.ty);
        let passing = Passing::of(ty, self.function.members, self.type_of);
        let Some(class) = passing.classes.first().copied().filter(|_| passing.classes.len() == 1) else {
            return Err(Error::Unsupported("a va_arg of a value wider than a register"));
        };
        let list = self.source(record.b, 8)?;
        self.line(&format!("movq {list}, %r11"));
        let (overflow, done) = (self.mark(), self.mark());
        let (offset, limit, stride) = match class {
            Class::Integer => (0u64, 48u64, 8u64),
            Class::Sse => (4u64, 48 + 16 * 8, 16u64),
            Class::Memory => return Err(Error::Unsupported("a va_arg of a value passed in memory")),
        };
        self.line(&format!("movl {offset}(%r11), %eax"));
        self.line(&format!("cmpl ${limit}, %eax"));
        self.line(&format!("jae {overflow}"));
        self.line("movq 16(%r11), %r10");
        self.line("addq %rax, %r10");
        self.line(&format!("addl ${stride}, {offset}(%r11)"));
        self.line(&format!("jmp {done}"));
        self.out.push_str(&format!("{overflow}:\n"));
        self.line("movq 8(%r11), %r10");
        self.line(&format!("addq ${stride}, 8(%r11)"));
        self.out.push_str(&format!("{done}:\n"));
        // The argument's value: loaded from its address, unless the type is held in
        // memory, whose value the address is.
        let address = "%r10";
        if held_in_memory(ty) {
            self.define_address(record.a, |this, to| {
                this.line(&format!("movq {address}, {}", r(to, 8)));
                Ok(())
            })
        } else if floating_type(ty) {
            self.define(record.a, ty, |this, to| {
                this.line(&format!("{} ({address}), {}", if width(ty) == 4 { "movss" } else { "movsd" }, floating(to)));
                Ok(())
            })
        } else {
            let w = width(ty);
            let mnemonic = if w == 8 { "movq".to_string() } else { extending(w, signed(ty)).to_string() };
            self.define(record.a, ty, |this, to| {
                this.line(&format!("{mnemonic} ({address}), {}", r(to, 8)));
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
            let place = self.place(*register)?;
            if place.register != SPILLED {
                reserved.push(place.register);
            }
        }
        for operand in &operands {
            let place = self.place(operand.value)?;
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
            let ty = (self.type_of)(operand.ty);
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
                                    break 'alternatives;
                                }
                            }
                            Some(Ask::Register(candidates)) if !held_in_memory(ty) => {
                                // A value's own register is its own to take; the register holding an
                                // object's address is not, as the statement's load and store read it.
                                let own = if address_held { SPILLED } else { self.place(operand.value)?.register };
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
            self.line(&format!("pushq {}", r(register, 8)));
        }
        // The operands the statement reads into registers: an output's object, when the
        // output reads and writes it, and the inputs' values.
        for (index, operand) in operands.iter().enumerate() {
            let ty = (self.type_of)(operand.ty);
            let w = width(ty);
            // The outputs come first in the operands; an output reads its object when its
            // constraint says `+`, an input its value.
            if index < outputs && !read[index] {
                continue;
            }
            match &bounds[index] {
                Some(Bound::Register(register)) if index >= outputs => {
                    let text = if floating_type(ty) {
                        let source = self.float_source(operand.value)?;
                        format!("{} {source}, {}", if w == 4 { "movss" } else { "movsd" }, floating(*register))
                    } else {
                        let source = self.source(operand.value, w)?;
                        format!("mov{} {source}, {}", suffix(w), r(*register, w))
                    };
                    self.line(&text);
                }
                Some(Bound::Register(register)) if read[index] => {
                    let address = self.indirect(operand.value)?;
                    let text = if floating_type(ty) {
                        format!("{} {address}, {}", if w == 4 { "movss" } else { "movsd" }, floating(*register))
                    } else {
                        format!("mov{} {address}, {}", suffix(w), r(*register, w))
                    };
                    self.line(&text);
                }
                _ => {}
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
                    self.label += 1;
                    text.push_str(&self.label.to_string());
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
                    text.push_str(&self.statement_label(label.value));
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
        self.out.push('\t');
        self.out.push_str(&text.replace('\n', "\n\t"));
        self.out.push('\n');
        // The outputs in registers, stored to their objects; then the callee's registers back.
        for (index, register) in &stores {
            let operand = operands[*index];
            let ty = (self.type_of)(operand.ty);
            let address = self.indirect(operand.value)?;
            let text = if floating_type(ty) {
                format!("{} {}, {address}", if width(ty) == 4 { "movss" } else { "movsd" }, floating(*register))
            } else {
                format!("mov{} {}, {address}", suffix(width(ty)), r(*register, width(ty)))
            };
            self.line(&text);
        }
        for &register in saved.iter().rev() {
            self.line(&format!("popq {}", r(register, 8)));
        }
        Ok(())
    }

    /// An operand of an `asm` statement as its template writes it: its register, by the
    /// width its type gives or the modifier's; its object's memory operand; or its
    /// constant, without the dollar by `c`, negated by `n`.
    fn operand_text(&mut self, operand: IrAsm, bound: &Bound, modifier: Option<char>) -> Result<String, Error> {
        let ty = (self.type_of)(operand.ty);
        match bound {
            Bound::Register(register) => Ok(match modifier {
                Some('P') => reg::NAMES[*register as usize].to_string(),
                Some('h') => ["ah", "ch", "dh", "bh"][*register as usize].to_string(),
                Some(modifier) => r(
                    *register,
                    match modifier {
                        'w' => 2,
                        'k' => 4,
                        'q' => 8,
                        _ => 1,
                    },
                ),
                None if floating_type(ty) => floating(*register),
                None => r(*register, width(ty)),
            }),
            Bound::Memory => self.indirect(operand.value),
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

/// Emits the function as assembly: the string constants it reads in `.rodata`, then the
/// function in `.text`.
pub fn emit<'a>(
    function: &'a Function<'a>,
    type_of: &'a dyn Fn(TypeId) -> Type,
    allocation: &'a Allocation,
    frame: &'a Frame,
) -> Result<String, Error> {
    let mut out = String::new();
    let mut constants: Vec<u32> =
        function.ir.iter().filter(|ir| ir.op == Op::String).map(|ir| ir.bits as u32).collect();
    constants.sort_unstable();
    constants.dedup();
    for at in constants {
        let constant =
            function.strings.get(at as usize).ok_or(Error::Unsupported("a string constant the unit has not"))?;
        out.push_str(&format!("\t.section .rodata\n.LC{}_{}:\n\t.string \"", function.name, at));
        for &byte in constant.iter().take(constant.len().saturating_sub(1)) {
            match byte {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\t' => out.push_str("\\t"),
                0x20..=0x7e => out.push(byte as char),
                _ => out.push_str(&format!("\\{byte:03o}")),
            }
        }
        out.push_str("\"\n");
    }
    out.push_str("\t.text\n");
    let mut saved: Vec<u8> = CALLEE_SAVED
        .iter()
        .copied()
        .filter(|register| allocation.places.iter().any(|place| place.register == *register))
        .collect();
    saved.sort_unstable();
    // An odd number of pushed registers leaves the frame eight bytes off its alignment.
    let shift = 8 * saved.len() as i64 + if saved.len() % 2 == 1 { 8 } else { 0 };
    let mut emitter = Emitter {
        function,
        type_of,
        allocation,
        frame,
        out: &mut out,
        saved,
        live: regalloc::live_in(function.ir, function.args, function.asm, type_of).map_err(|error| match error {
            regalloc::Error::Undefined(register) => Error::Undefined(register),
            regalloc::Error::Unsupported(_) => Error::Unsupported("a value the allocation refuses"),
        })?,
        saved_scopes: HashSet::new(),
        label: 0,
        shift,
    };
    emitter.run()?;
    Ok(out)
}
