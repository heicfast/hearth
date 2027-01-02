//! The walk over a function's IR that writes its instructions: the frame's plan, the
//! prologue and the epilogue, and every operation's sequence.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use hearth_abi::bind::SymbolKind;
use hearth_abi::declare::STATIC;
use hearth_abi::expr::{Binary, Unary};
use hearth_abi::ir::{Ir, IrArg, NO_REG, Op, VReg};
use hearth_abi::pp::expand::name_hash;
use hearth_abi::sema::PARAMETER;
use hearth_abi::types::{Param, Type, TypeId, TypeKind, VARIADIC};
use hearth_elf::{Binding, Object, Reloc, RelocKind, Section, SectionIndex, SymbolIndex, SymbolKind as ObjectKind};
use hearth_x86 as x86;
use hearth_x86::operand::{Address, Cond, Mem, Operand, Reg, Size, Xmm};
use hearth_x86::sse::{self, Precision};
use hearth_x86::{Count, Instruction};

use crate::abi::{self, Class, Layout, Passing};

/// A function to emit.
pub struct Function<'a> {
    /// The symbol the function has in the object.
    pub name: &'a str,
    /// The function's type.
    pub ty: TypeId,
    /// The function's instructions, in order.
    pub ir: &'a [Ir],
    /// The unit's argument records, which the calls' `c` fields index.
    pub args: &'a [IrArg],
}

/// A symbol of the unit, as the emitter names it in the object.
pub struct Symbol<'a> {
    pub name: &'a [u8],
    pub kind: SymbolKind,
    /// The `STATIC` flag of the symbol's declaration.
    pub storage: u8,
    /// Whether this unit defines the symbol.
    pub defined: bool,
}

/// The unit the emitter asks about types, parameters, symbols and strings.
pub trait Unit: Layout {
    /// The parameters of the function type `of`.
    fn params(&self, of: TypeId) -> &[Param];
    /// The symbol whose name's hash is `name`.
    fn symbol(&self, name: u64) -> Option<Symbol<'_>>;
    /// The `static` object a function body declares whose init-declarator is
    /// `declarator`: a symbol of the unit under the private name the object file gives
    /// it, which tells it from another body's object of the same name.
    fn body_static(&self, declarator: u32) -> Option<Symbol<'_>>;
    /// The bytes of the string constant `constant`.
    fn string(&self, constant: u32) -> Option<&[u8]>;
}

/// The declarator of a static object that is not a function body's: [`Static`]'s
/// symbol is then its name in the unit.
pub const NO_DECLARATOR: u32 = u32::MAX;

/// The object's sections the emitter writes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sections {
    pub text: SectionIndex,
    pub rodata: SectionIndex,
}

/// A function the emitter wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Emitted {
    /// The function's symbol in the object.
    pub symbol: SymbolIndex,
    /// The bytes the function takes in `.text`.
    pub bytes: usize,
}

/// What kept the emitter from writing a function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmitError {
    /// The IR uses what the emitter does not write yet, named.
    Unsupported(&'static str),
    /// The IR names something the unit has not: a register, a label, a symbol, a string.
    Missing(String),
    /// An instruction the encoder has no form for.
    Encoding(hearth_x86::Invalid),
    /// The object could not take what the emitter wrote.
    Object(hearth_elf::Invalid),
}

impl core::fmt::Display for EmitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            EmitError::Unsupported(what) => write!(f, "the emitter does not write {what} yet"),
            EmitError::Missing(what) => write!(f, "the IR names {what}, which the unit has not"),
            EmitError::Encoding(error) => write!(f, "the emitter asked for an instruction {error}"),
            EmitError::Object(error) => write!(f, "{error}"),
        }
    }
}

impl core::error::Error for EmitError {}

impl From<hearth_x86::Invalid> for EmitError {
    fn from(error: hearth_x86::Invalid) -> Self {
        EmitError::Encoding(error)
    }
}

impl From<hearth_elf::Invalid> for EmitError {
    fn from(error: hearth_elf::Invalid) -> Self {
        EmitError::Object(error)
    }
}

type Done<T> = Result<T, EmitError>;

/// Where a local object's bytes are: in this function's frame, or in the caller's
/// frame, as an argument passed in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Frame(i32),
    Caller(i32),
}

/// The frame's plan before a byte is written.
#[derive(Debug, Default)]
struct Plan {
    /// Each virtual register's slot, by its offset from `rbp`.
    slot: BTreeMap<VReg, i32>,
    /// Each temporary's storage: its offset from `rbp` and its bytes.
    storage: BTreeMap<VReg, (i32, u64)>,
    /// Each `Local` binding's place and size.
    binding: BTreeMap<u32, (Place, u64)>,
    /// The bindings a variably modified object's [`Op::Alloca`] gives its place, and the
    /// instruction whose result holds it.
    alloca: BTreeMap<u32, usize>,
    /// The slot each [`Op::Alloca`] saves the stack pointer to before taking storage.
    saved: Vec<Option<i32>>,
    /// The register save area of a variadic function, 176 bytes.
    va_area: Option<i32>,
    /// The slot the hidden pointer of a return in memory is kept in.
    hidden: Option<i32>,
    /// The bytes allocated so far below `rbp`; the whole frame, a multiple of 16.
    frame: i32,
    /// The integer registers and the SSE ones the named arguments take, for a
    /// variadic function's `va_start`.
    named: (usize, usize),
}

/// One piece of the function's code: an instruction, or a label's place.
enum Piece {
    Code(Code),
    Label(u32),
}

struct Code {
    instruction: Instruction,
    /// The label a branch names, for the layout to patch.
    target: Option<u32>,
    /// The relocation an instruction's fixup leaves to the object.
    relocation: Option<(RelocKind, SymbolIndex, i64)>,
}

/// The scratch registers of the scheme: an instruction's result, its operand address,
/// and the count of a shift or a division.
const ACC: Reg = Reg::Rax;
const OPERAND: Reg = Reg::Rcx;
const COUNT: Reg = Reg::Rdx;
const XMM_ACC: Xmm = Xmm::Xmm0;
const XMM_OPERAND: Xmm = Xmm::Xmm1;

/// An argument's registers: its eightbytes' integer and SSE registers, or neither.
type Placed = [(Option<Reg>, Option<Xmm>); 2];

/// The integer registers arguments go in, in order.
const INTEGER_ARGUMENTS: [Reg; 6] = [Reg::Rdi, Reg::Rsi, Reg::Rdx, Reg::Rcx, Reg::R8, Reg::R9];
/// The SSE registers arguments go in, in order.
const SSE_ARGUMENTS: [Xmm; 8] =
    [Xmm::Xmm0, Xmm::Xmm1, Xmm::Xmm2, Xmm::Xmm3, Xmm::Xmm4, Xmm::Xmm5, Xmm::Xmm6, Xmm::Xmm7];

/// The bytes of the register save area: six integer registers and eight SSE ones.
const VA_SAVE_BYTES: u64 = 6 * 8 + 8 * 16;

/// The emitter numbers its own labels from here, above every label of the IR's.
const OWN_LABELS: u32 = u32::MAX;

/// The emitter over one object: the functions go into its sections, and the symbols
/// and the string constants are defined once for all of them.
pub struct Codegen<'o> {
    object: &'o mut Object,
    sections: Sections,
    symbols: BTreeMap<u64, SymbolIndex>,
    strings: BTreeMap<u32, SymbolIndex>,
}

impl<'o> Codegen<'o> {
    /// An emitter over `object`, writing instructions to `text` and constants to
    /// `rodata`.
    pub fn new(object: &'o mut Object, sections: Sections) -> Self {
        Codegen { object, sections, symbols: BTreeMap::new(), strings: BTreeMap::new() }
    }

    /// The sections a code generator needs in an object: `.text` and `.rodata`, added
    /// to `object` if they are not there.
    pub fn sections(object: &mut Object) -> Sections {
        let text = match object.section_index(".text") {
            Some(index) => index,
            None => object.add_section(Section {
                name: ".text".into(),
                kind: hearth_elf::SectionKind::Text,
                alignment: 16,
                data: Vec::new(),
            }),
        };
        let rodata = match object.section_index(".rodata") {
            Some(index) => index,
            None => object.add_section(Section {
                name: ".rodata".into(),
                kind: hearth_elf::SectionKind::ReadOnly,
                alignment: 8,
                data: Vec::new(),
            }),
        };
        Sections { text, rodata }
    }

    /// Emits `function`: its bytes, its symbol, the string constants it uses and the
    /// relocations that tie them.
    pub fn function(&mut self, unit: &dyn Unit, function: &Function<'_>) -> Done<Emitted> {
        let mut emitter = Emitter {
            unit,
            function,
            object: self.object,
            sections: self.sections,
            symbols: &mut self.symbols,
            strings: &mut self.strings,
            defined: defined_by(function.ir),
            plan: Plan::default(),
            pieces: Vec::new(),
            own_label: OWN_LABELS,
            open_allocas: Vec::new(),
            epilogue: 0,
            variadic: false,
            param_base: 0,
        };
        emitter.plan()?;
        emitter.function_symbol(name_hash(function.name.as_bytes()))?;
        emitter.prologue()?;
        for ir in function.ir {
            emitter.instruction(*ir)?;
        }
        emitter.epilogue()
    }
}

/// The object's symbol for the unit's symbol of the name `name`, defined once in the
/// cache.
fn define_symbol(
    object: &mut Object,
    cache: &mut BTreeMap<u64, SymbolIndex>,
    unit: &dyn Unit,
    name: u64,
) -> Done<SymbolIndex> {
    let Some(symbol) = unit.symbol(name) else {
        return Err(EmitError::Missing(format!("symbol {name:#x}")));
    };
    define_as(object, cache, name, symbol)
}

/// The object's symbol for the unit's static object of the body declarator
/// `declarator`, defined once in the cache under the hash of the private name it
/// spells.
fn define_body_static(
    object: &mut Object,
    cache: &mut BTreeMap<u64, SymbolIndex>,
    unit: &dyn Unit,
    declarator: u32,
) -> Done<SymbolIndex> {
    let Some(symbol) = unit.body_static(declarator) else {
        return Err(EmitError::Missing(format!("the body's static object {declarator}")));
    };
    define_as(object, cache, name_hash(symbol.name), symbol)
}

/// The object's symbol for the unit's `symbol`, cached under `key`.
fn define_as(
    object: &mut Object,
    cache: &mut BTreeMap<u64, SymbolIndex>,
    key: u64,
    symbol: Symbol<'_>,
) -> Done<SymbolIndex> {
    if let Some(index) = cache.get(&key) {
        return Ok(*index);
    }
    let index = object.define(hearth_elf::Symbol {
        name: String::from_utf8_lossy(symbol.name).into_owned(),
        binding: if symbol.storage & STATIC != 0 { Binding::Local } else { Binding::Global },
        kind: if symbol.kind == SymbolKind::Function { ObjectKind::Func } else { ObjectKind::Object },
        section: None,
        value: 0,
        size: 0,
    })?;
    cache.insert(key, index);
    Ok(index)
}

/// The variadic builtin of the name `name`, if it is one: `va_start` 0, `va_end` 1,
/// `va_copy` 2.
fn variadic_builtin(name: u64) -> Option<u8> {
    [(name_hash(b"__builtin_va_start"), 0), (name_hash(b"__builtin_va_end"), 1), (name_hash(b"__builtin_va_copy"), 2)]
        .into_iter()
        .find(|(hash, _)| *hash == name)
        .map(|(_, which)| which)
}

/// The unary operation an [`Op::Un`] record's `bits` hold, by [`Unary`]'s numbering.
fn unary_of(ir: Ir) -> Unary {
    match ir.bits {
        1 => Unary::Minus,
        2 => Unary::Not,
        _ => Unary::BitNot,
    }
}

/// The instruction that defines each register, as the interpreter reads operand types.
fn defined_by(ir: &[Ir]) -> Vec<Ir> {
    let mut defined = vec![Ir::new(Op::Const, hearth_abi::types::NO_TYPE); ir.len() + 1];
    for &record in ir {
        if record.a != NO_REG {
            defined[record.a as usize] = record;
        }
    }
    defined
}

struct Emitter<'u, 'o> {
    unit: &'u dyn Unit,
    function: &'u Function<'u>,
    object: &'o mut Object,
    sections: Sections,
    symbols: &'o mut BTreeMap<u64, SymbolIndex>,
    strings: &'o mut BTreeMap<u32, SymbolIndex>,
    defined: Vec<Ir>,
    plan: Plan,
    pieces: Vec<Piece>,
    /// The next label of the emitter's own.
    own_label: u32,
    /// The [`Op::Alloca`]s whose storage is taken, innermost last.
    open_allocas: Vec<usize>,
    epilogue: u32,
    variadic: bool,
    param_base: u32,
}

impl<'u, 'o> Emitter<'u, 'o> {
    /// The function's type, its qualifiers removed.
    fn function_type(&self) -> Type {
        self.unit.ty(self.function.ty)
    }

    /// The type an instruction names, its qualifiers removed.
    fn ty(&self, id: TypeId) -> Type {
        self.unit.ty(id)
    }

    /// The record a call's callee names: through the copies that carry a function
    /// designator's address to it, to the symbol's record, when one does.
    fn callee(&self, vreg: VReg) -> Ir {
        let mut ir = self.defined[vreg as usize];
        while ir.op == Op::Copy {
            ir = self.defined[ir.b as usize];
        }
        ir
    }

    /// The type of the register `vreg`, as its defining instruction names it.
    /// Whether the record yields an address: a frame slot's, a static object's, a
    /// string constant's, a variably modified object's storage or a temporary's.
    fn is_address(ir: Ir) -> bool {
        matches!(ir.op, Op::Local | Op::Symbol | Op::String | Op::Alloca | Op::Temp | Op::Object)
    }

    fn type_of(&self, vreg: VReg) -> Type {
        let ir = self.defined[vreg as usize];
        // A record that yields the address of an object in memory carries the object's
        // type: as a value, the object is its bytes there, which a call passes by value.
        // The address of a scalar's object as a value, and any `&` expression's, is a
        // pointer: the lowering yields the latter as a copy of the pointer type.
        let ty = self.ty(ir.ty);
        if Self::is_address(ir) && !Self::in_memory(&ty) {
            return Type::pointer(hearth_abi::types::NO_TYPE);
        }
        ty
    }

    /// The place of `size` bytes below `rbp`, aligned to `align`, growing the frame.
    fn allocate(&mut self, size: u64, align: u64) -> i32 {
        let align = align.max(1) as i32;
        self.plan.frame = (self.plan.frame + align - 1) / align * align;
        self.plan.frame += size.max(1) as i32;
        -self.plan.frame
    }

    /// Gives the register a slot if it has none.
    fn slot_of(&mut self, vreg: VReg) -> i32 {
        if let Some(at) = self.plan.slot.get(&vreg) {
            return *at;
        }
        let at = self.allocate(8, 8);
        self.plan.slot.insert(vreg, at);
        at
    }

    /// The storage of the temporary `vreg`: `bytes` aligned to `align`.
    fn storage_of(&mut self, vreg: VReg, bytes: u64, align: u64) -> i32 {
        if let Some((at, _)) = self.plan.storage.get(&vreg) {
            return *at;
        }
        let at = self.allocate(bytes, align);
        self.plan.storage.insert(vreg, (at, bytes));
        at
    }

    fn parameters(&self) -> &'u [Param] {
        self.unit.params(self.function.ty)
    }

    /// How the function's return value travels.
    fn returning(&self) -> Passing {
        abi::classify(self.unit, self.function_type().target)
    }

    /// Walks the instructions once to place every slot, and sizes the frame.
    fn plan(&mut self) -> Done<()> {
        let function = self.function_type();
        self.variadic = function.count & VARIADIC != 0;
        self.param_base = function.record;
        // The hidden pointer of a return in memory is the first integer argument.
        if self.returning() == Passing::Memory {
            self.plan.hidden = Some(self.allocate(8, 8));
        }
        // The parameters' places: in the frame, or in the caller's for one passed in
        // memory; and the registers the named ones take.
        let (mut named_integer, mut named_sse) = (usize::from(self.plan.hidden.is_some()), 0usize);
        let mut caller = 0i32;
        for (index, parameter) in self.parameters().iter().enumerate() {
            let ty = self.ty(parameter.ty);
            // As the caller places them: an argument wanting a register the earlier
            // ones took goes wholly to the stack.
            let fits = match abi::classify(self.unit, parameter.ty) {
                Passing::Registers { eightbytes, count } => {
                    let needed = |class: Class| eightbytes.iter().take(count).filter(|c| **c == class).count();
                    named_integer + needed(Class::Integer) <= INTEGER_ARGUMENTS.len()
                        && named_sse + needed(Class::Sse) <= SSE_ARGUMENTS.len()
                }
                Passing::Memory => false,
            };
            let place = match abi::classify(self.unit, parameter.ty) {
                Passing::Registers { eightbytes, count } if fits => {
                    for class in eightbytes.iter().take(count) {
                        match class {
                            Class::Integer => named_integer += 1,
                            Class::Sse => named_sse += 1,
                        }
                    }
                    // A parameter's slot takes the registers' eight bytes, a scalar's
                    // extended and a structure's eightbytes.
                    Place::Frame(self.allocate(ty.size.max(8), ty.align.max(8).into()))
                }
                _ => {
                    let at = Place::Caller(caller);
                    caller += ty.size.div_ceil(8) as i32 * 8;
                    at
                }
            };
            // A parameter's key keeps the flag the lowering gives its `Op::Local`.
            self.plan.binding.insert(PARAMETER | (self.param_base + index as u32), (place, ty.size));
        }
        self.plan.named = (named_integer, named_sse);
        if self.variadic {
            self.plan.va_area = Some(self.allocate(VA_SAVE_BYTES, 16));
        }
        self.plan.saved = vec![None; self.function.ir.len()];
        let mut outgoing = 0u64;
        for (at, ir) in self.function.ir.iter().enumerate() {
            if ir.a != NO_REG {
                self.slot_of(ir.a);
            }
            match ir.op {
                Op::Temp => {
                    let ty = self.ty(ir.ty);
                    self.storage_of(ir.a, ir.bits, ty.align.into());
                }
                Op::Local => {
                    let binding = ir.bits as u32;
                    if !self.plan.binding.contains_key(&binding) {
                        let ty = self.ty(ir.ty);
                        let place = Place::Frame(self.allocate(ty.size, ty.align.into()));
                        self.plan.binding.insert(binding, (place, ty.size));
                    }
                }
                Op::Alloca => {
                    self.plan.alloca.insert(ir.c, at);
                    self.plan.saved[at] = Some(self.allocate(8, 8));
                }
                Op::Call => {
                    let (_, stack) = self.argument_places(*ir);
                    let bytes = stack
                        .iter()
                        .map(|index| self.type_of(self.arguments(ir.c)[*index].value).size.div_ceil(8) * 8)
                        .sum::<u64>();
                    outgoing = outgoing.max(bytes);
                }
                _ => {}
            }
        }
        // The outgoing area lies at the bottom of the frame, at `rsp` once the frame is
        // taken; the padding above it makes the whole a multiple of 16, so that a call
        // finds the stack aligned, whatever the area's own size.
        self.plan.frame = (self.plan.frame + outgoing as i32 + 15) / 16 * 16;
        self.epilogue = self.own_label();
        Ok(())
    }

    /// A label of the emitter's own.
    fn own_label(&mut self) -> u32 {
        self.own_label -= 1;
        self.own_label
    }

    /// The arguments of the call whose first record is `first`.
    fn arguments(&self, first: u32) -> Vec<IrArg> {
        let mut found = Vec::new();
        let mut entry = first;
        while entry != NO_REG {
            let arg = self.function.args[entry as usize];
            entry = arg.next;
            found.push(arg);
        }
        found
    }

    /// The object's symbol for the unit's symbol of the name `name`, defined once.
    fn symbol_index(&mut self, name: u64) -> Done<SymbolIndex> {
        define_symbol(self.object, self.symbols, self.unit, name)
    }

    /// The local symbol of the string constant `constant` in `.rodata`, defined once.
    fn string(&mut self, constant: u32) -> Done<(SymbolIndex, u64)> {
        if let Some(index) = self.strings.get(&constant) {
            let symbol = self.object.symbol(*index).ok_or_else(|| EmitError::Missing(format!("string {constant}")))?;
            return Ok((*index, symbol.value));
        }
        let bytes = self.unit.string(constant).ok_or(EmitError::Missing(format!("string constant {constant}")))?;
        let at = self.object.append(self.sections.rodata, bytes)?;
        self.object.align(self.sections.rodata, 1)?;
        let index = self.object.define(hearth_elf::Symbol {
            name: format!(".LC{constant}"),
            binding: Binding::Local,
            kind: ObjectKind::Object,
            section: Some(self.sections.rodata),
            value: at,
            size: bytes.len() as u64,
        })?;
        self.strings.insert(constant, index);
        Ok((index, at))
    }

    /// The memory operand of a register's slot.
    fn slot(&self, vreg: VReg) -> Operand {
        self.frame(self.plan.slot[&vreg], Size::Qword)
    }

    /// The memory operand of `size` bytes at `at` from `rbp`.
    fn frame(&self, at: i32, size: Size) -> Operand {
        Operand::Mem(Mem::at(Reg::Rbp, at, size))
    }

    fn code(&mut self, instruction: Result<Instruction, hearth_x86::Invalid>) -> Done<()> {
        self.push(instruction?);
        Ok(())
    }

    fn fixed(&mut self, instruction: Instruction) -> &mut Code {
        self.push(instruction);
        self.last_code()
    }

    fn push(&mut self, instruction: Instruction) {
        self.pieces.push(Piece::Code(Code { instruction, target: None, relocation: None }));
    }

    fn last_code(&mut self) -> &mut Code {
        let Some(Piece::Code(code)) = self.pieces.last_mut() else { unreachable!("a code piece was just pushed") };
        code
    }

    fn label(&mut self, label: u32) {
        self.pieces.push(Piece::Label(label));
    }

    /// `mov reg, [rbp + at]`.
    fn load_frame(&mut self, reg: Reg, at: i32) -> Done<()> {
        self.code(x86::mov(&Operand::qword(reg), &self.frame(at, Size::Qword)))?;
        Ok(())
    }

    /// `mov [rbp + at], reg`.
    fn store_frame(&mut self, at: i32, reg: Reg) -> Done<()> {
        self.code(x86::mov(&self.frame(at, Size::Qword), &Operand::qword(reg)))?;
        Ok(())
    }

    /// `mov reg, [slot]`.
    fn load(&mut self, reg: Reg, vreg: VReg) -> Done<()> {
        self.code(x86::mov(&Operand::qword(reg), &self.slot(vreg)))?;
        Ok(())
    }

    /// `mov [slot], reg`.
    fn store(&mut self, vreg: VReg, reg: Reg) -> Done<()> {
        self.code(x86::mov(&self.slot(vreg), &Operand::qword(reg)))?;
        Ok(())
    }

    /// `lea reg, [rbp + at]`.
    fn address_of(&mut self, reg: Reg, at: i32) -> Done<()> {
        self.code(x86::lea(reg, &Address::Base(Reg::Rbp, at)))?;
        Ok(())
    }

    /// A branch to `target`, unconditional or under `cond`, its distance patched once
    /// the labels have their places.
    fn branch(&mut self, cond: Option<Cond>, target: u32) -> Done<()> {
        let instruction = match cond {
            Some(cond) => x86::jcc(cond),
            None => x86::jmp(),
        }?;
        self.pieces.push(Piece::Code(Code { instruction, target: Some(target), relocation: None }));
        Ok(())
    }

    /// The integer type's width.
    fn width(ty: &Type) -> Size {
        match ty.size {
            1 => Size::Byte,
            2 => Size::Word,
            4 => Size::Dword,
            _ => Size::Qword,
        }
    }

    fn floating(ty: &Type) -> bool {
        matches!(ty.kind, TypeKind::Float | TypeKind::Double)
    }

    /// Whether the type's values are sign-extended in a register's slot; the other
    /// integer kinds are zero-extended.
    fn signed(ty: &Type) -> bool {
        matches!(
            ty.kind,
            TypeKind::Bool
                | TypeKind::Char
                | TypeKind::SChar
                | TypeKind::Short
                | TypeKind::Int
                | TypeKind::Long
                | TypeKind::LongLong
                | TypeKind::Int128
                | TypeKind::Enum
        )
    }

    /// Whether the type's value is held in memory: a structure, a union or an array.
    fn in_memory(ty: &Type) -> bool {
        matches!(ty.kind, TypeKind::Struct | TypeKind::Union | TypeKind::Array)
    }

    /// Whether the emitter writes the type's values; what it does not, it says.
    fn supported(ty: &Type) -> Done<()> {
        match ty.kind {
            TypeKind::LongDouble | TypeKind::Float128 | TypeKind::Float32x | TypeKind::Float64x => {
                Err(EmitError::Unsupported("a long double or a 128-bit floating value"))
            }
            TypeKind::Int128 | TypeKind::UInt128 => Err(EmitError::Unsupported("a 128-bit integer")),
            _ => Ok(()),
        }
    }

    /// The value in `ACC` reduced to the integer type's width and extended as its
    /// signedness says: the representation a register's slot holds.
    fn canonical(&mut self, ty: &Type) -> Done<()> {
        let size = Self::width(ty);
        if size == Size::Qword {
            return Ok(());
        }
        let extended = match (size, Self::signed(ty)) {
            (Size::Byte, true) => x86::movsx(&Operand::qword(ACC), &Operand::byte(ACC), Size::Byte)?,
            (Size::Word, true) => x86::movsx(&Operand::qword(ACC), &Operand::word(ACC), Size::Word)?,
            (Size::Dword, true) => x86::movsxd(&Operand::qword(ACC), &Operand::dword(ACC))?,
            (Size::Byte, false) => x86::movzx(&Operand::qword(ACC), &Operand::byte(ACC), Size::Byte)?,
            (Size::Word, false) => x86::movzx(&Operand::qword(ACC), &Operand::word(ACC), Size::Word)?,
            (Size::Dword, false) => x86::mov(&Operand::dword(ACC), &Operand::dword(ACC))?,
            (Size::Qword, _) => Instruction::default(),
        };
        if size != Size::Qword {
            self.fixed(extended);
        }
        Ok(())
    }

    /// The precision of a floating type.
    fn precision(ty: &Type) -> Precision {
        if ty.kind == TypeKind::Float { Precision::Single } else { Precision::Double }
    }

    /// The value of the register `vreg` of the floating type `ty` in `XMM_ACC`, from
    /// its slot's low bytes.
    fn load_float(&mut self, vreg: VReg, ty: &Type) -> Done<()> {
        let precision = Self::precision(ty);
        let size = if precision == Precision::Single { Size::Dword } else { Size::Qword };
        let at = self.plan.slot[&vreg];
        self.code(sse::load(precision, XMM_ACC, &self.frame(at, size)))?;
        Ok(())
    }

    /// The floating value in `XMM_ACC` of the type `ty` stored to the register's slot,
    /// the bits in the low bytes as the slot's representation holds them.
    fn store_float(&mut self, vreg: VReg, ty: &Type) -> Done<()> {
        let size = if ty.kind == TypeKind::Float { Size::Dword } else { Size::Qword };
        self.code(sse::xmm_to_int(&Operand::sized(ACC, size), XMM_ACC, size))?;
        self.store(vreg, ACC)
    }

    /// The prologue: the frame, the parameters in their places, the hidden pointer
    /// and the register save area.
    fn prologue(&mut self) -> Done<()> {
        self.code(x86::push(&Operand::qword(Reg::Rbp)))?;
        self.fixed(x86::mov(&Operand::qword(Reg::Rbp), &Operand::qword(Reg::Rsp))?);
        if self.plan.frame > 0 {
            self.code(x86::sub(&Operand::qword(Reg::Rsp), &Operand::imm(self.plan.frame as i64)))?;
        }
        // The arguments' registers, in the ABI's order: the hidden pointer first.
        let mut integer = 0usize;
        let mut sse = 0usize;
        if let Some(hidden) = self.plan.hidden {
            self.store_frame(hidden, INTEGER_ARGUMENTS[0])?;
            integer += 1;
        }
        for (index, parameter) in self.parameters().iter().enumerate() {
            let ty = self.ty(parameter.ty);
            let Passing::Registers { eightbytes, count } = abi::classify(self.unit, parameter.ty) else {
                continue;
            };
            let Place::Frame(at) = self.plan.binding[&(PARAMETER | (self.param_base + index as u32))].0 else {
                continue;
            };
            for (part, class) in eightbytes.iter().enumerate().take(count) {
                match class {
                    Class::Integer => {
                        let source = INTEGER_ARGUMENTS[integer];
                        integer += 1;
                        if !Self::in_memory(&ty) && Self::width(&ty) != Size::Qword {
                            // A scalar narrower than a register: extended as its type says.
                            self.fixed(x86::mov(
                                &Operand::sized(ACC, Self::width(&ty)),
                                &Operand::sized(source, Self::width(&ty)),
                            )?);
                            self.canonical(&ty)?;
                            self.store_frame(at, ACC)?;
                        } else {
                            self.store_frame(at + 8 * part as i32, source)?;
                        }
                    }
                    Class::Sse => {
                        let source = SSE_ARGUMENTS[sse];
                        sse += 1;
                        if Self::floating(&ty) {
                            self.code(sse::xmm_to_int(
                                &Operand::sized(ACC, Self::width(&ty)),
                                source,
                                Self::width(&ty),
                            ))?;
                            self.store_frame(at, ACC)?;
                        } else {
                            self.code(sse::xmm_to_int(
                                &self.frame(at + 8 * part as i32, Size::Qword),
                                source,
                                Size::Qword,
                            ))?;
                        }
                    }
                }
            }
        }
        // The register save area of a variadic function: the six integer registers and
        // the eight SSE ones, in the ABI's order.
        if let Some(area) = self.plan.va_area {
            for (index, reg) in INTEGER_ARGUMENTS.iter().enumerate() {
                self.store_frame(area + index as i32 * 8, *reg)?;
            }
            for (index, xmm) in SSE_ARGUMENTS.iter().enumerate() {
                let at = area + 48 + index as i32 * 16;
                self.code(sse::xmm_to_int(&self.frame(at, Size::Qword), *xmm, Size::Qword))?;
            }
        }
        Ok(())
    }

    /// The epilogue: every return jumps here; the frame is given back.
    fn epilogue(&mut self) -> Done<Emitted> {
        self.label(self.epilogue);
        self.fixed(x86::leave());
        self.fixed(x86::ret());
        self.layout()
    }

    /// Puts the pieces in order: the bytes, the branches patched to their labels and
    /// the relocations recorded.
    fn layout(&mut self) -> Done<Emitted> {
        let mut offsets = BTreeMap::new();
        let mut at = 0u64;
        for piece in &self.pieces {
            match piece {
                Piece::Label(label) => {
                    offsets.insert(*label, at);
                }
                Piece::Code(code) => at += code.instruction.len() as u64,
            }
        }
        let start = self.object.append(self.sections.text, &[])?;
        let mut bytes = Vec::new();
        let mut relocations = Vec::new();
        let mut at = 0u64;
        for piece in &self.pieces {
            let Piece::Code(code) = piece else { continue };
            let mut instruction = code.instruction.clone();
            if let Some(target) = code.target {
                let fixup = instruction.fixups[0];
                let target = *offsets.get(&target).ok_or_else(|| EmitError::Missing(format!("label {target}")))?;
                let distance = target as i64 - (at + instruction.len() as u64) as i64;
                instruction.bytes[fixup.at..fixup.at + 4].copy_from_slice(&(distance as i32).to_le_bytes());
            }
            if let Some((kind, symbol, addend)) = code.relocation {
                let fixup = instruction.fixups[0];
                relocations.push((start + at + fixup.at as u64, kind, symbol, addend));
            }
            at += instruction.len() as u64;
            bytes.extend_from_slice(&instruction.bytes);
        }
        self.object.append(self.sections.text, &bytes)?;
        for (offset, kind, symbol, addend) in relocations {
            self.object.relocate(self.sections.text, Reloc { offset, kind, symbol, addend })?;
        }
        let symbol = self.symbols[&name_hash(self.function.name.as_bytes())];
        self.object.resize(symbol, bytes.len() as u64)?;
        Ok(Emitted { symbol, bytes: bytes.len() })
    }

    /// The symbol of the function itself, defined before its bytes so that a
    /// recursive call can name it.
    fn function_symbol(&mut self, name: u64) -> Done<SymbolIndex> {
        let value = self.object.section(self.sections.text)?.data.len() as u64;
        // A symbol an earlier function named is already in the object, undefined: it
        // is placed here, once, for every reference to find.
        if let Some(index) = self.symbols.get(&name) {
            self.object.place(*index, self.sections.text, value, 0)?;
            return Ok(*index);
        }
        define_symbol(self.object, self.symbols, self.unit, name)?;
        let index = self.symbols[&name];
        self.object.place(index, self.sections.text, value, 0)?;
        Ok(index)
    }
}

impl<'u, 'o> Emitter<'u, 'o> {
    /// One instruction of the IR: its sequence of instructions.
    fn instruction(&mut self, ir: Ir) -> Done<()> {
        // The operations without a type name none; the others name the type of their
        // result or of the value they move.
        let typed =
            matches!(ir.op, Op::Load | Op::Store | Op::Bin | Op::Fbin | Op::Un | Op::Convert | Op::Copy | Op::VaArg);
        if typed {
            Self::supported(&self.ty(ir.ty))?;
        }
        match ir.op {
            Op::Const => {
                let value = ir.bits as i64;
                if i32::try_from(value).is_ok() {
                    self.code(x86::mov(&Operand::qword(ACC), &Operand::imm(value)))?;
                } else {
                    self.fixed(x86::mov_imm64(ACC, value));
                }
                self.store(ir.a, ACC)
            }
            Op::Local => self.local(ir),
            Op::Symbol => {
                if variadic_builtin(ir.bits).is_some() {
                    // The variadic builtins are not functions of the unit: their
                    // address is nothing, and the call to them is written by the emitter.
                    self.fixed(x86::mov(&Operand::qword(ACC), &Operand::imm(0))?);
                    return self.store(ir.a, ACC);
                }
                // A symbol of the unit is named by its name; a static object of a body
                // by its declarator, which another body's object of the same name
                // does not share.
                let (symbol, kind) = if ir.c == NO_REG { self.symbol(ir.bits)? } else { self.body_static(ir.c)? };
                let kind = if kind == SymbolKind::Function { RelocKind::Plt32 } else { RelocKind::Pc32 };
                let lea = x86::lea(ACC, &Address::Rip(0))?;
                self.relocate(lea, kind, symbol, -4);
                self.store(ir.a, ACC)
            }
            Op::String => {
                let (symbol, _) = self.string(ir.bits as u32)?;
                let lea = x86::lea(ACC, &Address::Rip(0))?;
                self.relocate(lea, RelocKind::Pc32, symbol, -4);
                self.store(ir.a, ACC)
            }
            Op::Load => self.load_value(ir, &self.ty(ir.ty)),
            Op::Store => self.store_value(ir, &self.ty(ir.ty)),
            Op::Bin => self.binary(ir, &self.ty(ir.ty)),
            Op::Fbin => self.floating_binary(ir, &self.ty(ir.ty)),
            Op::Cmp => self.compare(ir),
            Op::Checked => self.checked(ir),
            Op::Un => self.unary(ir, &self.ty(ir.ty)),
            Op::Machine => self.machine(ir),
            Op::Convert => self.convert(ir),
            Op::Reinterpret => {
                // The slot's bits as they are: a floating value's four are all the
                // integer sees, the rest of the slot cleared.
                self.load(ACC, ir.b)?;
                if self.ty(ir.from()).size == 4 {
                    self.code(x86::mov(&Operand::dword(ACC), &Operand::dword(ACC)))?;
                }
                self.store(ir.a, ACC)
            }
            Op::Call => self.call(ir),
            Op::Ret => self.return_(ir),
            Op::Br => {
                self.load(ACC, ir.a)?;
                self.fixed(x86::test(&Operand::qword(ACC), &Operand::qword(ACC))?);
                self.branch(Some(Cond::NotZero), ir.label())?;
                self.branch(None, ir.otherwise())
            }
            Op::Jmp => self.branch(None, ir.label()),
            Op::Label => {
                self.label(ir.label());
                Ok(())
            }
            // The address of the object, moved as a pointer is: the record's type
            // says what stands there.
            Op::Object => {
                self.load(ACC, ir.b)?;
                self.store(ir.a, ACC)
            }
            Op::Copy => {
                let ty = self.ty(ir.ty);
                if Self::in_memory(&ty) {
                    let size = self.plan.storage[&ir.b].1;
                    self.copy(ir.a, ir.b, size)
                } else {
                    self.load(ACC, ir.b)?;
                    self.store(ir.a, ACC)
                }
            }
            Op::Memcpy => self.copy(ir.a, ir.b, ir.bits),
            Op::Alloca => self.alloca(ir),
            Op::Free => {
                let index = self.open_allocas.pop().ok_or(EmitError::Missing("an alloca to free".into()))?;
                let saved =
                    self.plan.saved[index].ok_or(EmitError::Missing("the alloca's saved stack pointer".into()))?;
                self.code(x86::mov(&Operand::qword(Reg::Rsp), &self.frame(saved, Size::Qword)))
            }
            Op::Temp => {
                let at = self.plan.storage[&ir.a].0;
                self.address_of(ACC, at)?;
                self.store(ir.a, ACC)
            }
            Op::VaArg => self.va_arg(ir, &self.ty(ir.ty)),
            Op::Asm => Err(EmitError::Unsupported("inline assembly")),
        }
    }

    /// An instruction whose fixup names a symbol: recorded as a relocation.
    fn relocate(&mut self, instruction: Instruction, kind: RelocKind, symbol: SymbolIndex, addend: i64) {
        self.pieces.push(Piece::Code(Code { instruction, target: None, relocation: Some((kind, symbol, addend)) }));
    }

    /// The symbol of the name `ir.bits` names, and its kind.
    fn symbol(&mut self, name: u64) -> Done<(SymbolIndex, SymbolKind)> {
        let kind = self.unit.symbol(name).map(|symbol| symbol.kind).unwrap_or(SymbolKind::Object);
        Ok((self.symbol_index(name)?, kind))
    }

    /// The object's symbol for the unit's static object of the body declarator
    /// `declarator`, defined once.
    fn body_static(&mut self, declarator: u32) -> Done<(SymbolIndex, SymbolKind)> {
        let kind = self.unit.body_static(declarator).map_or(SymbolKind::Object, |symbol| symbol.kind);
        Ok((define_body_static(self.object, self.symbols, self.unit, declarator)?, kind))
    }

    /// `Local`: the address of the binding's place.
    fn local(&mut self, ir: Ir) -> Done<()> {
        let binding = ir.bits as u32;
        if let Some(alloca) = self.plan.alloca.get(&binding).copied() {
            let result = self.function.ir[alloca].a;
            self.load(ACC, result)?;
            return self.store(ir.a, ACC);
        }
        match self.plan.binding[&binding].0 {
            Place::Frame(at) => self.address_of(ACC, at)?,
            Place::Caller(at) => self.code(x86::lea(ACC, &Address::Base(Reg::Rbp, 16 + at)))?,
        };
        self.store(ir.a, ACC)
    }

    /// `va_start` for the list whose address is in the register `list`: the ABI's
    /// `__va_list_tag`.
    fn va_start(&mut self, list: Reg) -> Done<()> {
        let area = self.plan.va_area.ok_or(EmitError::Unsupported("va_start in a function that is not variadic"))?;
        self.code(x86::mov(&Operand::qword(OPERAND), &Operand::qword(list)))?;
        self.code(x86::lea(COUNT, &Address::Base(Reg::Rbp, 16)))?;
        self.code(x86::mov(&Operand::Mem(Mem::at(OPERAND, 8, Size::Qword)), &Operand::qword(COUNT)))?;
        self.address_of(COUNT, area)?;
        self.code(x86::mov(&Operand::Mem(Mem::at(OPERAND, 16, Size::Qword)), &Operand::qword(COUNT)))?;
        self.code(x86::mov(&Operand::dword(COUNT), &Operand::imm(8 * self.plan.named.0 as i64)))?;
        self.code(x86::mov(&Operand::Mem(Mem::at(OPERAND, 0, Size::Dword)), &Operand::dword(COUNT)))?;
        self.code(x86::mov(&Operand::dword(COUNT), &Operand::imm(48 + 16 * self.plan.named.1 as i64)))?;
        self.code(x86::mov(&Operand::Mem(Mem::at(OPERAND, 4, Size::Dword)), &Operand::dword(COUNT)))
    }

    /// `Load`: the value of the type at the address in `ir.b`'s slot.
    fn load_value(&mut self, ir: Ir, ty: &Type) -> Done<()> {
        self.load(ACC, ir.b)?;
        let at = Mem::at(ACC, 0, Self::width(ty));
        if Self::floating(ty) {
            self.code(sse::load(Self::precision(ty), XMM_ACC, &Operand::Mem(at)))?;
            return self.store_float(ir.a, ty);
        }
        let value = Operand::Mem(at);
        let extended = match (Self::width(ty), Self::signed(ty)) {
            (Size::Qword, _) => x86::mov(&Operand::qword(ACC), &value)?,
            (Size::Dword, false) => x86::mov(&Operand::dword(ACC), &value)?,
            (Size::Dword, true) => x86::movsxd(&Operand::qword(ACC), &value)?,
            (Size::Word, true) => x86::movsx(&Operand::qword(ACC), &value, Size::Word)?,
            (Size::Word, false) => x86::movzx(&Operand::qword(ACC), &value, Size::Word)?,
            (Size::Byte, true) => x86::movsx(&Operand::qword(ACC), &value, Size::Byte)?,
            (Size::Byte, false) => x86::movzx(&Operand::qword(ACC), &value, Size::Byte)?,
        };
        self.fixed(extended);
        self.store(ir.a, ACC)
    }

    /// `Store`: the value in `ir.a`'s slot at the address in `ir.b`'s slot.
    fn store_value(&mut self, ir: Ir, ty: &Type) -> Done<()> {
        if Self::floating(ty) {
            self.load_float(ir.a, ty)?;
            self.load(OPERAND, ir.b)?;
            let at = Mem::at(OPERAND, 0, Self::width(ty));
            return self.code(sse::store(Self::precision(ty), XMM_ACC, &at)).map(|_| ());
        }
        self.load(ACC, ir.a)?;
        self.load(OPERAND, ir.b)?;
        let size = Self::width(ty);
        let value = match size {
            Size::Byte => Operand::byte(ACC),
            Size::Word => Operand::word(ACC),
            Size::Dword => Operand::dword(ACC),
            Size::Qword => Operand::qword(ACC),
        };
        self.code(x86::mov(&Operand::Mem(Mem::at(OPERAND, 0, size)), &value))?;
        Ok(())
    }

    /// `Bin`: the integer operation, in 64 bits over the canonical operands, reduced to
    /// the type's width afterwards.
    fn binary(&mut self, ir: Ir, ty: &Type) -> Done<()> {
        self.load(ACC, ir.b)?;
        self.load(OPERAND, ir.c)?;
        let operation = ir.operation().ok_or(EmitError::Missing("a binary operation".into()))?;
        let wide = Operand::qword(ACC);
        let other = Operand::qword(OPERAND);
        match operation {
            Binary::Add => self.code(x86::add(&wide, &other))?,
            Binary::Sub => self.code(x86::sub(&wide, &other))?,
            Binary::BitAnd => self.code(x86::and(&wide, &other))?,
            Binary::BitOr => self.code(x86::or(&wide, &other))?,
            Binary::BitXor => self.code(x86::xor(&wide, &other))?,
            Binary::Mul => self.code(x86::imul(&wide, &other))?,
            Binary::Div | Binary::Rem if Self::signed(ty) => {
                self.fixed(x86::cqo());
                self.code(x86::idiv(&other))?;
                if operation == Binary::Rem {
                    self.code(x86::mov(&wide, &Operand::qword(COUNT)))?;
                }
            }
            Binary::Div | Binary::Rem => {
                self.code(x86::xor(&Operand::qword(COUNT), &Operand::qword(COUNT)))?;
                self.code(x86::div(&other))?;
                if operation == Binary::Rem {
                    self.code(x86::mov(&wide, &Operand::qword(COUNT)))?;
                }
            }
            Binary::Shl | Binary::Shr => {
                // The count is masked to the type's width, as the IR's meaning defines it.
                self.code(x86::mov(&Operand::qword(COUNT), &other))?;
                if ty.size < 8 {
                    self.code(x86::and(&Operand::qword(COUNT), &Operand::imm(ty.size as i64 * 8 - 1)))?;
                }
                let shift = if operation == Binary::Shl {
                    x86::shl(&wide, Count::Cl)
                } else if Self::signed(ty) {
                    x86::sar(&wide, Count::Cl)
                } else {
                    x86::shr(&wide, Count::Cl)
                };
                self.code(shift)?;
            }
            Binary::LogAnd | Binary::LogOr | Binary::Comma => {
                return Err(EmitError::Missing("a logical operation as a binary instruction".into()));
            }
            operation @ (Binary::Less
            | Binary::Greater
            | Binary::LessEq
            | Binary::GreaterEq
            | Binary::Eq
            | Binary::NotEq) => {
                let _ = operation;
                return Err(EmitError::Missing("a comparison as a binary instruction".into()));
            }
        }
        if !Self::in_memory(ty) && ty.kind != TypeKind::Pointer {
            self.canonical(ty)?;
        }
        self.store(ir.a, ACC)
    }

    /// `Fbin`: the floating operation.
    fn floating_binary(&mut self, ir: Ir, ty: &Type) -> Done<()> {
        let precision = Self::precision(ty);
        self.load_float(ir.b, ty)?;
        let at = self.plan.slot[&ir.c];
        let size = if precision == Precision::Single { Size::Dword } else { Size::Qword };
        let operand = self.frame(at, size);
        let operation = ir.operation().ok_or(EmitError::Missing("a floating operation".into()))?;
        self.code(match operation {
            Binary::Add => sse::add(precision, XMM_ACC, &operand),
            Binary::Sub => sse::sub(precision, XMM_ACC, &operand),
            Binary::Mul => sse::mul(precision, XMM_ACC, &operand),
            Binary::Div => sse::div(precision, XMM_ACC, &operand),
            _ => return Err(EmitError::Missing("a floating operation".into())),
        })?;
        self.store_float(ir.a, ty)
    }

    /// `Cmp`: the comparison of `ir.b` with `ir.c` as their type says, 0 or 1 in `int`.
    fn compare(&mut self, ir: Ir) -> Done<()> {
        let ty = self.type_of(ir.b);
        let operation = ir.operation().ok_or(EmitError::Missing("a comparison".into()))?;
        if Self::floating(&ty) {
            self.load_float(ir.b, &ty)?;
            let precision = Self::precision(&ty);
            let at = self.plan.slot[&ir.c];
            let size = if precision == Precision::Single { Size::Dword } else { Size::Qword };
            self.code(sse::compare(precision, false, XMM_ACC, &self.frame(at, size)))?;
            let (first, second) = match operation {
                Binary::Less => (Cond::Carry, Some(Cond::ParityOdd)),
                Binary::LessEq => (Cond::CarryOrZero, Some(Cond::ParityOdd)),
                Binary::Greater => (Cond::Above, None),
                Binary::GreaterEq => (Cond::NoCarry, Some(Cond::ParityOdd)),
                Binary::Eq => (Cond::Zero, Some(Cond::ParityOdd)),
                Binary::NotEq => (Cond::NotZero, Some(Cond::ParityEven)),
                _ => return Err(EmitError::Missing("a comparison".into())),
            };
            self.code(x86::setcc(first, &Operand::byte(ACC)))?;
            if let Some(second) = second {
                self.code(x86::setcc(second, &Operand::byte(OPERAND)))?;
                if operation == Binary::NotEq {
                    self.code(x86::or(&Operand::dword(ACC), &Operand::dword(OPERAND)))?;
                } else {
                    self.code(x86::and(&Operand::dword(ACC), &Operand::dword(OPERAND)))?;
                }
            }
            self.code(x86::movzx(&Operand::qword(ACC), &Operand::byte(ACC), Size::Byte))?;
            return self.store(ir.a, ACC);
        }
        self.load(ACC, ir.b)?;
        self.code(x86::cmp(&Operand::qword(ACC), &self.slot(ir.c)))?;
        let cond = match (operation, Self::signed(&ty)) {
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
            _ => return Err(EmitError::Missing("a comparison".into())),
        };
        self.code(x86::setcc(cond, &Operand::byte(ACC)))?;
        self.code(x86::movzx(&Operand::qword(ACC), &Operand::byte(ACC), Size::Byte))?;
        self.store(ir.a, ACC)
    }

    /// `Checked`: whether the operation on `b` and `c` overflows the type `ty`. At
    /// eight bytes the operation's own flag says — the overflow's for a signed type,
    /// the carry's for an unsigned one, which the unsigned multiplication sets when
    /// its high half is not zero. Below eight bytes the wide operation cannot
    /// overflow, and the type's overflow is the wide result's difference from its
    /// own truncation to the width, extended back as the type reads it.
    fn checked(&mut self, ir: Ir) -> Done<()> {
        let ty = self.type_of(ir.b);
        let operation = ir.operation().ok_or(EmitError::Missing("a checked operation".into()))?;
        self.load(ACC, ir.b)?;
        self.load(OPERAND, ir.c)?;
        let wide = Operand::qword(ACC);
        let other = Operand::qword(OPERAND);
        let signed = Self::signed(&ty);
        let arithmetic = match operation {
            Binary::Add => x86::add(&wide, &other),
            Binary::Sub => x86::sub(&wide, &other),
            Binary::Mul if signed => x86::imul(&wide, &other),
            Binary::Mul => x86::mul(&other),
            _ => return Err(EmitError::Missing("a checked operation".into())),
        };
        self.code(arithmetic)?;
        if ty.size == 8 {
            let cond = if signed { Cond::Overflow } else { Cond::Carry };
            self.code(x86::setcc(cond, &Operand::byte(ACC)))?;
        } else {
            // The operand's register is free once the operation has read it.
            self.code(x86::mov(&other, &wide))?;
            self.canonical(&ty)?;
            self.code(x86::cmp(&wide, &other))?;
            self.code(x86::setcc(Cond::NotZero, &Operand::byte(ACC)))?;
        }
        self.code(x86::movzx(&Operand::qword(ACC), &Operand::byte(ACC), Size::Byte))?;
        self.store(ir.a, ACC)
    }

    /// `Un`: the negation, the logical not or the bitwise complement.
    fn unary(&mut self, ir: Ir, ty: &Type) -> Done<()> {
        match unary_of(ir) {
            Unary::Minus if Self::floating(ty) => {
                // The sign bit flipped, as `-x` is for a floating value, `-0.0` included.
                self.load_float(ir.b, ty)?;
                let mask = if ty.kind == TypeKind::Float { 0x8000_0000u64 } else { 0x8000_0000_0000_0000 };
                self.fixed(x86::mov_imm64(ACC, mask as i64));
                let size = if ty.kind == TypeKind::Float { Size::Dword } else { Size::Qword };
                self.code(sse::int_to_xmm(XMM_OPERAND, &Operand::sized(ACC, size), size))?;
                self.code(sse::xor(Self::precision(ty), XMM_ACC, &Operand::Xmm(XMM_OPERAND)))?;
                self.store_float(ir.a, ty)
            }
            Unary::Minus => {
                self.load(ACC, ir.b)?;
                self.code(x86::neg(&Operand::qword(ACC)))?;
                self.canonical(ty)?;
                self.store(ir.a, ACC)
            }
            Unary::Not => {
                // The operand's truth: 0 or 1, of the operand's own type.
                let operand = self.type_of(ir.b);
                self.load(ACC, ir.b)?;
                let size = if operand.kind == TypeKind::Float { Size::Dword } else { Size::Qword };
                self.code(x86::test(&Operand::sized(ACC, size), &Operand::sized(ACC, size)))?;
                self.code(x86::setcc(Cond::Zero, &Operand::byte(ACC)))?;
                self.code(x86::movzx(&Operand::qword(ACC), &Operand::byte(ACC), Size::Byte))?;
                self.store(ir.a, ACC)
            }
            Unary::BitNot => {
                self.load(ACC, ir.b)?;
                self.code(x86::not(&Operand::qword(ACC)))?;
                self.canonical(ty)?;
                self.store(ir.a, ACC)
            }
            _ => Err(EmitError::Missing("a unary operation".into())),
        }
    }

    /// `Convert`: the value of the type `from` as a value of the type `to`.
    fn convert(&mut self, ir: Ir) -> Done<()> {
        let from = self.ty(ir.from());
        let to = self.ty(ir.ty);
        Self::supported(&from)?;
        self.load(ACC, ir.b)?;
        match (Self::floating(&from), Self::floating(&to)) {
            (false, false) => {
                if to.kind == TypeKind::Bool {
                    // The integer bits nonzero, or for a floating source the truncated value.
                    self.code(x86::test(&Operand::qword(ACC), &Operand::qword(ACC)))?;
                    self.code(x86::setcc(Cond::NotZero, &Operand::byte(ACC)))?;
                    self.code(x86::movzx(&Operand::qword(ACC), &Operand::byte(ACC), Size::Byte))?;
                    return self.store(ir.a, ACC);
                }
                self.canonical(&to)?;
                self.store(ir.a, ACC)
            }
            (true, false) => {
                self.load_float(ir.b, &from)?;
                if to.size == 8 && !Self::signed(&to) {
                    self.float_to_unsigned()?;
                } else {
                    let truncated = match to.kind {
                        TypeKind::Bool => {
                            // The truncated value's truth.
                            self.code(sse::float_to_int(
                                Self::precision(&from),
                                true,
                                &Operand::qword(ACC),
                                &Operand::Xmm(XMM_ACC),
                                Size::Qword,
                            ))?;
                            self.code(x86::test(&Operand::qword(ACC), &Operand::qword(ACC)))?;
                            self.code(x86::setcc(Cond::NotZero, &Operand::byte(ACC)))?;
                            self.code(x86::movzx(&Operand::qword(ACC), &Operand::byte(ACC), Size::Byte))?;
                            return self.store(ir.a, ACC);
                        }
                        _ => sse::float_to_int(
                            Self::precision(&from),
                            true,
                            &Operand::qword(ACC),
                            &Operand::Xmm(XMM_ACC),
                            Size::Qword,
                        ),
                    };
                    self.code(truncated)?;
                }
                if to.kind != TypeKind::Bool {
                    self.canonical(&to)?;
                }
                self.store(ir.a, ACC)
            }
            (false, true) => {
                if from.size == 8 && !Self::signed(&from) {
                    self.unsigned_to_float(to)?;
                } else {
                    self.code(sse::int_to_float(Self::precision(&to), XMM_ACC, &Operand::qword(ACC), Size::Qword))?;
                }
                self.store_float(ir.a, &to)
            }
            (true, true) => {
                self.load_float(ir.b, &from)?;
                self.code(sse::convert(Self::precision(&to), XMM_ACC, &Operand::Xmm(XMM_ACC)))?;
                self.store_float(ir.a, &to)
            }
        }
    }

    /// The unsigned 64-bit value in `ACC` as the floating value in `XMM_ACC`: the
    /// value halved with its low bit kept, converted signed, and doubled — the way
    /// GCC converts, exact to the floating format's precision.
    fn unsigned_to_float(&mut self, to: Type) -> Done<()> {
        let precision = Self::precision(&to);
        let done = self.own_label();
        let half = self.own_label();
        self.fixed(x86::test(&Operand::qword(ACC), &Operand::qword(ACC))?);
        // Negative as a signed word, that is 2^63 or more: halved below.
        self.branch(Some(Cond::Sign), half)?;
        // Below 2^63: converted as the signed word it also is.
        self.code(sse::int_to_float(precision, XMM_ACC, &Operand::qword(ACC), Size::Qword))?;
        self.branch(None, done)?;
        self.label(half);
        self.code(x86::mov(&Operand::qword(OPERAND), &Operand::qword(ACC)))?;
        self.code(x86::shr(&Operand::qword(OPERAND), Count::One))?;
        self.code(x86::and(&Operand::dword(ACC), &Operand::imm(1)))?;
        self.code(x86::or(&Operand::qword(ACC), &Operand::qword(OPERAND)))?;
        self.code(sse::int_to_float(precision, XMM_ACC, &Operand::qword(ACC), Size::Qword))?;
        self.code(sse::add(precision, XMM_ACC, &Operand::Xmm(XMM_ACC)))?;
        self.label(done);
        Ok(())
    }

    /// The floating value in `XMM_ACC` truncated to the unsigned 64-bit value in
    /// `ACC`: below 2^63 directly, otherwise 2^63 subtracted, converted and added back.
    fn float_to_unsigned(&mut self) -> Done<()> {
        let done = self.own_label();
        let big = self.own_label();
        self.fixed(x86::mov_imm64(OPERAND, 0x43e0_0000_0000_0000u64 as i64));
        self.code(sse::int_to_xmm(XMM_OPERAND, &Operand::qword(OPERAND), Size::Qword))?;
        self.code(sse::compare(Precision::Double, false, XMM_ACC, &Operand::Xmm(XMM_OPERAND)))?;
        self.branch(Some(Cond::NoCarry), big)?;
        self.code(sse::float_to_int(
            Precision::Double,
            true,
            &Operand::qword(ACC),
            &Operand::Xmm(XMM_ACC),
            Size::Qword,
        ))?;
        self.branch(None, done)?;
        self.label(big);
        self.code(sse::sub(Precision::Double, XMM_ACC, &Operand::Xmm(XMM_OPERAND)))?;
        self.code(sse::float_to_int(
            Precision::Double,
            true,
            &Operand::qword(ACC),
            &Operand::Xmm(XMM_ACC),
            Size::Qword,
        ))?;
        self.fixed(x86::mov_imm64(OPERAND, i64::MIN));
        self.code(x86::xor(&Operand::qword(ACC), &Operand::qword(OPERAND)))?;
        self.label(done);
        Ok(())
    }

    /// Copies `bytes` from the address in `from`'s slot to the address in `to`'s slot.
    fn copy(&mut self, to: VReg, from: VReg, bytes: u64) -> Done<()> {
        self.load(Reg::Rdi, to)?;
        self.load(Reg::Rsi, from)?;
        self.code(x86::mov(&Operand::qword(OPERAND), &Operand::imm(bytes as i64)))?;
        self.fixed(x86::repeat_move_byte());
        Ok(())
    }

    /// `Alloca`: storage taken from the stack for the block, its address the result and
    /// the binding's place.
    fn alloca(&mut self, ir: Ir) -> Done<()> {
        let index = self
            .function
            .ir
            .iter()
            .position(|record| record.op == Op::Alloca && record.a == ir.a)
            .ok_or(EmitError::Missing("the alloca's instruction".into()))?;
        let saved = self.plan.saved[index].ok_or(EmitError::Missing("the alloca's saved stack pointer".into()))?;
        self.open_allocas.push(index);
        self.load(ACC, ir.b)?;
        self.code(x86::add(&Operand::qword(ACC), &Operand::imm(15)))?;
        self.code(x86::and(&Operand::qword(ACC), &Operand::imm(-16)))?;
        self.code(x86::mov(&self.frame(saved, Size::Qword), &Operand::qword(Reg::Rsp)))?;
        self.code(x86::sub(&Operand::qword(Reg::Rsp), &Operand::qword(ACC)))?;
        self.code(x86::mov(&self.slot(ir.a), &Operand::qword(Reg::Rsp)))
    }

    /// `Machine`: a builtin's operation on the operand `ir.b`, of the result's type
    /// `ir.ty` and the operand's own width, or a trap. The operand is in its canonical
    /// form, zero-extended above its width for an unsigned type, so the 64-bit
    /// operations read the width's bits alone.
    fn machine(&mut self, ir: Ir) -> Done<()> {
        use hearth_abi::ir::Machine;
        let Some(op) = Machine::from_bits(ir.bits) else {
            return Err(EmitError::Missing(format!("a machine operation {}", ir.bits)));
        };
        // A trap and a fence take no operand: nothing is read before the match.
        if let Machine::Trap = op {
            return self.code(Ok(x86::ud2()));
        }
        if let Machine::Fence = op {
            return self.code(Ok(x86::mfence()));
        }
        let operand = self.type_of(ir.b);
        let bits = operand.size * 8;
        let ty = self.ty(ir.ty);
        let q = |reg: Reg| Operand::qword(reg);
        match op {
            // Handled above: neither reads an operand.
            Machine::Trap | Machine::Fence => Ok(()),
            Machine::Fabs => {
                // The sign bit cleared.
                self.load_float(ir.b, &operand)?;
                let mask = if operand.kind == TypeKind::Float { 0x7fff_ffffu64 } else { 0x7fff_ffff_ffff_ffff };
                self.fixed(x86::mov_imm64(ACC, mask as i64));
                let size = if operand.kind == TypeKind::Float { Size::Dword } else { Size::Qword };
                self.code(sse::int_to_xmm(XMM_OPERAND, &Operand::sized(ACC, size), size))?;
                self.code(sse::and(Self::precision(&operand), XMM_ACC, &Operand::Xmm(XMM_OPERAND)))?;
                self.store_float(ir.a, &operand)
            }
            Machine::Bswap => {
                self.load(ACC, ir.b)?;
                if operand.size == 2 {
                    // A rotate of the low half by eight; the bits above are zero.
                    self.code(x86::rol(&Operand::word(ACC), Count::Immediate(8)))?;
                    // A zero extension into a 32-bit register clears the upper half too.
                    self.code(x86::movzx(&Operand::dword(ACC), &Operand::word(ACC), Size::Word))?;
                } else if operand.size == 4 {
                    self.code(x86::bswap(&Operand::dword(ACC)))?;
                    // A 32-bit move into its own register clears the upper half.
                    self.code(x86::mov(&Operand::dword(ACC), &Operand::dword(ACC)))?;
                } else {
                    self.code(x86::bswap(&q(ACC)))?;
                }
                self.store(ir.a, ACC)
            }
            Machine::Clz | Machine::Ctz | Machine::Ffs => {
                // `bsr` or `bsf` of the operand, adjusted; of zero, where the
                // instructions' results are undefined, the operand's width for a count
                // and 0 for the first set bit.
                self.load(ACC, ir.b)?;
                self.code(x86::test(&q(ACC), &q(ACC)))?;
                let (zero, done) = (self.own_label(), self.own_label());
                self.branch(Some(Cond::Zero), zero)?;
                if op == Machine::Clz {
                    self.code(x86::bsr(&q(ACC), &q(ACC)))?;
                    self.code(x86::xor(&q(ACC), &Operand::imm((bits - 1) as i64)))?;
                } else {
                    self.code(x86::bsf(&q(ACC), &q(ACC)))?;
                    if op == Machine::Ffs {
                        self.code(x86::add(&q(ACC), &Operand::imm(1)))?;
                    }
                }
                self.branch(None, done)?;
                self.label(zero);
                let of_zero = if op == Machine::Ffs { 0 } else { bits as i64 };
                self.fixed(x86::mov_imm64(ACC, of_zero));
                self.label(done);
                self.store(ir.a, ACC)
            }
            Machine::Popcount | Machine::Parity => {
                // The population count by folds: the ones of each pair into two bits,
                // of each nibble into four, of each byte into eight; the sum of the
                // bytes then sits in the top byte.
                self.load(ACC, ir.b)?;
                self.code(x86::mov(&q(OPERAND), &q(ACC)))?;
                self.code(x86::shift(5, &q(OPERAND), Count::Immediate(1)))?;
                self.fixed(x86::mov_imm64(COUNT, 0x5555_5555_5555_5555u64 as i64));
                self.code(x86::and(&q(OPERAND), &q(COUNT)))?;
                self.code(x86::sub(&q(ACC), &q(OPERAND)))?;
                self.code(x86::mov(&q(OPERAND), &q(ACC)))?;
                self.fixed(x86::mov_imm64(COUNT, 0x3333_3333_3333_3333u64 as i64));
                self.code(x86::and(&q(OPERAND), &q(COUNT)))?;
                self.code(x86::shift(5, &q(ACC), Count::Immediate(2)))?;
                self.code(x86::and(&q(ACC), &q(COUNT)))?;
                self.code(x86::add(&q(ACC), &q(OPERAND)))?;
                self.code(x86::mov(&q(OPERAND), &q(ACC)))?;
                self.code(x86::shift(5, &q(OPERAND), Count::Immediate(4)))?;
                self.code(x86::add(&q(ACC), &q(OPERAND)))?;
                self.fixed(x86::mov_imm64(COUNT, 0x0f0f_0f0f_0f0f_0f0fu64 as i64));
                self.code(x86::and(&q(ACC), &q(COUNT)))?;
                self.fixed(x86::mov_imm64(COUNT, 0x0101_0101_0101_0101u64 as i64));
                self.code(x86::mov(&q(OPERAND), &q(COUNT)))?;
                self.code(x86::imul(&q(ACC), &q(OPERAND)))?;
                self.code(x86::shift(5, &q(ACC), Count::Immediate(56)))?;
                if op == Machine::Parity {
                    self.code(x86::and(&q(ACC), &Operand::imm(1)))?;
                }
                self.canonical(&ty)?;
                self.store(ir.a, ACC)
            }
            Machine::Abs => {
                // The sign bit extended over the register: the value xor it, less it.
                self.load(ACC, ir.b)?;
                self.code(x86::mov(&q(OPERAND), &q(ACC)))?;
                self.code(x86::shift(7, &q(OPERAND), Count::Immediate(63)))?;
                self.code(x86::xor(&q(ACC), &q(OPERAND)))?;
                self.code(x86::sub(&q(ACC), &q(OPERAND)))?;
                self.canonical(&ty)?;
                self.store(ir.a, ACC)
            }
        }
    }

    /// `VaArg`: the next argument of the type from the list at `ir.b`'s slot.
    fn va_arg(&mut self, ir: Ir, ty: &Type) -> Done<()> {
        if Self::in_memory(ty) {
            return Err(EmitError::Unsupported("va_arg of a structure, a union or an array"));
        }
        // The list may be the function's own or a parameter's, as `vprintf`'s is: the
        // tag's fields address the arguments wherever the list was opened.
        let precision = Self::precision(ty);
        let floating = Self::floating(ty);
        let (overflow, done) = (self.own_label(), self.own_label());
        self.load(ACC, ir.b)?;
        if floating {
            self.code(x86::mov(&Operand::dword(COUNT), &Operand::Mem(Mem::at(ACC, 4, Size::Dword))))?;
            self.code(x86::cmp(&Operand::dword(COUNT), &Operand::imm(176)))?;
            self.branch(Some(Cond::NoCarry), overflow)?;
            self.code(x86::mov(&Operand::qword(OPERAND), &Operand::Mem(Mem::at(ACC, 16, Size::Qword))))?;
            self.code(x86::add(&Operand::dword(COUNT), &Operand::imm(16)))?;
            self.code(x86::mov(&Operand::Mem(Mem::at(ACC, 4, Size::Dword)), &Operand::dword(COUNT)))?;
            self.code(sse::load(
                precision,
                XMM_ACC,
                &Operand::Mem(Mem::indexed(OPERAND, COUNT, 1, -16, Self::width(ty))),
            ))?;
            self.branch(None, done)?;
        } else {
            self.code(x86::mov(&Operand::dword(COUNT), &Operand::Mem(Mem::at(ACC, 0, Size::Dword))))?;
            self.code(x86::cmp(&Operand::dword(COUNT), &Operand::imm(48)))?;
            self.branch(Some(Cond::NoCarry), overflow)?;
            self.code(x86::mov(&Operand::qword(OPERAND), &Operand::Mem(Mem::at(ACC, 16, Size::Qword))))?;
            self.code(x86::add(&Operand::dword(COUNT), &Operand::imm(8)))?;
            self.code(x86::mov(&Operand::Mem(Mem::at(ACC, 0, Size::Dword)), &Operand::dword(COUNT)))?;
            self.code(x86::mov(&Operand::qword(ACC), &Operand::Mem(Mem::indexed(OPERAND, COUNT, 1, -8, Size::Qword))))?;
            self.branch(None, done)?;
        }
        self.label(overflow);
        self.code(x86::mov(&Operand::qword(OPERAND), &Operand::Mem(Mem::at(ACC, 8, Size::Qword))))?;
        self.code(x86::add(&Operand::qword(OPERAND), &Operand::imm(8)))?;
        self.code(x86::mov(&Operand::Mem(Mem::at(ACC, 8, Size::Qword)), &Operand::qword(OPERAND)))?;
        if floating {
            self.code(sse::load(precision, XMM_ACC, &Operand::Mem(Mem::at(OPERAND, -8, Self::width(ty)))))?;
        } else {
            self.code(x86::mov(&Operand::qword(ACC), &Operand::Mem(Mem::at(OPERAND, -8, Size::Qword))))?;
        }
        self.label(done);
        if floating {
            self.store_float(ir.a, ty)
        } else {
            self.canonical(ty)?;
            self.store(ir.a, ACC)
        }
    }

    /// `Ret`: the value on its way by the ABI's rules, then the epilogue.
    fn return_(&mut self, ir: Ir) -> Done<()> {
        if ir.a == NO_REG {
            return self.branch(None, self.epilogue);
        }
        let ty = self.ty(ir.ty);
        match abi::classify(self.unit, ir.ty) {
            Passing::Memory => {
                // The bytes copied to the hidden pointer, which is also the return value.
                self.load_frame(
                    Reg::Rdi,
                    self.plan.hidden.ok_or(EmitError::Missing("the hidden return pointer".into()))?,
                )?;
                self.load(Reg::Rsi, ir.a)?;
                self.code(x86::mov(&Operand::qword(OPERAND), &Operand::imm(ty.size as i64)))?;
                self.code(x86::mov(&Operand::qword(Reg::Rax), &Operand::qword(Reg::Rdi)))?;
                self.fixed(x86::repeat_move_byte());
            }
            Passing::Registers { eightbytes, count } => {
                if Self::in_memory(&ty) {
                    self.load(OPERAND, ir.a)?;
                    let mut integer = 0usize;
                    let mut sse = 0usize;
                    for (part, class) in eightbytes.iter().enumerate().take(count) {
                        let at = Mem::at(OPERAND, 8 * part as i32, Size::Qword);
                        match class {
                            Class::Integer => {
                                let target = if integer == 0 { Reg::Rax } else { Reg::Rdx };
                                integer += 1;
                                self.code(x86::mov(&Operand::qword(target), &Operand::Mem(at)))?;
                            }
                            Class::Sse => {
                                self.code(sse::int_to_xmm(SSE_ARGUMENTS[sse], &Operand::Mem(at), Size::Qword))?;
                                sse += 1;
                            }
                        }
                    }
                } else if Self::floating(&ty) {
                    self.load_float(ir.a, &ty)?;
                } else {
                    self.load(ACC, ir.a)?;
                }
            }
        }
        self.branch(None, self.epilogue)
    }

    /// The registers each argument of the call takes, and the arguments that go on
    /// the stack: an argument that wants a register the earlier ones have taken goes
    /// wholly to the stack, as the ABI says, with the hidden pointer of a return in
    /// memory counting as the first integer argument.
    fn argument_places(&self, ir: Ir) -> (Vec<Placed>, Vec<usize>) {
        let returns = abi::classify(self.unit, ir.ty);
        let arguments = self.arguments(ir.c);
        let mut integer = usize::from(returns == Passing::Memory);
        let mut sse = 0usize;
        let mut stack = Vec::new();
        let mut places = Vec::new();
        for argument in &arguments {
            let mut registers = [(None, None), (None, None)];
            // An object in memory at the address the record yields is passed by its
            // bytes, classified as its type; a pointer is one eightbyte of the integer
            // class.
            let defined = self.defined[argument.value as usize];
            let object = self.ty(defined.ty);
            let passing = if Self::is_address(defined) && !Self::in_memory(&object) {
                Passing::Registers { eightbytes: [Class::Integer; 2], count: 1 }
            } else {
                abi::classify(self.unit, defined.ty)
            };
            if let Passing::Registers { eightbytes, count } = passing {
                let needed = |class| eightbytes.iter().take(count).filter(|c| **c == class).count();
                if integer + needed(Class::Integer) <= INTEGER_ARGUMENTS.len()
                    && sse + needed(Class::Sse) <= SSE_ARGUMENTS.len()
                {
                    for (part, class) in eightbytes.iter().enumerate().take(count) {
                        match class {
                            Class::Integer => {
                                registers[part].0 = Some(INTEGER_ARGUMENTS[integer]);
                                integer += 1;
                            }
                            Class::Sse => {
                                registers[part].1 = Some(SSE_ARGUMENTS[sse]);
                                sse += 1;
                            }
                        }
                    }
                    places.push(registers);
                    continue;
                }
            }
            stack.push(places.len());
            places.push(registers);
        }
        (places, stack)
    }

    /// `Call`: the arguments in the ABI's registers and stack, the call, the result.
    fn call(&mut self, ir: Ir) -> Done<()> {
        // The variadic builtins are the emitter's own: `va_start` writes the list,
        // `va_end` is nothing, `va_copy` copies the list.
        let callee = self.callee(ir.b);
        if callee.op == Op::Symbol {
            let arguments = self.arguments(ir.c);
            match variadic_builtin(callee.bits) {
                Some(0) => {
                    let list = arguments.first().ok_or(EmitError::Missing("va_start's list".into()))?.value;
                    self.load(ACC, list)?;
                    return self.va_start(ACC);
                }
                Some(1) => return Ok(()),
                Some(2) => {
                    let (to, from) = (
                        arguments.first().ok_or(EmitError::Missing("va_copy's destination".into()))?.value,
                        arguments.get(1).ok_or(EmitError::Missing("va_copy's source".into()))?.value,
                    );
                    return self.copy(to, from, 24);
                }
                _ => {}
            }
        }
        let returns = abi::classify(self.unit, ir.ty);
        let arguments = self.arguments(ir.c);
        let types = arguments.iter().map(|argument| self.type_of(argument.value)).collect::<Vec<_>>();
        for ty in &types {
            Self::supported(ty)?;
        }
        let (places, stack) = self.argument_places(ir);
        // The arguments in memory first: copied to the outgoing area at `rsp`, before
        // any register is set, as the copy uses registers.
        let mut offset = 0i32;
        for index in &stack {
            let ty = self.type_of(arguments[*index].value);
            let size = ty.size.div_ceil(8) * 8;
            if Self::in_memory(&ty) {
                self.code(x86::lea(Reg::Rdi, &Address::Base(Reg::Rsp, offset)))?;
                self.load(Reg::Rsi, arguments[*index].value)?;
                self.code(x86::mov(&Operand::qword(OPERAND), &Operand::imm(ty.size as i64)))?;
                self.fixed(x86::repeat_move_byte());
            } else {
                // A scalar that ran out of registers: its value in the area's eight bytes.
                self.load(ACC, arguments[*index].value)?;
                self.code(x86::mov(&Operand::Mem(Mem::at(Reg::Rsp, offset, Size::Qword)), &Operand::qword(ACC)))?;
            }
            offset += size as i32;
        }
        if returns == Passing::Memory {
            self.load(INTEGER_ARGUMENTS[0], ir.a)?;
        }
        for (index, registers) in places.iter().enumerate() {
            let value = arguments[index].value;
            let ty = &types[index];
            for (part, (integer, sse)) in registers.iter().enumerate() {
                if let Some(target) = integer {
                    if Self::in_memory(ty) {
                        self.load(ACC, value)?;
                        self.code(x86::mov(
                            &Operand::qword(*target),
                            &Operand::Mem(Mem::at(ACC, 8 * part as i32, Size::Qword)),
                        ))?;
                    } else {
                        self.load(*target, value)?;
                    }
                }
                if let Some(target) = sse {
                    if Self::floating(ty) {
                        let at = self.plan.slot[&value];
                        let size = Self::width(ty);
                        self.code(sse::load(Self::precision(ty), *target, &self.frame(at, size)))?;
                    } else {
                        self.load(ACC, value)?;
                        self.code(sse::int_to_xmm(
                            *target,
                            &Operand::Mem(Mem::at(ACC, 8 * part as i32, Size::Qword)),
                            Size::Qword,
                        ))?;
                    }
                }
            }
        }
        if ir.bits == 1 {
            let sse = places.iter().flatten().filter(|(_, xmm)| xmm.is_some()).count();
            self.code(x86::mov(&Operand::dword(ACC), &Operand::imm(sse as i64)))?;
        }
        // The call: to the symbol the callee names, or through its address.
        let callee = self.callee(ir.b);
        if callee.op == Op::Symbol {
            let (symbol, _) = self.symbol(callee.bits)?;
            let call = x86::call()?;
            self.relocate(call, RelocKind::Plt32, symbol, -4);
        } else {
            self.load(ACC, ir.b)?;
            self.code(x86::call_indirect(&Operand::qword(ACC)))?;
        }
        // The result: in the registers the ABI gives it, or written through the hidden
        // pointer by the callee.
        match returns {
            Passing::Memory => Ok(()),
            Passing::Registers { eightbytes, count } => {
                if Self::in_memory(&self.ty(ir.ty)) {
                    self.load(OPERAND, ir.a)?;
                    let mut integer = 0usize;
                    let mut sse = 0usize;
                    for (part, class) in eightbytes.iter().enumerate().take(count) {
                        let at = Mem::at(OPERAND, 8 * part as i32, Size::Qword);
                        match class {
                            Class::Integer => {
                                let source = if integer == 0 { Reg::Rax } else { Reg::Rdx };
                                integer += 1;
                                self.code(x86::mov(&Operand::Mem(at), &Operand::qword(source)))?;
                            }
                            Class::Sse => {
                                self.code(sse::xmm_to_int(&Operand::Mem(at), SSE_ARGUMENTS[sse], Size::Qword))?;
                                sse += 1;
                            }
                        }
                    }
                } else if Self::floating(&self.ty(ir.ty)) {
                    self.store_float(ir.a, &self.ty(ir.ty))?;
                } else {
                    self.canonical(&self.ty(ir.ty))?;
                    self.store(ir.a, ACC)?;
                }
                Ok(())
            }
        }
    }
}

/// An object of static storage duration the unit defines, with its initializer's
/// image, as the initializer pass wrote it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Static<'a> {
    /// The object's name in the unit, for the error messages: the spelling its
    /// expressions name it by. Its symbol is [`Unit::symbol`]'s of that name for an
    /// object of the unit, and for an object of a function body the private name the
    /// object file gives it, which [`Unit::body_static`] spells.
    pub name: &'a str,
    /// The init-declarator of an object a function body declares, or
    /// [`NO_DECLARATOR`] for an object of the unit.
    pub declarator: u32,
    /// The object's type, for its alignment and its size when it has no image.
    pub ty: TypeId,
    /// The initializer's bytes; [`None`] for an object without an initializer, which
    /// takes its place in `.bss`.
    pub image: Option<&'a [u8]>,
    /// The addresses in the image: the word at `offset` holds the target's address plus
    /// the addend.
    pub relocations: &'a [StaticRelocation<'a>],
}

/// An address a static object's image holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticRelocation<'a> {
    pub offset: u64,
    pub target: StaticTarget<'a>,
    pub addend: i64,
}

/// What a static object's image holds the address of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StaticTarget<'a> {
    /// The unit's symbol of the name `name`, by the hash of its spelling.
    Symbol(u64),
    /// A string constant's bytes, which the emitter places in `.rodata`.
    String(&'a [u8]),
}

impl<'o> Codegen<'o> {
    /// Emits a static object: its image in `.data` with its relocations, or its size
    /// in `.bss`, and its symbol.
    pub fn static_object(&mut self, unit: &dyn Unit, object: &Static<'_>) -> Done<Emitted> {
        let ty = unit.ty(object.ty);
        // The unit's object is known by its name, a body's by its declarator.
        let (key, index) = if object.declarator == NO_DECLARATOR {
            let name = name_hash(object.name.as_bytes());
            let Some(symbol) = unit.symbol(name) else {
                return Err(EmitError::Missing(format!("the symbol {name:#x} of {}", object.name)));
            };
            (name, symbol)
        } else {
            let Some(symbol) = unit.body_static(object.declarator) else {
                return Err(EmitError::Missing(format!("the symbol of the body's object {}", object.name)));
            };
            (name_hash(symbol.name), symbol)
        };
        let (section, start, size) = match object.image {
            Some(image) => {
                let section = self.data_section();
                self.object.align(section, ty.align.into())?;
                let start = self.object.append(section, image)?;
                (section, start, image.len() as u64)
            }
            None => {
                let section = self.bss_section();
                self.object.align(section, ty.align.into())?;
                let start = self.object.append(section, &vec![0; ty.size as usize])?;
                (section, start, ty.size)
            }
        };
        for relocation in object.relocations {
            let (symbol, _) = self.static_target(unit, &relocation.target)?;
            self.object.relocate(
                section,
                Reloc { offset: start + relocation.offset, kind: RelocKind::Abs64, symbol, addend: relocation.addend },
            )?;
        }
        // The symbol is the unit's — the spelling the unit gives it, a body's object's
        // private name among them, its binding (local for a `static` object) — placed
        // where the bytes are: a reference that came first defined it undefined, and
        // finds it placed.
        let index = define_as(self.object, &mut self.symbols, key, index)?;
        self.object.place(index, section, start, size)?;
        Ok(Emitted { symbol: index, bytes: size as usize })
    }

    /// The object's symbol for a target of a static image, with a string placed.
    fn static_target(&mut self, unit: &dyn Unit, target: &StaticTarget<'_>) -> Done<(SymbolIndex, SymbolKind)> {
        match target {
            StaticTarget::Symbol(name) => {
                let kind = unit.symbol(*name).map(|symbol| symbol.kind).unwrap_or(SymbolKind::Object);
                Ok((define_symbol(self.object, &mut self.symbols, unit, *name)?, kind))
            }
            StaticTarget::String(bytes) => {
                let key = self.strings.len() as u32 + 1_000_000_000;
                let existing = self.strings.get(&key).copied();
                let symbol = match existing {
                    Some(symbol) => symbol,
                    None => {
                        let at = self.object.append(self.sections.rodata, bytes)?;
                        let symbol = self.object.define(hearth_elf::Symbol {
                            name: format!(".LC{key}"),
                            binding: Binding::Local,
                            kind: ObjectKind::Object,
                            section: Some(self.sections.rodata),
                            value: at,
                            size: bytes.len() as u64,
                        })?;
                        self.strings.insert(key, symbol);
                        symbol
                    }
                };
                Ok((symbol, SymbolKind::Object))
            }
        }
    }

    fn data_section(&mut self) -> SectionIndex {
        self.named_section(".data", hearth_elf::SectionKind::Data, 8)
    }

    fn bss_section(&mut self) -> SectionIndex {
        self.named_section(".bss", hearth_elf::SectionKind::ZeroInit, 8)
    }

    fn named_section(&mut self, name: &str, kind: hearth_elf::SectionKind, alignment: u64) -> SectionIndex {
        match self.object.section_index(name) {
            Some(index) => index,
            None => self.object.add_section(Section { name: name.into(), kind, alignment, data: Vec::new() }),
        }
    }
}
