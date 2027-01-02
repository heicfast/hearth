//! The IR a body lowers to means what GCC compiles the body to: each program's function
//! is lowered and run by an interpreter of the IR, and compiled by GCC at `-O0` and
//! run; the two results are one. The interpreter is the test's, not the compiler's: it
//! holds every object in one memory and every value in a register of the record's type,
//! as the emitter will.

#[allow(dead_code)]
mod common;

use std::collections::HashMap;

use common::programs::PROGRAMS;
use hearth_abi::bind::Tables;
use hearth_abi::expr::{Binary, Unary};
use hearth_abi::ir::{Ir, NO_REG, Op};
use hearth_abi::pp::expand::PpToken;
use hearth_abi::types::{NO_TYPE, Type, TypeId, TypeKind};
use hearth_frontend::bind::bind;
use hearth_frontend::declare::{Unit, read};
use hearth_frontend::pp::{self, MemoryHeaders};

/// The unit of `source`, read, bound, with the body of its function `which` typed and
/// lowered.
fn lowered(source: &'static str, which: usize) -> (Unit<'static>, Vec<Ir>, u32) {
    let mut files = HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    let (expansion, walk) = pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .expect("the unit preprocesses");
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [PpToken] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let index = hearth_frontend::index::model(tokens);
    assert_eq!(index.status, 0, "{}", source);
    let mut unit = read(tokens, &index, sources, arena);
    let bound = bind(&mut unit);
    assert!(bound.errors.is_empty(), "{source}: {:?}", bound.errors);
    let which = (which..index.declarations.len())
        .find(|at| index.declarations[*at].body != hearth_abi::index::NO_TOKEN)
        .expect("a function");
    let open = index.declarations[which].body;
    let close = index.partner[open as usize];
    let record = unit.records.declarations[which];
    let init = unit.records.init_declarators[record.declarators.start as usize];
    let name = unit.records.declarators[init.declarator as usize].name;
    let function = unit.symbol(name).map(|symbol| symbol.ty).unwrap_or(NO_TYPE);
    let body = unit.read_body(open, close).expect("the body reads");
    unit.type_body(function, body).unwrap_or_else(|error| panic!("{source}: {error:?}"));
    unit.ir.clear();
    unit.ir_args.clear();
    unit.asm.clear();
    hearth_abi::lower::lower(&mut unit, body).unwrap_or_else(|error| panic!("{source}: {error:?}"));
    let ir = unit.ir.clone();
    // The parameters are bound by their record in the parameter table, from the function's first.
    let base = unit.ty(hearth_abi::bind::unqualified(&unit, function)).record;
    (unit, ir, base)
}

/// A machine with one memory and the registers of one function's IR.
struct Machine<'u> {
    unit: &'u Unit<'static>,
    ir: &'u [Ir],
    /// The instruction that defines each register.
    defined: Vec<Ir>,
    regs: Vec<u64>,
    memory: Vec<u8>,
    /// The frame slots by binding, allocated at first use.
    slots: HashMap<u32, u64>,
    /// The static objects by name hash.
    statics: HashMap<u64, u64>,
    /// The string constants by table and number: the bodies' literals, then the
    /// static initializers'.
    strings: HashMap<(bool, u32), u64>,
    /// The storage the open block's [`Op::Alloca`]s took.
    taken: Vec<(u32, u64)>,
    params: Vec<i64>,
    /// The record of the function's first parameter, which the bindings count from.
    param_base: u32,
}

fn signed(ty: TypeKind) -> bool {
    matches!(
        ty,
        TypeKind::Bool
            | TypeKind::Char
            | TypeKind::SChar
            | TypeKind::Short
            | TypeKind::Int
            | TypeKind::Long
            | TypeKind::LongLong
            | TypeKind::Int128
    )
}

fn floating(ty: TypeKind) -> bool {
    matches!(ty, TypeKind::Float | TypeKind::Double)
}

impl<'u> Machine<'u> {
    fn new(unit: &'u Unit<'static>, ir: &'u [Ir], params: &[i64], param_base: u32) -> Self {
        // The registers are numbered from zero, one an instruction at the most.
        let mut defined = vec![Ir::new(Op::Const, NO_TYPE); ir.len() + 1];
        for &record in ir {
            if record.a != NO_REG {
                defined[record.a as usize] = record;
            }
        }
        Machine {
            unit,
            ir,
            defined,
            regs: vec![0; ir.len() + 1],
            // No object stands at address zero, which a program may test a pointer against.
            memory: vec![0; 4096],
            slots: HashMap::new(),
            statics: HashMap::new(),
            strings: HashMap::new(),
            taken: Vec::new(),
            params: params.to_vec(),
            param_base,
        }
    }

    /// The address of the string constant `index` of the unit: allocated where the
    /// machine first names it, its bytes copied. The strings of the bodies' literals
    /// and those of the static initializers are two tables.
    fn string_address(&mut self, initializer: bool, index: u32) -> u64 {
        let key = (initializer, index);
        if let Some(address) = self.strings.get(&key) {
            return *address;
        }
        let bytes = if initializer {
            self.unit.static_data.strings[index as usize].clone()
        } else {
            self.unit.strings[index as usize].clone()
        };
        let address = self.alloc(bytes.len());
        self.memory[address as usize..address as usize + bytes.len()].copy_from_slice(&bytes);
        self.strings.insert(key, address);
        address
    }

    /// The address of the static object of the body `declarator` declares, or of the
    /// unit's `name` when it is [`None`]: allocated where the machine first names it,
    /// its image copied and the addresses its relocations name written — a string's,
    /// as the machine places it, or another object's; a function's is zero.
    fn static_object(&mut self, declarator: Option<u32>, name: u64) -> u64 {
        let key = declarator.map_or(name, u64::from);
        if let Some(address) = self.statics.get(&key) {
            return *address;
        }
        let object = self
            .unit
            .block_objects
            .iter()
            .find(|object| declarator.map_or(object.name == name, |declarator| object.declarator == declarator));
        let size = object.map_or(8, |object| object.image.len());
        let address = self.alloc(size);
        // Placed before its relocations are followed: an object may name itself.
        self.statics.insert(key, address);
        if let Some(object) = object {
            let (image, relocations) = (object.image.clone(), object.relocations.clone());
            self.memory[address as usize..address as usize + image.len()].copy_from_slice(&image);
            for relocation in relocations {
                let target = match relocation.target {
                    hearth_abi::init::Target::String(index) => self.string_address(true, index),
                    hearth_abi::init::Target::Symbol(name) => match self.unit.symbol(name) {
                        Some(symbol) if symbol.kind == hearth_abi::bind::SymbolKind::Function => 0,
                        Some(_) => self.static_object(None, name),
                        None => panic!("a symbol the unit has: {:#x}", name),
                    },
                };
                let at = address as usize + relocation.offset as usize;
                let word = target.wrapping_add(relocation.addend as u64).to_le_bytes();
                self.memory[at..at + 8].copy_from_slice(&word);
            }
        }
        address
    }

    fn ty(&self, id: TypeId) -> Type {
        self.unit.ty(hearth_abi::bind::unqualified(self.unit, id))
    }

    fn size(&self, id: TypeId) -> usize {
        self.ty(id).size as usize
    }

    fn alloc(&mut self, size: usize) -> u64 {
        assert!(size < 1 << 24, "an allocation of {size} bytes");
        let at = self.memory.len() as u64;
        self.memory.resize(at as usize + size, 0);
        at
    }

    fn reg(&self, at: usize, which: fn(Ir) -> u32) -> u64 {
        let index = which(self.ir[at]) as usize;
        self.regs[index]
    }

    /// The value of the register `r` as a number of its type: an integer in the type's
    /// width and signedness, or a floating number.
    fn number(&self, r: u64, ty: TypeId) -> f64 {
        let t = self.ty(ty);
        if floating(t.kind) {
            return if t.kind == TypeKind::Float { f32::from_bits(r as u32) as f64 } else { f64::from_bits(r) };
        }
        if signed(t.kind) { (r as i64) as f64 } else { r as f64 }
    }

    fn load(&self, address: u64, ty: TypeId) -> u64 {
        let t = self.ty(ty);
        let size = t.size as usize;
        let at = address as usize;
        assert!(at + size <= self.memory.len(), "a load of {size} bytes at {address} of {:?}", t.kind);
        let bytes: Vec<u8> = self.memory[at..at + size].to_vec();
        let mut bits = 0u64;
        for (index, byte) in bytes.iter().enumerate() {
            bits |= u64::from(*byte) << (8 * index);
        }
        if signed(t.kind) && size < 8 {
            let shift = 64 - 8 * size;
            bits = ((bits << shift) as i64 >> shift) as u64;
        }
        bits
    }

    fn store(&mut self, address: u64, value: u64, ty: TypeId) {
        let size = self.size(ty);
        assert!(address as usize + size <= self.memory.len(), "a store of {size} bytes at {address}");
        for index in 0..size {
            self.memory[address as usize + index] = (value >> (8 * index)) as u8;
        }
    }

    fn binary(&self, op: Binary, left: u64, right: u64, ty: TypeId) -> u64 {
        let t = self.ty(ty);
        if t.kind == TypeKind::Pointer || t.kind == TypeKind::Array {
            return match op {
                Binary::Add => left.wrapping_add(right),
                Binary::Sub => left.wrapping_sub(right),
                _ => panic!("a pointer operation {op:?}"),
            };
        }
        // The operands' values exactly, in 128 bits: a 64-bit integer's does not fit
        // a double, which would round the large ones.
        let exact = |r: u64| if signed(t.kind) { r as i64 as i128 } else { r as i128 };
        let (a, b) = (exact(left), exact(right));
        let width = (t.size * 8) as u32;
        // The bitwise operations and the shifts work on the bits as they stand, which
        // a floating number of 2^64 does not hold.
        let mask = if width >= 128 { u128::MAX } else { (1u128 << width) - 1 };
        let raw = |r: u64| (r as u128 & mask) as i128;
        let (x, y) = (raw(left), raw(right));
        let result: i128 = match op {
            Binary::Mul => a * b,
            Binary::Div => {
                if b == 0 {
                    panic!("a division by zero");
                }
                a / b
            }
            Binary::Rem => {
                if b == 0 {
                    panic!("a remainder by zero");
                }
                a % b
            }
            Binary::Add => a + b,
            Binary::Sub => a - b,
            Binary::Shl => x << (y as u32 & (width - 1)),
            Binary::Shr if signed(t.kind) => a >> (y as u32 & (width - 1)),
            Binary::Shr => ((x as u128) >> (y as u32 & (width - 1))) as i128,
            Binary::BitAnd => x & y,
            Binary::BitXor => x ^ y,
            Binary::BitOr => x | y,
            _ => panic!("an operation {op:?} as a binary instruction"),
        };
        let bits = (result as u128 & mask) as u64;
        if signed(t.kind) && width < 64 { ((bits << (64 - width)) as i64 >> (64 - width)) as u64 } else { bits }
    }

    /// Runs the function; the value it returns.
    fn run(&mut self) -> i64 {
        let labels: HashMap<u32, usize> =
            self.ir.iter().enumerate().filter(|(_, ir)| ir.op == Op::Label).map(|(at, ir)| (ir.label(), at)).collect();
        let mut at = 0usize;
        let steps = &mut 0usize;
        loop {
            *steps += 1;
            assert!(*steps < 1_000_000, "the function does not end");
            let ir = self.ir[at];
            let a = ir.a as usize;
            match ir.op {
                Op::Const => self.regs[a] = ir.bits,
                Op::Local => {
                    // The lowering names a parameter by its record in the parameter table, from the function's first.
                    // A parameter's binding keeps its flag over the parameter table's index.
                    let parameter = ir.bits as u32 & hearth_abi::sema::PARAMETER != 0;
                    let binding = ir.bits as u32 & !hearth_abi::sema::PARAMETER;
                    let fresh = !self.slots.contains_key(&binding);
                    let size = self.size(ir.ty);
                    let entry = self.slots.get(&binding).copied().unwrap_or_else(|| {
                        let at = self.alloc(size);
                        self.slots.insert(binding, at);
                        at
                    });
                    // A parameter's slot is given its argument at its first use.
                    if parameter && fresh {
                        let value = self.params[(binding - self.param_base) as usize];
                        self.store(entry, value as u64, ir.ty);
                    }
                    self.regs[a] = entry;
                }
                Op::Symbol => {
                    // A static object of the body is named by its declarator, in `c`:
                    // an object of the unit, initialized as its image says, which the
                    // declarator tells from another body's object of the same name.
                    let body = if ir.c == NO_REG { None } else { Some(ir.c) };
                    let function = match self.unit.symbol(ir.bits) {
                        Some(symbol) if body.is_none() => symbol.kind == hearth_abi::bind::SymbolKind::Function,
                        Some(_) | None
                            if body.is_some_and(|declarator| {
                                self.unit.block_statics.iter().any(|found| found.declarator == declarator)
                            }) =>
                        {
                            false
                        }
                        None => panic!("a symbol the unit has: {:#x}", ir.bits),
                        Some(symbol) => symbol.kind == hearth_abi::bind::SymbolKind::Function,
                    };
                    if function {
                        self.regs[a] = 0;
                    } else {
                        let entry = self.static_object(body, ir.bits);
                        self.regs[a] = entry;
                    }
                }
                Op::String => {
                    let entry = self.string_address(false, ir.bits as u32);
                    self.regs[a] = entry;
                }
                Op::Load => {
                    let address = self.reg(at, |ir| ir.b);
                    self.regs[a] = self.load(address, ir.ty);
                }
                Op::Store => {
                    let address = self.reg(at, |ir| ir.b);
                    let value = self.reg(at, |ir| ir.a);
                    self.store(address, value, ir.ty);
                }
                Op::Bin => {
                    let (b, c) = (self.reg(at, |ir| ir.b), self.reg(at, |ir| ir.c));
                    self.regs[a] = self.binary(ir.operation().expect("a binary operation"), b, c, ir.ty);
                }
                Op::Fbin => {
                    let (x, y) =
                        (self.number(self.reg(at, |ir| ir.b), ir.ty), self.number(self.reg(at, |ir| ir.c), ir.ty));
                    let result = match ir.operation().expect("a binary operation") {
                        Binary::Mul => x * y,
                        Binary::Div => x / y,
                        Binary::Add => x + y,
                        Binary::Sub => x - y,
                        op => panic!("an operation {op:?} as a floating instruction"),
                    };
                    self.regs[a] = if self.ty(ir.ty).kind == TypeKind::Float {
                        (result as f32).to_bits() as u64
                    } else {
                        result.to_bits()
                    };
                }
                Op::Checked => {
                    // Whether the operation overflows the type's width: in 128 bits,
                    // which every product of two 64-bit values fits.
                    let ty = self.ty(ir.ty);
                    let (b, c) = (self.reg(at, |ir| ir.b), self.reg(at, |ir| ir.c));
                    let (signed, size) = (ty.is_signed(), ty.size);
                    let (x, y) = if signed { (b as i64 as i128, c as i64 as i128) } else { (b as i128, c as i128) };
                    let op = ir.operation().expect("a checked operation");
                    let wide = match op {
                        Binary::Add => x + y,
                        Binary::Sub => x - y,
                        Binary::Mul => x * y,
                        _ => panic!("a checked operation"),
                    };
                    let bits = size as u32 * 8;
                    let (low, high) = if signed {
                        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
                    } else {
                        (0, (1i128 << bits) - 1)
                    };
                    self.regs[a] = u64::from(!(low..=high).contains(&wide));
                }
                Op::Cmp => {
                    let (b, c) = (self.reg(at, |ir| ir.b), self.reg(at, |ir| ir.c));
                    let left = self.defined[ir.b as usize];
                    let ty = left.ty;
                    let (x, y) = (self.number(b, ty), self.number(c, ty));
                    self.regs[a] = u64::from(match ir.operation().expect("a comparison") {
                        Binary::Less => x < y,
                        Binary::Greater => x > y,
                        Binary::LessEq => x <= y,
                        Binary::GreaterEq => x >= y,
                        Binary::Eq => x == y,
                        Binary::NotEq => x != y,
                        op => panic!("an operation {op:?} as a comparison"),
                    });
                }
                Op::Un => match ir::unary_op(ir) {
                    Unary::Minus => {
                        let value = self.reg(at, |ir| ir.b);
                        self.regs[a] = if floating(self.ty(ir.ty).kind) {
                            let number = -self.number(value, ir.ty);
                            if self.ty(ir.ty).kind == TypeKind::Float {
                                (number as f32).to_bits() as u64
                            } else {
                                number.to_bits()
                            }
                        } else {
                            self.binary(Binary::Sub, 0, value, ir.ty)
                        };
                    }
                    Unary::BitNot => {
                        let value = self.reg(at, |ir| ir.b);
                        self.regs[a] = self.binary(Binary::BitXor, value, u64::MAX, ir.ty);
                    }
                    Unary::Not => {
                        let value = self.reg(at, |ir| ir.b);
                        self.regs[a] = u64::from(value == 0);
                    }
                    op => panic!("an operation {op:?} as a unary instruction"),
                },
                Op::Convert => {
                    let value = self.reg(at, |ir| ir.b);
                    let from = self.ty(ir.from());
                    let to = self.ty(ir.ty);
                    self.regs[a] = convert(value, from, to);
                }
                Op::Reinterpret => {
                    // The operand's bits in the type's width, as the emitter moves them.
                    let value = self.reg(at, |ir| ir.b);
                    let size = self.ty(ir.from()).size;
                    self.regs[a] = if size >= 8 { value } else { value & ((1u64 << (size * 8)) - 1) };
                }
                Op::Machine => {
                    // A builtin's operation, on the canonical bits of its operand.
                    use hearth_abi::ir::Machine;
                    if Machine::from_bits(ir.bits) == Some(Machine::Fence) {
                        // One thread: a barrier orders nothing it would not.
                        self.regs[a] = 0;
                        at += 1;
                        continue;
                    }
                    let value = self.reg(at, |ir| ir.b);
                    let width = (self.ty(self.defined[ir.b as usize].ty).size * 8) as u32;
                    self.regs[a] = match Machine::from_bits(ir.bits).expect("a machine operation") {
                        Machine::Trap => panic!("a trap"),
                        // Handled above, before its operand is read.
                        Machine::Fence => 0,
                        Machine::Bswap => match width {
                            16 => u64::from((value as u16).swap_bytes()),
                            32 => u64::from((value as u32).swap_bytes()),
                            _ => value.swap_bytes(),
                        },
                        Machine::Clz => u64::from(value.leading_zeros() - (64 - width)),
                        Machine::Ctz => u64::from(value.trailing_zeros().min(width)),
                        Machine::Ffs => u64::from(if value == 0 { 0 } else { value.trailing_zeros() + 1 }),
                        Machine::Popcount => u64::from(value.count_ones()),
                        Machine::Parity => u64::from(value.count_ones() & 1),
                        Machine::Abs => (value as i64).wrapping_abs() as u64,
                        Machine::Fabs => value & if width == 32 { 0x7fff_ffff } else { 0x7fff_ffff_ffff_ffff },
                    };
                }
                Op::Call | Op::VaArg | Op::Asm => {
                    panic!("{} is not run by the interpreter", format!("{:?}", ir.op).to_lowercase())
                }
                Op::Ret => return self.regs[a] as i64,
                Op::Br => {
                    let condition = self.reg(at, |ir| ir.a);
                    at = *labels
                        .get(&(if condition != 0 { ir.label() } else { ir.otherwise() }))
                        .unwrap_or_else(|| panic!("no label for the branch at {at}: {:?}", ir));
                    continue;
                }
                Op::Jmp => {
                    at = *labels.get(&ir.label()).unwrap_or_else(|| panic!("no label for the jump at {at}"));
                    continue;
                }
                Op::Label => {}
                Op::Memcpy => {
                    let (to, from) = (self.reg(at, |ir| ir.a), self.reg(at, |ir| ir.b));
                    let bytes: Vec<u8> = self.memory[from as usize..from as usize + ir.bits as usize].to_vec();
                    self.memory[to as usize..to as usize + ir.bits as usize].copy_from_slice(&bytes);
                }
                Op::Alloca => {
                    let size = self.reg(at, |ir| ir.b);
                    let address = self.alloc(size as usize);
                    // The object's slot is this storage, which its [`Op::Local`]s name by the declarator.
                    self.slots.insert(ir.c, address);
                    self.taken.push((ir.c, address));
                    self.regs[a] = address;
                }
                Op::Free => {
                    if let Some((declarator, _)) = self.taken.pop() {
                        self.slots.remove(&declarator);
                    }
                }
                Op::Object | Op::Copy => self.regs[a] = self.reg(at, |ir| ir.b),
                Op::Temp => self.regs[a] = self.alloc(ir.bits as usize),
            }
            at += 1;
        }
    }
}

mod ir {
    /// The unary operation an [`Op::Un`] record's `bits` hold, by [`hearth_abi::ir::unary`]'s numbering.
    pub fn unary_op(record: hearth_abi::ir::Ir) -> hearth_abi::expr::Unary {
        match record.bits {
            1 => hearth_abi::expr::Unary::Minus,
            2 => hearth_abi::expr::Unary::Not,
            3 => hearth_abi::expr::Unary::BitNot,
            _ => panic!("an operation {} as a unary instruction", record.bits),
        }
    }
}

/// The value `bits` of the type `from` as a value of the type `to`.
fn convert(bits: u64, from: Type, to: Type) -> u64 {
    let float = |ty: &Type| matches!(ty.kind, TypeKind::Float | TypeKind::Double);
    // The integer the bits stand for, as the type reads them.
    let integer = |bits: u64, ty: &Type| if signed(ty.kind) { bits as i64 as i128 } else { bits as i128 };
    let as_float = |bits: u64, ty: &Type| {
        if ty.kind == TypeKind::Float { f32::from_bits(bits as u32) as f64 } else { f64::from_bits(bits) }
    };
    let width = |ty: &Type| (ty.size * 8) as u32;
    let mask = |ty: &Type| if width(ty) >= 128 { u128::MAX } else { (1u128 << width(ty)) - 1 };
    // The value in the type's width, extended as its signedness says.
    let fit = |value: i128, ty: &Type| -> u64 {
        let bits = ((value as u128) & mask(ty)) as u64;
        let w = width(ty);
        if signed(ty.kind) && w < 64 { ((bits << (64 - w)) as i64 >> (64 - w)) as u64 } else { bits }
    };
    match (float(&from), float(&to)) {
        (false, false) if to.kind == TypeKind::Bool => u64::from((bits as u128) & mask(&from) != 0),
        (false, false) if to.size == 8 && !signed(to.kind) => bits,
        (false, false) => fit(integer(bits, &from), &to),
        (true, false) => fit(as_float(bits, &from).trunc() as i128, &to),
        (false, true) if to.kind == TypeKind::Float => (integer(bits, &from) as f64 as f32).to_bits() as u64,
        (false, true) => (integer(bits, &from) as f64).to_bits(),
        (true, true) if to.kind == TypeKind::Float => (as_float(bits, &from) as f32).to_bits() as u64,
        (true, true) => as_float(bits, &from).to_bits(),
    }
}

#[test]
fn the_ir_means_what_gcc_compiles() {
    let mut disagreements = Vec::new();
    let needle = std::env::var("RUN").unwrap_or_default();
    let only: Vec<&(&str, &[i64])> = PROGRAMS.iter().filter(|(source, _)| source.contains(&needle)).collect();
    for (source, args) in only {
        let leaked: &'static str = Box::leak(source.to_string().into_boxed_str());
        let (unit, ir, base) = match std::panic::catch_unwind(|| lowered(leaked, 0)) {
            Ok(found) => found,
            Err(_) => {
                disagreements.push(format!("{source}\n  hearth: the lowering failed"));
                continue;
            }
        };
        eprintln!("run: {source}");
        if std::env::var_os("TRACE").is_some() {
            eprintln!("run: {source}");
        }
        let mut machine = Machine::new(&unit, &ir, args, base);
        if std::env::var_os("TRACE").is_some() {
            for (at, ir) in ir.iter().enumerate() {
                eprintln!("{at} {:?}", ir);
            }
        }
        let hearth = machine.run();
        if std::env::var_os("TRACE").is_some() {
            for (at, value) in machine.regs.iter().enumerate().take(ir.len().min(80)) {
                eprintln!("reg {at} = {value}");
            }
            eprintln!("memory {:?}", &machine.memory[..64]);
        }
        let gcc = gcc_runs(source, args);
        match gcc {
            Ok(found) if found == hearth => {}
            Ok(found) => disagreements.push(format!("{source}\n  gcc: {found}\n  hearth: {hearth}")),
            Err(error) => disagreements.push(format!("{source}\n  gcc: {error}")),
        }
    }
    assert!(disagreements.is_empty(), "{}", disagreements.join("\n"));
}

/// The value `f(args)` has as GCC compiles the program at `-O0` and it runs.
fn gcc_runs(source: &str, args: &[i64]) -> Result<i64, String> {
    let dir = std::env::temp_dir().join(format!("hearth-lower-run-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|found| found.to_string())?;
    let arguments = args.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ");
    let program = format!(
        "#include <stdio.h>\n{source}\nint main(void) {{ printf(\"%lld\\n\", (long long)f({arguments})); return 0; }}\n"
    );
    let c = dir.join("unit.c");
    let binary = dir.join("unit");
    std::fs::write(&c, program).map_err(|found| found.to_string())?;
    let compiled = std::process::Command::new("gcc")
        .args(["-std=gnu99", "-O0", "-o"])
        .arg(&binary)
        .arg(&c)
        .output()
        .map_err(|found| found.to_string())?;
    if !compiled.status.success() {
        return Err(format!("gcc: {}", String::from_utf8_lossy(&compiled.stderr)));
    }
    let run = std::process::Command::new(&binary).output().map_err(|found| found.to_string())?;
    let _ = std::fs::remove_dir_all(&dir);
    String::from_utf8_lossy(&run.stdout)
        .trim()
        .parse()
        .map_err(|found: std::num::ParseIntError| format!("gcc's program: {found}"))
}

#[test]
fn a_program_with_an_array_parameter_is_given_its_elements() {
    // The parameter the interpreter is given as an address is zeroed memory, which the
    // program reads; the oracle is not asked of it.
    let (unit, ir, base) = lowered("int f(int a[static 2]) { return a[0] * 10 + a[1]; }", 0);
    let mut machine = Machine::new(&unit, &ir, &[0, 0], base);
    assert_eq!(machine.run(), 0);
}
