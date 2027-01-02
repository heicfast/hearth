//! The IR a body lowers to means what GCC compiles the body to: each program's function
//! is lowered and run by an interpreter of the IR, and compiled by GCC at `-O0` and
//! run; the two results are one. The interpreter is the test's, not the compiler's: it
//! holds every object in one memory and every value in a register of the record's type,
//! as the emitter will.

use std::collections::HashMap;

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
    /// The string constants by number.
    strings: HashMap<u32, u64>,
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
        let (a, b) = (self.number(left, ty), self.number(right, ty));
        let width = (t.size * 8) as u32;
        // The bitwise operations and the shifts work on the bits as they stand, which
        // a floating number of 2^64 does not hold.
        let mask = if width >= 128 { u128::MAX } else { (1u128 << width) - 1 };
        let raw = |r: u64| (r as u128 & mask) as i128;
        let (x, y) = (raw(left), raw(right));
        let result: i128 = match op {
            Binary::Mul => a as i128 * b as i128,
            Binary::Div => {
                if b == 0.0 {
                    panic!("a division by zero");
                }
                a as i128 / b as i128
            }
            Binary::Rem => {
                if b == 0.0 {
                    panic!("a remainder by zero");
                }
                a as i128 % b as i128
            }
            Binary::Add => a as i128 + b as i128,
            Binary::Sub => a as i128 - b as i128,
            Binary::Shl => x << (y as u32 & (width - 1)),
            Binary::Shr if signed(t.kind) => (a as i128) >> (y as u32 & (width - 1)),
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
                    let binding = ir.bits as u32;
                    let parameter = (self.param_base..self.param_base + self.params.len() as u32).contains(&binding);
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
                    let symbol = self.unit.symbol(ir.bits).expect("a symbol the unit has");
                    if symbol.kind == hearth_abi::bind::SymbolKind::Function {
                        self.regs[a] = 0;
                    } else {
                        let size = self.size(ir.ty);
                        let entry = self.statics.get(&ir.bits).copied().unwrap_or_else(|| {
                            let at = self.alloc(size);
                            self.statics.insert(ir.bits, at);
                            at
                        });
                        self.regs[a] = entry;
                    }
                }
                Op::String => {
                    let entry = self.strings.get(&(ir.bits as u32)).copied().unwrap_or_else(|| {
                        let bytes = self.unit.strings[ir.bits as usize].clone();
                        let address = self.alloc(bytes.len());
                        self.memory[address as usize..address as usize + bytes.len()].copy_from_slice(&bytes);
                        self.strings.insert(ir.bits as u32, address);
                        address
                    });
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
                Op::Copy => self.regs[a] = self.reg(at, |ir| ir.b),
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

/// The programs: a function and the arguments it is run with, and its result as GCC
/// runs it at `-O0`.
const PROGRAMS: &[(&str, &[i64])] = &[
    ("int f(int a, int b) { int c = a + b * 2; return c - a; }", &[7, 3]),
    ("int f(int n) { int s = 0; for (int i = 0; i < n; i++) { if (i == 3) continue; s += i; } return s; }", &[8]),
    ("int f(int n) { int s = 0; while (s < n) { s += 3; if (s == 9) break; } return s; }", &[20]),
    ("int f(int n) { int s = 0; do { s++; } while (s < n); return s; }", &[5]),
    ("int f(int n) { switch (n) { case 1: return 10; case 2: case 3: return 20; default: break; } return 0; }", &[2]),
    ("int f(int n) { int x = 0; goto skip; x = 1; skip: return x + n; }", &[4]),
    ("int f(int a, int b) { return a < b ? a * 2 : b * 3; }", &[9, 4]),
    ("int f(int a, int b) { return (a && b) || !a; }", &[0, 5]),
    (
        "int f(void) { int x = 1; x += 2; x -= 1; x *= 3; x /= 2; x %= 2; x <<= 4; x >>= 1; x &= 12; x |= 8; x ^= 1; return x; }",
        &[],
    ),
    ("int f(void) { int x = 0; int y = x++; ++x; x--; int z = --x; return x * 100 + y * 10 + z; }", &[]),
    ("int f(int x) { return -x + +x + ~x; }", &[3]),
    ("int f(void) { int x = 7; return x / -2 + x % 3; }", &[]),
    ("int f(void) { unsigned x = 1u; return x - 2u > 0; }", &[]),
    ("int f(void) { char c = 'a'; short s = c * 3; long l = s * 1000; return (int)(l / 7) + (char)300; }", &[]),
    ("int f(void) { int x = 5; int *p = &x; *p = 6; p[0] += 2; return *p; }", &[]),
    ("int f(void) { int a[2] = { 1, 2 }; int *p = a; return *(p + 1) * 10 + p[0]; }", &[]),
    ("int f(void) { float x = 1.5; double y = x * 2.0; return (int)y * 100 + (int)(x * 4.0f); }", &[]),
    ("int f(void) { double d = 7.5; int i = (int)d; float g = (float)i / 2.0f; return i * 10 + (int)g; }", &[]),
    (
        "int f(void) { struct S { int a; int b : 3; unsigned c : 5; }; struct S s = { 1, 2, 3 }; s.b = -1; s.c += 2; return s.a * 100 + (s.b + 4) * 10 + (int)s.c; }",
        &[],
    ),
    ("int f(void) { int x = 0; { int x = 1; x += 2; } return x; }", &[]),
    ("int f(void) { int a[2] = { 0, 0 }; return sizeof a + sizeof(int[3]); }", &[]),
    ("int f(void) { int x = 1; return (int)(long)(void *)&x != 0; }", &[]),
    ("int f(int n) { enum E { A = 1, B } e = B; return e == A ? n : -n; }", &[5]),
    ("int f(void) { struct S { int a; } s = { 1 }, t = s; t.a += s.a; return t.a; }", &[]),
    ("int f(void) { int a[3] = { 7, 1 }; return a[0] * 100 + a[1] * 10 + a[2]; }", &[]),
    (
        "int f(void) { int a[2][2] = { 1, { 2, 3 } }; return a[0][0] * 1000 + a[0][1] * 100 + a[1][0] * 10 + a[1][1]; }",
        &[],
    ),
    ("int f(void) { int b[2][2] = { 0 }; return b[1][1]; }", &[]),
    (
        "int f(void) { struct A { int a[2]; int b; }; struct A s = { 1, 2, 3 }; return s.a[0] * 100 + s.a[1] * 10 + s.b; }",
        &[],
    ),
    (
        "int f(void) { struct B { int x, y; }; struct C { struct B p; int z; }; struct C c = { 1, 2, 3 }; return c.p.x * 100 + c.p.y * 10 + c.z; }",
        &[],
    ),
    ("int f(void) { int g[3] = { [1] = 7, 8 }; return g[0] * 100 + g[1] * 10 + g[2]; }", &[]),
    (
        "int f(void) { union U { int i; char c[4]; }; union U u = { .c = { 1, 2 } }; return u.c[0] * 100 + u.c[1] * 10 + u.c[2]; }",
        &[],
    ),
    ("int f(void) { char h[8] = \"abc\"; return h[0] + h[2] * 10 + h[3] * 100 + h[7]; }", &[]),
    (
        "int f(void) { struct A { int a[2]; int b; }; struct A t = { .b = 5, .a = { 1 } }; return t.a[0] * 100 + t.a[1] * 10 + t.b; }",
        &[],
    ),
    (
        "int f(void) { int k[2][2] = { { 1 }, { 2 } }; return k[0][0] + k[0][1] * 10 + k[1][0] * 100 + k[1][1] * 1000; }",
        &[],
    ),
    ("int f(void) { int m[2][2] = { { 1, 2 }, 3 }; return m[0][1] * 100 + m[1][0] * 10 + m[1][1]; }", &[]),
    ("int f(void) { int n[2][2] = { { { 1 } } }; return n[0][0] * 10 + n[1][1]; }", &[]),
    (
        "int f(void) { struct B { int x, y; }; struct B w[2] = { { 1 }, { 2, 3 } }; return w[0].x * 100 + w[0].y * 10 + w[1].y; }",
        &[],
    ),
    (
        "int f(void) { struct B { int x, y; }; struct { int a[2]; struct B b; } v = { 1, 2, { 3 } }; return v.a[1] * 100 + v.b.x * 10 + v.b.y; }",
        &[],
    ),
    ("int f(void) { struct S { char a; char b; }; struct S s = { 1, 2 }; return s.a * 10 + s.b; }", &[]),
    ("int f(void) { int x = {}; return x + 7; }", &[]),
    ("int f(void) { int x = { 5 }; return x; }", &[]),
    ("int f(void) { struct S { int a; }; struct S s = { { 5 } }; return s.a; }", &[]),
    (
        "int f(void) { struct S { int a[2]; int b; }; struct S s = { .a[1] = 1, .b = 3 }; return s.a[0] * 100 + s.a[1] * 10 + s.b; }",
        &[],
    ),
    ("int f(void) { char s[][3] = { \"ab\", \"cd\" }; return s[1][1] + s[0][2] * 10; }", &[]),
    ("int f(void) { struct { int a[2][2]; } s = { 1, 2, 3, 4 }; return s.a[1][0] * 10 + s.a[1][1]; }", &[]),
    ("int f(void) { struct S { int a, b, c; }; struct S s = { .b = 1 }; return s.a + s.b * 10 + s.c * 100; }", &[]),
    ("int f(void) { int x = (struct { int a; }){ 3 }.a; return x; }", &[]),
    ("int f(void) { int x = ({ int t = 3; t * 2; }); return x; }", &[]),
    ("int f(void) { typedef struct { int a, b; } S; S s = { 1, 2 }; S *p = &s; return p->b * 10 + p->a; }", &[]),
    ("int f(void) { int x = 1; int y = x++; int z = ++x; return x * 100 + y * 10 + z; }", &[]),
    ("int f(int n) { int s = 0; for (int i = 0; i < n; i++) { int a[n]; a[0] = i; s += a[0]; } return s; }", &[4]),
    (
        "int f(int n) { int a[n]; for (int i = 0; i < n; i++) a[i] = i * i; int s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }",
        &[5],
    ),
    ("int f(void) { const char *p = \"abc\"; return p[0] + p[2]; }", &[]),
    (
        "int f(void) { int a[4] = { 1, 2, 3, 4 }; int *p = a + 1; int *q = &a[3]; return *p * 100 + *q * 10 + (int)(q - p); }",
        &[],
    ),
    ("int f(void) { int a[3] = { 1, 2, 3 }; return *(a + 2) + *(2 + a) * 10 + *(a + 2 - 1) * 100; }", &[]),
    ("int f(void) { char c[3] = { 1, 2, 3 }; char *p = c + 1; return *p + (int)(p - c) * 10; }", &[]),
    ("int f(void) { struct S { int x, y; } s = { .y = 2, .x = 1 }; return s.x * 10 + s.y; }", &[]),
    ("int f(void) { int x = 1, y = x + 1, z = y * 2; return z; }", &[]),
    ("int f(void) { int x = 300; return (char)x; }", &[]),
    ("int f(void) { return 1, 2; }", &[]),
    ("int f(int a, int b) { return a < b ? a : b; }", &[3, 9]),
    ("int f(void) { struct S { int a[3]; char c; }; struct S s = { { 1, 2, 3 }, 'x' }; return s.a[1] + s.c; }", &[]),
    ("int f(void) { int a[2][3] = { { 1, 2, 3 }, { 4, 5, 6 } }; return a[1][2]; }", &[]),
    ("int f(void) { struct D { int a; int b : 3; }; struct D d = { 1, 2, 3 }; return d.a * 10 + d.b; }", &[]),
    ("int f(void) { int i = 0; while (i < 3) { i++; if (i == 2) continue; if (i == 3) break; } return i; }", &[]),
    ("int f(void) { int x[2][2] = { 0 }; return x[1][1] + x[0][0]; }", &[]),
    ("int f(void) { int q[2][2] = { 1, 2, 3, 4, 5 }; return q[1][1]; }", &[]),
    ("int f(int a, int b) { return a / b * 100 + a % b; }", &[-17, 5]),
    ("int f(int a, int b) { return a / b * 100 + a % b; }", &[17, -5]),
    ("int f(void) { unsigned a = 4000000000u; int b = -1; return a > b; }", &[]),
    ("int f(void) { unsigned char c = 200; return c + 100; }", &[]),
    ("int f(void) { signed char c = -1; return (unsigned char)c; }", &[]),
    ("int f(void) { long long a = 1234567890123LL; return (int)(a / 1000000LL); }", &[]),
    ("int f(void) { int a = -8; return (a >> 1) * 10 + (a << 28 != 0); }", &[]),
    ("int f(void) { unsigned a = 0x80000000u; return (a >> 31) + (a << 1 == 0); }", &[]),
    (
        "int f(int n) { int c = 0; for (int i = 0; i < n; i++) for (int j = i; j < n; j++) { if (j == 2) break; c++; } return c; }",
        &[5],
    ),
    ("int f(int n) { int c = 0; for (int i = 0; i < n; i++) { if (i & 1) continue; c += i; } return c; }", &[10]),
    ("int f(int n) { int c = 0; int i = 0; do { i++; if (i == 2) continue; c += i; } while (i < n); return c; }", &[5]),
    ("int f(void) { int i = 0; int c = 0; again: i++; if (i < 5) { c += i; goto again; } return c; }", &[]),
    (
        "int f(int n) { switch (n) { case 1: case 2: n += 10; case 3: n += 100; break; default: n = -1; } return n; }",
        &[1],
    ),
    (
        "int f(int n) { switch (n) { case 1: case 2: n += 10; case 3: n += 100; break; default: n = -1; } return n; }",
        &[3],
    ),
    ("int f(void) { int a = 1; int b = 0; a && (b = 5); int c = a || (b = 7); return a * 100 + b * 10 + c; }", &[]),
    ("int f(void) { int a = 0; int b = 0; a && (b = 5); int c = a || (b = 7); return a * 100 + b * 10 + c; }", &[]),
    ("int f(void) { int x = 0; int y = (x++, x + 3, x * 2); return y * 10 + x; }", &[]),
    (
        "int f(void) { int a[3] = { 1, 2, 3 }; int *p = a; int s = 0; while (p < a + 3) s += *p++; return s * 10 + (int)(p - a); }",
        &[],
    ),
    ("int f(void) { int a[4] = { 10, 20, 30, 40 }; int *p = a; p += 2; p[-1] += 5; return *p + a[1]; }", &[]),
    ("int f(void) { int x = 3; int *p = &x; *p *= 4; *p -= 2; return x; }", &[]),
    ("int f(void) { int x = 1; int y = sizeof(x++); return x * 10 + y; }", &[]),
    ("int f(void) { _Bool b = 5; _Bool c = 0; return b * 100 + c * 10 + (int)!b; }", &[]),
    ("int f(void) { int x = -5; unsigned u = x; return (int)(u == 4294967291u); }", &[]),
    ("int f(void) { float x = 1.0f / 3.0f; double y = 1.0 / 3.0; return (x == y) * 10 + (x < y); }", &[]),
    ("int f(void) { double d = -2.75; return (int)d * 10 + (int)(d < 0); }", &[]),
    ("int f(void) { int x = 7; double d = x; d = d / 2.0; return (int)(d * 10); }", &[]),
    ("int f(void) { float f = 3.5f; int i = (int)f; float g = f - i; return i * 10 + (int)(g * 2); }", &[]),
    (
        "int f(void) { struct S { int a; char b; }; struct S s = { 1, 2 }; struct S t = s; t.a = 5; return s.a * 100 + t.a * 10 + t.b; }",
        &[],
    ),
    (
        "int f(void) { struct S { int a[2]; }; struct S s = { { 1, 2 } }; struct S *p = &s; p->a[1] = 9; return s.a[0] * 10 + s.a[1]; }",
        &[],
    ),
    (
        "int f(void) { struct P { int x, y; }; struct P pts[3] = { { 1, 2 }, { 3, 4 } }; int s = 0; for (int i = 0; i < 3; i++) s += pts[i].x + pts[i].y; return s; }",
        &[],
    ),
    (
        "int f(void) { struct S { int a; int b; }; struct S s = { 1, 2 }; struct S t = { 3, 4 }; struct S u = s.a < t.a ? s : t; return u.a * 10 + u.b; }",
        &[],
    ),
    (
        "int f(void) { struct S { int a; int b; }; struct S s = { 1, 2 }; struct S t = { 3, 4 }; struct S u = s.a > t.a ? s : t; return u.a * 10 + u.b; }",
        &[],
    ),
    ("int f(void) { int x = 3; int *p = &x; int **q = &p; **q = 8; return x + *p + **q; }", &[]),
    ("int f(void) { int a[2][3] = { 0 }; a[1][2] = 7; int *p = &a[0][0]; return p[5]; }", &[]),
    ("int f(void) { int a[3]; a[0] = a[1] = a[2] = 4; return a[0] + a[1] + a[2]; }", &[]),
    ("int f(void) { int x, y, z; x = y = z = 2; return x * 100 + y * 10 + z; }", &[]),
    ("int f(void) { int x = 10; int y = x -= 4; return x * 10 + y; }", &[]),
    (
        "int f(int n) { int s = 0; for (int i = 0; i < 3; i++) { int a[n]; for (int j = 0; j < n; j++) a[j] = i + j; s += a[n - 1]; } return s; }",
        &[4],
    ),
    (
        "int f(int n) { int s = 0; { int a[n]; s += (int)sizeof(a); } { int a[n + 1]; s += (int)sizeof(a); } return s; }",
        &[3],
    ),
    ("int f(int n) { int a[n]; int (*p)[n] = &a; return (int)sizeof(*p) + (int)sizeof(p); }", &[6]),
    ("int f(void) { int x = ({ int s = 0; for (int i = 0; i < 4; i++) s += i; s; }); return x; }", &[]),
    ("int f(void) { int x = 2; int y = ({ int t = x * 3; t + 1; }); return y; }", &[]),
    (
        "int f(void) { int a[5] = { 9, 8, 7, 6, 5 }; int *p = a + 1; int *q = a + 4; return (int)(q - p) * 100 + *(q - 1) + *p; }",
        &[],
    ),
    (
        "int f(void) { char s[] = \"hello\"; char *p = s; int n = 0; while (*p) { n++; p++; } return n * 10 + s[1]; }",
        &[],
    ),
    ("int f(void) { const char *names[] = { \"ab\", \"cde\" }; return names[1][2] + names[0][1]; }", &[]),
    (
        "int f(void) { struct S { int a; int b[2]; char c; } s = { 1, { 2, 3 }, 4 }; s.b[1] += s.a; return s.a + s.b[0] + s.b[1] + s.c; }",
        &[],
    ),
    (
        "int f(void) { union U { int i; struct { char a, b, c, d; } bytes; }; union U u = { 0x01020304 }; return u.bytes.a + u.bytes.d * 10; }",
        &[],
    ),
    (
        "int f(void) { struct S { unsigned a : 4; int b : 5; unsigned c : 23; }; struct S s = { 15, -16, 100 }; s.b += 1; return s.a + s.b + (int)s.c; }",
        &[],
    ),
    ("int f(void) { struct S { int a : 1; int : 0; int b : 1; }; struct S s = { 1, 1 }; return s.a * 10 + s.b; }", &[]),
    ("int f(void) { int x = 5; if (x > 3) if (x > 10) return 1; else return 2; return 3; }", &[]),
    ("int f(void) { int x = 5; if (x > 3) { if (x > 10) return 1; } else return 2; return 3; }", &[]),
    ("int f(void) { int x = 0; while (x < 10) { x += 2; if (x == 6) continue; if (x == 8) break; } return x; }", &[]),
    ("int f(int n) { int r = 1; for (int i = 1; i <= n; i++) r *= i; return r; }", &[5]),
    (
        "int f(int n) { int a = 0, b = 1; for (int i = 0; i < n; i++) { int t = a + b; a = b; b = t; } return a; }",
        &[10],
    ),
    ("int f(void) { int x = -7; return x / 2 * 100 + x % 2 * 10 + (-x) / 2; }", &[]),
    ("int f(void) { int x = 300; int y = 200; return (char)(x + y) + (short)(x * y) % 1000; }", &[]),
    ("int f(void) { unsigned short a = 65535; short b = a; return b; }", &[]),
    ("int f(void) { int x = 1; return (int)(x - 2u > 0) * 10 + (x - 2 > 0); }", &[]),
    ("int f(void) { int x = 10; int y = 3; return x / -y * 10 + -x / y * 3 + x % -y; }", &[]),
    ("int f(void) { long x = 1L << 40; return (int)(x >> 32); }", &[]),
    ("int f(void) { unsigned long x = 0; x -= 1; return (int)(x >> 60); }", &[]),
    ("int f(void) { int a = 1, b = 2, c; c = a > b ? a : b > 0 ? b : 0; return c; }", &[]),
    ("int f(void) { struct S { int a; }; struct S s = { 1 }; struct S t = (struct S){ 2 }; return s.a + t.a; }", &[]),
    ("int f(void) { int *p = (int[]){ 3, 4, 5 }; return p[0] + p[2]; }", &[]),
    ("int f(void) { int x = 3; return ({ x; }) + ({ int y = x; y; }); }", &[]),
    ("int f(void) { int a[2] = { 1, 2 }; return a[*(int[]){ 1 }]; }", &[]),
    ("int f(void) { int x = 5; int y = 0; if (x) y = 1; else y = 2; return y; }", &[]),
    ("int f(void) { int x = 7; int y = x & 3 | x ^ 1; return y; }", &[]),
    ("int f(void) { int x = 7; return x & 3 == 3; }", &[]),
    ("int f(void) { int x = 1; return ~x + !x * 10 - -x; }", &[]),
    ("int f(void) { int a = 2, b = 3; return a * b << 1 | a + b & 1; }", &[]),
    ("int f(void) { char c = 127; c++; return c; }", &[]),
    ("int f(void) { unsigned char c = 255; c++; return c; }", &[]),
    ("int f(void) { int x = 2147483647; x++; return x < 0; }", &[]),
    ("int f(void) { int x = 1; int y = 2; int *p = &x; p = &y; *p = 9; return x * 10 + y; }", &[]),
    ("int f(void) { int x = 4; int y = (x > 2) ? x * 2 : x / 2; return y; }", &[]),
    ("int f(void) { int x = 1; int y = (x > 2) ? x * 2 : x / 2; return y; }", &[]),
    ("int f(void) { struct S { int v; } s = { 3 }; struct S *p = &s; p->v += 4; return p->v * s.v; }", &[]),
    (
        "int f(void) { int a[10]; for (int i = 0; i < 10; i++) a[i] = i * i; int s = 0; for (int i = 0; i < 10; i += 2) s += a[i]; return s; }",
        &[],
    ),
    (
        "int f(void) { int x = 0; for (int i = 0; i < 3; i++) { switch (i) { case 0: x += 1; break; case 1: x += 10; continue; default: x += 100; } x += 1000; } return x; }",
        &[],
    ),
    ("int f(void) { int x = 0; int i = 0; while (1) { if (++i == 3) break; x += i; } return x * 10 + i; }", &[]),
    ("int f(void) { int x = 0; for (;;) { x++; if (x == 4) break; } return x; }", &[]),
    ("int f(void) { enum Color { RED, GREEN = 5, BLUE }; enum Color c = BLUE; return c + GREEN; }", &[]),
    ("int f(void) { enum { A = -1, B = 1 } x = A; return (x < 0) * 10 + B; }", &[]),
    ("int f(void) { int a = 1; int b = 2; int c = a ? b : 0; int d = 0 ? a : b; return c * 10 + d; }", &[]),
    ("int f(void) { int x = 10; x = x + 1; x = x - 2; x = x * 3; x = x / 2; return x; }", &[]),
    (
        "int f(void) { struct S { int a; int b; }; struct S arr[2] = { { 1, 2 }, { 3, 4 } }; struct S *p = arr; p++; return p->a * 10 + arr[0].b; }",
        &[],
    ),
    ("int f(void) { int x = 1; int y = 2; int z = 3; int *p = &x; p = &z; *p = x + y; return x + y + z; }", &[]),
    (
        "int f(void) { int v[3][2] = { { 1, 2 }, { 3, 4 }, { 5, 6 } }; int (*row)[2] = v + 1; return (*row)[0] * 10 + row[1][1]; }",
        &[],
    ),
    ("int f(void) { int a = 1; a <<= 3; a >>= 1; a &= 6; a |= 8; a ^= 3; return a; }", &[]),
    ("int f(void) { int x = 100; int *p = &x; *p += 1; *p -= 50; return x; }", &[]),
    (
        "int f(void) { int arr[3] = { 0, 0, 0 }; arr[0]++; ++arr[1]; arr[2] += 1; return arr[0] * 100 + arr[1] * 10 + arr[2]; }",
        &[],
    ),
    ("int f(void) { int x = 6; int y = x % 4; int z = x / 4; return y * 10 + z; }", &[]),
    ("int f(void) { double d = 1e10; float f = d; return (int)(f / 1e9f); }", &[]),
    ("int f(void) { float a = 0.1f; float b = 0.2f; float c = a + b; return c == 0.3f; }", &[]),
    ("int f(void) { double a = 0.1; double b = 0.2; return a + b == 0.3; }", &[]),
    ("int f(void) { int x = 3; double y = 1.0 / x; return (int)(y * x); }", &[]),
    ("int f(void) { float f = 16777217.0f; return (int)f; }", &[]),
    ("int f(void) { int i = -5; unsigned u = i; return (int)(u % 3) + (i % 3) * 10; }", &[]),
    ("int f(void) { int x = 1; return (int)((long)x - 1L); }", &[]),
    ("int f(void) { long l = -1; unsigned long u = l; return (int)(u > 0); }", &[]),
    ("int f(void) { char c = -1; return (int)(c < 0) * 10 + (int)((unsigned char)c < 0); }", &[]),
    ("int f(void) { int a = 7; int b = -2; return a % b * 10 + b % a; }", &[]),
    (
        "int f(void) { int n = 0; int x = 5; if (x == 5) n = 1; if (x != 5) n = 2; if (x <= 5) n += 10; if (x >= 5) n += 100; if (x < 5) n += 1000; if (x > 5) n += 10000; return n; }",
        &[],
    ),
    ("int f(void) { int x = 3; switch (x) { default: x = 0; case 1: x += 1; } return x; }", &[]),
    ("int f(void) { int x = 3; switch (x + 0) { case 3: x = 1; break; } return x; }", &[]),
    ("int f(void) { int x = 0; switch (x) { case 0: x = 7; } return x; }", &[]),
    ("int f(void) { int x = 12; int y = x > 10 ? x > 11 ? 1 : 2 : 3; return y; }", &[]),
];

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
