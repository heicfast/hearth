//! The lowering of a body's typed tree to its IR: a walk over the statements in order,
//! every expression's value in a virtual register of its type, every object in its
//! place. The walk has the semantics of `-O0`: nothing is kept in a register across a
//! statement, nothing is moved, and every conversion the typing pass made a node is an
//! instruction.
//!
//! A value of a structure, union or array type is held in memory: a virtual register of
//! such a type is the address of the bytes, a temporary's ([`Op::Temp`]) or an object's.
//! A bit-field is read and written by the instructions that mask and shift the storage
//! unit it lies in. A label is the index of the statement that marks its position — a
//! `case`, a `default` or a named label — or, from the count of the statements on, a
//! number the lowering counts for its control flow's own places.

use crate::TokenKind;
use crate::bind::{self, SymbolKind};
use crate::body::{self, ForInit, NO_STMT, Stmt};
use crate::declare::{self, NO_NODE, Span};
use crate::expr::{self, Args, Assign, Binary, Convert, Expr, NO_ARG, Unary};
use crate::fold::{self, Constant};
use crate::ir::{self, Ir, IrArg, IrAsm, Label, NO_LABEL, NO_REG, Op, VReg};
use crate::pp::expand::name_hash;
use crate::sema::{self, BINDING_FLAGS, ENUMERATOR, FUNCTION_NAME, NO_BINDING, PARAMETER, STATIC_OBJECT};
use crate::types::{self, Member, NO_NAME, NO_TYPE, Type, TypeId, TypeKind, VARIABLE_SIZE};

/// The tables the lowering reads, the typed tree's, and writes its records to.
pub trait Context: sema::Context {
    /// Appends an instruction; [`None`] when the tables have no room.
    fn push_ir(&mut self, ir: Ir) -> Option<u32>;
    fn ir(&self, index: u32) -> Ir;
    fn set_ir(&mut self, index: u32, ir: Ir);
    /// The count of the instructions, which is the index after the last.
    fn ir_count(&self) -> u32;
    /// The count of the body's statements, whose indices label their positions.
    fn stmt_count(&self) -> u32;
    /// Appends an argument record; [`None`] when the tables have no room.
    fn push_ir_arg(&mut self, arg: IrArg) -> Option<u32>;
    fn ir_arg(&self, index: u32) -> IrArg;
    fn set_ir_arg(&mut self, index: u32, arg: IrArg);
    /// Appends an entry of an `asm` statement's lists; [`None`] when the tables have no
    /// room.
    fn push_asm(&mut self, entry: IrAsm) -> Option<u32>;
    fn asm(&self, index: u32) -> IrAsm;
    fn set_asm(&mut self, index: u32, entry: IrAsm);
    /// The string the literals `tokens` spell, with the escapes decoded, as a constant
    /// of the unit's; its number, or [`None`] when the tables have no room.
    fn string_constant(&mut self, tokens: Span) -> Option<u32>;
}

/// What went wrong lowering a body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LowerError {
    /// The typed tree has a node the lowering does not read.
    Unsupported(&'static str),
    /// A table has no room for another record.
    OutOfStorage,
    /// An expression the lowering could not evaluate as a constant.
    NotConstant,
}

type Lowered<T> = Result<T, LowerError>;

/// The loops a statement may be nested in, innermost last: where their `break` and
/// their `continue` go.
const LOOPS: usize = 16;
/// The `switch` statements a statement may be nested in: where their `break` goes.
const SWITCHES: usize = 16;
/// The variably modified types a body may declare, each with its bound's value kept.
const BOUNDS: usize = 16;
/// The blocks a statement may be nested in, each with the storage its variably
/// modified objects took, given back at the block's end.
const BLOCKS: usize = 64;
/// The aggregates a braced initializer's items are filling at once, innermost last: the
/// object itself and each nested aggregate whose braces an item elided or a designator
/// descended into.
const FRAMES: usize = 32;

/// An object's place: the address of its first byte, its type, and the bit-field it is
/// within the storage unit at the address, if it is one.
#[derive(Debug, Clone, Copy)]
struct Place {
    address: VReg,
    ty: TypeId,
    /// A bit-field's offset in bits from the unit's start and its width; the unit's
    /// type is `ty`.
    bit_field: Option<(u8, u8)>,
    /// Whether the address record is an object's own, typed `ty`: a declared object's,
    /// a string constant's, a temporary's. Else it is computed as a pointer — a
    /// member's, an element's, a `*p`'s — and the object there is [`Lower::object`]'s.
    whole: bool,
}

/// An aggregate a braced initializer's items fill in order: its address, its type, and
/// the index of the subobject the next item fills.
#[derive(Debug, Clone, Copy)]
struct Frame {
    address: VReg,
    ty: TypeId,
    next: u32,
}

/// The lowering of one body.
struct Lower<'t, T> {
    tables: &'t mut T,
    /// The next virtual register.
    next: VReg,
    /// The next label above the statements' own.
    label: Label,
    /// The compound statement of the body being lowered, whose tree holds the labels
    /// its `goto`s name.
    body: u32,
    /// The open loops' `break` and `continue` labels and their order of opening,
    /// innermost last.
    loops: [(Label, Label, u32); LOOPS],
    /// How many loops are open.
    open_loops: usize,
    /// The open `switch` statements' end and `default` labels and their order of
    /// opening, innermost last.
    switches: [(Label, Label, u32); SWITCHES],
    /// How many `switch` statements are open.
    open_switches: usize,
    /// The openings of loops and switches so far: which a `break` ends is the one
    /// opened last, a loop's or a switch's.
    openings: u32,
    /// The typed nodes of the bounds of the variably modified types evaluated so far,
    /// and the register each bound's value is in.
    bounds: [(VReg, VReg); BOUNDS],
    /// The storage each open block's variably modified objects took: the number of
    /// their [`Op::Alloca`] instructions to give back at the block's end.
    taken: [u32; BLOCKS],
    /// The scope each open block's variably modified storage was taken under, which
    /// its [`Op::Alloca`]s and [`Op::Free`]s name: the emitter keeps the stack pointer
    /// of the scope's first alloca and gives the stack back to it.
    scopes: [u64; BLOCKS],
    /// The next scope's number.
    scope: u64,
    /// The typed argument of the next item of the initializer being lowered.
    next_item: u32,
    /// The nesting of the block being lowered, which a statement expression's block is
    /// one deeper than.
    depth: usize,
    /// The integer constants the latest instructions defined, the most recent at
    /// `constants` modulo [`CONSTANTS`]: the operands of the operation being lowered,
    /// which it folds when it reads them there. A constant the ring has dropped is
    /// left to the instructions.
    constants: [(VReg, TypeId, u64); CONSTANTS],
    /// How many constants have been defined.
    defined: usize,
}

/// The integer constants the lowering keeps at hand.
const CONSTANTS: usize = 16;

impl<'t, T: Context> Lower<'t, T> {
    fn new(tables: &'t mut T, statements: u32) -> Self {
        Lower {
            tables,
            next: 0,
            label: statements,
            body: 0,
            loops: [(NO_LABEL, NO_LABEL, 0); LOOPS],
            open_loops: 0,
            switches: [(NO_LABEL, NO_LABEL, 0); SWITCHES],
            openings: 0,
            open_switches: 0,
            bounds: [(NO_REG, NO_REG); BOUNDS],
            taken: [0; BLOCKS],
            scopes: [0; BLOCKS],
            scope: 0,
            next_item: NO_REG,
            depth: 0,
            constants: [(NO_REG, NO_TYPE, 0); CONSTANTS],
            defined: 0,
        }
    }

    fn reg(&mut self) -> VReg {
        let reg = self.next;
        self.next += 1;
        reg
    }

    fn mark(&mut self) -> Label {
        let label = self.label;
        self.label += 1;
        label
    }

    /// Emits the instruction with a fresh result register, and returns the register.
    fn emit(&mut self, ir: Ir) -> Lowered<VReg> {
        let a = self.reg();
        self.define(ir, a)?;
        Ok(a)
    }

    /// Emits the instruction as its record says it, defining the register its `a`
    /// names or none.
    fn emit_into(&mut self, ir: Ir) -> Lowered<()> {
        self.tables.push_ir(ir).ok_or(LowerError::OutOfStorage)?;
        Ok(())
    }

    /// Emits the instruction as defining the register `a`.
    fn define(&mut self, ir: Ir, a: VReg) -> Lowered<()> {
        self.emit_into(ir.into(a))
    }

    /// The position the next instruction takes.
    fn here(&self) -> Label {
        self.tables.ir_count()
    }

    fn jump(&mut self, label: Label) -> Lowered<()> {
        self.emit_into(Ir::new(Op::Jmp, NO_TYPE).with(u64::from(label)))
    }

    fn place_label(&mut self, label: Label) -> Lowered<()> {
        self.emit_into(Ir::new(Op::Label, NO_TYPE).with(u64::from(label)))
    }

    /// Goes to `then` when the register `condition` is not zero, and to `otherwise`
    /// when it is.
    fn branch(&mut self, condition: VReg, then: Label, otherwise: Label) -> Lowered<()> {
        self.emit_into(Ir::new(Op::Br, self.int()).into(condition).over(NO_REG, otherwise).with(u64::from(then)))
    }

    fn constant(&mut self, bits: u64, ty: TypeId) -> Lowered<VReg> {
        let a = self.reg();
        self.constants[self.defined % CONSTANTS] = (a, ty, bits);
        self.defined += 1;
        self.define(Ir::new(Op::Const, ty).with(bits), a)?;
        Ok(a)
    }

    /// The integer constant the register `register` holds, when the ring still has it.
    fn held(&self, register: VReg) -> Option<Constant> {
        self.constants
            .iter()
            .take(self.defined.min(CONSTANTS))
            .find(|(held, ..)| *held == register)
            .and_then(|(_, ty, bits)| Constant::of(*bits, &self.ty(self.bare(*ty))))
    }

    /// `left op right` as a constant of the integer type `ty`, when both operands are
    /// constants the ring holds.
    fn folded_binary(&self, op: Binary, left: VReg, right: VReg, ty: TypeId) -> Option<u64> {
        let ty = self.ty(self.bare(ty));
        fold::binary(op, self.held(left)?, self.held(right)?, &ty)
    }

    /// The type `int`.
    fn int(&self) -> TypeId {
        TypeKind::Int as TypeId
    }

    /// The type an address's arithmetic is done in: `unsigned long` on x86-64.
    fn address(&self) -> TypeId {
        TypeKind::ULong as TypeId
    }

    fn ty(&self, id: TypeId) -> Type {
        self.tables.ty(id)
    }

    /// The type without its qualifiers.
    fn bare(&self, id: TypeId) -> TypeId {
        crate::bind::unqualified(self.tables, id)
    }

    /// The bytes an object of the type takes, or [`None`] for a variably modified type,
    /// whose size is computed from its bound ([`Self::bytes`]).
    fn size(&self, ty: TypeId) -> Option<u64> {
        let size = self.ty(self.bare(ty)).size;
        (size != VARIABLE_SIZE).then_some(size)
    }

    /// The value of the bound of the variably modified type `ty`, evaluated at its
    /// first use here and kept: the register it is in. A type's bound is its record's
    /// typed node, which a typedef's type shares with the objects declared of it.
    fn bound(&mut self, ty: TypeId) -> Lowered<VReg> {
        let node = self.ty(self.bare(ty)).record;
        if let Some((_, reg)) = self.bounds.iter().find(|(found, _)| *found == node) {
            return Ok(*reg);
        }
        let value = self.value(node)?;
        let free = self.bounds.iter_mut().find(|(found, _)| *found == NO_REG).ok_or(LowerError::OutOfStorage)?;
        *free = (node, value);
        Ok(value)
    }

    /// The bytes an object of the type `ty` takes: a constant's, with no register, or
    /// a variably modified type's: its bound's value in a register, and the size of
    /// its element.
    fn bytes(&mut self, ty: TypeId) -> Lowered<(VReg, u64)> {
        let bare = self.bare(ty);
        let size = self.ty(bare).size;
        if size != VARIABLE_SIZE {
            return Ok((NO_REG, size));
        }
        let bound = self.bound(bare)?;
        let element = self.ty(self.bare(self.ty(bare).target)).size;
        Ok((bound, element))
    }

    /// The bytes an object of the type takes, as a value in a register.
    fn bytes_value(&mut self, ty: TypeId) -> Lowered<VReg> {
        let (bound, element) = self.bytes(ty)?;
        match bound {
            NO_REG => self.constant(element, self.address()),
            bound => {
                // The bound as the address type counts the bytes: a bound of a narrower
                // type is converted first, as an operand of pointer arithmetic is.
                let node = self.ty(self.bare(ty)).record;
                let bound = self.converted_value(bound, self.tables.typed(node).ty, self.address())?;
                self.in_bytes(bound, element)
            }
        }
    }

    /// Whether a value of the type is held in memory.
    fn in_memory(&self, ty: TypeId) -> bool {
        matches!(self.ty(self.bare(ty)).kind, TypeKind::Struct | TypeKind::Union | TypeKind::Array)
    }

    fn is_float(&self, ty: TypeId) -> bool {
        self.ty(self.bare(ty)).is_floating()
    }

    /// Whether the type is an aggregate an initializer's braces fill: a structure, a
    /// union or an array.
    fn aggregate(&self, ty: TypeId) -> bool {
        self.in_memory(ty)
    }

    /// The parse node the typed node `node` was read from.
    fn from(&self, node: VReg) -> u32 {
        self.tables.typed_from(node)
    }

    /// The name a typed node's identifier names.
    fn name_of(typed: sema::Typed) -> u64 {
        match typed.node {
            Expr::Ident(name) => name,
            _ => NO_NAME,
        }
    }

    /// An integer operation on two operands of the type `ty`.
    fn binary(&mut self, op: Binary, left: VReg, right: VReg, ty_id: TypeId) -> Lowered<VReg> {
        if let Some(bits) = self.folded_binary(op, left, right, ty_id) {
            return self.constant(bits, ty_id);
        }
        // The identities: a sum or a difference with zero, a product or a quotient by
        // one, is the other operand — a constant of the operation's own type, so the
        // operand has been converted to it.
        let ty = self.ty(self.bare(ty_id));
        let (zero, one) = (Constant::of(0, &ty), Constant::of(1, &ty));
        let is = |register: VReg, constant: Option<Constant>| constant.is_some() && self.held(register) == constant;
        let identity = match op {
            Binary::Add | Binary::Sub if is(right, zero) => Some(left),
            Binary::Add if is(left, zero) => Some(right),
            Binary::Mul | Binary::Div if is(right, one) => Some(left),
            _ => None,
        };
        if let Some(operand) = identity {
            return Ok(operand);
        }
        self.emit(Ir::new(Op::Bin, ty_id).over(left, right).with(ir::binary(op)))
    }

    /// The address `base` bytes `offset` further, folded when the offset is zero.
    fn offset(&mut self, base: VReg, offset: u64) -> Lowered<VReg> {
        if offset == 0 {
            return Ok(base);
        }
        let bytes = self.constant(offset, self.address())?;
        self.binary(Binary::Add, base, bytes, self.address())
    }

    /// The address `base` further by `count` elements of `size` bytes, the count a
    /// value of the type `count_ty`.
    fn scaled(&mut self, base: VReg, count: VReg, count_ty: TypeId, size: u64) -> Lowered<VReg> {
        let count = self.converted_value(count, count_ty, self.address())?;
        let bytes = self.constant(size, self.address())?;
        let bytes = self.binary(Binary::Mul, count, bytes, self.address())?;
        self.binary(Binary::Add, base, bytes, self.address())
    }

    /// A temporary of the type `ty`'s size for the function's duration.
    fn temp(&mut self, ty: TypeId) -> Lowered<VReg> {
        let Some(size) = self.size(ty) else {
            return Err(LowerError::Unsupported("a temporary of a variably modified type"));
        };
        self.emit(Ir::new(Op::Temp, ty).with(size))
    }

    /// Copies a value in memory of the type `ty` from the address `from` to the
    /// address `to`.
    fn copy(&mut self, to: VReg, from: VReg, ty: TypeId) -> Lowered<()> {
        let Some(size) = self.size(ty) else {
            return Err(LowerError::Unsupported("copying a variably modified type"));
        };
        self.emit_into(Ir::new(Op::Memcpy, ty).into(to).over(from, NO_REG).with(size))
    }

    /// The next typed item of the initializer being lowered, or [`None`] when the pass
    /// recorded no more.
    fn item(&mut self) -> Option<VReg> {
        if self.next_item == NO_REG {
            return None;
        }
        let arg = self.tables.typed_arg(self.next_item);
        self.next_item = arg.next;
        Some(arg.expr)
    }

    /// Opens a loop whose `break` goes to `brk` and whose `continue` to `again`.
    fn open_loop(&mut self, brk: Label, again: Label) -> Lowered<()> {
        let at = self.open_loops;
        let opened = self.next_opening();
        *self.loops.get_mut(at).ok_or(LowerError::OutOfStorage)? = (brk, again, opened);
        self.open_loops += 1;
        Ok(())
    }

    fn close_loop(&mut self) {
        self.open_loops -= 1;
    }

    /// The number of the next opening of a loop or a switch, in order.
    fn next_opening(&mut self) -> u32 {
        self.openings += 1;
        self.openings
    }

    /// Opens a `switch` whose `break` goes to `end`; its `default`'s label is set as
    /// its cases' tests are emitted, or stays [`NO_LABEL`].
    fn open_switch(&mut self, end: Label) -> Lowered<()> {
        let at = self.open_switches;
        let opened = self.next_opening();
        *self.switches.get_mut(at).ok_or(LowerError::OutOfStorage)? = (end, NO_LABEL, opened);
        self.open_switches += 1;
        Ok(())
    }

    fn close_switch(&mut self) {
        self.open_switches -= 1;
    }

    /// The innermost open `switch`.
    fn switch(&mut self) -> Lowered<&mut (Label, Label, u32)> {
        let at = self.open_switches.checked_sub(1).ok_or(LowerError::Unsupported("a case outside a switch"))?;
        self.switches.get_mut(at).ok_or(LowerError::OutOfStorage)
    }
}

/// Lowers the body `body`, a compound statement, to its IR in the tables.
/// The checked arithmetic builtin of the hashed `name`: the operation it does, or
/// [`None`] for any other name.
fn checked(name: u64) -> Option<Binary> {
    use crate::pp::expand::name_hash;
    [
        (name_hash(b"__builtin_add_overflow"), Binary::Add),
        (name_hash(b"__builtin_sub_overflow"), Binary::Sub),
        (name_hash(b"__builtin_mul_overflow"), Binary::Mul),
    ]
    .into_iter()
    .find(|(known, _)| *known == name)
    .map(|(_, operation)| operation)
}

pub fn lower<T: Context>(tables: &mut T, body: u32) -> Lowered<()> {
    let statements = tables.stmt_count();
    let mut lowering = Lower::new(tables, statements);
    // A `goto` names a label of the body's own statements, never one of a body read
    // before it: the label is looked for in the body's tree.
    lowering.body = body;
    lowering.block(body, 0)
}

impl<T: Context> Lower<'_, T> {
    /// The statements of the compound statement `block` nested `depth` blocks deep,
    /// one after another; the storage its variably modified objects took is given back
    /// at its end.
    fn block(&mut self, block: u32, depth: usize) -> Lowered<()> {
        let Stmt::Compound { first, .. } = self.tables.stmt(block) else {
            return Err(LowerError::Unsupported("a body that is not a block"));
        };
        let taken = *self.taken.get(depth).ok_or(LowerError::OutOfStorage)?;
        let outer = self.depth;
        self.depth = depth;
        let mut next = first;
        while next != body::NO_STMT {
            self.statement(next, depth)?;
            next = self.tables.next_stmt(next);
        }
        self.depth = outer;
        for _ in taken..self.taken[depth] {
            self.emit_into(Ir::new(Op::Free, NO_TYPE).with(self.scopes[depth]))?;
        }
        Ok(())
    }

    fn statement(&mut self, at: u32, depth: usize) -> Lowered<()> {
        match self.tables.stmt(at) {
            Stmt::Compound { .. } => self.block(at, depth + 1),
            Stmt::Expr { .. } => {
                let root = self.tables.operands(at).first;
                if root != NO_REG {
                    self.value(root)?;
                }
                Ok(())
            }
            Stmt::Decl { declaration, .. } => self.declaration(declaration, depth),
            Stmt::Return { .. } => {
                let value = self.tables.operands(at).first;
                let (a, ty) = match value {
                    NO_REG => (NO_REG, NO_TYPE),
                    value => (self.value(value)?, self.tables.typed(value).ty),
                };
                self.emit_into(Ir::new(Op::Ret, ty).into(a))
            }
            Stmt::Null(..) => Ok(()),
            Stmt::If { then, otherwise, .. } => {
                let condition = self.value(self.tables.operands(at).first)?;
                let (then_label, end) = (self.mark(), self.mark());
                match otherwise {
                    None => {
                        self.branch(condition, then_label, end)?;
                        self.place_label(then_label)?;
                        self.statement(then, depth)?;
                    }
                    Some(otherwise) => {
                        let else_ = self.mark();
                        self.branch(condition, then_label, else_)?;
                        self.place_label(then_label)?;
                        self.statement(then, depth)?;
                        self.jump(end)?;
                        self.place_label(else_)?;
                        self.statement(otherwise, depth)?;
                    }
                }
                self.place_label(end)
            }
            Stmt::While { body, .. } => {
                let top = self.mark();
                self.place_label(top)?;
                let condition = self.value(self.tables.operands(at).first)?;
                let (body_label, end) = (self.mark(), self.mark());
                self.branch(condition, body_label, end)?;
                self.place_label(body_label)?;
                self.open_loop(end, top)?;
                self.statement(body, depth)?;
                self.close_loop();
                self.jump(top)?;
                self.place_label(end)
            }
            Stmt::DoWhile { body, .. } => {
                let top = self.mark();
                self.place_label(top)?;
                let (end, again) = (self.mark(), self.mark());
                self.open_loop(end, again)?;
                self.statement(body, depth)?;
                self.close_loop();
                self.place_label(again)?;
                let condition = self.value(self.tables.operands(at).first)?;
                self.branch(condition, top, end)?;
                self.place_label(end)
            }
            Stmt::For { init, body, .. } => {
                // The pass typed the initial expression, the condition and the step as
                // the statement's three operands; a declaration is its own statement.
                let operands = self.tables.operands(at);
                match init {
                    Some(ForInit::Decl { declaration, .. }) => self.declaration(declaration, depth)?,
                    Some(ForInit::Expr(..)) => {
                        self.value(operands.first)?;
                    }
                    None => {}
                }
                let top = self.mark();
                self.place_label(top)?;
                let end = self.mark();
                if operands.second != NO_REG {
                    let condition = self.value(operands.second)?;
                    let body_label = self.mark();
                    self.branch(condition, body_label, end)?;
                    self.place_label(body_label)?;
                }
                let again = self.mark();
                self.open_loop(end, again)?;
                self.statement(body, depth)?;
                self.close_loop();
                self.place_label(again)?;
                if operands.third != NO_REG {
                    self.value(operands.third)?;
                }
                self.jump(top)?;
                self.place_label(end)
            }
            Stmt::Switch { body, .. } => {
                let condition = self.value(self.tables.operands(at).first)?;
                let end = self.mark();
                self.open_switch(end)?;
                self.case_tests(condition, body)?;
                let default = self.switch()?.1;
                self.jump(if default == NO_LABEL { end } else { default })?;
                self.statement(body, depth)?;
                self.close_switch();
                self.place_label(end)
            }
            Stmt::Case { body, .. } | Stmt::Default { body, .. } => {
                self.place_label(at)?;
                self.statement(body, depth)
            }
            Stmt::Break(..) => {
                // The innermost construct a `break` ends: a loop opened inside the
                // switch ends there, not at the switch's end.
                let loop_is_innermost = self.open_loops > 0
                    && (self.open_switches == 0
                        || self.loops[self.open_loops - 1].2 > self.switches[self.open_switches - 1].2);
                let target = if loop_is_innermost {
                    self.loops[self.open_loops - 1].0
                } else if self.open_switches > 0 {
                    self.switch()?.0
                } else {
                    return Err(LowerError::Unsupported("a break outside a loop or a switch"));
                };
                self.jump(target)
            }
            Stmt::Continue(..) => {
                let again = self
                    .open_loops
                    .checked_sub(1)
                    .and_then(|at| self.loops.get(at))
                    .map_or(NO_LABEL, |(_, again, _)| *again);
                if again == NO_LABEL {
                    return Err(LowerError::Unsupported("a continue outside a loop"));
                }
                self.jump(again)
            }
            Stmt::Goto(name, ..) => self.jump(self.label_of(name)?),
            Stmt::Label(_, labeled, ..) => {
                self.place_label(at)?;
                self.statement(labeled, depth)
            }
            Stmt::Asm { template, outputs, inputs, clobbers, labels, qualifiers, .. } => {
                // The operands' typed nodes, as the typing pass linked them.
                let typed = self.tables.operands(at);
                let operands = self.asm_operands(
                    Args { first: typed.first, count: outputs.count },
                    Args { first: typed.second, count: inputs.count },
                )?;
                let clobbers = self.asm_clobbers(clobbers)?;
                let labels = self.asm_labels(labels)?;
                let template = self.tables.string_constant(template).ok_or(LowerError::OutOfStorage)?;
                self.emit_into(Ir::assembling(template, qualifiers).into(operands).over(clobbers, labels))
            }
        }
    }

    /// The entries of the operands of an `asm` statement, its outputs' then its inputs',
    /// each in its list's order; the first's index, or [`NO_REG`] when there are none.
    /// An output's register is its object's address, which the emitter stores the
    /// output's register to; an input's is its value, or its object's address when its
    /// constraint takes memory alone, as the pass typed it an lvalue.
    fn asm_operands(&mut self, outputs: Args, inputs: Args) -> Lowered<VReg> {
        let (mut first, mut last) = (NO_REG, NO_REG);
        for (list, output) in [(outputs, true), (inputs, false)] {
            let mut at = list.first;
            while at != NO_ARG {
                let node = self.tables.typed_arg(at).expr;
                let Expr::AsmOperand { name, constraint, expression } = self.tables.typed(node).node else {
                    return Err(LowerError::Unsupported("an asm operand outside its statement"));
                };
                let value = if output || self.tables.typed(node).lvalue {
                    self.place(expression)?.address
                } else {
                    self.value(expression)?
                };
                let constraint = self.tables.string_constant(constraint).ok_or(LowerError::OutOfStorage)?;
                let name = if name == NO_NODE { NO_NAME } else { self.tables.name(name) };
                last = self.link(last, IrAsm::operand(value, constraint, name, self.tables.typed(node).ty))?;
                if first == NO_REG {
                    first = last;
                }
                at = self.tables.typed_arg(at).next;
            }
        }
        Ok(first)
    }

    /// The entries of the clobbers of an `asm` statement, the string literals within
    /// the tokens `span`, one or more a clobber: the first's index, or [`NO_REG`].
    fn asm_clobbers(&mut self, span: Span) -> Lowered<VReg> {
        let (mut first, mut last) = (NO_REG, NO_REG);
        let mut at = span.start;
        while at < span.end {
            let start = at;
            while self.tables.kind(at) == TokenKind::StringLiteral {
                at += 1;
            }
            if at == start {
                return Err(LowerError::Unsupported("a clobber that is not a string"));
            }
            let constant = self.tables.string_constant(Span { start, end: at }).ok_or(LowerError::OutOfStorage)?;
            last = self.link(last, IrAsm::clobber(constant))?;
            if first == NO_REG {
                first = last;
            }
            if self.tables.kind(at) == TokenKind::Comma {
                at += 1;
            }
        }
        Ok(first)
    }

    /// The entries of the labels an `asm goto` may reach, the names within the tokens
    /// `span`: each is the index of the labeled statement, which is its label in the IR;
    /// the first's index, or [`NO_REG`].
    fn asm_labels(&mut self, span: Span) -> Lowered<VReg> {
        let (mut first, mut last) = (NO_REG, NO_REG);
        for at in span.start..span.end {
            if self.tables.kind(at) != TokenKind::Identifier {
                continue;
            }
            let name = self.tables.name(at);
            last = self.link(last, IrAsm::label(self.label_of(name)?, name))?;
            if first == NO_REG {
                first = last;
            }
        }
        Ok(first)
    }

    /// Appends the entry `entry` to an `asm` statement's list after its last entry
    /// `last`, or as the list's first when `last` is [`NO_REG`]; the entry's index.
    fn link(&mut self, last: u32, entry: IrAsm) -> Lowered<u32> {
        let pushed = self.tables.push_asm(entry).ok_or(LowerError::OutOfStorage)?;
        if last != NO_REG {
            let mut previous = self.tables.asm(last);
            previous.next = pushed;
            self.tables.set_asm(last, previous);
        }
        Ok(pushed)
    }

    /// The index of the statement the label `name` marks, which the jumps to the name
    /// go to.
    fn label_of(&self, name: u64) -> Lowered<u32> {
        self.labeled(self.body, name)?.ok_or(LowerError::Unsupported("a label the body does not have"))
    }

    /// The statement of the tree at `at` that the label `name` marks, the first in
    /// statement order. The reader pushes a statement after the statements it holds, so
    /// the statements of a body end at its compound statement and begin below its
    /// first: the body's labels are found by walking its tree, which leaves out every
    /// statement of a body read before it.
    fn labeled(&self, at: u32, name: u64) -> Lowered<Option<u32>> {
        let children: [u32; 2] = match self.tables.stmt(at) {
            Stmt::Label(found, ..) if found == name => return Ok(Some(at)),
            Stmt::Compound { first, .. } => {
                let mut next = first;
                while next != NO_STMT {
                    if let Some(found) = self.labeled(next, name)? {
                        return Ok(Some(found));
                    }
                    next = self.tables.next_stmt(next);
                }
                [NO_STMT, NO_STMT]
            }
            Stmt::If { then, otherwise, .. } => [then, otherwise.unwrap_or(NO_STMT)],
            Stmt::While { body, .. }
            | Stmt::DoWhile { body, .. }
            | Stmt::For { body, .. }
            | Stmt::Switch { body, .. } => [body, NO_STMT],
            Stmt::Label(_, labeled, ..) | Stmt::Case { body: labeled, .. } | Stmt::Default { body: labeled, .. } => {
                [labeled, NO_STMT]
            }
            _ => [NO_STMT, NO_STMT],
        };
        for child in children.into_iter().filter(|child| *child != NO_STMT && *child != at) {
            if let Some(found) = self.labeled(child, name)? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// The tests of the `switch` whose condition's value is in `condition`: every
    /// `case` of the statement `at` and of the statements within it, outside a `switch`
    /// of its own, is compared and branched to the `case`'s statement; the `default`'s
    /// label is recorded for the switch.
    fn case_tests(&mut self, condition: VReg, at: u32) -> Lowered<()> {
        let children: [u32; 2] = match self.tables.stmt(at) {
            Stmt::Switch { .. } => return Ok(()),
            Stmt::Case { body, .. } => {
                let value = self.value(self.tables.operands(at).first)?;
                let equal =
                    self.emit(Ir::new(Op::Cmp, self.int()).over(condition, value).with(ir::binary(Binary::Eq)))?;
                // The next test follows, at its own label.
                let next = self.mark();
                self.branch(equal, at, next)?;
                self.place_label(next)?;
                [body, NO_STMT]
            }
            Stmt::Default { body, .. } => {
                self.switch()?.1 = at;
                [body, NO_STMT]
            }
            Stmt::Compound { first, .. } => {
                let mut next = first;
                while next != NO_STMT {
                    self.case_tests(condition, next)?;
                    next = self.tables.next_stmt(next);
                }
                [NO_STMT, NO_STMT]
            }
            Stmt::If { then, otherwise, .. } => [then, otherwise.unwrap_or(NO_STMT)],
            Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::For { body, .. } => [body, NO_STMT],
            Stmt::Label(_, labeled, ..) => [labeled, NO_STMT],
            _ => [NO_STMT, NO_STMT],
        };
        for child in children.into_iter().filter(|child| *child != NO_STMT && *child != at) {
            self.case_tests(condition, child)?;
        }
        Ok(())
    }

    /// A block declaration: a variably modified type's bound is evaluated here, a
    /// typedef's as much as an object's; an automatic object of such a type takes its
    /// storage from the stack for its block; an automatic object's initializer is
    /// stored into it. An object of static storage duration is written by the unit.
    fn declaration(&mut self, declaration: u32, depth: usize) -> Lowered<()> {
        let record = self.tables.body_declaration(declaration);
        if record.specs == NO_NODE {
            return Ok(());
        }
        let specs = self.tables.specifier(record.specs);
        let typedef = specs.storage & declare::TYPEDEF != 0;
        let stored = specs.storage & (declare::EXTERN | declare::STATIC) != 0;
        for at in record.declarators.start..record.declarators.end {
            let init = self.tables.init_declarator(at);
            let ty = self.tables.declarator_type(at);
            if ty == NO_TYPE {
                return Err(LowerError::Unsupported("a declarator without a type"));
            }
            if self.ty(self.bare(ty)).is_variable() {
                let size = self.bytes_value(ty)?;
                if !typedef && !stored {
                    // The object's place is this storage, which [`Op::Local`] names by
                    // the declarator.
                    // The block's first alloca opens a scope the emitter keeps the stack
                    // pointer under; the block's frees give the stack back to it.
                    let taken = self.taken.get_mut(depth).ok_or(LowerError::OutOfStorage)?;
                    if *taken == 0 {
                        let scope = self.scopes.get_mut(depth).ok_or(LowerError::OutOfStorage)?;
                        *scope = self.scope;
                        self.scope += 1;
                    }
                    self.emit(Ir::new(Op::Alloca, ty).over(size, at).with(self.scopes[depth]))?;
                    *self.taken.get_mut(depth).ok_or(LowerError::OutOfStorage)? += 1;
                }
            }
            if !typedef && !stored && init.initializer != NO_NODE {
                let address = self.emit(Ir::new(Op::Local, ty).with(u64::from(at)))?;
                self.initialize(Place { address, ty, bit_field: None, whole: true }, init.initializer)?;
            }
        }
        Ok(())
    }

    /// Stores the initializer `initializer` into the object at `place`, item by item as
    /// the pass typed them. A braced initializer of an aggregate zeroes the object and
    /// fills its subobjects with its items, in order or by their designators, the braces
    /// of its nested aggregates elided or not as they are written; one of a scalar holds
    /// the scalar's value, or nothing. A string literal that initializes an array of its
    /// element type fills it from its start and zeroes the rest; another value is
    /// converted to the place's type and stored, or copied.
    fn initialize(&mut self, place: Place, initializer: u32) -> Lowered<()> {
        let record = self.tables.initializer(initializer);
        let saved = self.next_item;
        self.next_item = self.tables.initializer_types(initializer).first;
        let found = if record.braced {
            self.braced(place, record.span)
        } else if let Some(item) = self.item() {
            if self.in_memory(place.ty) && matches!(self.tables.typed(item).node, Expr::Str(_)) {
                self.fill_string(place, item)
            } else {
                self.store_item(place, item)
            }
        } else {
            Err(LowerError::Unsupported("an initializer without a value"))
        };
        self.next_item = saved;
        found
    }

    /// A braced initializer of the tokens `span` into the object at `place`: an
    /// aggregate's zeroes the object and its items fill its subobjects ([`Self::fill`]);
    /// a scalar's holds its one item's value, or zeroes it when it holds nothing.
    fn braced(&mut self, place: Place, span: Span) -> Lowered<()> {
        if !self.aggregate(place.ty) {
            if span.end - span.start <= 2 {
                return self.zero(place);
            }
            let item = self.item().ok_or(LowerError::Unsupported("an initializer without a value"))?;
            return self.store_item(place, item);
        }
        self.zero(place)?;
        let mut stack = [Frame { address: place.address, ty: place.ty, next: 0 }; FRAMES];
        self.fill(&mut stack, 1, span)
    }

    /// The items of the braced list of the tokens `span` into the aggregate whose frame
    /// is at `depth` in `stack`, the frames above it the aggregates whose braces the
    /// items elided. An item with a designator fills the subobject the designator names
    /// in the innermost aggregate, a chain of designators descending into it; a braced
    /// item fills the innermost aggregate's next subobject with a list of its own; a
    /// plain item fills the first scalar down from that subobject, through the aggregates
    /// whose braces are elided ([`Self::descend`]). An item past the last subobject of
    /// the whole object is read for nothing: the pass typed it, and it is not evaluated.
    fn fill(&mut self, stack: &mut [Frame; FRAMES], mut depth: usize, span: Span) -> Lowered<()> {
        // The frame of this list: an item's advance moves no frame below it, as the
        // braced item that entered this list moves its owner's next itself.
        let floor = depth;
        let mut at = span.start + 1;
        while at < span.end && self.tables.kind(at) != TokenKind::RBrace {
            while matches!(self.tables.kind(at), TokenKind::Period | TokenKind::LBracket) {
                let top = stack[depth - 1];
                let index = self.designated(top.ty, at)?;
                at = sema::group_end(&mut *self.tables, at).map_err(|_| LowerError::NotConstant)?;
                stack[depth - 1].next = index;
                // `.a.b`: the designator after `a` names a subobject of `a`.
                if matches!(self.tables.kind(at), TokenKind::Period | TokenKind::LBracket) {
                    let (member, _) = self
                        .member_at(top.ty, index)
                        .ok_or(LowerError::Unsupported("a designator of a member the type has not"))?;
                    let address = self.offset(top.address, u64::from(member.offset))?;
                    *stack.get_mut(depth).ok_or(LowerError::OutOfStorage)? = Frame { address, ty: member.ty, next: 0 };
                    depth += 1;
                }
            }
            if self.tables.kind(at) == TokenKind::Assign {
                at += 1;
            }
            let end = sema::item_end(&mut *self.tables, at, span.end).map_err(|_| LowerError::NotConstant)?;
            let top = stack[depth - 1];
            if let Some((member, _)) = self.member_at(top.ty, top.next) {
                let place = self.member_place(top.address, member)?;
                if self.tables.kind(at) == TokenKind::LBrace {
                    if self.aggregate(member.ty) {
                        // The braces are the subobject's own: its items fill it from its first.
                        *stack.get_mut(depth).ok_or(LowerError::OutOfStorage)? =
                            Frame { address: place.address, ty: member.ty, next: 0 };
                        self.fill(stack, depth + 1, Span { start: at, end })?;
                    } else {
                        self.scalar_braces(place, Span { start: at, end })?;
                    }
                    depth = self.advance(stack, depth, floor);
                } else if self.next_item_string(&place) {
                    // A string literal is written for the array it is an item of, as its
                    // braces would be: it fills that subobject, and no smaller one.
                    let item = self.item().ok_or(LowerError::Unsupported("an initializer without a value"))?;
                    let Expr::Convert(Convert::Decay, literal) = self.tables.typed(item).node else {
                        return Err(LowerError::Unsupported("a string literal item that is not one"));
                    };
                    self.fill_string(place, literal)?;
                    depth = self.advance(stack, depth, floor);
                } else if let Some((place, owner)) = self.descend(stack, depth)? {
                    let item = self.item().ok_or(LowerError::Unsupported("an initializer without a value"))?;
                    self.store_item(place, item)?;
                    depth = self.advance(stack, owner, floor);
                }
            }
            at = end;
            if self.tables.kind(at) == TokenKind::Comma {
                at += 1;
            }
        }
        Ok(())
    }

    /// Whether the item to be read next is a string literal and `place` an array, which
    /// it fills as a whole: the pass typed an item of a braced list as a value, a string
    /// literal's as its decay, so the literal is the decay's operand.
    fn next_item_string(&mut self, place: &Place) -> bool {
        if !self.in_memory(place.ty) || self.next_item == NO_REG {
            return false;
        }
        let item = self.tables.typed_arg(self.next_item).expr;
        matches!(self.tables.typed(item).node, Expr::Convert(Convert::Decay, operand) if matches!(self.tables.typed(operand).node, Expr::Str(_)))
    }

    /// A braced item of the scalar subobject at `place`, the tokens `span`: its one
    /// item's value, when it has one; the object was zeroed, and more are nothing.
    fn scalar_braces(&mut self, place: Place, span: Span) -> Lowered<()> {
        if span.end - span.start <= 2 {
            return Ok(());
        }
        let item = self.item().ok_or(LowerError::Unsupported("an initializer without a value"))?;
        self.store_item(place, item)
    }

    /// The scalar a plain item fills, and the depth in `stack` of the aggregate that owns
    /// it: the innermost aggregate's next subobject, and, while that is an aggregate, a
    /// frame is opened for it and its first subobject taken. [`None`] when the innermost
    /// aggregate has no subobject left.
    fn descend(&mut self, stack: &mut [Frame; FRAMES], mut depth: usize) -> Lowered<Option<(Place, usize)>> {
        loop {
            let top = stack[depth - 1];
            let Some((member, _)) = self.member_at(top.ty, top.next) else {
                return Ok(None);
            };
            let place = self.member_place(top.address, member)?;
            if !self.aggregate(member.ty) {
                return Ok(Some((place, depth)));
            }
            *stack.get_mut(depth).ok_or(LowerError::OutOfStorage)? =
                Frame { address: place.address, ty: member.ty, next: 0 };
            depth += 1;
        }
    }

    /// The depth in `stack` of the innermost aggregate with a subobject left once the one
    /// at the `depth`th frame's next is filled: that frame's next moves on, and a frame
    /// past its last subobject is closed and its owner's next moves on in turn, down to
    /// the `floor`th frame at the most, which stays with its next past its last subobject
    /// when it is filled: a braced list filling it answers for it to its own owner, and
    /// a designator may still name one of its subobjects.
    fn advance(&self, stack: &mut [Frame; FRAMES], mut depth: usize, floor: usize) -> usize {
        loop {
            stack[depth - 1].next += 1;
            let top = stack[depth - 1];
            if depth == floor || self.member_at(top.ty, top.next).is_some() {
                return depth;
            }
            depth -= 1;
        }
    }

    /// A string literal, the typed node `literal` of the literal itself, into the array
    /// at `place`, whose element type it spells: the array is zeroed, and the literal's
    /// bytes, its terminator included, are copied into as many as they take.
    fn fill_string(&mut self, place: Place, literal: VReg) -> Lowered<()> {
        let bytes = self
            .size(self.tables.typed(literal).ty)
            .ok_or(LowerError::Unsupported("a string of a variably modified type"))?;
        let size = self.size(place.ty).ok_or(LowerError::Unsupported("an array of a variably modified type"))?;
        self.zero(place)?;
        let from = self.value(literal)?;
        self.emit_into(Ir::new(Op::Memcpy, place.ty).into(place.address).over(from, NO_REG).with(bytes.min(size)))
    }

    /// Zeroes the object at `place`: eight, four, two and one bytes at a time as its
    /// size takes each, and a loop over a variably modified object's bytes.
    fn zero(&mut self, place: Place) -> Lowered<()> {
        let Some(size) = self.size(place.ty) else {
            return self.zero_variable(place);
        };
        let mut offset = 0u64;
        while offset < size {
            let left = size - offset;
            let (width, ty) = if left >= 8 {
                (8, TypeKind::ULong as TypeId)
            } else if left >= 4 {
                (4, TypeKind::UInt as TypeId)
            } else if left >= 2 {
                (2, TypeKind::UShort as TypeId)
            } else {
                (1, TypeKind::UChar as TypeId)
            };
            let address = self.offset(place.address, offset)?;
            let zero = self.constant(0, ty)?;
            self.emit_into(Ir::new(Op::Store, ty).into(zero).over(address, NO_REG))?;
            offset += width;
        }
        Ok(())
    }

    /// Zeroes a variably modified object at `place`: a byte at a time, from its start
    /// to the end its size names, with the offset kept in a temporary.
    fn zero_variable(&mut self, place: Place) -> Lowered<()> {
        let address = self.address();
        let size = self.bytes_value(place.ty)?;
        let offset = self.temp(address)?;
        let zero = self.constant(0, address)?;
        self.emit_into(Ir::new(Op::Store, address).into(zero).over(offset, NO_REG))?;
        let (top, body, end) = (self.here(), self.mark(), self.mark());
        let current = self.emit(Ir::new(Op::Load, address).over(offset, NO_REG))?;
        let below = self.emit(Ir::new(Op::Cmp, self.int()).over(current, size).with(ir::binary(Binary::Less)))?;
        self.branch(below, body, end)?;
        self.place_label(body)?;
        let byte = self.binary(Binary::Add, place.address, current, address)?;
        let (zero, one) = (self.constant(0, TypeKind::Char as TypeId)?, self.constant(1, address)?);
        self.emit_into(Ir::new(Op::Store, TypeKind::Char as TypeId).into(zero).over(byte, NO_REG))?;
        let next = self.binary(Binary::Add, current, one, address)?;
        self.emit_into(Ir::new(Op::Store, address).into(next).over(offset, NO_REG))?;
        self.jump(top)?;
        self.place_label(end)
    }

    /// The index the designator at `at` names within an object of the type `ty`:
    /// `.name` a structure's member, `[constant]` an array's element.
    fn designated(&mut self, ty: TypeId, at: u32) -> Lowered<u32> {
        let bare = self.ty(self.bare(ty));
        if self.tables.kind(at) == TokenKind::Period {
            let name = self.tables.name(at + 1);
            let members = self.tables.members(bare.record, bare.record_len);
            return members
                .iter()
                .position(|member| member.name == name)
                .map(|index| index as u32)
                .ok_or(LowerError::Unsupported("a designator of a member the type has not"));
        }
        let close = sema::group_end(&mut *self.tables, at).map_err(|_| LowerError::NotConstant)?;
        let root =
            self.tables.read_expression(Span { start: at + 1, end: close - 1 }).map_err(|_| LowerError::NotConstant)?;
        let value = expr::evaluate(&mut *self.tables, root).map_err(|_| LowerError::NotConstant)?;
        Ok(value.as_i128() as u32)
    }

    /// The `index`th direct member of an object of the type `ty`, and the index of the
    /// one after it; [`None`] beyond the last. An unnamed bit-field takes no item.
    fn member_at(&self, ty: TypeId, index: u32) -> Option<(Member, u32)> {
        let bare = self.ty(self.bare(ty));
        match bare.kind {
            TypeKind::Struct => {
                let members = self.tables.members(bare.record, bare.record_len);
                members
                    .iter()
                    .enumerate()
                    .find(|(at, member)| *at as u32 >= index && member.name != NO_NAME)
                    .map(|(at, member)| (*member, at as u32 + 1))
            }
            TypeKind::Union => self
                .tables
                .members(bare.record, bare.record_len)
                .get(index as usize)
                .filter(|member| member.name != NO_NAME)
                .map(|member| (*member, index + 1)),
            TypeKind::Array if index < bare.count => {
                let target = self.ty(self.bare(bare.target));
                Some((
                    Member {
                        name: NO_NAME,
                        ty: bare.target,
                        offset: (index as u64 * target.size) as u32,
                        bit_offset: 0,
                        bit_width: 0,
                        align: target.align,
                        packed: false,
                    },
                    index + 1,
                ))
            }
            _ => None,
        }
    }

    /// The value of the typed node `node` in a register: of a structure, union or
    /// array type, the address of the bytes.
    fn value(&mut self, node: VReg) -> Lowered<VReg> {
        let typed = self.tables.typed(node);
        let ty = typed.ty;
        match typed.node {
            Expr::Convert(Convert::Lvalue, operand) => {
                // A value that is no lvalue but has a qualified type — a cast to
                // `const int` or to `const char * const`, a call of a function
                // returning one — has the operand's value: nothing is read, the
                // qualifiers only named the type.
                if !self.tables.typed(operand).lvalue {
                    return self.value(operand);
                }
                let place = self.place(operand)?;
                if self.in_memory(ty) {
                    return self.object(place);
                }
                self.load(place)
            }
            // An array decays to a pointer to its first element: the address as a value
            // of the pointer type, never the array's own register, which a call would
            // pass as the array's bytes. A function designator's address is already
            // the pointer's value, and its own register stays: the emitter knows the
            // function by it.
            Expr::Convert(Convert::Decay, operand) => {
                let place = self.place(operand)?;
                if self.ty(place.ty).kind == TypeKind::Function {
                    Ok(place.address)
                } else {
                    self.emit(Ir::new(Op::Copy, ty).over(place.address, NO_REG))
                }
            }
            Expr::Convert(_, operand) => self.converted(operand, ty),
            Expr::Ident(_) => self.identifier(typed),
            Expr::Int(..) | Expr::Char(..) => {
                let from = self.from(node);
                let value = expr::evaluate(&mut *self.tables, from).map_err(|_| LowerError::NotConstant)?;
                self.constant(value.bits, ty)
            }
            Expr::Float(span) => {
                let (real, _) = expr::floating(self.tables.spelling(span.start)).ok_or(LowerError::NotConstant)?;
                let bits = if self.ty(self.bare(ty)).kind == TypeKind::Float {
                    (real as f32).to_bits() as u64
                } else {
                    real.to_bits()
                };
                self.constant(bits, ty)
            }
            Expr::Str(tokens) => {
                let constant = self.tables.string_constant(tokens).ok_or(LowerError::OutOfStorage)?;
                self.emit(Ir::new(Op::String, ty).with(u64::from(constant)))
            }
            Expr::Unary(op @ (Unary::Minus | Unary::BitNot | Unary::Not), operand) => {
                let value = self.value(operand)?;
                // A constant operand gives the constant of the operation.
                let folded = self.held(value).and_then(|held| fold::unary(op, held, &self.ty(self.bare(ty))));
                if let Some(bits) = folded {
                    return self.constant(bits, ty);
                }
                self.emit(Ir::new(Op::Un, ty).over(value, NO_REG).with(ir::unary(op)))
            }
            // `+x` is `x` promoted: the integer promotions convert it, and nothing else
            // is done.
            Expr::Unary(Unary::Plus, operand) => self.converted(operand, ty),
            // The address as a value of the pointer type, never the object's own
            // register: that is the object's bytes to a call passing it by value.
            Expr::Unary(Unary::Address, operand) => {
                let place = self.place(operand)?;
                self.emit(Ir::new(Op::Copy, ty).over(place.address, NO_REG))
            }
            Expr::Unary(op @ (Unary::PreInc | Unary::PreDec | Unary::PostInc | Unary::PostDec), operand) => {
                self.increment(op, operand)
            }
            Expr::Binary(op @ (Binary::LogAnd | Binary::LogOr), left, right) => self.logical(op, left, right),
            Expr::Binary(Binary::Comma, left, right) => {
                self.value(left)?;
                self.value(right)
            }
            Expr::Binary(op @ (Binary::Add | Binary::Sub), left, right)
                if self.pointer(self.tables.typed(left).ty) || self.pointer(self.tables.typed(right).ty) =>
            {
                self.pointer_arithmetic(op, left, right, ty)
            }
            Expr::Binary(op, left, right) => {
                let (a, b) = (self.value(left)?, self.value(right)?);
                let operation = match op {
                    Binary::Less
                    | Binary::Greater
                    | Binary::LessEq
                    | Binary::GreaterEq
                    | Binary::Eq
                    | Binary::NotEq => Op::Cmp,
                    _ if self.is_float(self.tables.typed(left).ty) => Op::Fbin,
                    _ => Op::Bin,
                };
                // Constants compared give the comparison's constant.
                if operation == Op::Cmp
                    && let Some(bits) = self.folded_binary(op, a, b, ty)
                {
                    return self.constant(bits, ty);
                }
                self.emit(Ir::new(operation, ty).over(a, b).with(ir::binary(op)))
            }
            Expr::Assign(assign, left, right) => self.assignment(assign, left, right),
            Expr::Cond(condition, then, otherwise) => self.conditional(condition, then, otherwise, ty),
            Expr::Index(..) | Expr::Member(..) | Expr::Unary(Unary::Deref, _) => {
                let place = self.place(node)?;
                if self.in_memory(ty) { self.object(place) } else { self.load(place) }
            }
            Expr::Cast(_, _, operand) => self.converted(operand, ty),
            Expr::SizeofExpr(operand) => self.bytes_value(self.tables.typed(operand).ty),
            Expr::AlignofExpr(operand) => {
                self.constant(u64::from(self.ty(self.bare(self.tables.typed(operand).ty)).align), ty)
            }
            Expr::SizeofType(specs, declarator) => {
                // The size the typing pass kept for the type, while its tags were in
                // scope; a variably modified type's is computed from its bound.
                let kept = self.tables.typed(node).binding;
                if kept != NO_BINDING {
                    return self.constant(u64::from(kept), ty);
                }
                let of = bind::named_type(self.tables, specs, declarator).ok_or(LowerError::Unsupported("a type"))?;
                self.bytes_value(of)
            }
            Expr::AlignofType(specs, declarator) => {
                let kept = self.tables.typed(node).binding;
                if kept != NO_BINDING {
                    return self.constant(u64::from(kept), ty);
                }
                let of = bind::named_type(self.tables, specs, declarator).ok_or(LowerError::Unsupported("a type"))?;
                self.constant(u64::from(self.ty(self.bare(of)).align), ty)
            }
            Expr::Call(callee, args) => self.call(callee, args.first, ty),
            Expr::VaArg(list, ..) => {
                let list = self.value(list)?;
                self.emit(Ir::new(Op::VaArg, ty).over(list, NO_REG))
            }
            Expr::Compound(..) => {
                // An unnamed object: a temporary initialized as a declared one is.
                let initializer = typed.binding & !BINDING_FLAGS;
                let address = self.temp(ty)?;
                self.initialize(Place { address, ty, bit_field: None, whole: true }, initializer)?;
                Ok(address)
            }
            Expr::StmtExpr(..) => self.statement_expression(typed.block),
            Expr::Offsetof(..) => {
                // A constant: the byte offset the typing pass computed for the member
                // the designator names, kept in the node's binding.
                let offset = self.tables.typed(node).binding;
                if offset == NO_BINDING {
                    return Err(LowerError::NotConstant);
                }
                self.constant(u64::from(offset), self.address())
            }
            _ => Err(LowerError::Unsupported(self.tables.typed(node).node.kind_name())),
        }
    }

    /// The value of a statement expression, the block `block`: its statements run as a
    /// block's, and the value of its last statement, an expression's, is the value.
    fn statement_expression(&mut self, block: u32) -> Lowered<VReg> {
        let Stmt::Compound { first, .. } = self.tables.stmt(block) else {
            return Err(LowerError::Unsupported("a statement expression without a block"));
        };
        let (mut last, mut next) = (body::NO_STMT, first);
        while next != body::NO_STMT {
            if last != body::NO_STMT {
                self.statement(last, self.depth)?;
            }
            (last, next) = (next, self.tables.next_stmt(next));
        }
        let value = self.tables.operands(last).first;
        if value == NO_REG {
            return Err(LowerError::Unsupported("a statement expression without a value"));
        }
        self.value(value)
    }

    /// The value of an identifier: an enumerator's constant, an object's value or
    /// address, a function's or a static object's address.
    fn identifier(&mut self, typed: sema::Typed) -> Lowered<VReg> {
        let ty = typed.ty;
        let binding = typed.binding;
        let name = Self::name_of(typed);
        if binding != NO_BINDING && binding & ENUMERATOR != 0 {
            let enumerator = self.tables.enumerator(binding & !BINDING_FLAGS);
            return self.constant(enumerator.value as u64, ty);
        }
        if binding == NO_BINDING && self.tables.symbol(name).is_some_and(|symbol| symbol.kind == SymbolKind::Enumerator)
        {
            let value = self.tables.enumerator_value(name).ok_or(LowerError::NotConstant)?;
            return self.constant(value.bits, ty);
        }
        let place = self.place_of(typed)?;
        // An lvalue of a type held in registers is read; a function designator and an
        // object in memory are its address.
        if typed.lvalue && !self.in_memory(ty) && self.ty(self.bare(ty)).kind != TypeKind::Function {
            return self.load(place);
        }
        if self.in_memory(ty) { self.object(place) } else { Ok(place.address) }
    }

    /// The value of the object in memory at `place`: its address, as a record of the
    /// object's type. The place's own address record is one when it names an object
    /// whole ([`Place::whole`]); a member's or an element's address is computed as a
    /// pointer, and becomes an [`Op::Object`] record, which tells a call or a store
    /// to pass or copy the bytes there.
    fn object(&mut self, place: Place) -> Lowered<VReg> {
        if place.whole {
            return Ok(place.address);
        }
        self.emit(Ir::new(Op::Object, place.ty).over(place.address, NO_REG))
    }

    /// The value of the typed node `node` converted to the type `ty`, when the types
    /// differ in their bits; a value in memory is its address.
    fn converted(&mut self, node: VReg, ty: TypeId) -> Lowered<VReg> {
        let value = self.value(node)?;
        let before = self.tables.typed(node).ty;
        if self.in_memory(ty) || self.bare(before) == self.bare(ty) || self.ty(self.bare(ty)).kind == TypeKind::Void {
            return Ok(value);
        }
        self.converted_value(value, before, ty)
    }

    /// The place of the object the typed node `node` names: a string literal is an
    /// lvalue, the array of the unit's constants it spells, and a compound literal an
    /// unnamed object, a temporary initialized as it is written.
    fn place(&mut self, node: VReg) -> Lowered<Place> {
        let typed = self.tables.typed(node);
        match typed.node {
            Expr::Str(tokens) => {
                let constant = self.tables.string_constant(tokens).ok_or(LowerError::OutOfStorage)?;
                let address = self.emit(Ir::new(Op::String, typed.ty).with(u64::from(constant)))?;
                Ok(Place { address, ty: typed.ty, bit_field: None, whole: true })
            }
            Expr::Compound(..) => Ok(Place { address: self.value(node)?, ty: typed.ty, bit_field: None, whole: true }),
            _ => self.place_of(typed),
        }
    }

    /// The place of the object the typed node `node`, whose record is `typed`, names.
    fn place_of(&mut self, typed: sema::Typed) -> Lowered<Place> {
        let ty = typed.ty;
        match typed.node {
            Expr::Ident(_) => {
                let binding = typed.binding;
                let address = if binding != NO_BINDING && binding & STATIC_OBJECT != 0 {
                    // A `static` object of the body: a symbol of the unit under the
                    // private name the object file gives it. Its declarator, in `c`,
                    // tells it from another body's object of the same name; the bits
                    // keep the identifier.
                    let declarator = binding & !BINDING_FLAGS;
                    self.emit(Ir::new(Op::Symbol, ty).over(NO_REG, declarator).with(Self::name_of(typed)))?
                } else if binding != NO_BINDING && binding & FUNCTION_NAME != 0 {
                    // The enclosing function's name, `__func__`: a string constant of
                    // the unit, its index in the binding.
                    self.emit(Ir::new(Op::String, ty).with(u64::from(binding & !BINDING_FLAGS)))?
                } else if binding != NO_BINDING {
                    // A parameter keeps its flag: its index is the parameter table's,
                    // which a declarator's index of the body may equal.
                    let index = if binding & PARAMETER != 0 { binding } else { binding & !BINDING_FLAGS };
                    self.emit(Ir::new(Op::Local, ty).with(u64::from(index)))?
                } else {
                    self.emit(Ir::new(Op::Symbol, ty).with(Self::name_of(typed)))?
                };
                Ok(Place { address, ty, bit_field: None, whole: true })
            }
            Expr::Unary(Unary::Deref, pointer) => {
                let address = self.value(pointer)?;
                Ok(Place { address, ty, bit_field: None, whole: false })
            }
            Expr::Index(object, index) => {
                let base = self.value(object)?;
                let index_ty = self.tables.typed(index).ty;
                let index = self.value(index)?;
                let (bound, size) = self.bytes(ty)?;
                if bound != NO_REG {
                    // An element of a variably modified type: the index times the
                    // bound's value times the element's size.
                    let index = self.converted_value(index, index_ty, self.address())?;
                    let element = self.constant(size, self.address())?;
                    let size = self.binary(Binary::Mul, bound, element, self.address())?;
                    let bytes = self.binary(Binary::Mul, index, size, self.address())?;
                    return Ok(Place {
                        address: self.binary(Binary::Add, base, bytes, self.address())?,
                        ty,
                        bit_field: None,
                        whole: false,
                    });
                }
                Ok(Place { address: self.scaled(base, index, index_ty, size)?, ty, bit_field: None, whole: false })
            }
            Expr::Member(object, name, arrow) => {
                // Through a pointer, the members are the pointed-to type's.
                let pointed = self.ty(self.bare(self.tables.typed(object).ty));
                // The pointer's target may be qualified (`p->a` of a `const S *`): its
                // members are the type's without the qualifiers.
                let record = if arrow { self.ty(self.bare(pointed.target)) } else { pointed };
                // A value of a structure type that is no lvalue — a cast to the type,
                // GNU C — is the address of its bytes.
                let base = if arrow {
                    self.value(object)?
                } else if self.tables.typed(object).lvalue {
                    self.place(object)?.address
                } else {
                    self.value(object)?
                };
                let members = self.tables.members(record.record, record.record_len);
                let member = members
                    .iter()
                    .find(|member| member.name == name)
                    .copied()
                    .ok_or(LowerError::Unsupported("a member the type has not"))?;
                self.member_place(base, member)
            }
            _ => Err(LowerError::Unsupported(match typed.node {
                Expr::Call(..) => "a call's value as a place",
                Expr::Cond(..) => "a conditional as a place",
                Expr::Convert(..) => "a converted value as a place",
                Expr::Cast(..) => "a cast as a place",
                Expr::Assign(..) => "an assignment as a place",
                Expr::VaArg(..) => "va_arg as a place",
                Expr::StmtExpr(..) => "a statement expression as a place",
                Expr::SizeofExpr(..)
                | Expr::AlignofExpr(..)
                | Expr::SizeofType(..)
                | Expr::AlignofType(..)
                | Expr::Offsetof(..) => "a constant as a place",
                _ => "a place",
            })),
        }
    }

    /// The place of the member `member` of an object whose first byte is at `base`. A
    /// bit-field lies in the unit of its declared type that holds its first bit, as the
    /// type is aligned within the object: the unit is what is read and written, and the
    /// field's bits are within it. A bit-field the unit does not hold whole, as a packed
    /// structure's may, is not lowered.
    fn member_place(&mut self, base: VReg, member: Member) -> Lowered<Place> {
        if member.bit_width == 0 {
            return Ok(Place {
                address: self.offset(base, u64::from(member.offset))?,
                ty: member.ty,
                bit_field: None,
                whole: false,
            });
        }
        let unit = self.ty(self.bare(member.ty)).size;
        let start = u64::from(member.offset) * 8 + u64::from(member.bit_offset);
        let unit_start = start / (unit * 8) * unit;
        if start + u64::from(member.bit_width) > unit_start * 8 + unit * 8 {
            return Err(LowerError::Unsupported("a bit-field across its type's units"));
        }
        let address = self.offset(base, unit_start)?;
        let within = (start - unit_start * 8) as u8;
        Ok(Place { address, ty: member.ty, bit_field: Some((within, member.bit_width)), whole: false })
    }

    fn load(&mut self, place: Place) -> Lowered<VReg> {
        let Some((offset, width)) = place.bit_field else {
            return self.emit(Ir::new(Op::Load, place.ty).over(place.address, NO_REG));
        };
        // The unit is loaded whole, shifted left until the field's last bit is the
        // unit's first, and right by the rest of the unit's bits: the field's bits
        // remain, extended as the unit's signedness says, which is the field's.
        let bits = self.ty(self.bare(place.ty)).size * 8;
        let unit = self.emit(Ir::new(Op::Load, place.ty).over(place.address, NO_REG))?;
        let left = self.constant(bits - u64::from(width) - u64::from(offset), place.ty)?;
        let shifted = self.binary(Binary::Shl, unit, left, place.ty)?;
        let right = self.constant(bits - u64::from(width), place.ty)?;
        self.binary(Binary::Shr, shifted, right, place.ty)
    }

    /// Stores the value of the typed node `item`, converted to the place's type, at
    /// `place`: a value in memory is copied.
    fn store_item(&mut self, place: Place, item: VReg) -> Lowered<()> {
        let value = self.converted(item, place.ty)?;
        self.store(place, value)
    }

    /// Stores the register `value`'s value, of the place's type, at `place`; a
    /// bit-field's within its storage unit.
    fn store(&mut self, place: Place, value: VReg) -> Lowered<()> {
        if self.in_memory(place.ty) {
            return self.copy(place.address, value, place.ty);
        }
        let Some((offset, width)) = place.bit_field else {
            return self.emit_into(Ir::new(Op::Store, place.ty).into(value).over(place.address, NO_REG));
        };
        // The field's bits are masked out of the unit and the value's masked in.
        let unit = self.emit(Ir::new(Op::Load, place.ty).over(place.address, NO_REG))?;
        let field = self.constant(!(u64::MAX << width) << offset, place.ty)?;
        let cleared = self.emit(Ir::new(Op::Un, place.ty).over(field, NO_REG).with(ir::unary(Unary::BitNot)))?;
        let kept = self.binary(Binary::BitAnd, unit, cleared, place.ty)?;
        let bits = self.constant(u64::from(offset), place.ty)?;
        let shifted = self.binary(Binary::Shl, value, bits, place.ty)?;
        let inserted = self.binary(Binary::BitAnd, shifted, field, place.ty)?;
        let joined = self.binary(Binary::BitOr, kept, inserted, place.ty)?;
        self.emit_into(Ir::new(Op::Store, place.ty).into(joined).over(place.address, NO_REG))
    }

    /// Whether the type is a pointer's or an array's, whose arithmetic is in elements.
    fn pointer(&self, ty: TypeId) -> bool {
        matches!(self.ty(self.bare(ty)).kind, TypeKind::Pointer | TypeKind::Array)
    }

    /// The count of elements `count`, of the address type, as a count of bytes, each
    /// element being `size` bytes.
    fn in_bytes(&mut self, count: VReg, size: u64) -> Lowered<VReg> {
        if size == 1 {
            return Ok(count);
        }
        let size = self.constant(size, self.address())?;
        self.binary(Binary::Mul, count, size, self.address())
    }

    /// `p + n`, `n + p`, `p - n` and `p - q`: the integer is scaled by the size of the
    /// pointed-to type, as the address arithmetic is in bytes; a pointer's difference is
    /// divided by it. The result is of the type `ty`, the pointer's or the difference's.
    fn pointer_arithmetic(&mut self, op: Binary, left: VReg, right: VReg, ty: TypeId) -> Lowered<VReg> {
        let (left_pointer, right_pointer) =
            (self.pointer(self.tables.typed(left).ty), self.pointer(self.tables.typed(right).ty));
        let pointed = self.ty(self.bare(self.tables.typed(if left_pointer { left } else { right }).ty)).target;
        let size = self.size(pointed).ok_or(LowerError::Unsupported("arithmetic on a variably modified type"))?;
        let (a, b) = (self.value(left)?, self.value(right)?);
        if left_pointer && right_pointer {
            // `p - q`: the difference in bytes, in elements. The difference is signed,
            // `ptrdiff_t`'s: a pointer below the other gives a negative one, which an
            // unsigned division by the size would turn into a huge number.
            let difference = TypeKind::Long as TypeId;
            let bytes = self.binary(Binary::Sub, a, b, difference)?;
            let elements = if size == 1 {
                bytes
            } else {
                let size = self.constant(size, difference)?;
                self.binary(Binary::Div, bytes, size, difference)?
            };
            return self.converted_value(elements, difference, ty);
        }
        // The integer operand, of the address type and in bytes.
        let (pointer, integer, pointer_first) = if left_pointer { (a, b, true) } else { (b, a, false) };
        let integer_ty = self.bare(self.tables.typed(if left_pointer { right } else { left }).ty);
        let integer = self.converted_value(integer, integer_ty, self.address())?;
        let bytes = self.in_bytes(integer, size)?;
        let (a, b) = if pointer_first { (pointer, bytes) } else { (bytes, pointer) };
        self.emit(Ir::new(Op::Bin, ty).over(a, b).with(ir::binary(op)))
    }

    /// The register `value`, of the type `from`, as a value of the type `ty`.
    fn converted_value(&mut self, value: VReg, from: TypeId, ty: TypeId) -> Lowered<VReg> {
        if self.bare(from) == self.bare(ty) {
            return Ok(value);
        }
        // An integer constant converts to the constant of the conversion.
        let folded = self.held(value).and_then(|held| fold::convert(held, &self.ty(self.bare(ty))));
        if let Some(bits) = folded {
            return self.constant(bits, self.bare(ty));
        }
        self.emit(Ir::converting(ty, self.bare(from)).over(value, NO_REG))
    }

    /// `left = right` and `left op= right`: the pass made the right operand the value
    /// to store, a compound assignment's operation included, converted to the left
    /// operand's type; it is stored into the left operand's place, and is the value.
    fn assignment(&mut self, _assign: Assign, left: VReg, right: VReg) -> Lowered<VReg> {
        let place = self.place(left)?;
        let value = self.value(right)?;
        self.store(place, value)?;
        Ok(value)
    }

    /// `++x`, `--x`, `x++` and `x--`: the object one more or one less, and the value
    /// before or after.
    fn increment(&mut self, op: Unary, operand: VReg) -> Lowered<VReg> {
        let place = self.place(operand)?;
        let ty = self.tables.typed(operand).ty;
        let old = self.load(place)?;
        let one = self.constant(1, ty)?;
        // A pointer moves by the size of what it points to.
        let one = if self.pointer(ty) {
            let size = self
                .size(self.ty(self.bare(ty)).target)
                .ok_or(LowerError::Unsupported("arithmetic on a variably modified type"))?;
            // The unit is a constant of the address type, which the product folds.
            let count = self.constant(1, self.address())?;
            self.in_bytes(count, size)?
        } else {
            one
        };
        let operation = if matches!(op, Unary::PreInc | Unary::PostInc) { Binary::Add } else { Binary::Sub };
        let updated = self.binary(operation, old, one, ty)?;
        self.emit_into(Ir::new(Op::Store, ty).into(updated).over(place.address, NO_REG))?;
        Ok(if matches!(op, Unary::PreInc | Unary::PreDec) { updated } else { old })
    }

    /// `a && b` or `a || b`: the left operand decides whether the right is read; the
    /// value is 0 or 1.
    fn logical(&mut self, op: Binary, left: VReg, right: VReg) -> Lowered<VReg> {
        let result = self.reg();
        let (short, done) = (self.mark(), self.mark());
        let first = self.value(left)?;
        // The arm the left operand's truth goes to, and the other.
        let (then, otherwise) = if op == Binary::LogAnd { (self.mark(), short) } else { (short, self.mark()) };
        self.branch(first, then, otherwise)?;
        self.place_label(short)?;
        self.define(Ir::new(Op::Const, self.int()).with(u64::from(op == Binary::LogOr)), result)?;
        self.jump(done)?;
        self.place_label(if op == Binary::LogAnd { then } else { otherwise })?;
        let second = self.value(right)?;
        let zero = self.constant(0, self.tables.typed(right).ty)?;
        self.define(Ir::new(Op::Cmp, self.int()).over(second, zero).with(ir::binary(Binary::NotEq)), result)?;
        self.place_label(done)?;
        Ok(result)
    }

    /// `c ? a : b`: the value of the arm taken, in a register both arms define, or in
    /// a temporary both fill when the type is held in memory.
    fn conditional(&mut self, condition: VReg, then: VReg, otherwise: VReg, ty: TypeId) -> Lowered<VReg> {
        let condition = self.value(condition)?;
        let (then_label, else_, done) = (self.mark(), self.mark(), self.mark());
        // The temporary is taken before the branch, so that both arms find its address.
        // Of a void type there is no value: each arm runs for its effect alone.
        let void = self.ty(self.bare(ty)).kind == TypeKind::Void;
        let result = if self.in_memory(ty) { self.temp(ty)? } else { self.reg() };
        self.branch(condition, then_label, else_)?;
        self.place_label(then_label)?;
        if void {
            self.value(then)?;
        } else {
            self.arm(result, then, ty)?;
        }
        self.jump(done)?;
        self.place_label(else_)?;
        if void {
            self.value(otherwise)?;
        } else {
            self.arm(result, otherwise, ty)?;
        }
        self.place_label(done)?;
        Ok(result)
    }

    /// The arm of a conditional expression: its value is moved into the register
    /// `result`, or copied into the temporary at `result` when the type is held in
    /// memory.
    fn arm(&mut self, result: VReg, arm: VReg, ty: TypeId) -> Lowered<()> {
        let value = self.value(arm)?;
        if self.in_memory(ty) {
            return self.copy(result, value, ty);
        }
        self.emit_into(Ir::new(Op::Copy, ty).into(result).over(value, NO_REG))
    }

    /// The call of the function whose typed node is `callee`, with the arguments linked
    /// from the typed argument `first`; the result is of the type `ty`, in a temporary
    /// The call of the builtin `builtin` with the arguments linked from `first`, of
    /// the result type `ty`.
    /// A checked arithmetic builtin's call — `__builtin_add_overflow(a, b, &r)`,
    /// `__builtin_sub_overflow` and `__builtin_mul_overflow` — as GCC defines it: the
    /// operands are converted to the result object's type where the conversion loses
    /// nothing (an operand the type cannot hold is refused), the operation is done at
    /// the type's width, `r` receives its wrapped result and the call yields 1 when
    /// the operation overflowed, else 0.
    fn checked(&mut self, operation: Binary, first: u32, _ty: TypeId) -> Lowered<VReg> {
        let mut arguments = [NO_REG; 3];
        let (mut at, mut count) = (first, 0usize);
        while at != NO_REG && count < arguments.len() {
            let arg = self.tables.typed_arg(at);
            arguments[count] = arg.expr;
            count += 1;
            at = arg.next;
        }
        let [left, right, result] = arguments;
        let pointer = self.tables.typed(result).ty;
        let target = self.bare(self.ty(self.bare(pointer)).target);
        let target_ty = self.ty(target);
        let converted = |this: &mut Self, operand: VReg| -> Lowered<VReg> {
            let operand_ty = this.ty(this.bare(this.tables.typed(operand).ty));
            // The conversion loses nothing when both are integers of one signedness
            // and the operand's type is the result's or narrower, or when the
            // operand's is unsigned, the result's signed and the operand's narrower.
            let keeps = operand_ty.is_integer()
                && target_ty.is_integer()
                && (operand_ty.is_signed() == target_ty.is_signed() && operand_ty.size <= target_ty.size
                    || !operand_ty.is_signed() && target_ty.is_signed() && operand_ty.size < target_ty.size);
            if !keeps {
                return Err(LowerError::Unsupported("a checked operation an operand's value does not fit"));
            }
            this.converted(operand, target)
        };
        let a = converted(self, left)?;
        let b = converted(self, right)?;
        let address = self.value(result)?;
        let wrapped = self.emit(Ir::new(Op::Bin, target).over(a, b).with(ir::binary(operation)))?;
        self.emit_into(Ir::new(Op::Store, target).into(wrapped).over(address, NO_REG))?;
        self.emit(Ir::new(Op::Checked, target).over(a, b).with(ir::binary(operation)))
    }

    /// An atomic builtin's call, by the x86-64 memory model: a load of a scalar of
    /// eight bytes or less is a load, which the processor keeps sequentially
    /// consistent; a store is one, followed by a full barrier when the order is the
    /// sequential one; a fence is a full barrier. A read-modify-write — an exchange,
    /// a fetch, a compare and exchange — is refused until its locked instruction is
    /// written: a plain call would be a function nothing defines.
    fn atomic(&mut self, atomic: crate::sema::Atomic, first: u32, ty: TypeId) -> Lowered<VReg> {
        use crate::sema::AtomicResult;
        let mut arguments = [NO_REG; 3];
        let (mut at, mut count) = (first, 0usize);
        while at != NO_REG && count < arguments.len() {
            let arg = self.tables.typed_arg(at);
            arguments[count] = arg.expr;
            count += 1;
            at = arg.next;
        }
        // `__ATOMIC_SEQ_CST`.
        const SEQ_CST: u64 = 5;
        let fence = || Ir::new(Op::Machine, ty).with(ir::machine(ir::Machine::Fence));
        match atomic.result {
            AtomicResult::Fence => self.emit(fence()),
            AtomicResult::None => {
                // `__atomic_store_n(pointer, value, order)`: the value as the object's type.
                let [pointer, value, order] = arguments;
                let pointee = self.ty(self.bare(self.tables.typed(pointer).ty)).target;
                let size = self.ty(self.bare(pointee)).size;
                if !matches!(size, 1 | 2 | 4 | 8) {
                    return Err(LowerError::Unsupported("an atomic object of this size"));
                }
                let address = self.value(pointer)?;
                let value = self.converted(value, pointee)?;
                self.emit_into(Ir::new(Op::Store, pointee).into(value).over(address, NO_REG))?;
                // The sequential order's store is a store and a full barrier.
                if self.constant_value(order)? == SEQ_CST {
                    return self.emit(fence());
                }
                Ok(value)
            }
            AtomicResult::Pointed | AtomicResult::Bool => {
                // `__atomic_load_n(pointer, order)`.
                if atomic.result != AtomicResult::Pointed || !atomic.order || count != 2 {
                    return Err(LowerError::Unsupported("an atomic read-modify-write"));
                }
                let size = self.ty(self.bare(ty)).size;
                if !matches!(size, 1 | 2 | 4 | 8) {
                    return Err(LowerError::Unsupported("an atomic object of this size"));
                }
                let [pointer, ..] = arguments;
                let address = self.value(pointer)?;
                self.emit(Ir::new(Op::Load, ty).over(address, NO_REG))
            }
        }
    }

    /// The value of the typed node `node`, an integer constant expression under its
    /// conversions.
    fn constant_value(&mut self, mut node: VReg) -> Lowered<u64> {
        loop {
            match self.tables.typed(node).node {
                Expr::Convert(_, inner) => node = inner,
                Expr::Int(..) => break,
                _ => return Err(LowerError::NotConstant),
            }
        }
        let from = self.from(node);
        let value = expr::evaluate(&mut *self.tables, from).map_err(|_| LowerError::NotConstant)?;
        Ok(value.bits)
    }

    fn builtin(&mut self, builtin: crate::builtins::Builtin, first: u32, ty: TypeId) -> Lowered<VReg> {
        use crate::builtins::Builtin;
        let mut arguments = [NO_REG; 3];
        let (mut at, mut count) = (first, 0usize);
        while at != NO_REG && count < arguments.len() {
            let arg = self.tables.typed_arg(at);
            arguments[count] = arg.expr;
            count += 1;
            at = arg.next;
        }
        let argument = |at: usize| arguments.get(at).copied().filter(|node| *node != NO_REG);
        match builtin {
            Builtin::Machine(op) => {
                let value = self.value(argument(0).ok_or(LowerError::Unsupported("a builtin without its operand"))?)?;
                if op == crate::ir::Machine::Trap {
                    return self.emit(Ir::new(Op::Machine, ty).with(crate::ir::machine(op)));
                }
                self.emit(Ir::new(Op::Machine, ty).over(value, NO_REG).with(crate::ir::machine(op)))
            }
            Builtin::Library(function) => {
                let callee = self.emit(Ir::new(Op::Symbol, ty).with(name_hash(function.as_bytes())))?;
                let (mut last, mut first_arg) = (NO_REG, NO_REG);
                for node in arguments.into_iter().filter(|node| *node != NO_REG) {
                    let value = self.value(node)?;
                    let pushed =
                        self.tables.push_ir_arg(IrArg { value, next: NO_REG }).ok_or(LowerError::OutOfStorage)?;
                    if last == NO_REG {
                        first_arg = pushed;
                    } else {
                        let mut previous = self.tables.ir_arg(last);
                        previous.next = pushed;
                        self.tables.set_ir_arg(last, previous);
                    }
                    last = pushed;
                }
                self.emit(Ir::new(Op::Call, ty).over(callee, first_arg))
            }
            Builtin::Expect => {
                self.value(argument(0).ok_or(LowerError::Unsupported("__builtin_expect without its value"))?)
            }
            Builtin::ConstantP => {
                // A literal or an enumerator is a constant; another expression is not
                // read as one here (GCC reads every constant expression).
                let constant = argument(0).is_some_and(|node| {
                    let typed = self.tables.typed(node);
                    matches!(typed.node, Expr::Int(_) | Expr::Char(_) | Expr::Float(_))
                        || typed.binding != NO_BINDING && typed.binding & ENUMERATOR != 0
                });
                self.constant(u64::from(constant), self.int())
            }
            Builtin::Unreachable => Ok(self.reg()),
            Builtin::Infinity | Builtin::Nan => {
                let ty = self.bare(ty);
                let (single, nan) = (self.ty(ty).kind == TypeKind::Float, builtin == Builtin::Nan);
                let bits = match (single, nan) {
                    (true, false) => 0x7f80_0000,
                    (true, true) => 0x7fc0_0000,
                    (false, false) => 0x7ff0_0000_0000_0000,
                    (false, true) => 0x7ff8_0000_0000_0000,
                };
                self.constant(bits, ty)
            }
            Builtin::IsNan => {
                // A value that is not equal to itself.
                let value =
                    self.value(argument(0).ok_or(LowerError::Unsupported("__builtin_isnan without its value"))?)?;
                let equal = self.emit(Ir::new(Op::Cmp, self.int()).over(value, value).with(ir::binary(Binary::Eq)))?;
                self.emit(Ir::new(Op::Un, self.int()).over(equal, NO_REG).with(ir::unary(Unary::Not)))
            }
            Builtin::IsInf => {
                // A value whose absolute value is infinite: equal to the infinity of
                // its type and not a NaN.
                let value =
                    self.value(argument(0).ok_or(LowerError::Unsupported("__builtin_isinf without its value"))?)?;
                let ty = self.bare(self.tables.typed(argument(0).expect("the value")).ty);
                let bits = if self.ty(ty).kind == TypeKind::Float { 0x7f80_0000 } else { 0x7ff0_0000_0000_0000 };
                let infinity = self.constant(bits, ty)?;
                let magnitude = self.emit(
                    Ir::new(Op::Machine, ty).over(value, NO_REG).with(crate::ir::machine(crate::ir::Machine::Fabs)),
                )?;
                self.emit(Ir::new(Op::Cmp, self.int()).over(magnitude, infinity).with(ir::binary(Binary::Eq)))
            }
            Builtin::Signbit => {
                // The sign bit of the value's representation: its bits read as an
                // integer, which a register holding a floating value hands over by a
                // move of its bits.
                let node = argument(0).ok_or(LowerError::Unsupported("__builtin_signbit without its value"))?;
                let ty = self.bare(self.tables.typed(node).ty);
                let value = self.value(node)?;
                let bits = self.emit(Ir::reinterpreting(self.address(), ty).over(value, NO_REG))?;
                let shift = if self.ty(ty).kind == TypeKind::Float { 31 } else { 63 };
                let shift = self.constant(shift, self.int())?;
                let shifted = self.binary(Binary::Shr, bits, shift, self.address())?;
                let one = self.constant(1, self.int())?;
                self.binary(Binary::BitAnd, shifted, one, self.int())
            }
            Builtin::Alloca => {
                let bytes =
                    self.value(argument(0).ok_or(LowerError::Unsupported("__builtin_alloca without its size"))?)?;
                self.emit(Ir::new(Op::Alloca, ty).over(bytes, NO_REG).with(u64::MAX))
            }
        }
    }

    /// when the type is held in memory.
    fn call(&mut self, callee: VReg, first: u32, ty: TypeId) -> Lowered<VReg> {
        let function = self.tables.typed(callee).ty;
        // A builtin's call is what the builtin does: a machine operation, a call to a
        // library function of another name, an argument, a constant or nothing.
        // The designator decays to a pointer before the call: the identifier is under
        // the conversions.
        let mut designator = self.tables.typed(callee).node;
        while let Expr::Convert(_, inner) = designator {
            designator = self.tables.typed(inner).node;
        }
        if let Expr::Ident(name) = designator
            && let Some(builtin) = crate::builtins::builtin(name)
        {
            return self.builtin(builtin, first, ty);
        }
        if let Expr::Ident(name) = designator
            && let Some(atomic) = crate::sema::atomic(name)
        {
            return self.atomic(atomic, first, ty);
        }
        if let Expr::Ident(name) = designator
            && let Some(operation) = checked(name)
        {
            return self.checked(operation, first, ty);
        }
        let callee = self.value(callee)?;
        let (mut last, mut first_arg) = (NO_REG, NO_REG);
        let mut entry = first;
        while entry != NO_REG {
            let arg = self.tables.typed_arg(entry);
            let value = self.value(arg.expr)?;
            let pushed = self.tables.push_ir_arg(IrArg { value, next: NO_REG }).ok_or(LowerError::OutOfStorage)?;
            if last == NO_REG {
                first_arg = pushed;
            } else {
                let mut previous = self.tables.ir_arg(last);
                previous.next = pushed;
                self.tables.set_ir_arg(last, previous);
            }
            last = pushed;
            entry = arg.next;
        }
        // The callee's type as it was typed: a function's, or the pointer a designator
        // decays to, whose target is the function's.
        let mut signature = self.ty(self.bare(function));
        if signature.kind == TypeKind::Pointer {
            signature = self.ty(self.bare(signature.target));
        }
        let variadic = u64::from(signature.count & types::VARIADIC != 0);
        let call = Ir::new(Op::Call, ty).over(callee, first_arg).with(variadic);
        if self.in_memory(ty) {
            let temp = self.temp(ty)?;
            self.define(call, temp)?;
            Ok(temp)
        } else {
            self.emit(call)
        }
    }
}
