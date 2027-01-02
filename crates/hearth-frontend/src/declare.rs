//! The declaration pass's host side: the declarations of a unit read by the grammar
//! of `hearth_abi::declare` into the tables of a [`Unit`], which the binding pass
//! (`crate::bind`) then resolves and the device's kernels are compared with. The host
//! reads the declarations in order, each with the typedefs the declarations before it
//! bound, and records those typedefs with the position they were bound at: the device
//! reads every declaration at once, each asking whether a name is a typedef's before it
//! ([`Declarations::is_typedef_before`]).
//!
//! The records are the grammar's (`hearth_abi::declare`); the unit keeps them beside
//! its tokens, whose spellings lie in the files' sources or in the walk's arena.

use std::collections::HashMap;

use hearth_abi::TokenKind;
use hearth_abi::declare::{
    Attribute, Declaration, Declarator, DeclareError, EnumeratorDecl, InitDeclarator, Initializer, Layer, MemberDecl,
    NO_NAME, NO_NODE, ParamDecl, Parser, Span, Specifiers, Suffix, Table,
};
use hearth_abi::expr::Expr;
use hearth_abi::pp::expand::{PpToken, SPELLING_ARENA, name_hash};
use hearth_abi::sema::{Operands, Scoped, Typed};
use hearth_abi::types::TypeId;

use crate::index::Index;

/// The tables of a unit's declarations as read, and the declarations themselves.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Declarations {
    pub declarations: Vec<Declaration>,
    pub specifiers: Vec<Specifiers>,
    pub layers: Vec<Layer>,
    pub pointers: Vec<u32>,
    pub suffixes: Vec<Suffix>,
    pub declarators: Vec<Declarator>,
    pub members: Vec<MemberDecl>,
    pub enumerators: Vec<EnumeratorDecl>,
    pub params: Vec<ParamDecl>,
    pub initializers: Vec<Initializer>,
    pub init_declarators: Vec<InitDeclarator>,
    pub attributes: Vec<Attribute>,
    /// Every typedef's name with the declaration that bound it, in order of position.
    pub typedefs: Vec<(u64, u32)>,
    /// The declarations the grammar could not read, with the error.
    pub errors: Vec<(u32, DeclareError)>,
}

impl Declarations {
    /// Whether `name` is a typedef's name bound by a declaration before number
    /// `declaration`.
    pub fn is_typedef_before(&self, name: u64, declaration: u32) -> bool {
        self.typedefs.iter().any(|&(bound, at)| bound == name && at < declaration)
    }
}

/// The typedefs GCC defines before a unit's first token, which a unit may use as any
/// other type's name; [`crate::bind::bind_predefined`] gives the ones Hearth has a
/// kind for their types.
pub const GCC_TYPEDEFS: [&str; 12] = [
    "__builtin_va_list",
    "__builtin_ms_va_list",
    "__NSconstant_string",
    "__NSConstantString",
    "__int128_t",
    "__uint128_t",
    "__float128",
    "_Float32",
    "_Float64",
    "_Float128",
    "_Float32x",
    "_Float64x",
];

/// A unit as the declaration passes see it: its preprocessed tokens with their
/// spellings, the declarations the grammar read into [`Unit::records`], and the types,
/// members, parameters and names the binding pass binds over them.
#[derive(Debug, Default)]
pub struct Unit<'a> {
    pub tokens: &'a [PpToken],
    pub sources: &'a [&'a [u8]],
    pub arena: &'a [u8],
    /// The name of every token, by position.
    pub names: Vec<u64>,
    /// The spelling of every name, as first written.
    pub spellings: HashMap<u64, &'a [u8]>,
    /// The declarations as the grammar read them.
    pub records: Declarations,
    /// The names bound as typedefs so far, with the declaration that bound each.
    pub bound: HashMap<u64, u32>,
    /// The types of the typedefs the binding pass has resolved.
    pub typedef_types: HashMap<u64, hearth_abi::types::TypeId>,
    /// The declaration being read, by number of position.
    pub current: u32,
    /// The unit's type table, starting with the basic types.
    pub types: Vec<hearth_abi::types::Type>,
    /// The types that are not records, by value: a type declared again is the same.
    pub type_ids: HashMap<hearth_abi::types::Type, hearth_abi::types::TypeId>,
    /// The members of the unit's structures and unions, each structure's a range.
    pub members: Vec<hearth_abi::types::Member>,
    /// The parameters of the unit's function types, each function's a range.
    pub params: Vec<hearth_abi::types::Param>,
    /// The enumerators of the unit's enumerations, each enumeration's a range.
    pub enumerators: Vec<hearth_abi::types::Enumerator>,
    /// The types of the unit's tags.
    pub tags: HashMap<u64, hearth_abi::types::TypeId>,
    /// The values of the enumerators bound so far.
    pub constants: HashMap<u64, hearth_abi::expr::Value>,
    /// The unit's symbols, and each one's place by name.
    pub symbols: Vec<hearth_abi::bind::Symbol>,
    /// The names of the sections `section("...")` attributes give, by index.
    pub sections: Vec<Vec<u8>>,
    pub symbol_at: HashMap<u64, u32>,
    /// The expression nodes read while binding, and their arguments.
    pub exprs: Vec<Expr>,
    /// The tokens each expression node was read from, by node.
    pub expr_spans: Vec<Span>,
    pub args: Vec<hearth_abi::expr::Arg>,
    /// The statements of the function bodies read, each with the statement after it in
    /// its block, and the declarations among them.
    pub stmts: Vec<hearth_abi::body::Stmt>,
    pub next_stmt: Vec<u32>,
    pub body_declarations: Vec<Declaration>,
    /// The bindings of the blocks open in the body being read or typed, in order of
    /// declaration: a name means its last entry here before the unit's own binding.
    pub scopes: Vec<(u64, Scoped)>,
    /// Where each open block's bindings begin in [`Unit::scopes`].
    pub scope_marks: Vec<u32>,
    /// The typed tree of the body being typed, its nodes' parse nodes and the arguments
    /// of its calls.
    pub typed: Vec<Typed>,
    pub typed_from: Vec<u32>,
    pub typed_args: Vec<hearth_abi::expr::Arg>,
    /// The typed operands of each statement, by statement.
    pub operands: Vec<Operands>,
    /// The typed arguments of each initializer of the body being typed, by initializer.
    pub initializer_types: Vec<hearth_abi::expr::Args>,
    /// The typed node of each bound of the body being typed that is not an integer
    /// constant expression, by the array suffix that holds it.
    pub vla_bounds: Vec<(u32, u32)>,
    /// The type each init-declarator of the body being typed declares, by init-declarator.
    pub declarator_types: Vec<hearth_abi::types::TypeId>,
    /// The function definition being typed, by number of position, for the objects its
    /// body declares.
    pub typing: u32,
    /// Whether a call may name a function nothing declares: the unit's standard's
    /// mode says it, the driver's `--standard` as gcc reads it.
    pub implicit_functions: bool,
    /// The implicit function declarations the bodies' calls made, with the token of
    /// each call: the driver's warnings.
    pub implicit: Vec<(u64, u32)>,
    /// The `static` objects the bodies declare, in order of declaration, and among
    /// them those with an initializer, written.
    pub block_statics: Vec<crate::init::BlockStatic>,
    /// The static objects of bodies in the order of their first use, by the
    /// init-declarator declaring each.
    pub static_order: Vec<u32>,
    /// The tree of the open blocks of the body being typed, innermost last: each
    /// holds the static objects declared in it.
    static_frames: Vec<crate::init::Statics>,
    pub block_objects: Vec<crate::init::Object>,
    /// The strings and relocations of every object's initializer written so far.
    pub static_data: crate::init::Data,
    /// The IR of the body lowered last, its instructions and their argument records.
    pub ir: Vec<hearth_abi::ir::Ir>,
    pub ir_args: Vec<hearth_abi::ir::IrArg>,
    /// The entries of the `asm` statements' lists in `ir`.
    pub asm: Vec<hearth_abi::ir::IrAsm>,
    /// The string constants of the unit, with their terminating zero, by number.
    pub strings: Vec<Vec<u8>>,
}

macro_rules! push {
    ($($method:ident, $field:ident, $ty:ty);* $(;)?) => {
        $(fn $method(&mut self, record: $ty) -> Result<(), DeclareError> {
            self.records.$field.push(record);
            Ok(())
        })*
    };
}

impl hearth_abi::declare::Context for Unit<'_> {
    fn kind(&mut self, at: u32) -> TokenKind {
        TokenKind::from_raw(self.tokens[at as usize].kind).unwrap_or(TokenKind::Identifier)
    }

    fn name(&mut self, at: u32) -> u64 {
        self.names[at as usize]
    }

    fn is_typedef(&self, name: u64) -> bool {
        match self.scopes.iter().rev().find(|(bound, _)| *bound == name) {
            Some((_, Scoped::Typedef(_))) => true,
            Some((_, Scoped::Tag(_))) => self.bound.contains_key(&name),
            Some(_) => false,
            None => self.bound.contains_key(&name),
        }
    }

    fn len(&self, table: Table) -> u32 {
        match table {
            Table::Specifiers => self.records.specifiers.len() as u32,
            Table::Layers => self.records.layers.len() as u32,
            Table::Pointers => self.records.pointers.len() as u32,
            Table::Suffixes => self.records.suffixes.len() as u32,
            Table::Declarators => self.records.declarators.len() as u32,
            Table::Members => self.records.members.len() as u32,
            Table::Enumerators => self.records.enumerators.len() as u32,
            Table::Params => self.records.params.len() as u32,
            Table::Initializers => self.records.initializers.len() as u32,
            Table::InitDeclarators => self.records.init_declarators.len() as u32,
            Table::Attributes => self.records.attributes.len() as u32,
        }
    }

    fn set_suffix(&mut self, index: u32, record: Suffix) -> Result<(), DeclareError> {
        self.records.suffixes[index as usize] = record;
        Ok(())
    }

    fn set_layer(&mut self, index: u32, record: Layer) -> Result<(), DeclareError> {
        self.records.layers[index as usize] = record;
        Ok(())
    }

    fn set_member_decl(&mut self, index: u32, record: MemberDecl) -> Result<(), DeclareError> {
        self.records.members[index as usize] = record;
        Ok(())
    }

    fn set_param_decl(&mut self, index: u32, record: ParamDecl) -> Result<(), DeclareError> {
        self.records.params[index as usize] = record;
        Ok(())
    }

    push! {
        push_specifiers, specifiers, Specifiers;
        push_layer, layers, Layer;
        push_pointer, pointers, u32;
        push_suffix, suffixes, Suffix;
        push_declarator, declarators, Declarator;
        push_member, members, MemberDecl;
        push_enumerator, enumerators, EnumeratorDecl;
        push_param, params, ParamDecl;
        push_initializer, initializers, Initializer;
        push_init_declarator, init_declarators, InitDeclarator;
        push_attribute, attributes, Attribute;
    }
}

impl hearth_abi::expr::Context for Unit<'_> {
    fn push_expr(&mut self, expr: Expr, tokens: Span) -> Result<u32, hearth_abi::expr::ExprError> {
        let index = self.exprs.len() as u32;
        self.exprs.push(expr);
        self.expr_spans.push(tokens);
        Ok(index)
    }

    fn push_arg(&mut self, expr: u32, after: u32) -> Result<u32, hearth_abi::expr::ExprError> {
        let index = self.args.len() as u32;
        self.args.push(hearth_abi::expr::Arg { expr, next: hearth_abi::expr::NO_ARG });
        if after != hearth_abi::expr::NO_ARG {
            self.args[after as usize].next = index;
        }
        Ok(index)
    }

    fn expr(&self, index: u32) -> Expr {
        self.exprs[index as usize]
    }

    fn arg(&self, index: u32) -> hearth_abi::expr::Arg {
        self.args[index as usize]
    }

    fn args(&self) -> u32 {
        self.args.len() as u32
    }

    fn spelling(&self, at: u32) -> &[u8] {
        self.spelling(at)
    }
}

impl hearth_abi::body::Context for Unit<'_> {
    fn push_stmt(&mut self, stmt: hearth_abi::body::Stmt) -> Result<u32, hearth_abi::body::BodyError> {
        let index = self.stmts.len() as u32;
        self.stmts.push(stmt);
        self.next_stmt.push(hearth_abi::body::NO_STMT);
        self.operands.push(Operands::NONE);
        Ok(index)
    }

    fn set_stmt_next(&mut self, at: u32, next: u32) -> Result<(), hearth_abi::body::BodyError> {
        self.next_stmt[at as usize] = next;
        Ok(())
    }

    fn push_declaration(&mut self, declaration: Declaration) -> Result<u32, hearth_abi::body::BodyError> {
        // What the block declares shadows the names outside it from here to the
        // block's end: a typedef is a type name to the statements after it, and an
        // object is not one, whatever a name it shares with a typedef says. The types
        // come when the declaration is typed.
        if declaration.specs != NO_NODE {
            let typedef =
                self.records.specifiers[declaration.specs as usize].storage & hearth_abi::declare::TYPEDEF != 0;
            for init in &self.records.init_declarators
                [declaration.declarators.start as usize..declaration.declarators.end as usize]
            {
                let name = self.records.declarators[init.declarator as usize].name;
                if name != NO_NAME {
                    let scoped = if typedef {
                        Scoped::Typedef(hearth_abi::types::NO_TYPE)
                    } else {
                        Scoped::Object(hearth_abi::sema::Local {
                            ty: hearth_abi::types::NO_TYPE,
                            storage: 0,
                            initializer: NO_NODE,
                            declarator: NO_NODE,
                        })
                    };
                    self.scopes.push((name, scoped));
                }
            }
        }
        let index = self.body_declarations.len() as u32;
        self.body_declarations.push(declaration);
        Ok(index)
    }

    fn stmt_tokens(&self, at: u32) -> Span {
        self.stmts[at as usize].tokens()
    }

    fn open_scope(&mut self) {
        self.scope_marks.push(self.scopes.len() as u32);
        self.static_frames.push(crate::init::Statics::default());
    }

    fn close_scope(&mut self) {
        let mark = self.scope_marks.pop().unwrap_or(0);
        self.scopes.truncate(mark as usize);
        // The static objects a block declares but no expression reads follow those of
        // its nested blocks; the body's, once its scope closes, are numbered.
        if let Some(frame) = self.static_frames.pop()
            && !frame.is_empty()
        {
            match self.static_frames.last_mut() {
                Some(parent) => parent.children.push(frame),
                None => self.number_unread(&frame),
            }
        }
    }

    fn clear_scopes(&mut self) {
        self.scopes.clear();
        self.scope_marks.clear();
        self.static_frames.clear();
    }
}

impl Unit<'_> {
    /// Numbers the static objects of the body's block tree `frame` that no expression
    /// read, after those read: each block's nested blocks before its own objects, the
    /// nested blocks in reverse order of the source and the objects in reverse order of
    /// their declaration, as GCC numbers them.
    fn number_unread(&mut self, frame: &crate::init::Statics) {
        for child in frame.children.iter().rev() {
            self.number_unread(child);
        }
        for &declarator in frame.own.iter().rev() {
            hearth_abi::sema::Context::static_used(self, declarator);
        }
    }

    /// The use index of the static object of a body the init-declarator `declarator`
    /// declares, when there is one.
    fn block_static_used(&mut self, declarator: u32) -> Option<&mut u32> {
        self.block_statics.iter_mut().rev().find(|found| found.declarator == declarator).map(|found| &mut found.used)
    }
}

impl hearth_abi::lower::Context for Unit<'_> {
    fn stmt_count(&self) -> u32 {
        self.next_stmt.len() as u32
    }

    fn ir_count(&self) -> u32 {
        self.ir.len() as u32
    }

    fn push_ir(&mut self, ir: hearth_abi::ir::Ir) -> Option<u32> {
        self.ir.push(ir);
        Some(self.ir.len() as u32 - 1)
    }

    fn ir(&self, index: u32) -> hearth_abi::ir::Ir {
        self.ir[index as usize]
    }

    fn set_ir(&mut self, index: u32, ir: hearth_abi::ir::Ir) {
        self.ir[index as usize] = ir;
    }

    fn push_ir_arg(&mut self, arg: hearth_abi::ir::IrArg) -> Option<u32> {
        self.ir_args.push(arg);
        Some(self.ir_args.len() as u32 - 1)
    }

    fn ir_arg(&self, index: u32) -> hearth_abi::ir::IrArg {
        self.ir_args[index as usize]
    }

    fn set_ir_arg(&mut self, index: u32, arg: hearth_abi::ir::IrArg) {
        self.ir_args[index as usize] = arg;
    }
    fn push_asm(&mut self, entry: hearth_abi::ir::IrAsm) -> Option<u32> {
        self.asm.push(entry);
        Some(self.asm.len() as u32 - 1)
    }
    fn asm(&self, index: u32) -> hearth_abi::ir::IrAsm {
        self.asm[index as usize]
    }
    fn set_asm(&mut self, index: u32, entry: hearth_abi::ir::IrAsm) {
        self.asm[index as usize] = entry;
    }

    fn string_constant(&mut self, tokens: hearth_abi::declare::Span) -> Option<u32> {
        // The literals are decoded a chunk at a time, as the initializer writer reads
        // them, and end with a zero.
        let mut bytes = Vec::new();
        let mut buffer = [0u8; 64];
        for token in tokens.start..tokens.end {
            let mut from = 1;
            loop {
                let (count, next) = hearth_abi::expr::string(self.spelling(token), from, &mut buffer).ok()?;
                bytes.extend_from_slice(&buffer[..count]);
                from = next;
                if count < buffer.len() {
                    break;
                }
            }
        }
        self.add_string(bytes)
    }
}

impl hearth_abi::sema::Context for Unit<'_> {
    fn function_string(&mut self) -> Option<hearth_abi::sema::FunctionString> {
        let (name, _) = self.current_function()?;
        let spelling = self.text(name);
        let len = u32::try_from(spelling.len()).ok()?;
        let index = self.add_string(spelling.to_vec())?;
        Some(hearth_abi::sema::FunctionString { len, index })
    }

    fn implicit_functions(&self) -> bool {
        self.implicit_functions
    }

    fn implicit_function(&mut self, name: u64, at: u32) -> Option<TypeId> {
        // As GCC declares it: a function of `int` without a prototype, undefined.
        let ty = self.insert_type(hearth_abi::types::Type {
            kind: hearth_abi::types::TypeKind::Function,
            qualifiers: 0,
            target: hearth_abi::types::TypeKind::Int as TypeId,
            count: 0,
            record: u32::MAX,
            record_len: 0,
            size: 0,
            align: 0,
        });
        <Self as hearth_abi::bind::FileTables>::bind_symbol(
            self,
            hearth_abi::bind::Symbol {
                name,
                kind: hearth_abi::bind::SymbolKind::Function,
                ty,
                declaration: u32::MAX,
                storage: 0,
                definition: false,
                body: hearth_abi::bind::NO_BODY,
                value: 0,
                initialized: false,
                align: 0,
                assembly: NO_NAME,
                flags: 0,
                alias: NO_NAME,
                section: hearth_abi::bind::NO_SECTION,
            },
        );
        self.implicit.push((name, at));
        Some(ty)
    }
    fn push_typed(&mut self, from: u32, typed: Typed) -> Option<u32> {
        let index = self.typed.len() as u32;
        self.typed.push(typed);
        self.typed_from.push(from);
        Some(index)
    }

    fn typed(&self, index: u32) -> Typed {
        self.typed[index as usize]
    }

    fn typed_from(&self, index: u32) -> u32 {
        self.typed_from[index as usize]
    }

    fn push_typed_arg(&mut self, node: u32, after: u32) -> Option<u32> {
        let index = self.typed_args.len() as u32;
        self.typed_args.push(hearth_abi::expr::Arg { expr: node, next: hearth_abi::expr::NO_ARG });
        if after != hearth_abi::expr::NO_ARG {
            self.typed_args[after as usize].next = index;
        }
        Some(index)
    }

    fn typed_arg(&self, index: u32) -> hearth_abi::expr::Arg {
        self.typed_args[index as usize]
    }

    fn link_typed_arg(&mut self, after: u32, next: u32) {
        self.typed_args[after as usize].next = next;
    }

    fn set_operands(&mut self, at: u32, operands: Operands) {
        self.operands[at as usize] = operands;
    }

    fn operands(&self, at: u32) -> Operands {
        self.operands[at as usize]
    }

    fn expr_tokens(&self, index: u32) -> Span {
        self.expr_spans[index as usize]
    }

    fn body_declaration(&self, index: u32) -> Declaration {
        self.body_declarations[index as usize]
    }

    fn stmt(&self, index: u32) -> hearth_abi::body::Stmt {
        self.stmts[index as usize]
    }

    fn next_stmt(&self, index: u32) -> u32 {
        self.next_stmt[index as usize]
    }

    fn bind_scoped(&mut self, name: u64, scoped: Scoped) {
        self.scopes.push((name, scoped));
    }

    fn scoped(&self, name: u64) -> Option<Scoped> {
        self.scopes.iter().rev().find(|(bound, _)| *bound == name).map(|(_, scoped)| *scoped)
    }

    fn read_block(&mut self, span: Span) -> Result<u32, hearth_abi::body::BodyError> {
        hearth_abi::body::Parser::new(self, span).function()
    }

    fn read_expression(&mut self, span: Span) -> Result<u32, hearth_abi::expr::ExprError> {
        hearth_abi::expr::ExprParser::new(self, span).expression()
    }

    fn static_object(
        &mut self,
        name: u64,
        local: hearth_abi::sema::Local,
        initializer: u32,
    ) -> Result<(), hearth_abi::init::InitError> {
        self.block_statics.push(crate::init::BlockStatic {
            name,
            declarator: local.declarator,
            initializer,
            ty: local.ty,
            used: crate::init::UNUSED,
        });
        // The object's block is the innermost open one; a body's own objects are
        // declared in its outermost scope, which the pass keeps open.
        self.static_frames.last_mut().expect("a block is open").own.push(local.declarator);
        let mut object = crate::init::Object {
            name,
            declaration: self.typing,
            declarator: local.declarator,
            image: vec![0; hearth_abi::bind::Tables::ty(self, local.ty).size as usize],
            relocations: Vec::new(),
            label: None,
        };
        // An object without an initializer is zero-initialized, as `.bss` holds it.
        if initializer != NO_NODE {
            let record = hearth_abi::bind::Tables::initializer(self, initializer);
            let mut data = std::mem::take(&mut self.static_data);
            let written = hearth_abi::init::initialize(self, &mut data, local.ty, record, &mut object.image);
            self.static_data = data;
            written?;
            object.relocations = self.static_data.relocations_taken();
        }
        self.block_objects.push(object);
        Ok(())
    }

    fn static_used(&mut self, declarator: u32) {
        let next = self.static_order.len() as u32;
        let Some(used) = self.block_static_used(declarator) else { return };
        if *used == crate::init::UNUSED {
            *used = next;
            self.static_order.push(declarator);
        }
    }

    fn uses(&self) -> u32 {
        self.static_order.len() as u32
    }

    fn static_used_last(&mut self, declarator: u32, since: u32) {
        let Some(from) = self.static_order.iter().position(|&found| found == declarator) else { return };
        if from >= since as usize && from + 1 < self.static_order.len() {
            self.static_order.remove(from);
            self.static_order.push(declarator);
            let moved = self.static_order[from..].to_vec();
            for (used, found) in moved.into_iter().enumerate() {
                *self.block_static_used(found).expect("a static object of a body") = (from + used) as u32;
            }
        }
    }

    fn initializer_types(&self, initializer: u32) -> hearth_abi::expr::Args {
        self.initializer_types
            .get(initializer as usize)
            .copied()
            .unwrap_or(hearth_abi::expr::Args { first: hearth_abi::expr::NO_ARG, count: 0 })
    }

    fn set_declarator_type(&mut self, at: u32, ty: hearth_abi::types::TypeId) {
        if self.declarator_types.len() <= at as usize {
            self.declarator_types.resize(at as usize + 1, hearth_abi::types::NO_TYPE);
        }
        self.declarator_types[at as usize] = ty;
    }

    fn declarator_type(&self, at: u32) -> hearth_abi::types::TypeId {
        self.declarator_types.get(at as usize).copied().unwrap_or(hearth_abi::types::NO_TYPE)
    }

    fn set_initializer_types(&mut self, initializer: u32, args: hearth_abi::expr::Args) {
        let at = initializer as usize;
        if self.initializer_types.len() <= at {
            self.initializer_types.resize(at + 1, hearth_abi::expr::Args { first: hearth_abi::expr::NO_ARG, count: 0 });
        }
        self.initializer_types[at] = args;
    }
}

impl<'a> Unit<'a> {
    /// Reads the body of the function definition whose declaration is `which`, whose
    /// `{` the index placed at `body`: its statements and expressions into the unit's
    /// tables. The typedef names the body declares are the grammar's from there on.
    pub fn read_body(&mut self, body: u32, close: u32) -> Result<u32, hearth_abi::body::BodyError> {
        hearth_abi::body::Context::clear_scopes(self);
        let mut parser = hearth_abi::body::Parser::new(self, Span { start: body, end: close + 1 });
        parser.function()
    }

    /// Types the body `body` of the function of type `function`
    /// ([`hearth_abi::sema::type_body`]) into the unit's typed tree. The declaration
    /// [`Unit::typing`] names the function, which `__func__` reads.
    pub fn type_body(&mut self, function: TypeId, body: u32) -> Result<(), hearth_abi::sema::SemaError> {
        self.typed.clear();
        self.typed_from.clear();
        self.typed_args.clear();
        self.initializer_types.clear();
        self.vla_bounds.clear();
        self.declarator_types.clear();
        hearth_abi::sema::type_body(self, function, body)
    }

    /// An empty unit over the tokens, whose spellings lie in `sources` by file, or in
    /// the walk's `arena` when the expansion produced them.
    pub fn new(tokens: &'a [PpToken], sources: &'a [&'a [u8]], arena: &'a [u8]) -> Self {
        let mut unit = Unit {
            tokens,
            sources,
            arena,
            names: tokens.iter().map(|token| name_hash(unit_spelling(tokens, sources, arena, token))).collect(),
            spellings: HashMap::new(),
            records: Declarations::default(),
            bound: HashMap::new(),
            typedef_types: HashMap::new(),
            current: 0,
            types: hearth_abi::types::Type::BASICS.to_vec(),
            type_ids: HashMap::new(),
            members: Vec::new(),
            params: Vec::new(),
            enumerators: Vec::new(),
            tags: HashMap::new(),
            constants: HashMap::new(),
            symbols: Vec::new(),
            sections: Vec::new(),
            symbol_at: HashMap::new(),
            exprs: Vec::new(),
            expr_spans: Vec::new(),
            args: Vec::new(),
            stmts: Vec::new(),
            next_stmt: Vec::new(),
            body_declarations: Vec::new(),
            scopes: Vec::new(),
            scope_marks: Vec::new(),
            typed: Vec::new(),
            typed_from: Vec::new(),
            typed_args: Vec::new(),
            operands: Vec::new(),
            initializer_types: Vec::new(),
            vla_bounds: Vec::new(),
            declarator_types: Vec::new(),
            typing: 0,
            implicit_functions: false,
            implicit: Vec::new(),
            block_statics: Vec::new(),
            static_order: Vec::new(),
            static_frames: Vec::new(),
            block_objects: Vec::new(),
            ir: Vec::new(),
            ir_args: Vec::new(),
            asm: Vec::new(),
            strings: Vec::new(),
            static_data: crate::init::Data::new(),
        };
        for token in tokens {
            let spelling = unit_spelling(tokens, sources, arena, token);
            unit.spellings.entry(name_hash(spelling)).or_insert(spelling);
        }
        // The built-in typedefs are named by no token of the unit, and are spelled too.
        for name in GCC_TYPEDEFS {
            unit.spellings.entry(name_hash(name.as_bytes())).or_insert(name.as_bytes());
        }
        unit.bound = GCC_TYPEDEFS.iter().map(|name| (name_hash(name.as_bytes()), u32::MAX)).collect();
        unit
    }

    /// The bytes of the token `at`.
    pub fn spelling(&self, at: u32) -> &'a [u8] {
        unit_spelling(self.tokens, self.sources, self.arena, &self.tokens[at as usize])
    }

    /// The text of the name `name`, as first written in the unit.
    pub fn text(&self, name: u64) -> &'a [u8] {
        self.spellings[&name]
    }

    /// The name and the type of the function whose body the unit is typing, the
    /// declaration `typing` names.
    fn current_function(&self) -> Option<(u64, TypeId)> {
        let declaration = *self.records.declarations.get(self.typing as usize)?;
        let init = self.records.init_declarators[declaration.declarators.start as usize];
        let name = self.records.declarators[init.declarator as usize].name;
        let ty = <Self as hearth_abi::bind::Tables>::symbol(self, name)?.ty;
        Some((name, ty))
    }

    /// Keeps the string constant `bytes` — its zero appended — among the unit's unless
    /// one equal is there; its index, [`None`] when it does not fit one.
    pub fn add_string(&mut self, mut bytes: Vec<u8>) -> Option<u32> {
        bytes.push(0);
        let found = match self.strings.iter().position(|found| *found == bytes) {
            Some(found) => found,
            None => {
                self.strings.push(bytes);
                self.strings.len() - 1
            }
        };
        u32::try_from(found).ok()
    }

    /// Reads the declarations of the unit: every declaration in order of position with
    /// the typedefs bound before it; one the grammar cannot read is recorded in
    /// [`Declarations::errors`] and its records are left out.
    pub fn read(&mut self, index: &Index) {
        for declaration in &index.declarations {
            let which = self.current;
            let read = Parser::new(self, Span { start: declaration.start, end: declaration.end }).declaration();
            match read {
                Ok(found) => {
                    let is_typedef = found.specs != NO_NODE
                        && self.records.specifiers[found.specs as usize].storage & hearth_abi::declare::TYPEDEF != 0;
                    self.records.declarations.push(found);
                    // The typedefs this declaration binds, for the declarations after it.
                    if is_typedef {
                        for init in &self.records.init_declarators
                            [found.declarators.start as usize..found.declarators.end as usize]
                        {
                            let name = self.records.declarators[init.declarator as usize].name;
                            if name != NO_NAME {
                                self.bound.insert(name, which);
                                self.records.typedefs.push((name, which));
                            }
                        }
                    }
                }
                Err(error) => self.records.errors.push((which, error)),
            }
            self.current += 1;
        }
    }
}

fn unit_spelling<'a>(_: &[PpToken], sources: &'a [&'a [u8]], arena: &'a [u8], token: &PpToken) -> &'a [u8] {
    let source = if token.file == SPELLING_ARENA { arena } else { sources[token.file as usize] };
    &source[token.off as usize..(token.off + token.len) as usize]
}

/// Reads the declarations of a unit the walk expanded: its tokens' spellings lie in
/// `sources` by file, or in the walk's `arena` when the expansion produced them.
pub fn read<'a>(tokens: &'a [PpToken], index: &Index, sources: &'a [&'a [u8]], arena: &'a [u8]) -> Unit<'a> {
    let mut unit = Unit::new(tokens, sources, arena);
    unit.read(index);
    unit
}
