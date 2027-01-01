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
    pub args: Vec<u32>,
    /// The statements of the function bodies read, each with the statement after it in
    /// its block, and the declarations among them.
    pub stmts: Vec<hearth_abi::body::Stmt>,
    pub next_stmt: Vec<u32>,
    pub body_declarations: Vec<Declaration>,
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
        self.bound.contains_key(&name)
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
    fn push_expr(&mut self, expr: Expr) -> Result<u32, hearth_abi::expr::ExprError> {
        let index = self.exprs.len() as u32;
        self.exprs.push(expr);
        Ok(index)
    }

    fn push_arg(&mut self, expr: u32) -> Result<(), hearth_abi::expr::ExprError> {
        self.args.push(expr);
        Ok(())
    }

    fn expr(&self, index: u32) -> Expr {
        self.exprs[index as usize]
    }

    fn arg(&self, index: u32) -> u32 {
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
        Ok(index)
    }

    fn set_stmt_next(&mut self, at: u32, next: u32) -> Result<(), hearth_abi::body::BodyError> {
        self.next_stmt[at as usize] = next;
        Ok(())
    }

    fn push_declaration(&mut self, declaration: Declaration) -> Result<u32, hearth_abi::body::BodyError> {
        // A typedef the block declares is a type name to the statements after it.
        if declaration.specs != NO_NODE
            && self.records.specifiers[declaration.specs as usize].storage & hearth_abi::declare::TYPEDEF != 0
        {
            for init in &self.records.init_declarators
                [declaration.declarators.start as usize..declaration.declarators.end as usize]
            {
                let name = self.records.declarators[init.declarator as usize].name;
                if name != NO_NAME {
                    self.bound.insert(name, u32::MAX);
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
}

impl<'a> Unit<'a> {
    /// Reads the body of the function definition whose declaration is `which`, whose
    /// `{` the index placed at `body`: its statements and expressions into the unit's
    /// tables. The typedef names the body declares are the grammar's from there on.
    pub fn read_body(&mut self, body: u32, close: u32) -> Result<u32, hearth_abi::body::BodyError> {
        let mut parser = hearth_abi::body::Parser::new(self, Span { start: body, end: close + 1 });
        parser.function()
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
            args: Vec::new(),
            stmts: Vec::new(),
            next_stmt: Vec::new(),
            body_declarations: Vec::new(),
        };
        for token in tokens {
            let spelling = unit_spelling(tokens, sources, arena, token);
            unit.spellings.entry(name_hash(spelling)).or_insert(spelling);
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
