//! The declaration pass's host side: the declarations of a unit read by the grammar
//! of `hearth_abi::declare` into tables on the host, which the device's kernels are
//! compared with. The host reads the declarations in order, each with the typedefs
//! the declarations before it bound, and records those typedefs with the position
//! they were bound at: the device reads every declaration at once, each asking
//! whether a name is a typedef's before it ([`Declarations::is_typedef_before`]).
//!
//! The records are the grammar's (`hearth_abi::declare`); the binding pass that
//! resolves their types and names is built on them next.

use std::collections::HashMap;

use hearth_abi::TokenKind;
use hearth_abi::declare::{
    Declaration, Declarator, DeclareError, EnumeratorDecl, InitDeclarator, Initializer, Layer, MemberDecl, NO_NAME,
    NO_NODE, ParamDecl, Parser, Span, Specifiers, Suffix, Table,
};
use hearth_abi::pp::expand::SPELLING_ARENA;

use crate::index::Index;
use hearth_abi::pp::expand::{PpToken, name_hash};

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
    pub attributes: Vec<Span>,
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

/// The grammar's tables and tokens on the host.
struct Host<'a> {
    tokens: &'a [PpToken],
    names: Vec<u64>,
    tables: Declarations,
    /// The names bound as typedefs so far, with the declaration that bound each.
    bound: HashMap<u64, u32>,
    /// The declaration being read, by number of position.
    current: u32,
}

macro_rules! push {
    ($($method:ident, $field:ident, $ty:ty);* $(;)?) => {
        $(fn $method(&mut self, record: $ty) -> Result<(), DeclareError> {
            self.tables.$field.push(record);
            Ok(())
        })*
    };
}

impl hearth_abi::declare::Context for Host<'_> {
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
            Table::Specifiers => self.tables.specifiers.len() as u32,
            Table::Layers => self.tables.layers.len() as u32,
            Table::Pointers => self.tables.pointers.len() as u32,
            Table::Suffixes => self.tables.suffixes.len() as u32,
            Table::Declarators => self.tables.declarators.len() as u32,
            Table::Members => self.tables.members.len() as u32,
            Table::Enumerators => self.tables.enumerators.len() as u32,
            Table::Params => self.tables.params.len() as u32,
            Table::Initializers => self.tables.initializers.len() as u32,
            Table::InitDeclarators => self.tables.init_declarators.len() as u32,
            Table::Attributes => self.tables.attributes.len() as u32,
        }
    }

    fn last_suffix_kind(&self) -> hearth_abi::declare::SuffixKind {
        self.tables.suffixes.last().map_or(hearth_abi::declare::SuffixKind::Array, |suffix| suffix.kind)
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
        push_attribute, attributes, Span;
    }
}

/// The typedefs GCC defines before a unit's first token, which a unit may use as
/// any other type's name; the binding pass gives them their types.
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

/// Reads the declarations of a unit: its preprocessed tokens, `spelling` the bytes of
/// each by position, and the structural index that cuts them. Every declaration is read in order of
/// position with the typedefs bound before it; one the grammar cannot read is
/// recorded in [`Declarations::errors`] and its records are left out.
pub fn read<'a>(tokens: &[PpToken], index: &Index, spelling: &'a dyn Fn(u32) -> &'a [u8]) -> Declarations {
    let names: Vec<u64> = tokens.iter().enumerate().map(|(at, _)| name_hash(spelling(at as u32))).collect();
    let mut host = Host {
        tokens,
        names,
        tables: Declarations::default(),
        bound: GCC_TYPEDEFS.iter().map(|name| (name_hash(name.as_bytes()), u32::MAX)).collect(),
        current: 0,
    };
    for declaration in &index.declarations {
        let which = host.current;
        let mut parser = Parser::new(&mut host, Span { start: declaration.start, end: declaration.end });
        let read = parser.declaration();
        match read {
            Ok(found) => {
                host.tables.declarations.push(found);
                // The typedefs this declaration binds, for the declarations after it.
                if found.specs != NO_NODE
                    && host.tables.specifiers[found.specs as usize].storage & hearth_abi::declare::TYPEDEF != 0
                {
                    for init in
                        &host.tables.init_declarators[found.declarators.start as usize..found.declarators.end as usize]
                    {
                        let name = host.tables.declarators[init.declarator as usize].name;
                        if name != NO_NAME {
                            host.bound.insert(name, which);
                            host.tables.typedefs.push((name, which));
                        }
                    }
                }
            }
            Err(error) => host.tables.errors.push((which, error)),
        }
        host.current += 1;
    }
    host.tables
}

/// Reads the declarations of a unit the walk expanded: its tokens' spellings lie in
/// the files' sources at the token's offset, or in the walk's arena when the expansion
/// produced them.
pub fn read_walked(tokens: &[PpToken], index: &Index, sources: &[&[u8]], arena: &[u8]) -> Declarations {
    let spelling = |at: u32| -> &[u8] {
        let token = &tokens[at as usize];
        let source = if token.file == SPELLING_ARENA { arena } else { sources[token.file as usize] };
        &source[token.off as usize..(token.off + token.len) as usize]
    };
    read(tokens, index, &spelling)
}
