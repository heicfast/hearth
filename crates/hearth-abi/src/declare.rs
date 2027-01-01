//! The declarations of a unit as the declaration pass reads them: what each external
//! declaration's tokens say, before any name but a typedef's is looked up. The parser
//! here walks the tokens of one declaration and writes its parts as records into the
//! context's tables — the specifier lists, the declarators with their pointers, arrays
//! and parameter lists as layers from the name outward, the member lists and the
//! enumerator lists — so that the binding pass, which runs in order of position, can
//! resolve every type and name against what came before (decision record
//! `docs/adr/0006-declarations-and-parsing.md`).
//!
//! The grammar is C's with the GNU extensions the units Hearth compiles use: attributes
//! and assembler names, which stand in many places and are kept as token ranges;
//! `typeof`; `__extension__`; and the keywords spelled with underscores, which the
//! lexer reads as identifiers. A static assertion and an empty declaration are
//! declarations that declare nothing.
//!
//! A declarator's parentheses are ambiguous without the typedefs in scope — `int (T);`
//! declares `T` unless `T` is a typedef's name, when it declares a function type — so
//! the context answers whether a name is a typedef's at the declaration being read
//! ([`Context::is_typedef`]). The typedefs are bound in order like every name. A
//! declaration that binds them can be read without the answer — its parentheses hold
//! the declarator, never a parameter list, as a parameter list names no one — and the
//! binding pass reads those first.
//!
//! A declarator's type is built from its layers from the outside in: in each layer
//! the pointers, left to right, then the suffixes, right to left, wrap the type the
//! layers around it built; the name at the core has the result. So `int (*x)[3]` makes
//! `x` a pointer to an array of three `int`, `int *(x[3])` an array of three pointers
//! to `int`, and `char *const *p` a pointer to a const pointer to `char`.

use crate::TokenKind;
use crate::pp::expand::{PpToken, name_hash};
use crate::types::{QUAL_CONST, QUAL_RESTRICT, QUAL_VOLATILE};

/// The index of no record in a table.
pub const NO_NODE: u32 = u32::MAX;

/// The name of no identifier.
pub const NO_NAME: u64 = u64::MAX;

/// A range of tokens of the unit or of entries of a table: from `start` to `end`,
/// one past the last.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

impl Span {
    /// No range.
    pub const NONE: Span = Span { start: u32::MAX, end: u32::MAX };

    /// The range of the `count` entries a table holds from `start`.
    pub const fn of(start: u32, count: u32) -> Span {
        Span { start, end: start + count }
    }

    /// The number of tokens or entries in the range; zero for a [`Span::NONE`].
    pub fn len(self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    /// Whether the range holds nothing; a [`Span::NONE`] does.
    pub fn is_empty(self) -> bool {
        self.end <= self.start
    }
}

/// The tables the parser writes.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Table {
    Specifiers,
    Layers,
    Pointers,
    Suffixes,
    Declarators,
    Members,
    Enumerators,
    Params,
    Initializers,
    InitDeclarators,
    Attributes,
}

/// The number of tables.
pub const TABLES: usize = 11;

/// `typedef` among a specifier list's storage classes.
pub const TYPEDEF: u8 = 1 << 0;
/// `extern`.
pub const EXTERN: u8 = 1 << 1;
/// `static`.
pub const STATIC: u8 = 1 << 2;
/// `_Thread_local` or `__thread`.
pub const THREAD_LOCAL: u8 = 1 << 3;

/// What a declaration's specifier list says about its type.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecKind {
    /// No type specifier: a specifier list that names none, as a parameter's of the
    /// old style may; the type is `int`.
    Default = 0,
    /// One or more of the basic type keywords, `signed`, `unsigned`, `short` or
    /// `long`, or `__int128`.
    Basic,
    /// `struct`, with or without a tag, with or without the definition.
    Struct,
    /// `union`, likewise.
    Union,
    /// `enum`, with or without a tag, with or without the enumerators.
    Enum,
    /// An identifier that stands where a type specifier does: a typedef's name, as
    /// the context knows it to be at this declaration.
    TypedefName,
    /// `typeof(...)`, whose operand is a type name or an expression the binding
    /// pass reads.
    Typeof,
    /// `_Atomic(type-name)`: the type named, qualified atomic.
    Atomic,
    /// `__auto_type`.
    Auto,
}

/// The basic type keywords given, as flags; `Complex` qualifies the floating type it
/// stands with.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Base {
    Void = 1 << 0,
    Char = 1 << 1,
    Int = 1 << 2,
    Float = 1 << 3,
    Double = 1 << 4,
    Bool = 1 << 5,
    Complex = 1 << 6,
    Int128 = 1 << 7,
}

/// A list of declaration specifiers as written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Specifiers {
    /// The storage classes given: the `TYPEDEF`, `EXTERN`, `STATIC` and
    /// `THREAD_LOCAL` flags; `auto` and `register` are in `auto_` and `register_`.
    pub storage: u8,
    /// `inline` in bit 0 and `_Noreturn` in bit 1.
    pub function: u8,
    /// The type qualifiers given: the `QUAL_` flags of `crate::types`.
    pub qualifiers: u8,
    pub auto_: bool,
    pub register_: bool,
    pub kind: SpecKind,
    /// For a `struct`, `union` or `enum`: the tag; for a typedef's name: the name;
    /// else [`NO_NAME`].
    pub name: u64,
    /// For a `struct`, `union` or `enum` defined here: its members or enumerators in
    /// their table; else [`Span::NONE`].
    pub record: Span,
    /// The basic type keywords given, as the `Base` flags.
    pub base: u8,
    /// `short` once at most; `long` twice at most.
    pub short: bool,
    pub longs: u8,
    pub signed: bool,
    pub unsigned: bool,
    /// The tokens of `_Alignas(...)`, else [`Span::NONE`].
    pub alignas: Span,
    /// The tokens of `typeof(...)` or `_Atomic(type)`, else [`Span::NONE`].
    pub operand: Span,
    /// The attributes given in the list, with those of the structure, union or
    /// enumeration it defines: the head of their chain in the attribute table, or
    /// [`NO_NODE`].
    pub attributes: u32,
    /// The list's tokens.
    pub span: Span,
}

impl Specifiers {
    /// A list with nothing read into it.
    pub const EMPTY: Specifiers = Specifiers {
        storage: 0,
        function: 0,
        qualifiers: 0,
        auto_: false,
        register_: false,
        kind: SpecKind::Default,
        name: NO_NAME,
        record: Span::NONE,
        base: 0,
        short: false,
        longs: 0,
        signed: false,
        unsigned: false,
        alignas: Span::NONE,
        operand: Span::NONE,
        attributes: NO_NODE,
        span: Span::NONE,
    };

    /// Whether a type specifier was given: `long` and `unsigned` name a type as
    /// `int` does, so a typedef's name after them begins a declarator.
    pub fn names_a_type(&self) -> bool {
        self.kind != SpecKind::Default
            || self.base != 0
            || self.short
            || self.longs != 0
            || self.signed
            || self.unsigned
    }
}

/// What follows a declarator's core, or a parenthesized declarator, in the source.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuffixKind {
    /// `[...]`: an array. `expr` is the tokens between the brackets, or [`Span::NONE`]
    /// for `[]`; `qualifiers` holds the `static` and the qualifiers a parameter's
    /// brackets may contain, as [`ARRAY_STATIC`] with the `QUAL_` flags.
    Array = 0,
    /// `(...)`: a function's parameter list, in the parameter table; `variadic` says
    /// whether it ends with `...`. A list of identifiers, `f(a, b)`, is recorded as
    /// parameters without specifiers.
    Function,
}

/// Set in [`Suffix::qualifiers`] when an array's brackets hold `static`.
pub const ARRAY_STATIC: u8 = 1 << 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Suffix {
    pub kind: SuffixKind,
    pub expr: Span,
    pub params: Span,
    pub qualifiers: u8,
    pub variadic: bool,
}

/// One layer of a declarator: the pointers written before the layer's parenthesized
/// declarator or name, and what follows that declarator. A declarator's layers are
/// in order from its core outward. A layer's suffixes are its own: a parameter list's
/// declarators push suffixes of their own, after the list's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Layer {
    /// The name at the core: set in the first layer alone when the declarator names
    /// one, in none when it is abstract.
    pub name: u64,
    /// The pointers of the layer, left to right, each the `QUAL_` flags written after
    /// its `*`, in the pointer table.
    pub pointers: Span,
    /// The suffixes of the layer, in the order they are written, in the suffix table.
    pub suffixes: Span,
}

/// A declarator: named or abstract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Declarator {
    /// The layers from the core outward, in the layer table.
    pub layers: Span,
    /// The declarator's tokens, the attributes after it excluded.
    pub span: Span,
    /// The identifier at its core, else [`NO_NAME`].
    pub name: u64,
    /// The attributes and the assembler name written after it, in the attribute table:
    /// the head of their chain, or [`NO_NODE`].
    pub attributes: u32,
    /// Whether the outermost layer ends with a function's parameter list: the
    /// declarator names a function.
    pub function: bool,
}

/// An attribute of a declaration, a specifier list or a declarator: `__attribute__((...))`,
/// `[[...]]` or an assembler name, as the tokens it takes. The attributes of one owner
/// form a chain through [`Attribute::next`], from the last written to the first, so that
/// the declarators a parameter list holds, whose records follow the lists' own in every
/// table, keep their attributes to themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Attribute {
    pub tokens: Span,
    /// The attribute written before this one for the same owner, or [`NO_NODE`].
    pub next: u32,
}

/// A member of a structure or a union: a specifier list with one declarator, or a
/// bit-field without one, or an anonymous structure or union. The members a list
/// holds stand together in the member table: the list reserves their range before
/// they are read, as a member's specifier list may define a structure whose members
/// would else stand among them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct MemberDecl {
    /// The specifier list in the specifier table.
    pub specs: u32,
    /// The declarator in the declarator table, or [`NO_NODE`].
    pub declarator: u32,
    /// The tokens of a bit-field's width, else [`Span::NONE`].
    pub bits: Span,
    /// The member's tokens.
    pub span: Span,
}

impl MemberDecl {
    /// A reserved member's record, before its declaration is read.
    pub const EMPTY: MemberDecl =
        MemberDecl { specs: NO_NODE, declarator: NO_NODE, bits: Span::NONE, span: Span::NONE };
}

/// An enumerator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct EnumeratorDecl {
    pub name: u64,
    /// The tokens of its value, else [`Span::NONE`].
    pub value: Span,
}

/// A parameter of a function declarator. The parameters a list holds stand together in
/// the parameter table: the list reserves their range before they are read, as a
/// parameter's declarator may hold a function whose parameters would else stand among
/// them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct ParamDecl {
    /// The specifier list in the specifier table, or [`NO_NODE`] for a name of a
    /// list of identifiers.
    pub specs: u32,
    /// The declarator in the declarator table, or [`NO_NODE`] when none was written.
    pub declarator: u32,
    /// The parameter's name, else [`NO_NAME`].
    pub name: u64,
}

impl ParamDecl {
    /// A reserved parameter's record, before its declaration is read.
    pub const EMPTY: ParamDecl = ParamDecl { specs: NO_NODE, declarator: NO_NODE, name: NO_NAME };
}

/// An initializer: an expression, or a brace-enclosed list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Initializer {
    /// The initializer's tokens, the braces included when braced.
    pub span: Span,
    pub braced: bool,
}

/// A declarator with its initializer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct InitDeclarator {
    pub declarator: u32,
    /// The initializer in the initializer table, or [`NO_NODE`].
    pub initializer: u32,
}

/// What an external declaration is.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclarationKind {
    /// `;`
    Empty = 0,
    /// `_Static_assert(...);`
    Assertion,
    /// A declaration ended by `;`.
    Declared,
    /// A function definition: one declarator and a body.
    Function,
}

/// An external declaration as written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Declaration {
    pub kind: DeclarationKind,
    /// The declaration's tokens, from its first to the `;` or the `}` of its body.
    pub span: Span,
    /// The specifier list in the specifier table, or [`NO_NODE`] for an empty
    /// declaration or a static assertion.
    pub specs: u32,
    /// The declarators in the init-declarator table.
    pub declarators: Span,
    /// The `{` of the function body, for a function definition.
    pub body: u32,
    /// The tokens of a static assertion, parentheses included.
    pub assertion: Span,
    /// The attributes written before the declaration's specifiers: the head of their
    /// chain in the attribute table, or [`NO_NODE`].
    pub attributes: u32,
}

/// What went wrong reading a declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeclareError {
    pub kind: DeclareErrorKind,
    /// The token the error is at; the declaration's end when it ran out of tokens.
    pub at: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclareErrorKind {
    /// A token that begins nothing where it stands.
    UnexpectedToken,
    /// A declarator without a name where one is needed.
    NoName,
    /// The declaration's tokens end before it is complete.
    CutShort,
    /// A member list or an enumerator list that is not closed.
    OpenList,
    /// A declaration that neither defines a function nor ends with a `;`.
    NoTerminator,
    /// A body that follows a declarator that is not a function's.
    NotAFunction,
    /// Declarations between a declarator and a body: the old style of function
    /// definition, which Hearth does not read.
    OldStyle,
    /// A declarator nested in more parentheses than [`MAX_LAYERS`].
    TooDeep,
    /// The context's tables have no room for another record.
    OutOfStorage,
}

/// The most layers of parentheses a declarator may nest in.
pub const MAX_LAYERS: usize = 32;

/// A unit's files as the device reads them: one slab of bytes and, per file, the
/// offset of its first byte in the slab.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Slab {
    pub bytes: *const u8,
    /// Per file: where its bytes start in `bytes`.
    pub starts: *const u32,
}

/// The arrays the device's declaration kernels read and write. A declaration's records
/// stand together in each table: the counting kernel writes how many a declaration
/// holds into `counts`, a row of [`TABLES`] counts per declaration, the host lays the
/// rows out into `bases`, and the writing kernel stores each record at its table's
/// base for the declaration. An error is packed as the kind in the low eight bits and
/// the token in the rest.
impl DeclareErrorKind {
    /// The kind's number as a device reports it; none has 0.
    pub fn code(self) -> u32 {
        self as u32 + 1
    }

    /// The kind of its number, as [`Self::code`] numbers it; 0 is none.
    pub fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            0 => return None,
            1 => DeclareErrorKind::UnexpectedToken,
            2 => DeclareErrorKind::NoName,
            3 => DeclareErrorKind::CutShort,
            4 => DeclareErrorKind::OpenList,
            5 => DeclareErrorKind::NoTerminator,
            6 => DeclareErrorKind::NotAFunction,
            7 => DeclareErrorKind::OldStyle,
            8 => DeclareErrorKind::TooDeep,
            _ => DeclareErrorKind::OutOfStorage,
        })
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct DeclareParams {
    pub tokens: *const PpToken,
    pub token_count: u32,
    /// The external declarations, as the index found them.
    pub declarations: *const crate::index::Declaration,
    pub declaration_count: u32,
    pub slab: Slab,
    /// The expansion's spelling arena, which the tokens of [`SPELLING_ARENA`] file read.
    pub arena: *const u8,
    pub arena_len: u32,
    /// The typedef names the unit declares, an open-addressed table of names with zero
    /// for a free slot.
    pub typedefs: *mut u64,
    pub typedef_capacity: u32,
    /// Per declaration, a row of [`TABLES`] counts or bases.
    pub counts: *mut u32,
    pub bases: *const u32,
    pub specifiers: *mut Specifiers,
    pub layers: *mut Layer,
    pub pointers: *mut u32,
    pub suffixes: *mut Suffix,
    pub declarators: *mut Declarator,
    pub members: *mut MemberDecl,
    pub enumerators: *mut EnumeratorDecl,
    pub params: *mut ParamDecl,
    pub initializers: *mut Initializer,
    pub init_declarators: *mut InitDeclarator,
    pub attributes: *mut Attribute,
    /// Per declaration: the error its reading ended with, packed; zero for none.
    pub errors: *mut u32,
    /// Per declaration: the record of the declaration as read, for one that read whole.
    pub found: *mut Declaration,
}

impl DeclareParams {
    /// An error packed for `errors`: the kind's number in the low byte, the token above.
    pub fn pack(error: DeclareError) -> u32 {
        error.kind.code() | (error.at << 8)
    }

    /// The error packed in `word`, when there is one.
    pub fn unpack(word: u32) -> Option<DeclareError> {
        let kind = DeclareErrorKind::from_code(word & 0xff)?;
        Some(DeclareError { kind, at: word >> 8 })
    }
}

/// The tokens the parser reads and the tables it writes. One implementation holds the
/// unit's tokens and growable tables on the host; another a region of device memory.
pub trait Context {
    /// The kind of the token `at` of the unit.
    fn kind(&mut self, at: u32) -> TokenKind;
    /// The name of the identifier `at`: [`name_hash`] of its spelling, for any token.
    fn name(&mut self, at: u32) -> u64;
    /// Whether `name` is a typedef's name at the declaration being read.
    fn is_typedef(&self, name: u64) -> bool;
    /// The entries a table holds.
    fn len(&self, table: Table) -> u32;
    fn push_specifiers(&mut self, record: Specifiers) -> Result<(), DeclareError>;
    fn push_pointer(&mut self, qualifiers: u32) -> Result<(), DeclareError>;
    fn push_suffix(&mut self, record: Suffix) -> Result<(), DeclareError>;
    /// Rewrites a suffix: a parameter list is recorded before its parameters are read,
    /// and completed after.
    fn set_suffix(&mut self, index: u32, record: Suffix) -> Result<(), DeclareError>;
    fn push_layer(&mut self, record: Layer) -> Result<(), DeclareError>;
    /// Rewrites a layer: a declarator's layers are recorded before its suffixes are
    /// read, and completed as each is.
    fn set_layer(&mut self, index: u32, record: Layer) -> Result<(), DeclareError>;
    fn push_declarator(&mut self, record: Declarator) -> Result<(), DeclareError>;
    fn push_member(&mut self, record: MemberDecl) -> Result<(), DeclareError>;
    /// Rewrites a member a list reserved ([`MemberDecl::EMPTY`]) once its declaration
    /// is read.
    fn set_member_decl(&mut self, index: u32, record: MemberDecl) -> Result<(), DeclareError>;
    fn push_enumerator(&mut self, record: EnumeratorDecl) -> Result<(), DeclareError>;
    fn push_param(&mut self, record: ParamDecl) -> Result<(), DeclareError>;
    /// Rewrites a parameter a list reserved ([`ParamDecl::EMPTY`]) once its declaration
    /// is read.
    fn set_param_decl(&mut self, index: u32, record: ParamDecl) -> Result<(), DeclareError>;
    fn push_initializer(&mut self, record: Initializer) -> Result<(), DeclareError>;
    fn push_init_declarator(&mut self, record: InitDeclarator) -> Result<(), DeclareError>;
    fn push_attribute(&mut self, record: Attribute) -> Result<(), DeclareError>;
}

macro_rules! keywords {
    ($($name:ident = $spelling:literal),* $(,)?) => {
        $(const $name: u64 = name_hash($spelling);)*
    };
}

keywords! {
    ALIGNAS = b"_Alignas", ASM = b"asm", ASM_GNU = b"__asm__", ATOMIC = b"_Atomic",
    ATTRIBUTE = b"__attribute__", AUTO_TYPE = b"__auto_type", EXTENSION = b"__extension__",
    INT128 = b"__int128", NORETURN = b"_Noreturn", RESTRICT = b"restrict",
    RESTRICT_GNU = b"__restrict__", RESTRICT_GNU2 = b"__restrict", STATIC_ASSERT = b"_Static_assert",
    THREAD = b"__thread", THREAD_LOCAL_KW = b"_Thread_local", TYPEOF = b"typeof",
    TYPEOF_GNU = b"__typeof__", TYPEOF_GNU2 = b"__typeof", VOLATILE_GNU = b"__volatile__",
}

/// `__const__`, `__const`, `__inline__`, `__inline`, `__signed__` and `__signed`: the
/// spellings GCC adds to `const`, `inline` and `signed`, each with the word it means.
const SYNONYMS: [(u64, u8); 6] = [
    (name_hash(b"__const__"), CONST_WORD),
    (name_hash(b"__const"), CONST_WORD),
    (name_hash(b"__inline__"), INLINE_WORD),
    (name_hash(b"__inline"), INLINE_WORD),
    (name_hash(b"__signed__"), SIGNED_WORD),
    (name_hash(b"__signed"), SIGNED_WORD),
];

const CONST_WORD: u8 = 0;
const INLINE_WORD: u8 = 1;
const SIGNED_WORD: u8 = 2;

/// The identifiers that qualify a type as the lexer reads them, with the `QUAL_` flag
/// of each.
const QUALIFIER_WORDS: [(u64, u8); 5] = [
    (RESTRICT, QUAL_RESTRICT),
    (RESTRICT_GNU, QUAL_RESTRICT),
    (RESTRICT_GNU2, QUAL_RESTRICT),
    (VOLATILE_GNU, QUAL_VOLATILE),
    (VOLATILE_GNU, QUAL_VOLATILE),
];

/// The identifiers that begin a declaration specifier without being a type keyword.
const SPECIFIER_LEADS: [u64; 4] = [ATTRIBUTE, EXTENSION, ATOMIC, ALIGNAS];

/// The parser over the tokens of one declaration.
pub struct Parser<'c, C: Context> {
    context: &'c mut C,
    at: u32,
    end: u32,
}

/// A declarator as [`Parser::declarator`] read it.
struct Read {
    index: u32,
    name: u64,
    function: bool,
}

impl<C: Context> Parser<'_, C> {
    /// A parser over the tokens `span` of the unit.
    pub fn new(context: &mut C, span: Span) -> Parser<'_, C> {
        Parser { context, at: span.start, end: span.end }
    }

    /// Where the parser stands.
    pub fn position(&self) -> u32 {
        self.at
    }

    fn kind(&mut self, at: u32) -> TokenKind {
        if at < self.end { self.context.kind(at) } else { TokenKind::Semicolon }
    }

    fn here(&mut self) -> TokenKind {
        let at = self.at;
        self.kind(at)
    }

    fn name(&mut self, at: u32) -> u64 {
        if at < self.end { self.context.name(at) } else { NO_NAME }
    }

    fn error(&self, kind: DeclareErrorKind) -> DeclareError {
        DeclareError { kind, at: self.at.min(self.end) }
    }

    /// Whether the token `at` is the identifier `name`.
    fn is(&mut self, at: u32, name: u64) -> bool {
        self.kind(at) == TokenKind::Identifier && self.name(at) == name
    }

    /// Whether the token `at` is one of the identifiers `names`.
    fn one_of(&mut self, at: u32, names: &[u64]) -> bool {
        self.kind(at) == TokenKind::Identifier && names.contains(&self.name(at))
    }

    /// Takes the token at the parser's position when it is `kind`.
    fn take(&mut self, kind: TokenKind) -> bool {
        if self.here() == kind && self.at < self.end {
            self.at += 1;
            return true;
        }
        false
    }

    /// The range a table gained since it held `start`.
    fn gained(&self, table: Table, start: u32) -> Span {
        Span { start, end: self.context.len(table) }
    }

    /// The member records the member list holds: one per declarator, so as many as
    /// the list's own semicolons and commas, the ones inside a nested structure's
    /// braces, a parenthesis or brackets apart. The parser stands just inside the `{`
    /// and does not move.
    fn count_members(&mut self) -> Result<u32, DeclareError> {
        self.count_inside(TokenKind::LBrace, &[TokenKind::Semicolon, TokenKind::Comma], false)
    }

    /// The parameter records the list holds: one per parameter, so one more than the
    /// list's own commas, none for an empty list and none for a trailing `...`. The
    /// parser stands just inside the `(` and does not move.
    fn count_params(&mut self) -> Result<u32, DeclareError> {
        self.count_inside(TokenKind::LParen, &[TokenKind::Comma], true)
    }

    /// The records a bracketed list holds: as many as the tokens that end one record
    /// at the list's own depth; a parameter list's first record needs no separator, and
    /// its `...` is none.
    fn count_inside(
        &mut self,
        open: TokenKind,
        separators: &[TokenKind],
        parameters: bool,
    ) -> Result<u32, DeclareError> {
        // The parser stands just inside the opening bracket.
        let saved = self.at;
        let mut depth = 1u32;
        let mut count = 0u32;
        let mut last = open;
        while depth != 0 {
            if self.at >= self.end {
                return Err(self.error(DeclareErrorKind::OpenList));
            }
            let here = self.here();
            match here {
                TokenKind::LBrace | TokenKind::LParen | TokenKind::LBracket => depth += 1,
                TokenKind::RBrace | TokenKind::RParen | TokenKind::RBracket => depth -= 1,
                _ if depth == 1 && separators.contains(&here) => count += 1,
                _ => {}
            }
            if depth != 0 {
                last = here;
            }
            self.at += 1;
        }
        self.at = saved;
        if !parameters {
            return Ok(count);
        }
        // A parameter list's first parameter needs no comma before it; an empty list
        // has none, and `...` is no parameter record.
        let empty = self.kind(saved) == TokenKind::RParen;
        Ok(count + u32::from(!empty) - u32::from(!empty && last == TokenKind::Ellipsis))
    }

    /// Moves past the balanced group at the parser's `open` and returns its tokens,
    /// the brackets included.
    fn group(&mut self, open: TokenKind, close: TokenKind) -> Result<Span, DeclareError> {
        let start = self.at;
        if !self.take(open) {
            return Err(self.error(DeclareErrorKind::UnexpectedToken));
        }
        let mut depth = 1u32;
        while self.at < self.end {
            let here = self.here();
            if here == open {
                depth += 1;
            } else if here == close {
                depth -= 1;
                if depth == 0 {
                    self.at += 1;
                    return Ok(Span { start, end: self.at });
                }
            }
            self.at += 1;
        }
        Err(self.error(DeclareErrorKind::CutShort))
    }

    /// Records the tokens of an attribute for the owner whose chain's head is
    /// `head`: the attribute becomes the head.
    fn record_attribute(&mut self, head: &mut u32, tokens: Span) -> Result<(), DeclareError> {
        let index = self.context.len(Table::Attributes);
        self.context.push_attribute(Attribute { tokens, next: *head })?;
        *head = index;
        Ok(())
    }

    /// Moves past the attribute at the parser's position and records it for the owner
    /// whose chain's head is `head`: an `__attribute__((...))` or a `[[...]]`. Returns
    /// whether one was there.
    fn attribute(&mut self, head: &mut u32) -> Result<bool, DeclareError> {
        let start = self.at;
        if self.is(self.at, ATTRIBUTE) && self.kind(self.at + 1) == TokenKind::LParen {
            self.at += 1;
            self.group(TokenKind::LParen, TokenKind::RParen)?;
        } else if self.here() == TokenKind::LBracket && self.kind(self.at + 1) == TokenKind::LBracket {
            self.at += 1;
            self.group(TokenKind::LBracket, TokenKind::RBracket)?;
        } else {
            return Ok(false);
        }
        self.record_attribute(head, Span { start, end: self.at })?;
        Ok(true)
    }

    /// Moves past every attribute at the parser's position, recording each for the
    /// owner whose chain's head is `head`.
    fn attributes(&mut self, head: &mut u32) -> Result<(), DeclareError> {
        while self.attribute(head)? {}
        Ok(())
    }

    /// Moves past an assembler name, `asm("...")` or `__asm__("...")`, recording it as
    /// an attribute of the owner whose chain's head is `head`.
    fn asm_name(&mut self, head: &mut u32) -> Result<(), DeclareError> {
        if self.one_of(self.at, &[ASM, ASM_GNU]) && self.kind(self.at + 1) == TokenKind::LParen {
            let start = self.at;
            self.at += 1;
            let group = self.group(TokenKind::LParen, TokenKind::RParen)?;
            self.record_attribute(head, Span { start, end: group.end })?;
        }
        Ok(())
    }

    /// Whether the token `at` begins a type: a type keyword, a typedef's name, or a
    /// specifier lead. The specifiers of a parameter list begin with one, and the
    /// operand of a `typeof` is a type name when it begins with one.
    pub fn begins_type(&mut self, at: u32) -> bool {
        match self.kind(at) {
            TokenKind::Void
            | TokenKind::Char
            | TokenKind::Double
            | TokenKind::Float
            | TokenKind::Int
            | TokenKind::Long
            | TokenKind::Short
            | TokenKind::Signed
            | TokenKind::Unsigned
            | TokenKind::Struct
            | TokenKind::Union
            | TokenKind::Enum
            | TokenKind::Bool
            | TokenKind::Complex
            | TokenKind::Const
            | TokenKind::Volatile
            | TokenKind::Restrict
            | TokenKind::Register => true,
            TokenKind::Identifier => {
                let name = self.name(at);
                self.context.is_typedef(name) || SPECIFIER_LEADS.contains(&name) || name == INT128
            }
            _ => false,
        }
    }

    /// Whether the parenthesis group at the parser's position is a parameter list:
    /// it begins with a type, an attribute or `...`, is empty, or holds the names
    /// of the old style's parameters. A list of names follows a declarator alone.
    fn is_parameter_list(&mut self) -> bool {
        self.is_type_parameter_list() || self.identifier_list(self.at + 1)
    }

    /// Whether the parenthesis group at the parser's position lists types: it begins
    /// with a type, an attribute or `...`, or is empty. Such a group is a parameter
    /// list wherever it stands, before a declarator's name included.
    fn is_type_parameter_list(&mut self) -> bool {
        let next = self.at + 1;
        let kind = self.kind(next);
        kind == TokenKind::RParen || kind == TokenKind::Ellipsis || self.begins_type(next)
    }

    /// Whether the tokens from `at` are a list of identifiers: the old style's
    /// parameter list, `a, b`, closed by a `)`.
    fn identifier_list(&mut self, at: u32) -> bool {
        self.kind(at) == TokenKind::Identifier
            && !self.begins_type(at)
            && matches!(self.kind(at + 1), TokenKind::Comma | TokenKind::RParen)
    }

    /// Reads the tokens of an expression up to a `stop` token outside every bracket,
    /// parenthesis and brace; the parser stands at the stop token.
    fn expression(&mut self, stop: &[TokenKind]) -> Result<Span, DeclareError> {
        let start = self.at;
        let mut depth = 0u32;
        while self.at < self.end {
            let here = self.here();
            if depth == 0 && stop.contains(&here) {
                break;
            }
            match here {
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => depth += 1,
                TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace => depth = depth.saturating_sub(1),
                _ => {}
            }
            self.at += 1;
        }
        if depth != 0 {
            return Err(self.error(DeclareErrorKind::CutShort));
        }
        Ok(Span { start, end: self.at })
    }

    /// Reads an initializer: a brace-enclosed list, or an assignment expression.
    fn initializer(&mut self) -> Result<Initializer, DeclareError> {
        if self.here() == TokenKind::LBrace {
            let span = self.group(TokenKind::LBrace, TokenKind::RBrace)?;
            return Ok(Initializer { span, braced: true });
        }
        let span = self.expression(&[TokenKind::Comma, TokenKind::Semicolon, TokenKind::RBrace])?;
        if span.is_empty() {
            // `= ;`: an initializer without an expression.
            return Err(self.error(DeclareErrorKind::UnexpectedToken));
        }
        Ok(Initializer { span, braced: false })
    }

    /// Reads a declaration specifier list up to the token that ends it: the first
    /// token that is no specifier and, once the list names a type, the first
    /// identifier, which the declarator begins with.
    fn specifiers(&mut self) -> Result<u32, DeclareError> {
        let start = self.at;
        let mut attributes = NO_NODE;
        let mut specs = Specifiers::EMPTY;
        while self.at < self.end {
            let here = self.here();
            match here {
                TokenKind::Typedef => specs.storage |= TYPEDEF,
                TokenKind::Extern => specs.storage |= EXTERN,
                TokenKind::Static => specs.storage |= STATIC,
                TokenKind::Auto => specs.auto_ = true,
                TokenKind::Register => specs.register_ = true,
                TokenKind::Inline => specs.function |= 1,
                TokenKind::Const => specs.qualifiers |= QUAL_CONST,
                TokenKind::Volatile => specs.qualifiers |= QUAL_VOLATILE,
                TokenKind::Restrict => specs.qualifiers |= QUAL_RESTRICT,
                TokenKind::Void => specs.base |= Base::Void as u8,
                TokenKind::Char => specs.base |= Base::Char as u8,
                TokenKind::Int => specs.base |= Base::Int as u8,
                TokenKind::Float => specs.base |= Base::Float as u8,
                TokenKind::Double => specs.base |= Base::Double as u8,
                TokenKind::Bool => specs.base |= Base::Bool as u8,
                TokenKind::Complex => specs.base |= Base::Complex as u8,
                TokenKind::Short => specs.short = true,
                TokenKind::Long => specs.longs = specs.longs.saturating_add(1),
                TokenKind::Signed => specs.signed = true,
                TokenKind::Unsigned => specs.unsigned = true,
                TokenKind::Struct | TokenKind::Union => {
                    let union = here == TokenKind::Union;
                    (specs.name, specs.record) = self.struct_or_union(union, &mut attributes)?;
                    specs.kind = if union { SpecKind::Union } else { SpecKind::Struct };
                    continue;
                }
                TokenKind::Enum => {
                    (specs.name, specs.record) = self.enum_specifier(&mut attributes)?;
                    specs.kind = SpecKind::Enum;
                    continue;
                }
                TokenKind::Identifier => {
                    let name = self.name(self.at);
                    if name == EXTENSION || name == THREAD || name == THREAD_LOCAL_KW {
                        specs.storage |= if name == EXTENSION { 0 } else { THREAD_LOCAL };
                    } else if name == NORETURN {
                        specs.function |= 2;
                    } else if let Some(&(_, word)) = SYNONYMS.iter().find(|(spelling, _)| *spelling == name) {
                        match word {
                            CONST_WORD => specs.qualifiers |= QUAL_CONST,
                            INLINE_WORD => specs.function |= 1,
                            _ => specs.signed = true,
                        }
                    } else if let Some((_, flag)) = QUALIFIER_WORDS.iter().find(|(spelling, _)| *spelling == name) {
                        specs.qualifiers |= flag;
                    } else if name == INT128 {
                        specs.base |= Base::Int128 as u8;
                    } else if name == AUTO_TYPE {
                        specs.kind = SpecKind::Auto;
                    } else if name == ATTRIBUTE {
                        self.attribute(&mut attributes)?;
                        continue;
                    } else if (name == ALIGNAS
                        || name == ATOMIC
                        || self.one_of(self.at, &[TYPEOF, TYPEOF_GNU, TYPEOF_GNU2]))
                        && self.kind(self.at + 1) == TokenKind::LParen
                    {
                        // The operand is read by the binding pass; here it is a range.
                        self.at += 1;
                        let operand = self.group(TokenKind::LParen, TokenKind::RParen)?;
                        if name == ALIGNAS {
                            specs.alignas = operand;
                        } else {
                            specs.operand = operand;
                            specs.kind = if name == ATOMIC { SpecKind::Atomic } else { SpecKind::Typeof };
                        }
                        continue;
                    } else if name == ATOMIC {
                        specs.qualifiers |= QUAL_VOLATILE;
                    } else if !specs.names_a_type() && self.context.is_typedef(name) {
                        specs.kind = SpecKind::TypedefName;
                        specs.name = name;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
            self.at += 1;
        }
        if specs.base != 0 || specs.short || specs.longs != 0 || specs.signed || specs.unsigned {
            specs.kind = SpecKind::Basic;
        }
        specs.attributes = attributes;
        specs.span = Span { start, end: self.at };
        let index = self.context.len(Table::Specifiers);
        self.context.push_specifiers(specs)?;
        Ok(index)
    }

    /// Reads a `struct` or `union` specifier at the parser's keyword: the keyword, a
    /// tag, attributes, and the member list when it is defined here. Returns the tag
    /// and the members' range in the member table.
    fn struct_or_union(&mut self, _union: bool, attributes: &mut u32) -> Result<(u64, Span), DeclareError> {
        self.at += 1;
        self.attributes(attributes)?;
        let tag = if self.here() == TokenKind::Identifier {
            let tag = self.name(self.at);
            self.at += 1;
            tag
        } else {
            NO_NAME
        };
        self.attributes(attributes)?;
        let mut record = Span::NONE;
        if self.here() == TokenKind::LBrace {
            // The members' range is reserved before the declarations are read, as a
            // member's specifier list may define a structure of its own.
            self.at += 1;
            let count = self.count_members()?;
            let start = self.context.len(Table::Members);
            for _ in 0..count {
                self.context.push_member(MemberDecl::EMPTY)?;
            }
            let mut next = start;
            self.attributes(attributes)?;
            while self.at < self.end && self.here() != TokenKind::RBrace {
                self.member(&mut next)?;
                self.attributes(attributes)?;
            }
            if !self.take(TokenKind::RBrace) {
                return Err(self.error(DeclareErrorKind::OpenList));
            }
            self.attributes(attributes)?;
            record = Span::of(start, next - start);
        }
        Ok((tag, record))
    }

    /// Reads one member declaration up to and including its `;`: a specifier list and
    /// its declarators, each perhaps a bit-field, into the records from `next`, which
    /// moves past them.
    fn member(&mut self, next: &mut u32) -> Result<(), DeclareError> {
        let start = self.at;
        let specs = self.specifiers()?;
        loop {
            let declarator = if self.here() == TokenKind::Colon { NO_NODE } else { self.declarator(true)?.index };
            let bits = if self.take(TokenKind::Colon) {
                self.expression(&[TokenKind::Semicolon, TokenKind::Comma])?
            } else {
                Span::NONE
            };
            let span = Span { start, end: self.at };
            self.context.set_member_decl(*next, MemberDecl { specs, declarator, bits, span })?;
            *next += 1;
            if !self.take(TokenKind::Comma) {
                break;
            }
        }
        if !self.take(TokenKind::Semicolon) {
            return Err(self.error(DeclareErrorKind::NoTerminator));
        }
        Ok(())
    }

    /// Reads an `enum` specifier at the parser's keyword: the keyword, a tag, and the
    /// enumerators when they are defined here. Returns the tag and the enumerators'
    /// range in the enumerator table.
    fn enum_specifier(&mut self, attributes: &mut u32) -> Result<(u64, Span), DeclareError> {
        self.at += 1;
        self.attributes(attributes)?;
        let tag = if self.here() == TokenKind::Identifier {
            let tag = self.name(self.at);
            self.at += 1;
            tag
        } else {
            NO_NAME
        };
        self.attributes(attributes)?;
        let mut record = Span::NONE;
        if self.here() == TokenKind::LBrace {
            let start = self.context.len(Table::Enumerators);
            self.at += 1;
            self.attributes(attributes)?;
            while self.at < self.end && self.here() != TokenKind::RBrace {
                if self.here() != TokenKind::Identifier {
                    return Err(self.error(DeclareErrorKind::UnexpectedToken));
                }
                let name = self.name(self.at);
                self.at += 1;
                self.attributes(attributes)?;
                let value = if self.take(TokenKind::Assign) {
                    self.expression(&[TokenKind::Comma, TokenKind::RBrace])?
                } else {
                    Span::NONE
                };
                self.context.push_enumerator(EnumeratorDecl { name, value })?;
                self.attributes(attributes)?;
                if !self.take(TokenKind::Comma) {
                    break;
                }
            }
            if !self.take(TokenKind::RBrace) {
                return Err(self.error(DeclareErrorKind::OpenList));
            }
            self.attributes(attributes)?;
            record = self.gained(Table::Enumerators, start);
        }
        Ok((tag, record))
    }

    /// Reads the pointers at the parser's position into the pointer table, each the
    /// qualifiers written after its `*`.
    fn pointers(&mut self) -> Result<(), DeclareError> {
        while self.take(TokenKind::Star) {
            let mut qualifiers = 0u8;
            loop {
                match self.here() {
                    TokenKind::Const => qualifiers |= QUAL_CONST,
                    TokenKind::Volatile => qualifiers |= QUAL_VOLATILE,
                    TokenKind::Restrict => qualifiers |= QUAL_RESTRICT,
                    TokenKind::Identifier => {
                        match QUALIFIER_WORDS.iter().find(|(spelling, _)| *spelling == self.name(self.at)) {
                            Some((_, flag)) => qualifiers |= flag,
                            None => break,
                        }
                    }
                    _ => break,
                }
                self.at += 1;
            }
            self.context.push_pointer(u32::from(qualifiers))?;
        }
        Ok(())
    }

    /// Reads the array and function suffixes at the parser's position into the suffix
    /// table; the parser stands at the first token that is not one. Returns their range
    /// in the table, which the declarator's layer keeps, and the kind of the last one
    /// read, which a declarator's function-ness follows. A parameter list's own
    /// declarators push suffixes of their own, after the list's: the range ends at the
    /// last one this call reads.
    fn suffixes(&mut self, attributes: &mut u32) -> Result<(Span, Option<SuffixKind>), DeclareError> {
        let start = self.context.len(Table::Suffixes);
        let mut end = start;
        let mut last = None;
        loop {
            self.attributes(attributes)?;
            match self.here() {
                TokenKind::LBracket => {
                    self.at += 1;
                    self.attributes(attributes)?;
                    let mut qualifiers = 0u8;
                    loop {
                        match self.here() {
                            TokenKind::Static => qualifiers |= ARRAY_STATIC,
                            TokenKind::Const => qualifiers |= QUAL_CONST,
                            TokenKind::Volatile => qualifiers |= QUAL_VOLATILE,
                            TokenKind::Restrict => qualifiers |= QUAL_RESTRICT,
                            TokenKind::Identifier
                                if QUALIFIER_WORDS.iter().any(|(spelling, _)| self.name(self.at) == *spelling) => {}
                            _ => break,
                        }
                        self.at += 1;
                    }
                    let expr = if self.here() == TokenKind::RBracket {
                        Span::NONE
                    } else {
                        self.expression(&[TokenKind::RBracket])?
                    };
                    if !self.take(TokenKind::RBracket) {
                        return Err(self.error(DeclareErrorKind::CutShort));
                    }
                    let index = self.context.len(Table::Suffixes);
                    self.context.push_suffix(Suffix {
                        kind: SuffixKind::Array,
                        expr,
                        params: Span::NONE,
                        qualifiers,
                        variadic: false,
                    })?;
                    end = index + 1;
                    last = Some(SuffixKind::Array);
                }
                TokenKind::LParen if self.is_parameter_list() => {
                    self.at += 1;
                    self.attributes(attributes)?;
                    // The list is recorded before its parameters are read, as their
                    // declarators push suffixes of their own; it is completed after.
                    let index = self.context.len(Table::Suffixes);
                    self.context.push_suffix(Suffix {
                        kind: SuffixKind::Function,
                        expr: Span::NONE,
                        params: Span::NONE,
                        qualifiers: 0,
                        variadic: false,
                    })?;
                    end = index + 1;
                    last = Some(SuffixKind::Function);
                    // The parameters' range is reserved before they are read, as a
                    // parameter's declarator may hold a function of its own.
                    let count = self.count_params()?;
                    let params = self.context.len(Table::Params);
                    for _ in 0..count {
                        self.context.push_param(ParamDecl::EMPTY)?;
                    }
                    let mut next = params;
                    let mut variadic = false;
                    while self.at < self.end && self.here() != TokenKind::RParen {
                        self.attributes(attributes)?;
                        if self.take(TokenKind::Ellipsis) {
                            variadic = true;
                            break;
                        }
                        let record = if self.identifier_list(self.at) {
                            let name = self.name(self.at);
                            self.at += 1;
                            ParamDecl { specs: NO_NODE, declarator: NO_NODE, name }
                        } else {
                            let (specs, declarator, name) = self.parameter()?;
                            ParamDecl { specs, declarator, name }
                        };
                        self.context.set_param_decl(next, record)?;
                        next += 1;
                        self.attributes(attributes)?;
                        if !self.take(TokenKind::Comma) {
                            break;
                        }
                    }
                    if !self.take(TokenKind::RParen) {
                        return Err(self.error(DeclareErrorKind::CutShort));
                    }
                    self.context.set_suffix(
                        index,
                        Suffix {
                            kind: SuffixKind::Function,
                            expr: Span::NONE,
                            params: Span::of(params, next - params),
                            qualifiers: 0,
                            variadic,
                        },
                    )?;
                }
                _ => return Ok((Span { start, end }, last)),
            }
        }
    }

    /// Reads one parameter declaration: its specifiers and its declarator, which may
    /// be abstract or absent.
    fn parameter(&mut self) -> Result<(u32, u32, u64), DeclareError> {
        let specs = self.specifiers()?;
        if matches!(self.here(), TokenKind::Comma | TokenKind::RParen) {
            return Ok((specs, NO_NODE, NO_NAME));
        }
        let read = self.declarator(true)?;
        Ok((specs, read.index, read.name))
    }

    /// Reads a declarator at the parser's position: its pointers, its core and every
    /// layer around it. `abstract_` allows a declarator without a name.
    fn declarator(&mut self, abstract_: bool) -> Result<Read, DeclareError> {
        let start = self.at;
        let mut attributes = NO_NODE;
        // The layers open around the core, outermost first: where each layer's
        // pointers begin in their table.
        let mut open = [(0u32, 0u32); MAX_LAYERS];
        let mut depth = 0usize;
        let mut name = NO_NAME;
        loop {
            let pointers = self.context.len(Table::Pointers);
            self.pointers()?;
            let pointer_end = self.context.len(Table::Pointers);
            if self.here() == TokenKind::Identifier {
                name = self.name(self.at);
                self.at += 1;
                open[depth] = (pointers, pointer_end);
                break;
            }
            if self.here() == TokenKind::LParen && !self.is_type_parameter_list() {
                if depth == MAX_LAYERS {
                    return Err(self.error(DeclareErrorKind::TooDeep));
                }
                open[depth] = (pointers, pointer_end);
                depth += 1;
                self.at += 1;
                self.attributes(&mut attributes)?;
                continue;
            }
            if abstract_ {
                open[depth] = (pointers, pointer_end);
                break;
            }
            return Err(self.error(DeclareErrorKind::NoName));
        }
        // The core: its suffixes, then each layer around it from its `)` to its own.
        // The layers are recorded before any suffix is read, as a parameter list reads
        // declarators of its own whose layers would else stand among these; each is
        // completed once its suffixes are. They are written from the core outward, as
        // the record keeps them.
        let layers = self.context.len(Table::Layers);
        let empty = Layer { name: NO_NAME, pointers: Span::NONE, suffixes: Span::NONE };
        for _ in 0..=depth {
            self.context.push_layer(empty)?;
        }
        let (suffixes, mut last) = self.suffixes(&mut attributes)?;
        self.context
            .set_layer(layers, Layer { name, pointers: Span { start: open[depth].0, end: open[depth].1 }, suffixes })?;
        self.asm_name(&mut attributes)?;
        self.attributes(&mut attributes)?;
        let closed = depth;
        while depth > 0 {
            depth -= 1;
            if !self.take(TokenKind::RParen) {
                return Err(self.error(DeclareErrorKind::CutShort));
            }
            let layer = layers + 1 + (closed - depth - 1) as u32;
            self.asm_name(&mut attributes)?;
            self.attributes(&mut attributes)?;
            let (suffixes, inner) = self.suffixes(&mut attributes)?;
            last = inner;
            self.context.set_layer(
                layer,
                Layer { name: NO_NAME, pointers: Span { start: open[depth].0, end: open[depth].1 }, suffixes },
            )?;
        }
        self.asm_name(&mut attributes)?;
        self.attributes(&mut attributes)?;
        // The declarator names a function when the layer around every other ends in
        // a parameter list.
        let function = last == Some(SuffixKind::Function);
        let span = Span { start, end: self.at };
        let index = self.context.len(Table::Declarators);
        self.context.push_declarator(Declarator {
            layers: Span::of(layers, closed as u32 + 1),
            span,
            name,
            attributes,
            function,
        })?;
        Ok(Read { index, name, function })
    }

    /// Reads a declaration: the specifiers, the declarators and the `;`, or a function
    /// definition. The parser stands at the declaration's end.
    pub fn declaration(&mut self) -> Result<Declaration, DeclareError> {
        let start = self.at;
        let mut attributes = NO_NODE;
        self.attributes(&mut attributes)?;
        let empty = |kind: &mut Self, assertion: Span, attributes: u32| Declaration {
            kind: DeclarationKind::Empty,
            span: Span { start, end: kind.at },
            specs: NO_NODE,
            declarators: Span::NONE,
            body: NO_NODE,
            assertion,
            attributes,
        };
        if self.take(TokenKind::Semicolon) {
            return Ok(empty(self, Span::NONE, attributes));
        }
        if self.is(self.at, STATIC_ASSERT) && self.kind(self.at + 1) == TokenKind::LParen {
            self.at += 1;
            let assertion = self.group(TokenKind::LParen, TokenKind::RParen)?;
            self.attributes(&mut attributes)?;
            if !self.take(TokenKind::Semicolon) {
                return Err(self.error(DeclareErrorKind::NoTerminator));
            }
            let mut found = empty(self, assertion, attributes);
            found.kind = DeclarationKind::Assertion;
            return Ok(found);
        }
        let specs = self.specifiers()?;
        let declarators = self.context.len(Table::InitDeclarators);
        let mut count = 0u32;
        // A specifier list may stand alone: a structure, union or enumeration defined
        // with nothing declared beside it.
        if self.take(TokenKind::Semicolon) {
            let span = Span { start, end: self.at };
            return Ok(Declaration {
                kind: DeclarationKind::Declared,
                span,
                specs,
                declarators: Span::of(declarators, 0),
                body: NO_NODE,
                assertion: Span::NONE,
                attributes,
            });
        }
        loop {
            let declarator = self.declarator(false)?;
            let initializer = if self.take(TokenKind::Assign) {
                let init = self.initializer()?;
                let index = self.context.len(Table::Initializers);
                self.context.push_initializer(init)?;
                index
            } else {
                NO_NODE
            };
            self.context.push_init_declarator(InitDeclarator { declarator: declarator.index, initializer })?;
            count += 1;
            if self.take(TokenKind::Comma) {
                continue;
            }
            if self.here() == TokenKind::LBrace && count == 1 && initializer == NO_NODE {
                if !declarator.function {
                    return Err(self.error(DeclareErrorKind::NotAFunction));
                }
                let body = self.at;
                self.group(TokenKind::LBrace, TokenKind::RBrace)?;
                return Ok(Declaration {
                    kind: DeclarationKind::Function,
                    span: Span { start, end: self.at },
                    specs,
                    declarators: self.gained(Table::InitDeclarators, declarators),
                    body,
                    assertion: Span::NONE,
                    attributes,
                });
            }
            break;
        }
        if !self.take(TokenKind::Semicolon) {
            let kind = if self.old_style() { DeclareErrorKind::OldStyle } else { DeclareErrorKind::NoTerminator };
            return Err(self.error(kind));
        }
        Ok(Declaration {
            kind: DeclarationKind::Declared,
            span: Span { start, end: self.at },
            specs,
            declarators: self.gained(Table::InitDeclarators, declarators),
            body: NO_NODE,
            assertion: Span::NONE,
            attributes,
        })
    }

    /// Reads a type name, as a cast, a `sizeof` or a compound literal names one: a
    /// specifier list and an abstract declarator, which may be absent. Returns the two
    /// records' indices, the declarator's [`NO_NODE`] when none was written. The parser
    /// stands at the token after the type name.
    pub fn type_name(&mut self) -> Result<(u32, u32), DeclareError> {
        let specs = self.specifiers()?;
        if matches!(self.here(), TokenKind::RParen | TokenKind::LBrace | TokenKind::Comma) {
            return Ok((specs, NO_NODE));
        }
        Ok((specs, self.declarator(true)?.index))
    }

    /// Whether the tokens at the parser's position are the declarations of the old
    /// style's parameters, each ended by a `;`, followed by a body: declarations
    /// between a declarator and a `{`.
    fn old_style(&mut self) -> bool {
        let saved = self.at;
        let mut found = false;
        while self.begins_type(self.at) {
            while self.at < self.end && self.here() != TokenKind::Semicolon {
                if self.here() == TokenKind::LBrace {
                    break;
                }
                self.at += 1;
            }
            if !self.take(TokenKind::Semicolon) {
                break;
            }
            if self.here() == TokenKind::LBrace {
                found = true;
                break;
            }
        }
        self.at = saved;
        found
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::vec::Vec;

    use super::*;

    /// A context over token kinds and names, with its tables in `Vec`s.
    struct Host {
        tokens: Vec<(TokenKind, u64)>,
        typedefs: Vec<u64>,
        specifiers: Vec<Specifiers>,
        layers: Vec<Layer>,
        pointers: Vec<u32>,
        suffixes: Vec<Suffix>,
        declarators: Vec<Declarator>,
        members: Vec<MemberDecl>,
        enumerators: Vec<EnumeratorDecl>,
        params: Vec<ParamDecl>,
        initializers: Vec<Initializer>,
        init_declarators: Vec<InitDeclarator>,
        attributes: Vec<Attribute>,
        /// The entries a table may hold, when a limit is under test.
        room: Option<usize>,
    }

    impl Host {
        fn new(source: &str) -> Self {
            let tokens =
                source.split_whitespace().map(|word| (kind_of_word(word), name_hash(word.as_bytes()))).collect();
            Self {
                tokens,
                typedefs: Vec::new(),
                specifiers: Vec::new(),
                layers: Vec::new(),
                pointers: Vec::new(),
                suffixes: Vec::new(),
                declarators: Vec::new(),
                members: Vec::new(),
                enumerators: Vec::new(),
                params: Vec::new(),
                initializers: Vec::new(),
                init_declarators: Vec::new(),
                attributes: Vec::new(),
                room: None,
            }
        }

        fn typedef(mut self, name: &str) -> Self {
            self.typedefs.push(name_hash(name.as_bytes()));
            self
        }

        fn declarator(&self, index: u32) -> Declarator {
            self.declarators[index as usize]
        }

        /// The declarator's layers, outermost first.
        fn layers_outward(&self, declarator: Declarator) -> Vec<Layer> {
            self.layers[declarator.layers.start as usize..declarator.layers.end as usize].to_vec()
        }
    }

    fn kind_of_word(word: &str) -> TokenKind {
        match word {
            "(" => TokenKind::LParen,
            ")" => TokenKind::RParen,
            "[" => TokenKind::LBracket,
            "]" => TokenKind::RBracket,
            "{" => TokenKind::LBrace,
            "}" => TokenKind::RBrace,
            ";" => TokenKind::Semicolon,
            "," => TokenKind::Comma,
            "*" => TokenKind::Star,
            ":" => TokenKind::Colon,
            "=" => TokenKind::Assign,
            "..." => TokenKind::Ellipsis,
            "int" => TokenKind::Int,
            "char" => TokenKind::Char,
            "void" => TokenKind::Void,
            "unsigned" => TokenKind::Unsigned,
            "struct" => TokenKind::Struct,
            "union" => TokenKind::Union,
            "enum" => TokenKind::Enum,
            _ => TokenKind::Identifier,
        }
    }

    macro_rules! impl_push {
        ($($method:ident, $table:path, $field:ident, $ty:ty);* $(;)?) => {
            $(fn $method(&mut self, record: $ty) -> Result<(), DeclareError> {
                if let Some(room) = self.room && self.$field.len() >= room {
                    return Err(DeclareError { kind: DeclareErrorKind::OutOfStorage, at: 0 });
                }
                self.$field.push(record);
                Ok(())
            })*
        };
    }

    impl Context for Host {
        fn kind(&mut self, at: u32) -> TokenKind {
            self.tokens[at as usize].0
        }

        fn name(&mut self, at: u32) -> u64 {
            self.tokens[at as usize].1
        }

        fn is_typedef(&self, name: u64) -> bool {
            self.typedefs.contains(&name)
        }

        fn len(&self, table: Table) -> u32 {
            match table {
                Table::Specifiers => self.specifiers.len() as u32,
                Table::Layers => self.layers.len() as u32,
                Table::Pointers => self.pointers.len() as u32,
                Table::Suffixes => self.suffixes.len() as u32,
                Table::Declarators => self.declarators.len() as u32,
                Table::Members => self.members.len() as u32,
                Table::Enumerators => self.enumerators.len() as u32,
                Table::Params => self.params.len() as u32,
                Table::Initializers => self.initializers.len() as u32,
                Table::InitDeclarators => self.init_declarators.len() as u32,
                Table::Attributes => self.attributes.len() as u32,
            }
        }

        fn set_suffix(&mut self, index: u32, record: Suffix) -> Result<(), DeclareError> {
            self.suffixes[index as usize] = record;
            Ok(())
        }

        fn set_layer(&mut self, index: u32, record: Layer) -> Result<(), DeclareError> {
            self.layers[index as usize] = record;
            Ok(())
        }

        fn set_member_decl(&mut self, index: u32, record: MemberDecl) -> Result<(), DeclareError> {
            self.members[index as usize] = record;
            Ok(())
        }

        fn set_param_decl(&mut self, index: u32, record: ParamDecl) -> Result<(), DeclareError> {
            self.params[index as usize] = record;
            Ok(())
        }

        impl_push! {
            push_specifiers, Table::Specifiers, specifiers, Specifiers;
            push_layer, Table::Layers, layers, Layer;
            push_pointer, Table::Pointers, pointers, u32;
            push_suffix, Table::Suffixes, suffixes, Suffix;
            push_declarator, Table::Declarators, declarators, Declarator;
            push_member, Table::Members, members, MemberDecl;
            push_enumerator, Table::Enumerators, enumerators, EnumeratorDecl;
            push_param, Table::Params, params, ParamDecl;
            push_initializer, Table::Initializers, initializers, Initializer;
            push_init_declarator, Table::InitDeclarators, init_declarators, InitDeclarator;
            push_attribute, Table::Attributes, attributes, Attribute;
        }
    }

    /// The tokens of the attributes in the chain from `head`, first written first.
    fn chain(host: &Host, head: u32) -> Vec<Span> {
        let mut found = Vec::new();
        let mut next = head;
        while next != NO_NODE {
            let attribute = host.attributes[next as usize];
            found.push(attribute.tokens);
            next = attribute.next;
        }
        found.reverse();
        found
    }

    fn parse(host: &mut Host) -> Declaration {
        let end = host.tokens.len() as u32;
        Parser::new(host, Span { start: 0, end }).declaration().expect("the declaration reads")
    }

    #[test]
    fn a_declaration_with_declarators() {
        let mut host = Host::new("int x , * y [ 3 ] ;");
        let found = parse(&mut host);
        assert_eq!(found.kind, DeclarationKind::Declared);
        assert_eq!(found.declarators.len(), 2);
        let (x, y) = (
            host.declarator(host.init_declarators[0].declarator),
            host.declarator(host.init_declarators[1].declarator),
        );
        assert_eq!(x.name, name_hash(b"x"));
        assert_eq!(y.name, name_hash(b"y"));
        let layers = host.layers_outward(y);
        assert_eq!(layers.len(), 1);
        assert_eq!(host.pointers[layers[0].pointers.start as usize], 0);
        assert_eq!(host.suffixes[layers[0].suffixes.start as usize].kind, SuffixKind::Array);
        assert_eq!(host.suffixes[0].expr.len(), 1);
    }

    #[test]
    fn a_function_definition() {
        let mut host = Host::new("int f ( int a , char * b ) { return a ; }");
        let found = parse(&mut host);
        assert_eq!(found.kind, DeclarationKind::Function);
        let f = host.declarator(host.init_declarators[0].declarator);
        assert!(f.function);
        let suffix = host.suffixes[host.layers[f.layers.start as usize].suffixes.start as usize];
        assert_eq!(suffix.params.len(), 2);
        assert_eq!(host.params[0].name, name_hash(b"a"));
        assert_eq!(host.params[1].name, name_hash(b"b"));
    }

    #[test]
    fn a_pointer_to_an_array_and_an_array_of_pointers() {
        let mut host = Host::new("int ( * p ) [ 4 ] ;");
        parse(&mut host);
        let p = host.declarator(0);
        let layers = host.layers_outward(p);
        assert_eq!(layers.len(), 2);
        // The core holds the pointer; the layer around it the array.
        assert_eq!(layers[0].pointers.len(), 1);
        assert_eq!(layers[0].suffixes.len(), 0);
        assert_eq!(layers[1].pointers.len(), 0);
        assert_eq!(layers[1].suffixes.len(), 1);

        let mut host = Host::new("int * ( q [ 4 ] ) ;");
        parse(&mut host);
        let layers = host.layers_outward(host.declarator(0));
        assert_eq!(layers.len(), 2);
        assert_eq!(layers[0].pointers.len(), 0);
        assert_eq!(layers[0].suffixes.len(), 1);
        assert_eq!(layers[1].pointers.len(), 1);
        assert_eq!(layers[1].suffixes.len(), 0);
    }

    #[test]
    fn a_struct_with_bit_fields_and_its_variable() {
        let mut host = Host::new("struct S { int a : 3 ; unsigned : 0 ; char c , d ; } s , * t ;");
        let found = parse(&mut host);
        assert_eq!(found.kind, DeclarationKind::Declared);
        let specs = host.specifiers[found.specs as usize];
        assert_eq!(specs.kind, SpecKind::Struct);
        assert_eq!(specs.name, name_hash(b"S"));
        assert_eq!(specs.record.len(), 4);
        assert_eq!(host.members[0].bits.len(), 1);
        assert_eq!(host.members[1].declarator, NO_NODE);
        assert_eq!(host.members[1].bits.len(), 1);
        assert_eq!(host.declarator(host.members[2].declarator).name, name_hash(b"c"));
        assert_eq!(found.declarators.len(), 2);
    }

    #[test]
    fn a_parenthesized_name_is_a_typedef_s_parameter_list_only_for_a_typedef() {
        let mut host = Host::new("int ( T ) ;");
        let found = parse(&mut host);
        assert_eq!(host.declarator(host.init_declarators[0].declarator).name, name_hash(b"T"));
        assert_eq!(found.kind, DeclarationKind::Declared);

        let mut host = Host::new("int ( T ) ;").typedef("T");
        assert_eq!(
            Parser::new(&mut host, Span { start: 0, end: 5 }).declaration().unwrap_err().kind,
            DeclareErrorKind::NoName
        );
    }

    #[test]
    fn the_keywords_spelled_as_identifiers() {
        let mut host = Host::new("int __attribute__ ( ( packed ) ) x ;");
        let found = parse(&mut host);
        assert_eq!(chain(&host, host.specifiers[found.specs as usize].attributes)[0].len(), 6);
        let mut host = Host::new("int f ( void ) __asm__ ( \"f\" ) ;");
        parse(&mut host);
        assert_eq!(chain(&host, host.declarator(0).attributes).len(), 1);
        // A parameter's declarator keeps its attributes, a suffix and its layers to
        // itself: the declarator around it has the one layer and the one suffix.
        let mut host = Host::new("int f ( int a [ 2 ] ) ;");
        parse(&mut host);
        let (f, a) = (host.declarator(1), host.declarator(0));
        assert_eq!((f.layers.len(), host.layers[f.layers.start as usize].suffixes.len()), (1, 1));
        assert_eq!((a.layers.len(), host.layers[a.layers.start as usize].suffixes.len()), (1, 1));
        assert_eq!(host.suffixes[host.layers[a.layers.start as usize].suffixes.start as usize].kind, SuffixKind::Array);
    }

    #[test]
    fn the_old_style_and_the_errors() {
        let mut host = Host::new("int f ( a , b ) int a ; { }");
        assert_eq!(
            Parser::new(&mut host, Span { start: 0, end: 11 }).declaration().unwrap_err().kind,
            DeclareErrorKind::OldStyle
        );
        let mut host = Host::new("int x");
        assert_eq!(
            Parser::new(&mut host, Span { start: 0, end: 2 }).declaration().unwrap_err().kind,
            DeclareErrorKind::NoTerminator
        );
        let mut host = Host::new("int ( * ) ;");
        assert_eq!(
            Parser::new(&mut host, Span { start: 0, end: 6 }).declaration().unwrap_err().kind,
            DeclareErrorKind::NoName
        );
        let mut host = Host::new("int x ;");
        host.room = Some(0);
        let error = Parser::new(&mut host, Span { start: 0, end: 3 }).declaration().unwrap_err();
        assert_eq!(error.kind, DeclareErrorKind::OutOfStorage);
    }
}

#[cfg(test)]
mod error_code_tests {
    use super::{DeclareError, DeclareErrorKind, DeclareParams};

    #[test]
    fn every_error_packs_and_unpacks() {
        let kinds = [
            DeclareErrorKind::UnexpectedToken,
            DeclareErrorKind::NoName,
            DeclareErrorKind::CutShort,
            DeclareErrorKind::OpenList,
            DeclareErrorKind::NoTerminator,
            DeclareErrorKind::NotAFunction,
            DeclareErrorKind::OldStyle,
            DeclareErrorKind::TooDeep,
            DeclareErrorKind::OutOfStorage,
        ];
        for kind in kinds {
            let error = DeclareError { kind, at: 0x1234 };
            assert_eq!(DeclareParams::unpack(DeclareParams::pack(error)), Some(error), "{kind:?}");
        }
        assert_eq!(DeclareParams::unpack(0), None);
    }
}
