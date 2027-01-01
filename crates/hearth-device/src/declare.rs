//! The declarations of a unit read on the device: one thread a declaration, by the
//! grammar of `hearth_abi::declare` over a context in global memory.
//!
//! The typedef names a declaration reads with are the unit's: at file scope a name is
//! a typedef throughout once it is one anywhere, as a typedef has no linkage and cannot
//! share a name with an object of external linkage. The names are found by reading the
//! declarations that declare one, each read again until every typedef of a typedef is
//! found ([`hearth_declare_typedefs`]); the table is then whole, and every declaration
//! reads with it. A declaration's records are counted first ([`hearth_declare_count`]),
//! so that its ranges in the tables are laid out by a sum over the declarations, then
//! written into them ([`hearth_declare_write`]).
//!
//! A token's name is the hash of its spelling as the host's declaration pass takes it:
//! the bytes between the token's offsets, in the slab or in the spelling arena.

use hearth_abi::TokenKind;
use hearth_abi::declare::{
    Attribute, Context, DeclareError, DeclareErrorKind, DeclareParams, EnumeratorDecl, InitDeclarator, Initializer,
    Layer, MemberDecl, ParamDecl, Parser, Specifiers, Suffix, TABLES, Table,
};
use hearth_abi::pp::expand::{NameHasher, SPELLING_ARENA};

use crate::simt::atomic_cas_u64;
#[cfg(not(feature = "host"))]
use crate::simt::{block_idx, thread_idx};

/// The threads of a block of the declaration kernels. A thread reads a declaration
/// whole, with the grammar's working storage in its registers and local memory.
#[cfg(not(feature = "host"))]
pub const BLOCK: u32 = 64;

/// The most specifier lists, declarators and init-declarators a declaration may hold
/// for the kernel that finds the typedef names to see the declaration's own, by index.
const KEPT: usize = 64;

fn kind_at(p: &DeclareParams, at: u32) -> TokenKind {
    if at >= p.token_count {
        return TokenKind::Semicolon;
    }
    unsafe { TokenKind::from_raw((*p.tokens.add(at as usize)).kind).unwrap_or(TokenKind::Identifier) }
}

/// The [`NameHasher`] hash of the token `at`'s spelling.
fn token_name(p: &DeclareParams, at: u32) -> u64 {
    let mut hasher = NameHasher::new();
    spell(p, at, |byte| hasher.push(byte));
    hasher.finish()
}

/// The token `at`'s spelling, a byte at a time.
fn spell(p: &DeclareParams, at: u32, mut byte: impl FnMut(u8)) {
    if at >= p.token_count {
        return;
    }
    let token = unsafe { *p.tokens.add(at as usize) };
    let (bytes, start) = if token.file == SPELLING_ARENA {
        (p.arena, token.off)
    } else {
        (p.slab.bytes, unsafe { *p.slab.starts.add(token.file as usize) } + token.off)
    };
    for index in start..start + token.len {
        byte(unsafe { *bytes.add(index as usize) });
    }
}

/// The open-addressed table of the typedef names, a power-of-two capacity.
#[derive(Clone, Copy)]
struct Typedefs {
    names: *mut u64,
    capacity: u32,
}

impl Typedefs {
    fn has(&self, name: u64) -> bool {
        let mask = self.capacity - 1;
        let mut slot = (name % u64::from(self.capacity)) as u32;
        for _ in 0..self.capacity {
            let found = unsafe { *self.names.add(slot as usize) };
            if found == name {
                return true;
            }
            if found == 0 {
                return false;
            }
            slot = (slot + 1) & mask;
        }
        false
    }

    /// Inserts the name; `false` when the table holds no free slot.
    fn insert(&self, name: u64) -> bool {
        let mask = self.capacity - 1;
        let mut slot = (name % u64::from(self.capacity)) as u32;
        for _ in 0..self.capacity {
            let at = unsafe { self.names.add(slot as usize) };
            let found = unsafe { atomic_cas_u64(at, 0, name) };
            if found == 0 || found == name {
                return true;
            }
            slot = (slot + 1) & mask;
        }
        false
    }
}

/// What the contexts of the two kernels share: the parameters, the declaration being
/// read, and the typedef names.
#[derive(Clone, Copy)]
struct Shared {
    p: *const DeclareParams,
    declaration: u32,
    typedefs: Typedefs,
}

impl Shared {
    fn params(&self) -> &DeclareParams {
        unsafe { &*self.p }
    }

    fn error(&self, kind: DeclareErrorKind) -> DeclareError {
        let start = unsafe { (*self.params().declarations.add(self.declaration as usize)).start };
        DeclareError { kind, at: start }
    }
}

/// The context of the counting kernel: the records are counted, not stored.
struct Counting {
    shared: Shared,
    counts: [u32; TABLES],
}

/// The context of the kernel that finds the typedef names: the records are counted,
/// and the specifier lists, declarators and init-declarators are kept by index too, so
/// that the declaration's own, which its record names, give a typedef's storage class
/// and names.
struct Typedefing {
    shared: Shared,
    counts: [u32; TABLES],
    specs: [Specifiers; KEPT],
    declarators: [hearth_abi::declare::Declarator; KEPT],
    init_declarators: [InitDeclarator; KEPT],
}

/// The counting both contexts share, and the hooks the typedef context fills.
macro_rules! counting {
    ($name:ident) => {
        impl $name {
            fn stored(&self, table: Table) -> u32 {
                self.counts[table as usize]
            }

            fn store<T>(&mut self, table: Table, _record: T) -> Result<(), DeclareError> {
                self.counts[table as usize] += 1;
                Ok(())
            }

            fn rewrite<T>(&mut self, _table: Table, _index: u32, _record: T) -> Result<(), DeclareError> {
                Ok(())
            }
        }
    };
}

counting!(Counting);
counting!(Typedefing);

impl Counting {
    fn new(shared: Shared) -> Self {
        Self { shared, counts: [0; TABLES] }
    }
}

impl Typedefing {
    fn new(shared: Shared) -> Self {
        let no_declarator = hearth_abi::declare::Declarator {
            layers: hearth_abi::declare::Span::NONE,
            span: hearth_abi::declare::Span::NONE,
            name: hearth_abi::declare::NO_NAME,
            attributes: hearth_abi::declare::NO_NODE,
            function: false,
        };
        Self {
            shared,
            counts: [0; TABLES],
            specs: [Specifiers::EMPTY; KEPT],
            declarators: [no_declarator; KEPT],
            init_declarators: [InitDeclarator {
                declarator: hearth_abi::declare::NO_NODE,
                initializer: hearth_abi::declare::NO_NODE,
            }; KEPT],
        }
    }

    /// The names a typedef declaration declares: its specifier list's storage class
    /// says whether it is one, and its init-declarators name its declarators. [`None`]
    /// when the declaration kept more records than [`KEPT`].
    fn typedef_names(&self, declaration: &hearth_abi::declare::Declaration) -> Option<([u64; KEPT], usize)> {
        let specs = *self.specs.get(declaration.specs as usize)?;
        let mut names = [0u64; KEPT];
        if specs.storage & hearth_abi::declare::TYPEDEF == 0 {
            return Some((names, 0));
        }
        let mut count = 0usize;
        for at in declaration.declarators.start..declaration.declarators.end {
            let declarator = *self.declarators.get(self.init_declarators.get(at as usize)?.declarator as usize)?;
            *names.get_mut(count)? = declarator.name;
            count += 1;
        }
        Some((names, count))
    }

    /// The specifier list by its index, for the declaration's own.
    fn saw_specifiers(&mut self, record: Specifiers) {
        // The record was just counted: its index is the count less one.
        let index = self.counts[Table::Specifiers as usize] as usize - 1;
        if index < KEPT {
            self.specs[index] = record;
        }
    }

    /// The declarator by its index, for a typedef's names.
    fn saw_declarator(&mut self, record: hearth_abi::declare::Declarator) {
        let index = self.counts[Table::Declarators as usize] as usize - 1;
        if index < KEPT {
            self.declarators[index] = record;
        }
    }

    /// The init-declarator by its index, for a typedef's declarators.
    fn saw_init_declarator(&mut self, record: InitDeclarator) {
        let index = self.counts[Table::InitDeclarators as usize] as usize - 1;
        if index < KEPT {
            self.init_declarators[index] = record;
        }
    }
}

/// The context of the writing kernel: each record is stored in its table at the
/// declaration's base, and a record beyond the count the counting kernel wrote is an
/// error, as the two readings must agree.
struct Writing {
    shared: Shared,
    stored: [u32; TABLES],
}

/// The methods both contexts share; `store` and `rewrite` are each context's own.
macro_rules! context {
    ($name:ident) => {
        impl Context for $name {
            fn kind(&mut self, at: u32) -> TokenKind {
                kind_at(self.shared.params(), at)
            }

            fn name(&mut self, at: u32) -> u64 {
                token_name(self.shared.params(), at)
            }

            fn is_typedef(&self, name: u64) -> bool {
                self.shared.typedefs.has(name)
            }

            fn len(&self, table: Table) -> u32 {
                self.stored(table)
            }

            fn push_specifiers(&mut self, record: Specifiers) -> Result<(), DeclareError> {
                self.store(Table::Specifiers, record)?;
                self.saw_specifiers(record);
                Ok(())
            }

            fn push_pointer(&mut self, qualifiers: u32) -> Result<(), DeclareError> {
                self.store(Table::Pointers, qualifiers)
            }

            fn push_suffix(&mut self, record: Suffix) -> Result<(), DeclareError> {
                self.store(Table::Suffixes, record)
            }

            fn set_suffix(&mut self, index: u32, record: Suffix) -> Result<(), DeclareError> {
                self.rewrite(Table::Suffixes, index, record)
            }

            fn push_layer(&mut self, record: Layer) -> Result<(), DeclareError> {
                self.store(Table::Layers, record)
            }

            fn set_layer(&mut self, index: u32, record: Layer) -> Result<(), DeclareError> {
                self.rewrite(Table::Layers, index, record)
            }

            fn push_declarator(&mut self, record: hearth_abi::declare::Declarator) -> Result<(), DeclareError> {
                self.store(Table::Declarators, record)?;
                self.saw_declarator(record);
                Ok(())
            }

            fn push_member(&mut self, record: MemberDecl) -> Result<(), DeclareError> {
                self.store(Table::Members, record)
            }

            fn set_member_decl(&mut self, index: u32, record: MemberDecl) -> Result<(), DeclareError> {
                self.rewrite(Table::Members, index, record)
            }

            fn push_enumerator(&mut self, record: EnumeratorDecl) -> Result<(), DeclareError> {
                self.store(Table::Enumerators, record)
            }

            fn push_param(&mut self, record: ParamDecl) -> Result<(), DeclareError> {
                self.store(Table::Params, record)
            }

            fn set_param_decl(&mut self, index: u32, record: ParamDecl) -> Result<(), DeclareError> {
                self.rewrite(Table::Params, index, record)
            }

            fn push_initializer(&mut self, record: Initializer) -> Result<(), DeclareError> {
                self.store(Table::Initializers, record)
            }

            fn push_init_declarator(&mut self, record: InitDeclarator) -> Result<(), DeclareError> {
                self.store(Table::InitDeclarators, record)?;
                self.saw_init_declarator(record);
                Ok(())
            }

            fn push_attribute(&mut self, record: Attribute) -> Result<(), DeclareError> {
                self.store(Table::Attributes, record)
            }
        }
    };
}

impl Counting {
    fn saw_specifiers(&mut self, _record: Specifiers) {}

    fn saw_declarator(&mut self, _record: hearth_abi::declare::Declarator) {}

    fn saw_init_declarator(&mut self, _record: InitDeclarator) {}
}

context!(Counting);
context!(Typedefing);

impl Writing {
    fn new(shared: Shared) -> Self {
        Writing { shared, stored: [0; TABLES] }
    }

    /// The table's length as the parser sees it: the declaration's base and the
    /// records it stored, so that an index the parser keeps is the record's in the table.
    fn stored(&self, table: Table) -> u32 {
        let row = self.shared.declaration as usize * TABLES + table as usize;
        let base = unsafe { *self.shared.params().bases.add(row) };
        base + self.stored[table as usize]
    }

    fn saw_specifiers(&mut self, _record: Specifiers) {}

    fn saw_declarator(&mut self, _record: hearth_abi::declare::Declarator) {}

    fn saw_init_declarator(&mut self, _record: InitDeclarator) {}

    /// The slot of the record `table`'s next entry: the declaration's base and the
    /// records stored so far, within the count the counting kernel wrote.
    fn slot(&mut self, table: Table) -> Result<usize, DeclareError> {
        let row = self.shared.declaration as usize * TABLES + table as usize;
        let p = self.shared.params();
        let count = unsafe { *p.counts.add(row) };
        if self.stored[table as usize] >= count {
            return Err(self.shared.error(DeclareErrorKind::OutOfStorage));
        }
        let slot = unsafe { *p.bases.add(row) } as usize + self.stored[table as usize] as usize;
        self.stored[table as usize] += 1;
        Ok(slot)
    }

    fn store<T>(&mut self, table: Table, record: T) -> Result<(), DeclareError> {
        let slot = self.slot(table)?;
        let p = self.shared.params();
        let at = unsafe {
            match table {
                Table::Specifiers => p.specifiers.add(slot) as *mut T,
                Table::Layers => p.layers.add(slot) as *mut T,
                Table::Pointers => p.pointers.add(slot) as *mut T,
                Table::Suffixes => p.suffixes.add(slot) as *mut T,
                Table::Declarators => p.declarators.add(slot) as *mut T,
                Table::Members => p.members.add(slot) as *mut T,
                Table::Enumerators => p.enumerators.add(slot) as *mut T,
                Table::Params => p.params.add(slot) as *mut T,
                Table::Initializers => p.initializers.add(slot) as *mut T,
                Table::InitDeclarators => p.init_declarators.add(slot) as *mut T,
                Table::Attributes => p.attributes.add(slot) as *mut T,
            }
        };
        unsafe { at.write(record) };
        Ok(())
    }

    /// Stores the record at the index the parser was given for it, which is the
    /// declaration's base and the record's place among its own.
    fn rewrite<T>(&mut self, table: Table, index: u32, record: T) -> Result<(), DeclareError> {
        let row = self.shared.declaration as usize * TABLES + table as usize;
        let p = self.shared.params();
        let base = unsafe { *p.bases.add(row) };
        if index < base || index - base >= self.stored[table as usize] {
            return Err(self.shared.error(DeclareErrorKind::OutOfStorage));
        }
        // The slot the index names, found as `store` finds its own.
        let slot = index as usize;
        let at = unsafe {
            match table {
                Table::Specifiers => p.specifiers.add(slot) as *mut T,
                Table::Layers => p.layers.add(slot) as *mut T,
                Table::Pointers => p.pointers.add(slot) as *mut T,
                Table::Suffixes => p.suffixes.add(slot) as *mut T,
                Table::Declarators => p.declarators.add(slot) as *mut T,
                Table::Members => p.members.add(slot) as *mut T,
                Table::Enumerators => p.enumerators.add(slot) as *mut T,
                Table::Params => p.params.add(slot) as *mut T,
                Table::Initializers => p.initializers.add(slot) as *mut T,
                Table::InitDeclarators => p.init_declarators.add(slot) as *mut T,
                Table::Attributes => p.attributes.add(slot) as *mut T,
            }
        };
        unsafe { at.write(record) };
        Ok(())
    }
}

context!(Writing);

/// Reads the declaration of `shared` whole into a context `make` builds, and returns
/// the context with the error the reading ended with, if it did.
fn read<C: Context>(
    shared: &Shared,
    make: impl FnOnce(Shared) -> C,
) -> (C, Result<hearth_abi::declare::Declaration, DeclareError>) {
    let declaration = unsafe { *shared.params().declarations.add(shared.declaration as usize) };
    let span = hearth_abi::declare::Span { start: declaration.start, end: declaration.end };
    let mut context = make(*shared);
    let found = {
        let mut parser = Parser::new(&mut context, span);
        parser.declaration()
    };
    if let Ok(found) = &found {
        unsafe { shared.params().found.add(shared.declaration as usize).write(*found) };
    }
    (context, found)
}

/// The shared state of the declaration `which`, the kernel's thread's.
fn shared(p: &DeclareParams, which: u32) -> Shared {
    Shared { p, declaration: which, typedefs: Typedefs { names: p.typedefs, capacity: p.typedef_capacity } }
}

/// The typedef names of the unit: the thread of the declaration `which` reads it and
/// inserts the names it declares into the table. A declaration that reads with an
/// error here may be a typedef of a typedef the table does not hold yet, so the kernel
/// is launched again until the table grows no more.
///
/// # Safety
///
/// The arrays of `p` must be as the struct says, for the whole unit.
pub unsafe fn typedefs_thread(p: &DeclareParams, which: u32) {
    unsafe {
        let shared = shared(p, which);
        let (context, found) = read(&shared, Typedefing::new);
        let Ok(found) = &found else { return };
        let Some(names) = context.typedef_names(found) else {
            p.errors.add(which as usize).write(DeclareParams::pack(shared.error(DeclareErrorKind::OutOfStorage)));
            return;
        };
        for name in &names.0[..names.1] {
            if !shared.typedefs.insert(*name) {
                p.errors.add(which as usize).write(DeclareParams::pack(shared.error(DeclareErrorKind::OutOfStorage)));
                return;
            }
        }
    }
}

/// The counts of the declaration `which`: the thread reads it and writes its row of
/// `counts`, and the error of one that does not read.
///
/// # Safety
///
/// The arrays of `p` must be as the struct says, for the whole unit.
pub unsafe fn count_thread(p: &DeclareParams, which: u32) {
    unsafe {
        let shared = shared(p, which);
        let (context, found) = read(&shared, Counting::new);
        for (table, count) in context.counts.iter().enumerate() {
            p.counts.add(which as usize * TABLES + table).write(*count);
        }
        p.errors.add(which as usize).write(found.err().map_or(0, DeclareParams::pack));
    }
}

/// The records of the declaration `which`, written into the ranges `bases` lays out
/// for them; the error of one that does not read is recorded again.
///
/// # Safety
///
/// The arrays of `p` must be as the struct says, for the whole unit, with room for
/// every record the counting kernel counted.
pub unsafe fn write_thread(p: &DeclareParams, which: u32) {
    unsafe {
        let shared = shared(p, which);
        let (_, found) = read(&shared, Writing::new);
        if let Err(error) = found {
            p.errors.add(which as usize).write(DeclareParams::pack(error));
        }
    }
}

/// Finds the typedef names, one thread a declaration ([`typedefs_thread`]).
#[cfg(not(feature = "host"))]
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_declare_typedefs(p: DeclareParams) {
    unsafe {
        let which = block_idx() * BLOCK + thread_idx();
        if which < p.declaration_count {
            typedefs_thread(&p, which);
        }
    }
}

/// Counts each declaration's records, one thread a declaration ([`count_thread`]).
#[cfg(not(feature = "host"))]
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_declare_count(p: DeclareParams) {
    unsafe {
        let which = block_idx() * BLOCK + thread_idx();
        if which < p.declaration_count {
            count_thread(&p, which);
        }
    }
}

/// Writes each declaration's records, one thread a declaration ([`write_thread`]).
#[cfg(not(feature = "host"))]
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_declare_write(p: DeclareParams) {
    unsafe {
        let which = block_idx() * BLOCK + thread_idx();
        if which < p.declaration_count {
            write_thread(&p, which);
        }
    }
}
