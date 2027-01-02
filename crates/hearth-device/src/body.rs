//! Function bodies read and typed on the device: one thread a body, by the grammar of
//! `hearth_abi::body` and the pass of `hearth_abi::sema` over a region of global memory
//! the body's token count lays out ([`hearth_abi::body::Layout`]).
//!
//! A block of threads takes bodies from one counter until none is left, so that the
//! bodies, which differ a hundredfold in size, are shared out over the multiprocessors.
//! What a name is bound to where a statement is read is decided as the host decides it:
//! the body's own declarations, the innermost first, then the unit's typedef names, the
//! table the declaration kernels found ([`crate::declare`]). The unit's bound tables are
//! uploaded whole ([`UnitTables`]): their records come before the body's own in every
//! index, so that a type, a member or a declarator is one number on the device whatever
//! table holds it. The typing pass then runs over what the reading wrote, as the host's
//! does, and writes the typed tree beside the parse tree.
//!
//! What a body came to is written beside it for the host to read. A body that did not
//! read is reported with its error; a body that did not type is reported with the token
//! the typing failed at, the error itself being the host's to name by typing the body
//! again. The image of a `static` object of a body is the host's to write from the
//! object's record, as an image is not bounded by the body's tokens.

use hearth_abi::TokenKind;
use hearth_abi::bind::{Symbol, Tables};
use hearth_abi::body::{
    self, Binding, BodyError, BodyErrorKind, BodyParams, Layout, PackParams, READ_ERROR, RECORDS, Records, Static,
    Status, Stmt, TYPE, TYPED, UNUSED,
};
use hearth_abi::declare::{
    self, Attribute, Declaration, DeclareError, DeclareErrorKind, EnumeratorDecl, InitDeclarator, Initializer, Layer,
    MemberDecl, ParamDecl, Span, Specifiers, Suffix, Table,
};
use hearth_abi::expr::{self, Arg, Expr, ExprError, ExprErrorKind, NO_ARG};
use hearth_abi::init::{self, InitError, InitErrorKind};
use hearth_abi::pp::expand::{NameHasher, SPELLING_ARENA};
use hearth_abi::sema::{self, Local, Operands, Scoped, Typed, UnitTables};
use hearth_abi::types::{self, Enumerator, INCOMPLETE, Member, NO_NAME, NO_TYPE, Param, Type, TypeId, TypeKind};

#[cfg(not(feature = "host"))]
use crate::simt::{atomic_add, block_idx, thread_idx};

/// The threads of a block of the body kernel: a thread reads a body whole, with the
/// grammar's working storage in its registers and local memory.
pub const BLOCK: u32 = 64;

/// The tables of one body's region as they fill: the length of each, and the unit's
/// records that come before them in the tables' index space.
struct Region<'p> {
    region: *mut u8,
    layout: Layout,
    lens: [u32; RECORDS],
    unit: &'p UnitTables,
}

impl Region<'_> {
    /// The unit's part of the table: how many of its records come before the body's own
    /// in the index space, and where they are; none for a table that is the body's alone.
    fn unit_part<T>(&self, table: Records) -> (u32, *const T) {
        let unit = self.unit;
        match table {
            Records::Specifiers => (unit.specifier_count, unit.specifiers as *const T),
            Records::Layers => (unit.layer_count, unit.layers as *const T),
            Records::Pointers => (unit.pointer_count, unit.pointers as *const T),
            Records::Suffixes => (unit.suffix_count, unit.suffixes as *const T),
            Records::Declarators => (unit.declarator_count, unit.declarators as *const T),
            Records::Members => (unit.member_decl_count, unit.member_decls as *const T),
            Records::Enumerators => (unit.enumerator_decl_count, unit.enumerator_decls as *const T),
            Records::Params => (unit.param_decl_count, unit.param_decls as *const T),
            Records::Initializers => (unit.initializer_count, unit.initializers as *const T),
            Records::InitDeclarators => (unit.init_declarator_count, unit.init_declarators as *const T),
            Records::Attributes => (unit.attribute_count, unit.attributes as *const T),
            Records::Types => (unit.type_count, unit.types as *const T),
            Records::TypeMembers => (unit.member_count, unit.members as *const T),
            Records::TypeParams => (unit.param_count, unit.params as *const T),
            Records::TypeEnumerators => (unit.enumerator_count, unit.enumerators as *const T),
            _ => (0, core::ptr::null()),
        }
    }

    fn region_table<T>(&self, table: Records) -> *mut T {
        // SAFETY: the caller keeps `table` below `RECORDS`, where the layout has an offset.
        unsafe { self.region.add(self.layout.offsets[table as usize] as usize) as *mut T }
    }

    /// The length of the body's part of the table.
    fn len(&self, table: Records) -> u32 {
        self.lens[table as usize]
    }

    /// Appends a record to the body's part of the table and returns its index in the
    /// table's index space; [`Err`] when the table is full.
    fn push<T>(&mut self, table: Records, record: T) -> Result<u32, ()> {
        let len = self.lens[table as usize];
        if len == self.layout.capacity(table) {
            return Err(());
        }
        // SAFETY: `len` is below the table's capacity, for which the layout made room.
        unsafe { self.region_table::<T>(table).add(len as usize).write(record) };
        self.lens[table as usize] = len + 1;
        Ok(self.unit_part::<T>(table).0 + len)
    }

    /// The record `index` of the table: the unit's when the index is below its count,
    /// the body's after it.
    fn get<T>(&self, table: Records, index: u32) -> T {
        let (base, unit) = self.unit_part::<T>(table);
        if index < base {
            // SAFETY: the unit's table holds `base` records and `index` is below `base`.
            unsafe { unit.add(index as usize).read() }
        } else {
            // SAFETY: the index is one the body's part holds: every record read was
            // appended or reserved before.
            unsafe { self.region_table::<T>(table).add((index - base) as usize).read() }
        }
    }

    /// Rewrites the body's record `index` of the table.
    fn set<T>(&mut self, table: Records, index: u32, record: T) {
        let (base, _) = self.unit_part::<T>(table);
        debug_assert!(index >= base, "a record of the unit is rewritten");
        // SAFETY: as [`Self::get`]'s second case.
        unsafe { self.region_table::<T>(table).add((index - base) as usize).write(record) }
    }
}

/// The context of a thread on one body: the parameters, the body's tokens, the tables
/// its records fill, and the blocks whose scopes it opened for the static objects.
struct Reading<'p> {
    p: &'p BodyParams,
    tables: Region<'p>,
    /// The body's first token and one past its last.
    span: Span,
    /// The scopes opened so far, by order of opening: a static object remembers the one
    /// that declares it.
    blocks: u32,
    /// How many of them are open.
    open: u32,
    /// The static objects of the body an expression has read, and how many there are.
    uses: u32,
    /// Set when the log of the scopes could not hold a mark: the body is then reported
    /// unread, as the host reads it again.
    fault: bool,
    /// The typed node of each bound of the body that is not an integer constant
    /// expression, by the array suffix that holds it; a suffix of [`declare::NO_NODE`] is free.
    bounds: [(u32, u32); BOUNDS],
}

/// The bounds of the body a thread may record: a declaration's dimensions that are
/// not integer constant expressions, each a typed node.
const BOUNDS: usize = 16;

impl Reading<'_> {
    fn out_of_storage(&self) -> BodyError {
        BodyError { kind: BodyErrorKind::OutOfStorage, at: self.span.start }
    }

    /// The last binding of `name` in the log of the scopes, the innermost open block's.
    fn logged(&self, name: u64) -> Option<Scoped> {
        let mut at = self.tables.len(Records::Bindings);
        while at > 0 {
            at -= 1;
            let (bound, scoped): Binding = self.tables.get(Records::Bindings, at);
            if bound == name {
                return Some(scoped);
            }
        }
        None
    }

    /// The index in the static objects of the one the init-declarator `declarator`
    /// declares, when the body declares it.
    fn static_of(&self, declarator: u32) -> Option<u32> {
        (0..self.tables.len(Records::Statics))
            .rev()
            .find(|&at| self.tables.get::<Static>(Records::Statics, at).declarator == declarator)
    }

    fn static_record(&self, at: u32) -> Static {
        self.tables.get(Records::Statics, at)
    }

    /// Numbers the static objects no expression of the body read, after those read:
    /// each block's nested blocks before its own objects, the nested blocks in reverse
    /// order of the source and the objects in reverse order of their declaration, as GCC
    /// numbers them ([`hearth_frontend::init`]'s `block_objects` labels them from these).
    fn number_unread(&mut self) {
        let statics = self.tables.len(Records::Statics);
        for block in (0..self.blocks).rev() {
            for at in (0..statics).rev() {
                let found = self.static_record(at);
                if found.block == block {
                    sema::Context::static_used(self, found.declarator);
                }
            }
        }
    }
}

/// The thread's work: bodies taken from the counter until none is left, each read
/// whole, typed when the parameters say so, and its outcome written beside it.
///
/// # Safety
///
/// The host uploads the arrays `p` names for as long as the kernel runs, and the
/// regions are laid out for the bodies' token counts.
pub unsafe fn body_thread(p: &BodyParams) {
    loop {
        // SAFETY: `taken` is writable for the kernel's duration.
        let body = unsafe { take(p) };
        if body >= p.body_count {
            return;
        }
        // SAFETY: `body` is below `body_count`.
        let found = unsafe { read(p, body) };
        // SAFETY: `body` is below `body_count`.
        unsafe { p.statuses.add(body as usize).write(found) };
    }
}

/// The next body to read.
///
/// # Safety
///
/// `taken` is writable for as long as the kernel runs.
unsafe fn take(p: &BodyParams) -> u32 {
    #[cfg(not(feature = "host"))]
    // SAFETY: the host's counter, writable.
    unsafe {
        atomic_add(p.taken, 1)
    }
    #[cfg(feature = "host")]
    // SAFETY: the host runs the threads one at a time.
    unsafe {
        let taken = *p.taken;
        *p.taken = taken + 1;
        taken
    }
}

/// Reads the body `which` whole, types it when the parameters say so, and returns what
/// it came to.
///
/// # Safety
///
/// As [`body_thread`]'s.
unsafe fn read(p: &BodyParams, which: u32) -> Status {
    // SAFETY: `which` is below `body_count`, the unit's tables are uploaded for the
    // kernel's duration, and the body's region is laid out for its token count.
    unsafe {
        let body = p.bodies.add(which as usize).read();
        let mut reading = Reading {
            p,
            tables: Region {
                region: p.regions.add(body.region as usize),
                layout: Layout::of(body.end - body.start),
                lens: [0; RECORDS],
                unit: &*p.unit,
            },
            span: Span { start: body.start, end: body.end },
            blocks: 0,
            open: 0,
            uses: 0,
            fault: false,
            bounds: [(declare::NO_NODE, 0); BOUNDS],
        };
        let span = reading.span;
        let mut status = match body::Parser::new(&mut reading, span).function() {
            Err(found) => Status::read_error(found),
            Ok(_) if reading.fault => {
                Status { state: READ_ERROR, kind: BodyErrorKind::OutOfStorage.code(), nested: 0, at: span.start }
            }
            Ok(root) if p.typing == TYPE => {
                // The typed arguments of the body's initializers, before the pass sets
                // any: none, as the host's table holds none. The pass may read more
                // initializers, a statement expression's declarations, so the table is
                // filled to its capacity and its length taken after the pass.
                for at in 0..reading.tables.layout.capacity(Records::InitializerTypes) {
                    reading.tables.set(Records::InitializerTypes, at, expr::Args { first: NO_ARG, count: 0 });
                }
                // The types of the body's init-declarators likewise: none until the pass
                // binds them.
                for at in 0..reading.tables.layout.capacity(Records::DeclaratorTypes) {
                    reading.tables.set(Records::DeclaratorTypes, at, hearth_abi::types::NO_TYPE);
                }
                // `which` is below `body_count`, as `functions` is long.
                let function = p.functions.add(which as usize).read();
                sema::type_body(&mut reading, function, root)
                    .map(|_| Status::TYPED)
                    .unwrap_or_else(|error| Status::type_error(error.kind.code(), error.at))
            }
            Ok(_) => Status::READ,
        };
        if reading.fault && status.state == TYPED {
            status = Status::type_error(hearth_abi::sema::SemaErrorKind::OutOfStorage.code(), span.start);
        }
        reading.tables.lens[Records::InitializerTypes as usize] =
            if p.typing == TYPE { reading.tables.len(Records::Initializers) } else { 0 };
        // One type an init-declarator of the body.
        reading.tables.lens[Records::DeclaratorTypes as usize] =
            if p.typing == TYPE { reading.tables.len(Records::InitDeclarators) } else { 0 };
        // `which` is below `body_count`; the lens are the host's.
        let lens = core::slice::from_raw_parts_mut(p.lens.add(which as usize * RECORDS), RECORDS);
        lens.copy_from_slice(&reading.tables.lens);
        status
    }
}

/// The token `at`'s spelling, a byte at a time.
fn spell(p: &BodyParams, at: u32, mut byte: impl FnMut(u8)) {
    if at >= p.token_count {
        return;
    }
    // SAFETY: `at` is below `token_count`.
    let token = unsafe { p.tokens.add(at as usize).read() };
    let (bytes, start) = if token.file == SPELLING_ARENA {
        (p.arena, token.off)
    } else {
        // SAFETY: a token's file is one of the slab's.
        (p.slab.bytes, unsafe { p.slab.starts.add(token.file as usize).read() } + token.off)
    };
    for index in start..start + token.len {
        // SAFETY: a token's bytes are within its file.
        byte(unsafe { *bytes.add(index as usize) });
    }
}

#[cfg(not(feature = "host"))]
#[unsafe(no_mangle)]
/// Reads every body of the unit, typing each when the parameters say so; the threads of
/// the grid share them out.
///
/// # Safety
///
/// The host uploads the arrays `p` names for the kernel's duration, and the regions
/// are laid out for the bodies' token counts.
pub unsafe extern "ptx-kernel" fn hearth_body_read(p: BodyParams) {
    // SAFETY: as the kernel's.
    unsafe {
        let _ = (block_idx(), thread_idx());
        body_thread(&p);
    }
}

/// Copies the body `which`'s records, as its lengths say, from its region to the
/// packed buffer at its place: a block's threads share the words.
///
/// # Safety
///
/// As [`pack_thread`]'s.
unsafe fn pack_body(p: &PackParams, which: u32, thread: usize, step: usize) {
    // SAFETY: `which` is below `body_count`; the region and the packed buffer hold
    // what the layout and the lengths name.
    unsafe {
        let found = p.bodies.add(which as usize).read();
        let mut lens = [0u32; RECORDS];
        lens.copy_from_slice(core::slice::from_raw_parts(p.lens.add(which as usize * RECORDS), RECORDS));
        let layout = Layout::of(found.end - found.start);
        let offsets = Layout::packed_offsets(&lens);
        let region = p.regions.add(found.region as usize);
        let packed = p.packed.add(p.packed_at.add(which as usize).read() as usize);
        for (table, records) in Records::ALL.iter().enumerate() {
            let words = lens[table] as usize * records.size() as usize / 4;
            let from = region.add(layout.offsets[table] as usize) as *const u32;
            let to = packed.add(offsets[table] as usize) as *mut u32;
            let mut word = thread;
            while word < words {
                // SAFETY: `word` is below the table's records, and the packed range was
                // made for them.
                to.add(word).write(from.add(word).read());
                word += step;
            }
        }
    }
}

/// Copies every body's records into the packed buffer, the host running the blocks
/// one after another.
///
/// # Safety
///
/// The host uploads the arrays `p` names for the kernel's duration, and `packed`
/// holds the bytes the lengths name.
pub unsafe fn pack_thread(p: &PackParams) {
    for which in 0..p.body_count {
        // SAFETY: `which` is below `body_count`.
        unsafe { pack_body(p, which, 0, 1) };
    }
}

#[cfg(not(feature = "host"))]
#[unsafe(no_mangle)]
/// Copies each body's records, as its lengths say, from its region into one packed
/// buffer; a block takes a body, its threads the words.
///
/// # Safety
///
/// The host uploads the arrays `p` names for the kernel's duration, and `packed`
/// holds the bytes the lengths name.
pub unsafe extern "ptx-kernel" fn hearth_body_pack(p: PackParams) {
    // SAFETY: as the kernel's.
    unsafe {
        let (block, thread) = (block_idx(), thread_idx());
        if block < p.body_count {
            pack_body(&p, block, thread as usize, BLOCK as usize);
        }
    }
}

macro_rules! declared {
    ($($method:ident, $table:ident, $record:ty);* ;) => {
        $(
            fn $method(&mut self, record: $record) -> Result<(), DeclareError> {
                self.tables.push(Records::$table, record).map(|_| ()).map_err(|_| self.declaration_out_of_storage())
            }
        )*
    };
}

impl Reading<'_> {
    /// Appends `count` records without a type to the table and returns the index of
    /// the first; [`None`] when the table has no room for them.
    fn reserved<T: Copy>(&mut self, table: Records, empty: T, count: u32) -> Option<u32> {
        let len = self.tables.len(table);
        if len + count > self.tables.layout.capacity(table) {
            return None;
        }
        for _ in 0..count {
            self.tables.push(table, empty).ok()?;
        }
        Some(len + self.tables.unit_part::<T>(table).0)
    }

    fn declaration_out_of_storage(&self) -> DeclareError {
        DeclareError { kind: DeclareErrorKind::OutOfStorage, at: self.span.start }
    }

    fn expression_out_of_storage(&self) -> ExprError {
        ExprError { kind: ExprErrorKind::OutOfStorage, at: self.span.start }
    }

    fn initializer_out_of_storage(&self) -> InitError {
        InitError { kind: InitErrorKind::OutOfStorage, at: self.span.start }
    }
}

impl declare::Context for Reading<'_> {
    fn kind(&mut self, at: u32) -> TokenKind {
        if at >= self.p.token_count {
            return TokenKind::Semicolon;
        }
        // SAFETY: `at` is below `token_count`.
        let kind = unsafe { self.p.tokens.add(at as usize).read().kind };
        TokenKind::from_raw(kind).unwrap_or(TokenKind::Identifier)
    }

    fn name(&mut self, at: u32) -> u64 {
        let mut hasher = NameHasher::new();
        spell(self.p, at, |byte| hasher.push(byte));
        hasher.finish()
    }

    fn is_typedef(&self, name: u64) -> bool {
        match self.logged(name) {
            Some(scoped) => matches!(scoped, Scoped::Typedef(_)),
            // SAFETY: the host fills the unit's table for the capacity it names.
            None => unsafe { self.tables.unit.typedef_types.get(name) }.is_some(),
        }
    }

    fn len(&self, table: Table) -> u32 {
        let records = Layout::table(table);
        self.tables.unit_part::<u8>(records).0 + self.tables.len(records)
    }

    fn set_suffix(&mut self, index: u32, record: Suffix) -> Result<(), DeclareError> {
        self.tables.set(Records::Suffixes, index, record);
        Ok(())
    }

    fn set_layer(&mut self, index: u32, record: Layer) -> Result<(), DeclareError> {
        self.tables.set(Records::Layers, index, record);
        Ok(())
    }

    fn set_member_decl(&mut self, index: u32, record: MemberDecl) -> Result<(), DeclareError> {
        self.tables.set(Records::Members, index, record);
        Ok(())
    }

    fn set_param_decl(&mut self, index: u32, record: ParamDecl) -> Result<(), DeclareError> {
        self.tables.set(Records::Params, index, record);
        Ok(())
    }

    declared! {
        push_specifiers, Specifiers, Specifiers;
        push_layer, Layers, Layer;
        push_suffix, Suffixes, Suffix;
        push_declarator, Declarators, declare::Declarator;
        push_member, Members, MemberDecl;
        push_enumerator, Enumerators, EnumeratorDecl;
        push_param, Params, ParamDecl;
        push_initializer, Initializers, Initializer;
        push_init_declarator, InitDeclarators, InitDeclarator;
        push_attribute, Attributes, Attribute;
    }

    fn push_pointer(&mut self, qualifiers: u32) -> Result<(), DeclareError> {
        self.tables.push(Records::Pointers, qualifiers).map(|_| ()).map_err(|_| self.declaration_out_of_storage())
    }
}

impl expr::Context for Reading<'_> {
    fn push_expr(&mut self, expr: Expr, tokens: Span) -> Result<u32, ExprError> {
        let index = self.tables.push(Records::Expressions, expr).map_err(|_| self.expression_out_of_storage())?;
        self.tables.push(Records::Spans, tokens).map_err(|_| self.expression_out_of_storage())?;
        Ok(index)
    }

    fn push_arg(&mut self, expr: u32, after: u32) -> Result<u32, ExprError> {
        let index = self
            .tables
            .push(Records::Arguments, Arg { expr, next: NO_ARG })
            .map_err(|_| self.expression_out_of_storage())?;
        if after != NO_ARG {
            let mut previous: Arg = self.tables.get(Records::Arguments, after);
            previous.next = index;
            self.tables.set(Records::Arguments, after, previous);
        }
        Ok(index)
    }

    fn expr(&self, index: u32) -> Expr {
        self.tables.get(Records::Expressions, index)
    }

    fn arg(&self, index: u32) -> Arg {
        self.tables.get(Records::Arguments, index)
    }

    fn args(&self) -> u32 {
        self.tables.len(Records::Arguments)
    }

    fn spelling(&self, at: u32) -> &[u8] {
        if at >= self.p.token_count {
            return &[];
        }
        // SAFETY: `at` is below `token_count`.
        let token = unsafe { self.p.tokens.add(at as usize).read() };
        let (bytes, start) = if token.file == SPELLING_ARENA {
            (self.p.arena, token.off)
        } else {
            // SAFETY: a token's file is one of the slab's.
            (self.p.slab.bytes, unsafe { self.p.slab.starts.add(token.file as usize).read() } + token.off)
        };
        // SAFETY: a token's bytes are within its file.
        unsafe { core::slice::from_raw_parts(bytes.add(start as usize), token.len as usize) }
    }
}

impl body::Context for Reading<'_> {
    fn push_stmt(&mut self, stmt: Stmt) -> Result<u32, BodyError> {
        let index = self.tables.push(Records::Statements, stmt).map_err(|_| self.out_of_storage())?;
        self.tables.push(Records::Next, body::NO_STMT).map_err(|_| self.out_of_storage())?;
        self.tables.push(Records::Operands, Operands::NONE).map_err(|_| self.out_of_storage())?;
        Ok(index)
    }

    fn set_stmt_next(&mut self, at: u32, next: u32) -> Result<(), BodyError> {
        self.tables.set(Records::Next, at, next);
        Ok(())
    }

    fn push_declaration(&mut self, declaration: Declaration) -> Result<u32, BodyError> {
        // What the block declares shadows the names outside it from here to the block's
        // end: a typedef is a type name to the statements after it, and an object is not
        // one, whatever a name it shares with a typedef says. The types come when the
        // declaration is typed.
        if declaration.specs != declare::NO_NODE {
            let specs: Specifiers = self.tables.get(Records::Specifiers, declaration.specs);
            let typedef = specs.storage & declare::TYPEDEF != 0;
            for at in declaration.declarators.start..declaration.declarators.end {
                let init: InitDeclarator = self.tables.get(Records::InitDeclarators, at);
                let declarator: declare::Declarator = self.tables.get(Records::Declarators, init.declarator);
                if declarator.name != NO_NAME {
                    let scoped = if typedef {
                        Scoped::Typedef(NO_TYPE)
                    } else {
                        Scoped::Object(Local {
                            ty: NO_TYPE,
                            storage: 0,
                            initializer: declare::NO_NODE,
                            declarator: declare::NO_NODE,
                        })
                    };
                    self.tables
                        .push(Records::Bindings, (declarator.name, scoped))
                        .map_err(|_| self.out_of_storage())?;
                }
            }
        }
        self.tables.push(Records::Blocks, declaration).map_err(|_| self.out_of_storage())
    }

    fn stmt_tokens(&self, at: u32) -> Span {
        self.tables.get::<Stmt>(Records::Statements, at).tokens()
    }

    fn open_scope(&mut self) {
        // The marks are a stack of the scopes open, each after a token of its own: a
        // body nests fewer of them than it has tokens.
        if self.tables.push(Records::Marks, self.tables.len(Records::Bindings)).is_err() {
            self.fault = true;
        }
        self.blocks += 1;
        self.open += 1;
    }

    fn close_scope(&mut self) {
        let marks = self.tables.len(Records::Marks);
        if marks > 0 {
            let mark: u32 = self.tables.get(Records::Marks, marks - 1);
            self.tables.lens[Records::Marks as usize] = marks - 1;
            self.tables.lens[Records::Bindings as usize] = mark;
        }
        self.open = self.open.saturating_sub(1);
        // The static objects a block declares but no expression reads follow those of
        // its nested blocks; the body's, once its scope closes, are numbered.
        if self.open == 0 {
            self.number_unread();
        }
    }

    fn clear_scopes(&mut self) {
        self.tables.lens[Records::Bindings as usize] = 0;
        self.tables.lens[Records::Marks as usize] = 0;
        self.blocks = 0;
        self.open = 0;
    }
}

impl Tables for Reading<'_> {
    fn declaration(&self, index: u32) -> declare::Declaration {
        self.tables.get(Records::Blocks, index)
    }

    fn specifier(&self, index: u32) -> declare::Specifiers {
        self.tables.get(Records::Specifiers, index)
    }

    fn attribute(&self, index: u32) -> declare::Attribute {
        self.tables.get(Records::Attributes, index)
    }

    fn declarator(&self, index: u32) -> declare::Declarator {
        self.tables.get(Records::Declarators, index)
    }

    fn layer(&self, index: u32) -> Layer {
        self.tables.get(Records::Layers, index)
    }

    fn pointer(&self, index: u32) -> u32 {
        self.tables.get(Records::Pointers, index)
    }

    fn suffix(&self, index: u32) -> Suffix {
        self.tables.get(Records::Suffixes, index)
    }

    fn param_decl(&self, index: u32) -> ParamDecl {
        self.tables.get(Records::Params, index)
    }

    fn member_decl(&self, index: u32) -> MemberDecl {
        self.tables.get(Records::Members, index)
    }

    fn enumerator_decl(&self, index: u32) -> declare::EnumeratorDecl {
        self.tables.get(Records::Enumerators, index)
    }

    fn init_declarator(&self, index: u32) -> InitDeclarator {
        self.tables.get(Records::InitDeclarators, index)
    }

    fn initializer(&self, index: u32) -> declare::Initializer {
        self.tables.get(Records::Initializers, index)
    }

    fn runtime_bound(&self, suffix: u32) -> Option<u32> {
        self.bounds.iter().find(|(at, _)| *at == suffix).map(|(_, node)| *node)
    }

    fn set_runtime_bound(&mut self, suffix: u32, node: u32) -> bool {
        let Some(free) = self.bounds.iter_mut().find(|(at, _)| *at == declare::NO_NODE) else {
            return false;
        };
        *free = (suffix, node);
        true
    }

    fn add_type(&mut self, ty: Type) -> Option<TypeId> {
        // A structure, union or enumeration is a type of its own, and every other type
        // declared again is the one declared before, except an array of unknown size.
        let shared = !matches!(ty.kind, TypeKind::Struct | TypeKind::Union | TypeKind::Enum)
            && !(ty.kind == TypeKind::Array && ty.count == INCOMPLETE);
        if shared {
            let (base, unit) = self.tables.unit_part::<Type>(Records::Types);
            for index in 0..base {
                // SAFETY: `index` is below the unit's count of types.
                if unsafe { unit.add(index as usize).read() } == ty {
                    return Some(index);
                }
            }
            let len = self.tables.len(Records::Types);
            for index in base..base + len {
                if self.tables.get::<Type>(Records::Types, index) == ty {
                    return Some(index);
                }
            }
        }
        self.tables.push(Records::Types, ty).ok()
    }

    fn ty(&self, id: TypeId) -> Type {
        self.tables.get(Records::Types, id)
    }

    fn complete(&mut self, id: TypeId, ty: Type) {
        self.tables.set(Records::Types, id, ty)
    }

    fn add_section(&mut self, _: &[u8], tokens: Span) -> Option<u32> {
        // The section's name is the string literals at `tokens`, which the host reads.
        self.tables.push(Records::Sections, tokens).ok()
    }

    fn reserve_members(&mut self, count: u32) -> Option<u32> {
        let empty =
            Member { name: NO_NAME, ty: NO_TYPE, offset: 0, bit_offset: 0, bit_width: 0, align: 0, packed: false };
        self.reserved(Records::TypeMembers, empty, count)
    }

    fn set_member(&mut self, index: u32, member: Member) {
        self.tables.set(Records::TypeMembers, index, member)
    }

    fn members(&self, start: u32, count: u32) -> &[Member] {
        let (base, unit) = self.tables.unit_part::<Member>(Records::TypeMembers);
        if start < base {
            // SAFETY: a structure of the unit's: its members lie within the unit's table.
            return unsafe { core::slice::from_raw_parts(unit.add(start as usize), count as usize) };
        }
        // SAFETY: the range was reserved whole, and nothing but the pass writes it.
        unsafe {
            core::slice::from_raw_parts(
                self.tables.region_table::<Member>(Records::TypeMembers).add((start - base) as usize),
                count as usize,
            )
        }
    }

    fn lay_out(&mut self, start: u32, count: u32, union: bool, packed: bool) -> (u64, u32) {
        let (type_base, unit_types) = self.tables.unit_part::<Type>(Records::Types);
        let region_types = self.tables.region_table::<Type>(Records::Types);
        let type_of = |id: TypeId| {
            if id < type_base {
                // SAFETY: a type of the unit, below its count.
                unsafe { unit_types.add(id as usize).read() }
            } else {
                // SAFETY: a type the pass added, below the table's length.
                unsafe { region_types.add((id - type_base) as usize).read() }
            }
        };
        let (member_base, _) = self.tables.unit_part::<Member>(Records::TypeMembers);
        // SAFETY: the range was reserved whole.
        let members = unsafe {
            core::slice::from_raw_parts_mut(
                self.tables.region_table::<Member>(Records::TypeMembers).add((start - member_base) as usize),
                count as usize,
            )
        };
        types::layout(members, type_of, union, packed)
    }

    fn reserve_params(&mut self, count: u32) -> Option<u32> {
        let empty = Param { ty: NO_TYPE, name: NO_NAME };
        self.reserved(Records::TypeParams, empty, count)
    }

    fn set_param(&mut self, index: u32, param: Param) {
        self.tables.set(Records::TypeParams, index, param)
    }

    fn param(&self, index: u32) -> Param {
        self.tables.get(Records::TypeParams, index)
    }

    fn add_enumerator(&mut self, enumerator: Enumerator) -> Option<u32> {
        self.tables.push(Records::TypeEnumerators, enumerator).ok()
    }

    fn enumerator_count(&self) -> u32 {
        self.tables.unit_part::<Enumerator>(Records::TypeEnumerators).0 + self.tables.len(Records::TypeEnumerators)
    }

    fn enumerator(&self, index: u32) -> Enumerator {
        self.tables.get(Records::TypeEnumerators, index)
    }

    // A body's declarations bind into its scope log while a block is open, and the
    // lookups see the log before the unit's bindings.
    fn bind_enumerator(&mut self, name: u64, value: expr::Value, index: u32) {
        sema::Context::bind_scoped(self, name, Scoped::Constant(value, index));
    }

    fn enumerator_value(&self, name: u64) -> Option<expr::Value> {
        match self.logged(name) {
            Some(Scoped::Constant(value, _)) => Some(value),
            Some(_) => None,
            // SAFETY: the host fills the unit's table for the capacity it names.
            None => unsafe { self.tables.unit.constants.get(name) },
        }
    }

    fn typedef(&self, name: u64) -> Option<TypeId> {
        match self.logged(name) {
            Some(Scoped::Typedef(ty)) => Some(ty),
            Some(_) => None,
            // SAFETY: as above.
            None => unsafe { self.tables.unit.typedef_types.get(name) },
        }
    }

    fn bind_typedef(&mut self, name: u64, ty: TypeId) {
        sema::Context::bind_scoped(self, name, Scoped::Typedef(ty));
    }

    fn tag(&self, name: u64) -> Option<TypeId> {
        match self.logged(name) {
            Some(Scoped::Tag(ty)) => Some(ty),
            Some(_) => None,
            // SAFETY: as above.
            None => unsafe { self.tables.unit.tags.get(name) },
        }
    }

    fn bind_tag(&mut self, name: u64, ty: TypeId) {
        sema::Context::bind_scoped(self, name, Scoped::Tag(ty));
    }

    fn symbol(&self, name: u64) -> Option<Symbol> {
        // SAFETY: as above; a slot the table names holds a symbol of the unit's.
        let at = unsafe { self.tables.unit.symbol_at.get(name) }?;
        // SAFETY: `at` indexes the unit's symbols.
        Some(unsafe { *self.tables.unit.symbols.add(at as usize) })
    }
}

impl expr::Resolver for Reading<'_> {
    fn constant(&mut self, name: u64) -> Option<expr::Value> {
        Tables::enumerator_value(self, name)
    }

    fn integer_type(&mut self, specs: u32, declarator: u32) -> Option<Option<u8>> {
        hearth_abi::bind::integer_type(self, specs, declarator)
    }

    fn type_layout(&mut self, specs: u32, declarator: u32) -> Option<(u64, u32)> {
        hearth_abi::bind::type_layout(self, specs, declarator)
    }

    fn expression_size(&mut self, root: u32) -> Option<(u64, u32)> {
        sema::expression_size(self, root)
    }

    fn member_offset(&mut self, specs: u32, declarator: u32, designator: Span) -> Option<u64> {
        hearth_abi::bind::member_offset(self, specs, declarator, designator)
    }
}

impl sema::Context for Reading<'_> {
    fn depth_limit(&self) -> u32 {
        self.p.max_depth
    }

    fn push_typed(&mut self, from: u32, typed: Typed) -> Option<u32> {
        let index = self.tables.push(Records::Typed, typed).ok()?;
        self.tables.push(Records::TypedFrom, from).ok()?;
        Some(index)
    }

    fn typed(&self, index: u32) -> Typed {
        self.tables.get(Records::Typed, index)
    }

    fn typed_from(&self, index: u32) -> u32 {
        self.tables.get(Records::TypedFrom, index)
    }

    fn push_typed_arg(&mut self, node: u32, after: u32) -> Option<u32> {
        let index = self.tables.push(Records::TypedArgs, Arg { expr: node, next: NO_ARG }).ok()?;
        if after != NO_ARG {
            self.link_typed_arg(after, index);
        }
        Some(index)
    }

    fn typed_arg(&self, index: u32) -> Arg {
        self.tables.get(Records::TypedArgs, index)
    }

    fn link_typed_arg(&mut self, after: u32, next: u32) {
        let mut found: Arg = self.tables.get(Records::TypedArgs, after);
        found.next = next;
        self.tables.set(Records::TypedArgs, after, found);
    }

    fn set_operands(&mut self, at: u32, operands: Operands) {
        self.tables.set(Records::Operands, at, operands);
    }

    fn operands(&self, at: u32) -> Operands {
        self.tables.get(Records::Operands, at)
    }

    fn expr_tokens(&self, index: u32) -> Span {
        self.tables.get(Records::Spans, index)
    }

    fn body_declaration(&self, index: u32) -> Declaration {
        self.tables.get(Records::Blocks, index)
    }

    fn stmt(&self, index: u32) -> Stmt {
        self.tables.get(Records::Statements, index)
    }

    fn next_stmt(&self, index: u32) -> u32 {
        self.tables.get(Records::Next, index)
    }

    fn bind_scoped(&mut self, name: u64, scoped: Scoped) {
        // A body's statements declare fewer names than they have tokens.
        if self.tables.push(Records::Bindings, (name, scoped)).is_err() {
            self.fault = true;
        }
    }

    fn scoped(&self, name: u64) -> Option<Scoped> {
        self.logged(name)
    }

    fn read_block(&mut self, span: Span) -> Result<u32, BodyError> {
        body::Parser::new(self, span).function()
    }

    fn read_expression(&mut self, span: Span) -> Result<u32, ExprError> {
        expr::ExprParser::new(self, span).expression()
    }

    #[inline(never)]
    fn static_object(&mut self, name: u64, local: Local, initializer: u32) -> Result<(), InitError> {
        // The initializer is read as the host writes it, without an image.
        if initializer != declare::NO_NODE {
            let record = Tables::initializer(self, initializer);
            init::check(self, local.ty, record)?;
        }
        let found = Static {
            name,
            declarator: local.declarator,
            ty: local.ty,
            initializer,
            used: UNUSED,
            block: self.blocks - 1,
        };
        self.tables.push(Records::Statics, found).map(|_| ()).map_err(|_| self.initializer_out_of_storage())
    }

    fn static_used(&mut self, declarator: u32) {
        let Some(at) = self.static_of(declarator) else { return };
        if self.static_record(at).used == UNUSED {
            let used = self.uses;
            self.uses += 1;
            self.tables.set(Records::Statics, at, Static { used, ..self.static_record(at) });
        }
    }

    fn uses(&self) -> u32 {
        self.uses
    }

    fn static_used_last(&mut self, declarator: u32, since: u32) {
        let Some(at) = self.static_of(declarator) else { return };
        let from = self.static_record(at).used;
        if from != UNUSED && from >= since && from + 1 < self.uses {
            // The uses recorded after it come one forward, and it becomes the latest.
            for other in 0..self.tables.len(Records::Statics) {
                let found = self.static_record(other);
                if found.used > from && found.used != UNUSED {
                    self.tables.set(Records::Statics, other, Static { used: found.used - 1, ..found });
                }
            }
            self.tables.set(Records::Statics, at, Static { used: self.uses - 1, ..self.static_record(at) });
        }
    }

    // The device's reading declares no function implicitly: the unit the host
    // reads carries the mode's leave for it, and types the bodies the device
    // reads in the benchmark before they reach it.
    fn implicit_functions(&self) -> bool {
        false
    }

    fn implicit_function(&mut self, _name: u64, _at: u32) -> Option<hearth_abi::types::TypeId> {
        None
    }

    // The device reads a body without the unit's strings: `__func__` is undeclared
    // to its reading, and the host reads the body again (as `Reading::fault` says).
    fn function_string(&mut self) -> Option<sema::FunctionString> {
        None
    }

    fn set_initializer_types(&mut self, initializer: u32, args: expr::Args) {
        let (records, _) = self.tables.unit_part::<Initializer>(Records::Initializers);
        self.tables.set(Records::InitializerTypes, initializer - records, args);
    }

    fn initializer_types(&self, initializer: u32) -> expr::Args {
        let unit = self.tables.unit_part::<expr::Args>(Records::Initializers).0;
        self.tables.get(Records::InitializerTypes, initializer - unit)
    }

    fn set_declarator_type(&mut self, at: u32, ty: hearth_abi::types::TypeId) {
        // The table holds the body's own init-declarators' types: the unit's precede them
        // in the index space and hold none here.
        let unit = self.tables.unit_part::<hearth_abi::types::TypeId>(Records::InitDeclarators).0;
        self.tables.set(Records::DeclaratorTypes, at - unit, ty);
    }

    fn declarator_type(&self, at: u32) -> hearth_abi::types::TypeId {
        let unit = self.tables.unit_part::<hearth_abi::types::TypeId>(Records::InitDeclarators).0;
        self.tables.get(Records::DeclaratorTypes, at - unit)
    }
}
