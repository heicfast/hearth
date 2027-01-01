//! Function bodies read on the device: one thread a body, by the grammar of
//! `hearth_abi::body` over a region of global memory the body's token count lays out
//! ([`hearth_abi::body::Layout`]).
//!
//! A block of threads takes bodies from one counter until none is left, so that the
//! bodies, which differ a hundredfold in size, are shared out over the multiprocessors.
//! What a name is bound to where a statement is read is decided as the host decides it:
//! the body's own declarations, the innermost first, then the unit's typedef names, the
//! table the declaration kernels found ([`crate::declare`]). What reading a body came
//! to is written beside it for the host to read; a body that did not read is reported,
//! never guessed past.

use hearth_abi::TokenKind;
use hearth_abi::body::{
    BodyError, BodyErrorKind, BodyParams, Bound, Layout, RECORDS, Records, ScopeEntry, Status, Stmt,
};
use hearth_abi::declare::{
    self, Attribute, Declaration, DeclareError, DeclareErrorKind, EnumeratorDecl, InitDeclarator, Initializer, Layer,
    MemberDecl, ParamDecl, Span, Specifiers, Suffix, Table,
};
use hearth_abi::expr::{Arg, Expr, ExprError, ExprErrorKind, NO_ARG};
use hearth_abi::pp::expand::{NameHasher, SPELLING_ARENA};

#[cfg(not(feature = "host"))]
use crate::simt::{atomic_add, block_idx, thread_idx};

/// The threads of a block of the body kernel: a thread reads a body whole, with the
/// grammar's working storage in its registers and local memory.
pub const BLOCK: u32 = 64;

/// The tables of one body's region as they fill: the length of each.
#[derive(Clone, Copy)]
struct Tables {
    region: *mut u8,
    layout: Layout,
    lens: [u32; RECORDS],
}

impl Tables {
    fn push<T>(&mut self, table: Records, record: T) -> Result<u32, ()> {
        let capacity = self.layout.capacity(table);
        let table = table as usize;
        let len = self.lens[table];
        if len == capacity {
            return Err(());
        }
        unsafe { self.base::<T>(table).add(len as usize).write(record) };
        self.lens[table] = len + 1;
        Ok(len)
    }

    fn get<T>(&self, table: Records, index: u32) -> T {
        unsafe { self.base::<T>(table as usize).add(index as usize).read() }
    }

    fn set<T>(&mut self, table: Records, index: u32, record: T) {
        unsafe { self.base::<T>(table as usize).add(index as usize).write(record) }
    }

    fn base<T>(&self, table: usize) -> *mut T {
        // SAFETY: the caller keeps `table` below `RECORDS` and the index within the table.
        unsafe { self.region.add(self.layout.offsets[table] as usize) as *mut T }
    }
}

/// The context of a thread reading one body: the parameters, the body's tokens, and
/// the tables its records fill.
struct Reading<'p> {
    p: &'p BodyParams,
    tables: Tables,
    /// The body's first token and one past its last.
    span: Span,
}

impl Reading<'_> {
    fn out_of_storage(&self) -> BodyError {
        BodyError { kind: BodyErrorKind::OutOfStorage, at: self.span.start }
    }

    /// What `name` is bound to here: the body's innermost declaration of it, else the
    /// unit's typedef table, else an object.
    fn bound(&self, name: u64) -> Bound {
        let mut at = self.tables.lens[Records::Scopes as usize];
        while at > 0 {
            at -= 1;
            let entry: ScopeEntry = self.tables.get(Records::Scopes, at);
            if entry.name == name {
                return entry.bound;
            }
        }
        let mask = self.p.typedef_capacity - 1;
        let mut slot = (name % u64::from(self.p.typedef_capacity)) as u32;
        for _ in 0..self.p.typedef_capacity {
            // SAFETY: `slot` is below the table's capacity.
            let found = unsafe { *self.p.typedefs.add(slot as usize) };
            if found == name {
                return Bound::Typedef;
            }
            if found == 0 {
                break;
            }
            slot = (slot + 1) & mask;
        }
        Bound::Object
    }
}

/// The thread's work: bodies taken from the counter until none is left, each read
/// whole and its outcome written beside it.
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

/// Reads the body `which` whole and returns what reading it came to.
///
/// # Safety
///
/// As [`body_thread`]'s.
unsafe fn read(p: &BodyParams, which: u32) -> Status {
    // SAFETY: `which` is below `body_count`, and the body's region is laid out for its
    // token count.
    unsafe {
        let body = p.bodies.add(which as usize).read();
        let mut reading = Reading {
            p,
            tables: Tables {
                region: p.regions.add(body.region as usize),
                layout: Layout::of(body.end - body.start),
                lens: [0; RECORDS],
            },
            span: Span { start: body.start, end: body.end },
        };
        let span = reading.span;
        let found = hearth_abi::body::Parser::new(&mut reading, span).function();
        // `which` is below `body_count`; the lens are the host's.
        let lens = core::slice::from_raw_parts_mut(p.lens.add(which as usize * RECORDS), RECORDS);
        lens.copy_from_slice(&reading.tables.lens);
        match found {
            Ok(_) => Status::READ,
            Err(found) => {
                let (kind, nested, at) = found.code();
                Status { read: 0, kind, nested, at }
            }
        }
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
/// Reads every body of the unit, the threads of the grid sharing them out.
///
/// # Safety
///
/// The host uploads the arrays `p` names for the kernel's duration, and the regions
/// are laid out for the bodies' token counts.
pub unsafe extern "ptx-kernel" fn hearth_body_read(p: BodyParams) {
    // SAFETY: the host uploads the arrays `p` names for the kernel's duration.
    unsafe {
        let _ = (block_idx(), thread_idx());
        body_thread(&p);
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

impl hearth_abi::declare::Context for Reading<'_> {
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
        self.bound(name) == Bound::Typedef
    }

    fn len(&self, table: Table) -> u32 {
        self.tables.lens[Layout::table(table) as usize]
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

impl Reading<'_> {
    fn declaration_out_of_storage(&self) -> DeclareError {
        DeclareError { kind: DeclareErrorKind::OutOfStorage, at: self.span.start }
    }

    fn expression_out_of_storage(&self) -> ExprError {
        ExprError { kind: ExprErrorKind::OutOfStorage, at: self.span.start }
    }
}

impl hearth_abi::expr::Context for Reading<'_> {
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
        self.tables.lens[Records::Arguments as usize]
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

impl hearth_abi::body::Context for Reading<'_> {
    fn push_stmt(&mut self, stmt: Stmt) -> Result<u32, BodyError> {
        let index = self.tables.push(Records::Statements, stmt).map_err(|_| self.out_of_storage())?;
        self.tables.push(Records::Next, hearth_abi::body::NO_STMT).map_err(|_| self.out_of_storage())?;
        Ok(index)
    }

    fn set_stmt_next(&mut self, at: u32, next: u32) -> Result<(), BodyError> {
        self.tables.set(Records::Next, at, next);
        Ok(())
    }

    fn push_declaration(&mut self, declaration: Declaration) -> Result<u32, BodyError> {
        // What the block declares shadows the outer names from here to the block's end:
        // a typedef is a type name to the statements after it, an object is not.
        if declaration.specs != declare::NO_NODE {
            let specs: Specifiers = self.tables.get(Records::Specifiers, declaration.specs);
            let bound = if specs.storage & declare::TYPEDEF != 0 { Bound::Typedef } else { Bound::Object };
            for at in declaration.declarators.start..declaration.declarators.end {
                let init: InitDeclarator = self.tables.get(Records::InitDeclarators, at);
                let declarator: declare::Declarator = self.tables.get(Records::Declarators, init.declarator);
                if declarator.name != declare::NO_NAME {
                    self.tables
                        .push(Records::Scopes, ScopeEntry { name: declarator.name, bound })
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
        self.tables
            .push(Records::Marks, self.tables.lens[Records::Scopes as usize])
            .expect("a body nests fewer blocks than it has tokens");
    }

    fn close_scope(&mut self) {
        let marks = self.tables.lens[Records::Marks as usize];
        if marks > 0 {
            self.tables.lens[Records::Marks as usize] = marks - 1;
            self.tables.lens[Records::Scopes as usize] = self.tables.get(Records::Marks, marks - 1);
        }
    }

    fn clear_scopes(&mut self) {
        self.tables.lens[Records::Scopes as usize] = 0;
        self.tables.lens[Records::Marks as usize] = 0;
    }
}
