//! Directive decoding, the first pass of the preprocessor (decision record
//! `docs/adr/0005-preprocessor-structure.md`).
//!
//! Three kernels: one thread per token marks every `#` that starts a line and compacts
//! the marks per block; one block turns the block counts into a list in source order;
//! one thread per directive then classifies the line and decodes a `#define` with the
//! shared decoder. A malformed `#define` is recorded, not raised: whether the line
//! matters is decided by the walk that follows, which reaches it only in an active
//! region.

#[cfg(not(feature = "host"))]
use crate::lex::scan;
use crate::simt::{DeviceSource, block_dim, block_idx, thread_idx};
#[cfg(not(feature = "host"))]
use hearth_abi::pp::MAX_PARAMS;
#[cfg(not(feature = "host"))]
use hearth_abi::pp::PpParams;
use hearth_abi::pp::directive::VARIADIC_NONE;
#[cfg(not(feature = "host"))]
use hearth_abi::pp::directive::{DefineError, DirectiveKind, DirectiveRecord, decode_define, directive_kind};
use hearth_abi::pp::expand::NameHasher;
use hearth_abi::pp::expand::{Builtin, Context, Expander, Macro, NO_HIDE, PpError, PpToken, SPELLING_ARENA, TokenList};
use hearth_abi::pp::expr;
use hearth_abi::pp::hide;
#[cfg(feature = "host")]
use hearth_abi::pp::worker::Task;
use hearth_abi::pp::worker::{
    ARENA_SLACK, CutParams, EventKind, GatherParams, HasIncludeAnswer, OP_ARGUMENT, OP_BOUNDS, OP_GENERATED, OP_HIDE,
    OP_INPUT, OP_KINDS, OP_LOOKUP, OP_NAME, OP_PASTE, OP_SMALL, OP_SPELL, OP_STRINGIZE, OP_WRITE, SegmentRecord, Span,
    WorkerOps, WorkerParams, WorkerResult, WorkerStatus, macro_at, name_slot,
};
use hearth_abi::tokenizer;
use hearth_abi::tokenizer::Source as _;
use hearth_abi::{FLAG_STARTS_LINE, Token, TokenKind};

#[cfg(not(feature = "host"))]
/// Marks the directives among the unit's tokens: one thread per token.
///
/// # Safety
///
/// See [`PpParams`]. `block_dir_tokens` must hold `token_count` entries, `block_dirs`
/// one per block of tokens. Launch with one block of [`PpParams::BLOCK`] threads per
/// 256 tokens.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_pp_mark_directives(p: PpParams) {
    unsafe {
        let t = block_idx() * PpParams::BLOCK + thread_idx();
        let active = t < p.token_count;
        let token = if active { *p.tokens.add(t as usize) } else { Token::EMPTY };
        let is_directive = active && token.kind == TokenKind::Hash && token.flags & FLAG_STARTS_LINE != 0;
        // Every thread takes part in the scan, also those past the last token.
        let marks = scan::block_scan(u32::from(is_directive));
        if is_directive {
            *p.block_dir_tokens.add((block_idx() * PpParams::BLOCK + marks.exclusive) as usize) = t;
        }
        if thread_idx() == 0 {
            *p.block_dirs.add(block_idx() as usize) = marks.total;
        }
    }
}

#[cfg(not(feature = "host"))]
/// Turns the blocks' directive counts into a prefix, and the per-block marks into the
/// list of directives in source order.
///
/// # Safety
///
/// See [`PpParams`]. `hearth_pp_mark_directives` must have run. Launch with one block
/// of [`PpParams::BLOCK`] threads.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_pp_scan_dir_blocks(p: PpParams) {
    unsafe {
        let blocks = p.token_count.div_ceil(PpParams::BLOCK);
        let mut running = 0u32;
        let mut base = 0;
        while base < blocks {
            let b = base + thread_idx();
            let count = if b < blocks { *p.block_dirs.add(b as usize) } else { 0 };
            let marks = scan::block_scan(count);
            if b < blocks {
                let first = running + marks.exclusive;
                *p.block_dir_prefix.add(b as usize) = first;
                for k in 0..count {
                    *p.dir_hash.add((first + k) as usize) = *p.block_dir_tokens.add((b * PpParams::BLOCK + k) as usize);
                }
            }
            running += marks.total;
            base += PpParams::BLOCK;
        }
        if thread_idx() == 0 {
            *p.dir_count = running;
        }
    }
}

#[cfg(not(feature = "host"))]
/// The token at `index`: one of the unit's tokens, or a parameter name slot after
/// them.
///
/// # Safety
///
/// `index` must be below `token_count` plus the capacity of `dir_params`.
unsafe fn token_at(p: PpParams, index: u32) -> Token {
    unsafe {
        if index < p.token_count {
            *p.tokens.add(index as usize)
        } else {
            *p.dir_params.add((index - p.token_count) as usize)
        }
    }
}

/// The [`hearth_abi::pp::expand::name_hash`] of a token's spelling, read from the
/// source without spliced line endings.
unsafe fn token_name(src: *const u8, token: Token) -> u64 {
    unsafe {
        let mut src = DeviceSource::new(src);
        let mut hasher = NameHasher::new();
        let end = token.off + token.len;
        let mut i = token.off;
        while i < end {
            let byte = src.byte(i);
            if byte == b'\\' && i + 1 < end && src.byte(i + 1) == b'\n' {
                i += 2;
                continue;
            }
            if byte == b'\\' && i + 2 < end && src.byte(i + 1) == b'\r' && src.byte(i + 2) == b'\n' {
                i += 3;
                continue;
            }
            hasher.push(byte);
            i += 1;
        }
        hasher.finish()
    }
}

#[cfg(not(feature = "host"))]
/// Whether nothing but a line splice lies between the end of token `a` and the start
/// of token `b`.
///
/// # Safety
///
/// `a` and `b` must be indices into the unit's tokens.
unsafe fn adjacent(p: PpParams, a: u32, b: u32) -> bool {
    unsafe {
        let (a, b) = (*p.tokens.add(a as usize), *p.tokens.add(b as usize));
        let gap = b.off - (a.off + a.len);
        let mut src = DeviceSource::new(p.src);
        match gap {
            0 => true,
            2 => src.byte(a.off + a.len) == b'\\' && src.byte(a.off + a.len + 1) == b'\n',
            3 => {
                src.byte(a.off + a.len) == b'\\'
                    && src.byte(a.off + a.len + 1) == b'\r'
                    && src.byte(a.off + a.len + 2) == b'\n'
            }
            _ => false,
        }
    }
}

#[cfg(not(feature = "host"))]
/// Decodes every directive: one thread per directive.
///
/// # Safety
///
/// See [`PpParams`]. `hearth_pp_scan_dir_blocks` must have run; `dir_params` must hold
/// `MAX_PARAMS` tokens per directive. Launch with one block of [`PpParams::BLOCK`]
/// threads per 256 directives.
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_pp_decode_directives(p: PpParams) {
    unsafe {
        let d = block_idx() * PpParams::BLOCK + thread_idx();
        let count = *p.dir_count;
        if d >= count {
            return;
        }
        let hash = *p.dir_hash.add(d as usize);
        // The directive line ends at the next token that starts a line.
        let mut end = hash + 1;
        while end < p.token_count && (*p.tokens.add(end as usize)).flags & FLAG_STARTS_LINE == 0 {
            end += 1;
        }
        let mut record = DirectiveRecord {
            hash,
            end,
            operands: end.min(hash + 2),
            body: end,
            kind: DirectiveKind::Null.code(),
            error: 0,
            function_like: 0,
            variadic: VARIADIC_NONE,
            parameters: 0,
        };
        let word = if hash + 1 < end {
            let token = *p.tokens.add((hash + 1) as usize);
            Some((token_name(p.src, token), token.kind == TokenKind::Number))
        } else {
            None
        };
        let kind = directive_kind(word.map(|(hash, _)| hash), word.is_some_and(|(_, number)| number));
        record.kind = kind.code();
        if kind == DirectiveKind::Define {
            // The parameter names go to this directive's slot; the decoder reads them
            // back through `token_at` by their unit index.
            let slot = d * MAX_PARAMS as u32;
            let base = p.token_count + slot;
            let mut stored = 0u32;
            let define = decode_define(
                |at| token_at(p, at),
                |a, b| adjacent(p, a, b),
                |token| {
                    *p.dir_params.add((slot + stored) as usize) = token;
                    stored += 1;
                    base + stored - 1
                },
                |at| token_name(p.src, token_at(p, at)),
                hash,
                end,
            );
            match define {
                Ok(define) => {
                    record.function_like = u8::from(define.function_like);
                    record.variadic = define.variadic.map_or(VARIADIC_NONE, |index| index as u8);
                    record.parameters = stored as u8;
                    record.body = define.body.start();
                }
                Err(_) => record.error = DefineError::Malformed as u8,
            }
        }
        *p.dir_records.add(d as usize) = record;
    }
}

/// Runs one context operation of kind `$op` and adds the clock ticks it took, and one
/// operation, to the worker's counts for that kind.
#[cfg(feature = "count")]
macro_rules! counted {
    ($self:ident, $op:ident, $body:expr) => {{
        let mark = crate::simt::clock64();
        let value = $body;
        $self.op_ticks[$op].set($self.op_ticks[$op].get() + crate::simt::clock64().saturating_sub(mark));
        $self.ops[$op].set($self.ops[$op].get().saturating_add(1));
        value
    }};
}

#[cfg(not(feature = "count"))]
macro_rules! counted {
    ($self:ident, $op:ident, $body:expr) => {
        $body
    };
}

/// One worker's elements in an array whose workers' parts lie as the worker
/// parameters' `strides` says: worker by worker, each worker's `capacity` elements
/// from its first; or interleaved, element `i` of the worker's part the
/// `i * strides + slot`-th element of the array.
#[derive(Clone, Copy)]
struct Placed<T> {
    array: *mut T,
    origin: usize,
    strides: usize,
}

impl<T> Placed<T> {
    /// The part of the worker `slot` in `array`, `capacity` elements a worker.
    fn new(array: *mut T, capacity: u32, strides: u32, slot: usize) -> Self {
        let (strides, origin) = if strides == 1 { (1, slot * capacity as usize) } else { (strides as usize, slot) };
        Self { array, origin, strides }
    }

    /// Where element `at` of the worker's part lies.
    #[inline(always)]
    fn at(self, at: usize) -> *mut T {
        unsafe { self.array.add(self.origin + at * self.strides) }
    }
}

/// A worker's arena as a source: its bytes lie among the other workers', and were
/// written during this launch, so they are read coherently, not through the
/// read-only cache.
struct ArenaSource(Placed<u8>);

impl tokenizer::Source for ArenaSource {
    #[inline(always)]
    unsafe fn byte(&mut self, index: u32) -> u8 {
        unsafe { self.0.at(index as usize).read() }
    }
}

/// One expansion worker's view of the unit and of its own storage.
pub struct WorkerContext<'a> {
    p: &'a WorkerParams,
    /// The worker's slot in the per-worker arrays.
    slot: usize,
    work_len: u32,
    output_len: u32,
    arguments_len: u32,
    hides_len: u32,
    bounds_len: u32,
    /// The worker's own spellings, which follow the shared ones in the arena's
    /// address space: a token's offset counts from the start of the shared spellings.
    arena_len: u32,
    /// [`WorkerStatus`] flags set when a storage ran short.
    status: u32,
    /// The most entries each storage held at once.
    work_peak: u32,
    /// Clock ticks spent in each kind of context operation, and how many of each
    /// kind ran. The readings include the two clock reads that take them.
    op_ticks: [core::cell::Cell<u64>; OP_KINDS],
    ops: [core::cell::Cell<u32>; OP_KINDS],
    /// The file found last for a token's offset, with its start and its end (one past
    /// its last offset); see [`WorkerContext::file_of`].
    file: core::cell::Cell<(u32, u32, u32)>,
    /// Clock readings: at the worker's start, when its engine is ready, and at its end.
    born: u64,
    started: core::cell::Cell<u64>,
    ended: core::cell::Cell<u64>,
    arguments_peak: u32,
    hides_peak: u32,
    position: u32,
    /// The name `__FILE__` reports: the line mapping's, or the file's.
    file_name: Span,
    depth: u32,
    line_from: u32,
    line_to: u32,
}

impl<'a> WorkerContext<'a> {
    /// A worker's view of the unit at `slot`, expanding `segment`.
    pub fn new(p: &'a WorkerParams, slot: usize, segment: &SegmentRecord) -> Self {
        Self {
            p,
            slot,
            work_len: 0,
            output_len: 0,
            arguments_len: 0,
            hides_len: 0,
            bounds_len: 0,
            arena_len: 0,
            status: 0,
            work_peak: 0,
            op_ticks: [const { core::cell::Cell::new(0) }; OP_KINDS],
            ops: [const { core::cell::Cell::new(0) }; OP_KINDS],
            file: core::cell::Cell::new((0, 0, 0)),
            born: crate::simt::clock64(),
            started: core::cell::Cell::new(0),
            ended: core::cell::Cell::new(0),
            arguments_peak: 0,
            hides_peak: 0,
            position: segment.position,
            file_name: if segment.name[1] != 0 {
                Span { off: segment.name[0], len: segment.name[1] }
            } else {
                unsafe { *p.file_names.add(segment.file as usize) }
            },
            depth: segment.depth,
            line_from: segment.line_from,
            line_to: segment.line_to,
        }
    }

    /// The worker's part of `array`, `capacity` elements a worker.
    fn placed<T>(&self, array: *mut T, capacity: u32) -> Placed<T> {
        Placed::new(array, capacity, self.p.strides, self.slot)
    }

    /// What a worker's spelling arena holds: its capacity and the lexer's slack.
    fn arena_extent(&self) -> u32 {
        self.p.arena_capacity + ARENA_SLACK
    }

    /// Where element `at` of the worker's part of `array` lies.
    fn at<T>(&self, array: *mut T, capacity: u32, at: usize) -> *mut T {
        self.placed(array, capacity).at(at)
    }

    /// Records that the storage `flag` names ran short, and ends the worker.
    fn overflow<T>(&mut self, flag: WorkerStatus) -> Result<T, PpError> {
        self.status |= flag as u32;
        Err(PpError::OutOfTokens)
    }

    /// A unit token as the engine sees it: with its file, its spacing and its line
    /// under the mapping in force. Its offset counts from its file's start, as the
    /// host's tokens do, so that both spellings read the same way.
    fn pp_token(&self, token: Token) -> PpToken {
        unsafe {
            let (file, start) = self.file_of(token.off);
            let mut src = DeviceSource::new(self.p.src);
            let space = token.flags & FLAG_STARTS_LINE != 0
                || (token.off > start && hearth_abi::lex_state::is_space(src.byte(token.off - 1)));
            let line =
                if token.line >= self.line_from { token.line - self.line_from + self.line_to } else { token.line };
            PpToken {
                off: token.off - start,
                len: token.len,
                line,
                kind: token.kind as u16,
                file: file as u16,
                hide: NO_HIDE,
                space,
            }
        }
    }

    /// The file a slab offset lies in, and where the file starts: the file found
    /// last when the offset lies within it, else the one a search over the files'
    /// starts finds. The tokens a worker reads lie mostly in one file at a time, and
    /// the search is a chain of a read a step.
    fn file_of(&self, offset: u32) -> (u32, u32) {
        let (file, start, end) = self.file.get();
        if start <= offset && offset < end {
            return (file, start);
        }
        unsafe {
            let (mut low, mut high) = (0u32, self.p.file_count);
            while low < high {
                let middle = (low + high) / 2;
                if *self.p.file_starts.add(middle as usize) <= offset {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            let file = low - 1;
            let start = *self.p.file_starts.add(file as usize);
            let end = if file + 1 < self.p.file_count { *self.p.file_starts.add(file as usize + 1) } else { u32::MAX };
            self.file.set((file, start, end));
            (file, start)
        }
    }

    /// Appends `bytes` to the worker's arena and returns them as a token of `kind`
    /// placed at `at`.
    fn append(
        &mut self,
        bytes: impl Iterator<Item = u8>,
        len: usize,
        kind: TokenKind,
        at: PpToken,
    ) -> Result<PpToken, PpError> {
        if self.arena_len as usize + len > self.p.arena_capacity as usize {
            return self.overflow(WorkerStatus::ArenaOverflow);
        }
        let off = self.arena_len;
        unsafe {
            for (k, b) in bytes.enumerate() {
                *self.at(self.p.arena, self.arena_extent(), off as usize + k) = b;
            }
        }
        self.arena_len += len as u32;
        Ok(PpToken {
            off: self.p.shared_len + off,
            len: len as u32,
            line: at.line,
            kind: kind as u16,
            file: SPELLING_ARENA,
            hide: NO_HIDE,
            space: at.space,
        })
    }

    /// A number token with the decimal spelling of `value`.
    fn decimal(&mut self, value: u64, at: PpToken) -> Result<PpToken, PpError> {
        let mut text = [0u8; 20];
        let mut len = 0;
        let mut value = value;
        loop {
            text[len] = b'0' + (value % 10) as u8;
            value /= 10;
            len += 1;
            if value == 0 {
                break;
            }
        }
        text[..len].reverse();
        self.append(text[..len].iter().copied(), len, TokenKind::Number, at)
    }

    /// A string literal holding the bytes of the span `text` of the shared spellings.
    fn quoted(&mut self, text: Span, at: PpToken) -> Result<PpToken, PpError> {
        let bytes = core::iter::once(b'"')
            .chain((0..text.len).map(|k| unsafe { *self.p.shared.add((text.off + k) as usize) }))
            .chain(core::iter::once(b'"'));
        self.append(bytes, text.len as usize + 2, TokenKind::StringLiteral, at)
    }

    /// The span of the shared spellings that spells a constant builtin's value.
    fn constant(&mut self, kind: TokenKind, text: &'static [u8], at: PpToken) -> Result<PpToken, PpError> {
        self.append(text.iter().copied(), text.len(), kind, at)
    }
    fn input_untimed(&mut self, index: u32) -> PpToken {
        unsafe {
            if index < self.p.token_count {
                self.pp_token(*self.p.tokens.add(index as usize))
            } else if index - self.p.token_count < self.p.params_count {
                self.pp_token(*self.p.params.add((index - self.p.token_count) as usize))
            } else {
                expr::END
            }
        }
    }

    fn push_untimed(&mut self, token: PpToken) -> Result<(), PpError> {
        if self.work_len >= self.p.work_capacity {
            return self.overflow(WorkerStatus::WorkOverflow);
        }
        unsafe { *self.at(self.p.work, self.p.work_capacity, self.work_len as usize) = token };
        self.work_len += 1;
        self.work_peak = self.work_peak.max(self.work_len);
        Ok(())
    }

    fn emit_untimed(&mut self, token: PpToken, argument: bool) -> Result<(), PpError> {
        if argument {
            if self.arguments_len >= self.p.arguments_capacity {
                return self.overflow(WorkerStatus::ArgumentsOverflow);
            }
            unsafe { *self.at(self.p.arguments, self.p.arguments_capacity, self.arguments_len as usize) = token };
            self.arguments_len += 1;
            self.arguments_peak = self.arguments_peak.max(self.arguments_len);
        } else {
            if self.output_len >= self.p.output_capacity {
                return self.overflow(WorkerStatus::OutputOverflow);
            }
            unsafe { *self.at(self.p.output, self.p.output_capacity, self.output_len as usize) = token };
            self.output_len += 1;
        }
        Ok(())
    }

    fn name_untimed(&mut self, token: PpToken) -> u64 {
        let mut hasher = NameHasher::new();
        for byte in Speller::new(self, token) {
            hasher.push(byte);
        }
        hasher.finish()
    }

    fn lookup_untimed(&mut self, name: u64) -> Option<Macro> {
        unsafe {
            let slots = self.p.name_slots;
            let mut slot = name_slot(name, slots);
            let entry = loop {
                let entry = *self.p.names.add(slot as usize);
                if entry.name == name {
                    break entry;
                }
                if entry.name == 0 {
                    return None;
                }
                slot = (slot + 1) & (slots - 1);
            };
            // The latest of the name's events at or before the position; most names
            // have one, and no search then, which is a chain of a read a step.
            let events = self.p.events.add(entry.first as usize);
            if (*events).position > self.position {
                return None;
            }
            let mut low = 0u32;
            let mut high = entry.count;
            while high - low > 1 {
                let middle = (low + high) / 2;
                if (*events.add(middle as usize)).position <= self.position {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            let event = *events.add(low as usize);
            match EventKind::from_code(event.kind)? {
                EventKind::Undef => None,
                EventKind::Define => Some(Macro {
                    name: event.name_token,
                    invoked_at: 0,
                    function_like: event.function_like != 0,
                    parameters: TokenList::Input { start: event.parameters[0], end: event.parameters[1] },
                    variadic: (event.variadic != VARIADIC_NONE).then_some(event.variadic as u32),
                    body: TokenList::Input { start: event.body[0], end: event.body[1] },
                    builtin: None,
                }),
                EventKind::Builtin => Some(Macro {
                    name: event.name_token,
                    invoked_at: 0,
                    function_like: event.function_like != 0,
                    parameters: TokenList::EMPTY,
                    variadic: None,
                    body: TokenList::EMPTY,
                    builtin: Some(Builtin::from_code(event.builtin)),
                }),
            }
        }
    }

    /// The worker's hide sets' storage, lying worker by worker: a set is read as a
    /// stretch, which the interleaving would scatter.
    ///
    /// # Safety
    ///
    /// Only the worker of `slot` uses that worker's storage, and it holds
    /// `hides_capacity` entries.
    /// The worker's hide sets' storage as a slice.
    ///
    /// # Safety
    ///
    /// The worker of `slot` alone uses that worker's storage, which holds
    /// `hides_capacity` entries; the slice is not used once the worker's param is gone.
    unsafe fn hides(&self) -> *mut u64 {
        let at = self.slot * self.p.hides_capacity as usize;
        unsafe { self.p.hides.add(at) }
    }

    /// The worker's hide sets' storage, as [`Self::hides`] points at it.
    ///
    /// # Safety
    ///
    /// As for [`Self::hides`]; the slice is used within the call that makes it.
    unsafe fn hide_sets<'s>(&self) -> &'s mut [u64] {
        let hides = unsafe { self.hides() };
        unsafe { core::slice::from_raw_parts_mut(hides, self.p.hides_capacity as usize) }
    }

    /// Changes the worker's hide sets with `operation`, given the storage and what it
    /// holds; a storage too short for the result ends the worker.
    fn hide_change(
        &mut self,
        operation: impl FnOnce(&mut [u64], usize) -> Result<(u32, usize), hide::Full>,
    ) -> Result<u32, PpError> {
        let (hides, used) = unsafe { (self.hide_sets(), self.hides_len as usize) };
        let (set, used) = operation(hides, used)
            .inspect_err(|_| self.status |= WorkerStatus::HidesOverflow as u32)
            .map_err(|_: hide::Full| PpError::OutOfTokens)?;
        self.hides_len = used as u32;
        self.hides_peak = self.hides_peak.max(self.hides_len);
        Ok(set)
    }

    fn hide_add_untimed(&mut self, parent: u32, name: u64) -> Result<u32, PpError> {
        self.hide_change(|hides, used| hide::add(hides, used, parent, name))
    }

    fn hide_has_untimed(&self, hide: u32, name: u64) -> bool {
        hide::has(unsafe { self.hide_sets() }, hide, name)
    }

    fn hide_intersect_untimed(&mut self, a: u32, b: u32) -> Result<u32, PpError> {
        self.hide_change(|hides, used| hide::intersect(hides, used, a, b))
    }

    fn hide_union_untimed(&mut self, a: u32, b: u32) -> Result<u32, PpError> {
        self.hide_change(|hides, used| hide::union(hides, used, a, b))
    }

    fn generated_untimed(&self, index: u32) -> PpToken {
        unsafe { *self.at(self.p.work, self.p.work_capacity, index as usize) }
    }

    fn argument_untimed(&self, index: u32) -> PpToken {
        unsafe { *self.at(self.p.arguments, self.p.arguments_capacity, index as usize) }
    }

    fn bound_untimed(&self, start: u32, index: u32) -> u32 {
        unsafe { *self.at(self.p.bounds, self.p.bounds_capacity, (start + index) as usize) }
    }

    fn parameter_hash_untimed(&mut self, parameters: TokenList, index: u32) -> u64 {
        // A parameter list lies after the unit's tokens; the hashes lie in step.
        let at = (parameters.start() + index - self.p.token_count) as usize;
        unsafe { *self.p.param_hashes.add(at) }
    }
    fn same_spelling_untimed(&mut self, a: PpToken, b: PpToken) -> bool {
        let mut left = Speller::new(self, a);
        let mut right = Speller::new(self, b);
        loop {
            match (left.next(), right.next()) {
                (None, None) => return true,
                (Some(x), Some(y)) if x == y => {}
                _ => return false,
            }
        }
    }

    #[inline(never)]
    fn paste_untimed(&mut self, left: PpToken, right: PpToken) -> Result<PpToken, PpError> {
        let len = Speller::new(self, left).count() + Speller::new(self, right).count();
        if self.arena_len as usize + len > self.p.arena_capacity as usize {
            return self.overflow(WorkerStatus::ArenaOverflow);
        }
        let off = self.arena_len;
        for (k, byte) in (off..).zip(Speller::new(self, left).chain(Speller::new(self, right))) {
            unsafe { *self.at(self.p.arena, self.arena_extent(), k as usize) = byte };
        }
        self.arena_len += len as u32;
        // The pasted bytes must be one preprocessing token.
        let mut lexed = [Token::EMPTY; 2];
        let mut count = 0;
        unsafe {
            let source = ArenaSource(self.placed(self.p.arena, self.arena_extent()));
            // The lexer bounds a token by the buffer's length, not by the region's
            // end: the pasted text is the whole buffer, or an identifier would run on
            // into whatever the arena holds after it.
            let found = tokenizer::walk_region(
                source,
                off + len as u32,
                off,
                off + len as u32,
                left.line,
                false,
                &mut |token| {
                    if count < 2 {
                        lexed[count as usize] = token;
                    }
                    count += 1;
                },
            );
            if found != 1 || lexed[0].len as usize != len || lexed[0].off != off {
                return Err(PpError::InvalidPaste { line: left.line });
            }
            let kind = TokenKind::from_raw(lexed[0].kind as u16).ok_or(PpError::InvalidPaste { line: left.line })?;
            Ok(PpToken {
                off: self.p.shared_len + off,
                len: len as u32,
                line: left.line,
                kind: kind as u16,
                file: SPELLING_ARENA,
                hide: NO_HIDE,
                space: left.space,
            })
        }
    }

    #[inline(never)]
    fn stringize_untimed(&mut self, tokens: TokenList, at: PpToken) -> Result<PpToken, PpError> {
        let off = self.arena_len;
        let capacity = self.p.arena_capacity;
        let arena = self.placed(self.p.arena, self.arena_extent());
        let mut k = off;
        let mut overflow = false;
        let mut put = |byte: u8| {
            if k < capacity {
                unsafe { *arena.at(k as usize) = byte };
                k += 1;
            } else {
                overflow = true;
            }
        };
        put(b'"');
        for index in 0..tokens.len() {
            let token = match tokens {
                TokenList::Generated { start, .. } => self.generated(start + index),
                TokenList::Input { start, .. } => self.input(start + index),
            };
            if index > 0 && token.space {
                put(b' ');
            }
            let literal = token.kind == TokenKind::StringLiteral as u16 || token.kind == TokenKind::CharLiteral as u16;
            for byte in Speller::new(self, token) {
                if literal && (byte == b'\\' || byte == b'"') {
                    put(b'\\');
                }
                put(byte);
            }
        }
        put(b'"');
        if overflow {
            return self.overflow(WorkerStatus::ArenaOverflow);
        }
        self.arena_len = k;
        Ok(PpToken {
            off: self.p.shared_len + off,
            len: k - off,
            line: at.line,
            kind: TokenKind::StringLiteral as u16,
            file: SPELLING_ARENA,
            hide: NO_HIDE,
            space: at.space,
        })
    }

    fn store_bounds_untimed(&mut self, bounds: &[u32]) -> Result<u32, PpError> {
        if self.bounds_len as usize + bounds.len() > self.p.bounds_capacity as usize {
            return self.overflow(WorkerStatus::BoundsOverflow);
        }
        let start = self.bounds_len;
        unsafe {
            for (k, &bound) in bounds.iter().enumerate() {
                *self.at(self.p.bounds, self.p.bounds_capacity, start as usize + k) = bound;
            }
        }
        self.bounds_len += bounds.len() as u32;
        Ok(start)
    }

    fn drop_bounds_untimed(&mut self, start: u32) {
        self.bounds_len = start;
    }
}

/// The bytes of one token's spelling without spliced line endings.
struct Speller<'a> {
    context: &'a WorkerContext<'a>,
    token: PpToken,
    /// The next byte: an offset into the spellings for an arena token, into the
    /// file otherwise.
    next: u32,
    /// Where the token's file starts in the slab.
    base: u32,
}

impl<'a> Speller<'a> {
    fn new(context: &'a WorkerContext<'a>, token: PpToken) -> Self {
        let base =
            if token.file == SPELLING_ARENA { 0 } else { unsafe { *context.p.file_starts.add(token.file as usize) } };
        Self { context, token, next: token.off, base }
    }
}

impl Iterator for Speller<'_> {
    type Item = u8;

    /// The spelling without spliced line endings. The loop replaces recursion: a
    /// thread's stack on the device is small, and the number of splices in a token is
    /// the input's to choose.
    fn next(&mut self) -> Option<u8> {
        let end = self.token.off + self.token.len;
        loop {
            if self.next >= end {
                return None;
            }
            unsafe {
                if self.token.file == SPELLING_ARENA {
                    let byte = if self.next < self.context.p.shared_len {
                        *self.context.p.shared.add(self.next as usize)
                    } else {
                        *self.context.at(
                            self.context.p.arena,
                            self.context.arena_extent(),
                            (self.next - self.context.p.shared_len) as usize,
                        )
                    };
                    self.next += 1;
                    return Some(byte);
                }
                let mut src = DeviceSource::new(self.context.p.src);
                let i = self.base + self.next;
                let byte = src.byte(i);
                if byte == b'\\' {
                    if self.next + 1 < end && src.byte(i + 1) == b'\n' {
                        self.next += 2;
                        continue;
                    }
                    if self.next + 2 < end && src.byte(i + 1) == b'\r' && src.byte(i + 2) == b'\n' {
                        self.next += 3;
                        continue;
                    }
                }
                self.next += 1;
                return Some(byte);
            }
        }
    }
}

impl Context for WorkerContext<'_> {
    #[cfg(feature = "count")]
    fn now(&self) -> u64 {
        crate::simt::clock64()
    }

    #[cfg(not(feature = "count"))]
    fn now(&self) -> u64 {
        0
    }

    #[cfg(feature = "count")]
    fn phase(&mut self, phase: usize, ticks: u64) {
        self.op_ticks[phase].set(self.op_ticks[phase].get() + ticks);
    }

    fn input(&mut self, index: u32) -> PpToken {
        counted!(self, OP_INPUT, self.input_untimed(index))
    }

    fn push(&mut self, token: PpToken) -> Result<(), PpError> {
        counted!(self, OP_WRITE, self.push_untimed(token))
    }

    fn generated(&self, index: u32) -> PpToken {
        counted!(self, OP_GENERATED, self.generated_untimed(index))
    }

    fn replace(&mut self, index: u32, token: PpToken) {
        unsafe { *self.at(self.p.work, self.p.work_capacity, index as usize) = token }
    }

    fn generated_len(&self) -> u32 {
        self.work_len
    }

    fn emit(&mut self, token: PpToken, argument: bool) -> Result<(), PpError> {
        counted!(self, OP_WRITE, self.emit_untimed(token, argument))
    }

    fn arguments_len(&self) -> u32 {
        self.arguments_len
    }

    fn argument(&self, index: u32) -> PpToken {
        counted!(self, OP_ARGUMENT, self.argument_untimed(index))
    }

    fn store_bounds(&mut self, bounds: &[u32]) -> Result<u32, PpError> {
        counted!(self, OP_BOUNDS, self.store_bounds_untimed(bounds))
    }

    fn bound(&self, start: u32, index: u32) -> u32 {
        counted!(self, OP_SMALL, self.bound_untimed(start, index))
    }

    fn drop_bounds(&mut self, start: u32) {
        counted!(self, OP_BOUNDS, self.drop_bounds_untimed(start))
    }

    fn truncate_arguments(&mut self, len: u32) {
        self.arguments_len = len;
    }

    fn truncate_work(&mut self, len: u32) {
        self.work_len = len;
    }

    fn name_of(&mut self, token: PpToken) -> u64 {
        counted!(self, OP_NAME, self.name_untimed(token))
    }

    fn parameter_hash(&mut self, parameters: TokenList, index: u32) -> u64 {
        counted!(self, OP_SMALL, self.parameter_hash_untimed(parameters, index))
    }

    fn same_spelling(&mut self, a: PpToken, b: PpToken) -> bool {
        counted!(self, OP_SPELL, self.same_spelling_untimed(a, b))
    }

    #[inline(never)]
    fn paste(&mut self, left: PpToken, right: PpToken) -> Result<PpToken, PpError> {
        counted!(self, OP_PASTE, self.paste_untimed(left, right))
    }

    #[inline(never)]
    fn stringize(&mut self, tokens: TokenList, at: PpToken) -> Result<PpToken, PpError> {
        counted!(self, OP_STRINGIZE, self.stringize_untimed(tokens, at))
    }

    fn lookup(&mut self, name: u64) -> Option<Macro> {
        counted!(self, OP_LOOKUP, self.lookup_untimed(name))
    }

    fn hide_add(&mut self, parent: u32, name: u64) -> Result<u32, PpError> {
        counted!(self, OP_HIDE, self.hide_add_untimed(parent, name))
    }

    fn hide_has(&self, hide: u32, name: u64) -> bool {
        counted!(self, OP_HIDE, self.hide_has_untimed(hide, name))
    }

    fn hide_intersect(&mut self, a: u32, b: u32) -> Result<u32, PpError> {
        counted!(self, OP_HIDE, self.hide_intersect_untimed(a, b))
    }

    fn hide_union(&mut self, a: u32, b: u32) -> Result<u32, PpError> {
        counted!(self, OP_HIDE, self.hide_union_untimed(a, b))
    }

    #[inline(never)]
    fn builtin(&mut self, builtin: Builtin, operand: Option<TokenList>, at: PpToken) -> Result<PpToken, PpError> {
        match builtin {
            Builtin::Line => self.decimal(u64::from(at.line), at),
            Builtin::File => self.quoted(self.file_name, at),
            Builtin::BaseFile => self.quoted(self.p.base_file, at),
            Builtin::IncludeLevel => self.decimal(u64::from(self.depth), at),
            Builtin::Date => self.constant(TokenKind::StringLiteral, b"\"Jan  1 2027\"", at),
            Builtin::Time => self.constant(TokenKind::StringLiteral, b"\"00:00:00\"", at),
            Builtin::Timestamp => self.constant(TokenKind::StringLiteral, b"\"Fri Jan  1 00:00:00 2027\"", at),
            Builtin::Counter => self.overflow(WorkerStatus::Sequential),
            Builtin::HasInclude { .. } => {
                // The walk answered every query the expansion meets, by file and by
                // operand as written; one outside its answers needs the header search.
                let operand = operand.ok_or(PpError::InvalidBody { line: at.line })?;
                let mut hasher = NameHasher::new();
                for k in 0..self.file_name.len {
                    hasher.push(unsafe { *self.p.shared.add((self.file_name.off + k) as usize) });
                }
                let includer = hasher.finish();
                let mut hasher = NameHasher::new();
                for index in 0..operand.len() {
                    let token = match operand {
                        TokenList::Generated { start, .. } => self.generated(start + index),
                        TokenList::Input { start, .. } => self.input(start + index),
                    };
                    if index > 0 && token.space {
                        hasher.push(b' ');
                    }
                    for byte in Speller::new(self, token) {
                        hasher.push(byte);
                    }
                }
                let spelled = hasher.finish();
                let answers = unsafe {
                    core::slice::from_raw_parts(
                        self.p.has_includes.cast::<HasIncludeAnswer>(),
                        self.p.has_include_count as usize,
                    )
                };
                match answers.binary_search_by_key(&(includer, spelled), |answer| (answer.includer, answer.operand)) {
                    Ok(index) => self.decimal(u64::from(answers[index].found != 0), at),
                    Err(_) => self.overflow(WorkerStatus::Sequential),
                }
            }
            Builtin::Has => {
                let operand = operand.ok_or(PpError::InvalidBody { line: at.line })?;
                let name = match operand {
                    TokenList::Generated { start, .. } => self.generated(start),
                    TokenList::Input { start, .. } => self.input(start),
                };
                let found = name.is_name()
                    && unsafe {
                        let hash = self.name_of(name);
                        (0..self.p.supported_count).any(|k| *self.p.supported.add(k as usize) == hash)
                    };
                self.decimal(u64::from(found), at)
            }
        }
    }

    fn number(&mut self, value: u64, at: PpToken) -> Result<PpToken, PpError> {
        self.decimal(value, at)
    }
}

/// Expands one task alone, for tests of the host build, and reports as the kernel does.
///
/// # Safety
///
/// As for the device's `hearth_pp_expand`, for the one worker of slot `slot`.
#[cfg(feature = "host")]
pub unsafe fn worker_report_of(
    p: &WorkerParams,
    slot: usize,
    segment: &SegmentRecord,
    task: Task,
) -> (WorkerResult, WorkerOps) {
    let mut context = WorkerContext::new(p, slot, segment);
    let (started, ended, expanded) = {
        let mut expander = Expander::new(&mut context);
        let started = crate::simt::clock64();
        let expanded = expander.expand_range(task.start, task.limit, segment.tokens[1]);
        (started, crate::simt::clock64(), expanded)
    };
    context.started.set(started);
    context.ended.set(ended);
    // A worker that stopped because its result depends on what came before it did not
    // fail: its flag stands alone, and the host expands the unit.
    let (consumed, error, status) = match expanded {
        Ok(consumed) if context.status == 0 => (consumed, None, 0),
        Ok(consumed) => (consumed, None, context.status),
        Err(_) if context.status & WorkerStatus::Sequential as u32 != 0 => (task.start, None, context.status),
        Err(error) => (task.start, Some(error), context.status | WorkerStatus::Failed as u32),
    };
    (report(&context, consumed, error, status), account_of(&context))
}

/// The worker's report: what it read and produced, and the storage it needed.
fn report(context: &WorkerContext<'_>, consumed: u32, error: Option<PpError>, status: u32) -> WorkerResult {
    let (code, error_line) = error.map_or((0, 0), PpError::parts);
    WorkerResult {
        consumed,
        output: context.output_len,
        arena: context.arena_len,
        error: code,
        error_line,
        init_ticks: context.started.get().saturating_sub(context.born).min(u64::from(u32::MAX)),
        expand_ticks: context.ended.get().saturating_sub(context.started.get()).min(u64::from(u32::MAX)),
        work: context.work_peak,
        arguments: context.arguments_peak,
        hides: context.hides_peak,
        status,
    }
}

/// The worker's account of the context operations it ran.
fn account_of(context: &WorkerContext<'_>) -> WorkerOps {
    WorkerOps {
        ticks: core::array::from_fn(|k| context.op_ticks[k].get()),
        counts: core::array::from_fn(|k| context.ops[k].get()),
    }
}

/// Expands every task with one worker: one thread per task.
///
/// # Safety
///
/// See [`WorkerParams`]. Every per-worker array must hold `task_count` workers'
/// strides, and the arenas sixteen bytes of slack more each.
#[cfg(not(feature = "host"))]
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_pp_expand(p: WorkerParams) {
    unsafe { expand_tasks(&p) }
}

/// The host build's entry point, for tests that run the worker thread by thread.
///
/// # Safety
///
/// As for the device's `hearth_pp_expand`, with arrays for every thread of the task
/// list.
#[cfg(feature = "host")]
pub unsafe fn hearth_pp_expand(p: &WorkerParams) {
    unsafe { expand_tasks(p) }
}

/// Marks where a worker's task may start: one thread per token of the unit. A token
/// of an active segment that names a macro in force there is a start, a
/// function-like one only when `(` follows it; see
/// [`hearth_abi::pp::worker::macro_at`]. An expansion then begins where its task
/// does, and a heavy invocation does not hold its neighbours' work.
///
/// # Safety
///
/// `src` must address every token's spelling, `tokens` and `cuts` `token_count`
/// entries, `segments` `segment_count` records whose token ranges lie in order,
/// `by_start` the indices of `segments` in order of their first token,
/// `events` `event_count` records grouped by name as the host groups them, and
/// `names` a power of two of entries.
#[cfg(not(feature = "host"))]
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_pp_cuts(p: CutParams) {
    unsafe { cuts(p) }
}

/// The host build's entry point of the kernel marking where tasks may start.
///
/// # Safety
///
/// As for the device's `hearth_pp_cuts`, run for the thread's position.
#[cfg(feature = "host")]
pub unsafe fn hearth_pp_cuts(p: &CutParams) {
    unsafe { cuts(*p) }
}

unsafe fn cuts(p: CutParams) {
    let at = block_idx() * block_dim() + thread_idx();
    if at >= p.token_count {
        return;
    }
    unsafe { *p.cuts.add(at as usize) = 0 };
    if unsafe { marks(p, at) } {
        unsafe { *p.cuts.add(at as usize) = 1 };
    }
}

/// Whether the token `t` is a start, as [`hearth_pp_cuts`] counts one.
unsafe fn marks(p: CutParams, t: u32) -> bool {
    unsafe {
        if t >= p.token_count {
            return false;
        }
        let token = *p.tokens.add(t as usize);
        if token.kind != TokenKind::Identifier {
            return false;
        }
        // The segment holding the token, among those in order of their first token:
        // the last whose tokens begin at or before it.
        let segments = core::slice::from_raw_parts(p.segments, p.segment_count as usize);
        let by_start = core::slice::from_raw_parts(p.by_start, p.segment_count as usize);
        let Some(found) = by_start.partition_point(|&index| segments[index as usize].tokens[0] <= t).checked_sub(1)
        else {
            return false;
        };
        let segment = &segments[by_start[found] as usize];
        let end = segment.tokens[1];
        if t >= end {
            return false;
        }
        let hash = token_name(p.src, token);
        let events = core::slice::from_raw_parts(p.events, p.event_count as usize);
        let names = core::slice::from_raw_parts(p.names, p.name_slots as usize);
        let Some(function_like) = macro_at(events, names, hash, segment.position) else {
            return false;
        };
        !function_like || (t + 1 < end && (*p.tokens.add(t as usize + 1)).kind == TokenKind::LParen)
    }
}

/// The worker of the calling thread, or nothing when the thread has no task.
unsafe fn expand_tasks(p: &WorkerParams) {
    unsafe {
        let w = block_idx() * block_dim() + thread_idx();
        if w >= p.task_count {
            return;
        }
        // Zero, then the status: the compiler stores these a word at a time, where a
        // copy of the whole constant went a byte at a time.
        core::ptr::write_bytes(p.results.add(w as usize), 0, 1);
        (*p.results.add(w as usize)).status = WorkerStatus::Pending as u32;
        let task = *p.tasks.add(w as usize);
        let segment = *p.segments.add(task.segment as usize);
        let mut context = WorkerContext::new(p, w as usize, &segment);
        // The engine borrows the context while it lives; the readings are stored after.
        let (started, ended, expanded) = {
            let mut expander = Expander::new(&mut context);
            let started = crate::simt::clock64();
            let expanded = expander.expand_range(task.start, task.limit, segment.tokens[1]);
            (started, crate::simt::clock64(), expanded)
        };
        context.started.set(started);
        context.ended.set(ended);
        let (consumed, error, status) = match expanded {
            Ok(consumed) if context.status == 0 => (consumed, None, 0),
            Ok(consumed) => (consumed, None, context.status),
            Err(_) if context.status & WorkerStatus::Sequential as u32 != 0 => (task.start, None, context.status),
            Err(error) => (task.start, Some(error), context.status | WorkerStatus::Failed as u32),
        };
        *p.results.add(w as usize) = report(&context, consumed, error, status);
        *p.ops.add(w as usize) = account_of(&context);
    }
}

/// Copies the kept outputs of a wave into two contiguous arrays: one thread per token
/// and per arena byte.
///
/// # Safety
///
/// See [`GatherParams`]: the per-worker arrays must hold `slots` strides, the packed
/// arrays `token_total` tokens and `arena_total` bytes, and the offsets and results
/// `slots` entries each. Launch with [`PpParams::BLOCK`] threads per block.
#[cfg(not(feature = "host"))]
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_pp_gather(p: GatherParams) {
    unsafe { gather(&p) }
}

/// The host build's entry point of [`hearth_pp_gather`], run thread by thread.
///
/// # Safety
///
/// As for the device's `hearth_pp_gather`.
#[cfg(feature = "host")]
pub unsafe fn hearth_pp_gather(p: &GatherParams) {
    unsafe { gather(p) }
}

unsafe fn gather(p: &GatherParams) {
    unsafe {
        let t = block_idx() * block_dim() + thread_idx();
        // The last slot whose offset is at or before `position`: the one holding it.
        let slot_of = |offsets: *const u32, position: u32| -> u32 {
            let (mut low, mut high) = (0u32, p.slots);
            while low < high {
                let middle = (low + high) / 2;
                if *offsets.add(middle as usize) <= position {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            low - 1
        };
        // Where element `k` of the worker `slot`'s part of an array lies, as the
        // worker parameters' `strides` says.
        let at = |capacity: u32, k: u32, slot: u32| -> usize {
            if p.strides == 1 { (slot * capacity + k) as usize } else { (k * p.strides + slot) as usize }
        };
        if t < p.token_total {
            let slot = slot_of(p.token_offsets, t);
            let k = t - *p.token_offsets.add(slot as usize);
            *p.packed_tokens.add(t as usize) = *p.outputs.add(at(p.output_capacity, k, slot));
        } else if t - p.token_total < p.arena_total {
            let a = t - p.token_total;
            let slot = slot_of(p.arena_offsets, a);
            let k = a - *p.arena_offsets.add(slot as usize);
            *p.packed_arena.add(a as usize) = *p.arenas.add(at(p.arena_extent, k, slot));
        }
    }
}
