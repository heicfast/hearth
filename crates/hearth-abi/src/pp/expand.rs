//! Macro expansion with hide sets (Prosser's algorithm, the one behind the examples
//! of the C standard, 6.10.3.5).
//!
//! The engine is written once for the host and the device. It owns no memory: tokens
//! it produces go to the [`Context`], which also answers which macro a name denotes
//! at the position being expanded. The work stacks are fixed arrays inside the
//! [`Expander`], so the depth of an expansion is bounded and reported, never a stack
//! overflow.
//!
//! The expansion runs as a stack of *runs*. The bottom run reads the input stream and
//! writes the result; a run started to expand a macro argument reads only that
//! argument and writes to the context's generated storage. Inside a run, a stack of
//! *frames* holds the token lists still to be scanned, the innermost expansion on
//! top; the input stream is the bottom frame. When the run finds an invocation it
//! builds the substitution token by token, starting a nested run whenever an
//! argument has to be expanded first.

use core::mem::MaybeUninit;

use crate::TokenKind;
use crate::pp::worker::{OP_BEGIN, OP_COLLECT, OP_SCAN, OP_STEP};

/// `file` of a token whose bytes the preprocessor created: stringizing, pasting or a
/// builtin's value.
pub const SPELLING_ARENA: u16 = u16::MAX;
/// `hide` of a token that no expansion has to skip.
pub const NO_HIDE: u32 = u32::MAX;

/// Expansions whose rescanning may be in progress at once.
pub const MAX_FRAMES: usize = 256;
/// Argument expansions that may be in progress at once.
pub const MAX_RUNS: usize = 32;
/// Parameters of one macro, the variadic one included.
pub const MAX_PARAMS: usize = 64;
/// `__VA_OPT__` groups open at once in one replacement list.
pub const MAX_VA_OPT: usize = 8;
/// Files a translation unit may hold: a token's `file` is a `u16`.
pub const MAX_FILES: usize = u16::MAX as usize;
/// The most nested `#include`s.
pub const MAX_INCLUDE_DEPTH: u32 = 200;

/// A token as the preprocessor handles it.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PpToken {
    /// Byte offset in the token's file, or in the spelling arena when `file` is
    /// [`SPELLING_ARENA`].
    pub off: u32,
    pub len: u32,
    /// The line as `#line` directives present it.
    pub line: u32,
    pub kind: u16,
    pub file: u16,
    /// Node of the hide set, or [`NO_HIDE`].
    pub hide: u32,
    /// Whitespace preceded the token where it was written.
    pub space: bool,
}

impl PpToken {
    /// Identifiers and keywords: the preprocessor treats both as names.
    pub fn is_name(self) -> bool {
        self.kind <= TokenKind::Imaginary as u16
    }

    pub fn is(self, kind: TokenKind) -> bool {
        self.kind == kind as u16
    }

    pub fn with_hide(self, hide: u32) -> Self {
        Self { hide, ..self }
    }
}

/// A run of tokens: part of the input stream or part of the generated storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenList {
    Input { start: u32, end: u32 },
    Generated { start: u32, end: u32 },
}

impl TokenList {
    pub const EMPTY: TokenList = TokenList::Generated { start: 0, end: 0 };

    /// The index of the list's first token; the end when the list is empty.
    pub fn start(self) -> u32 {
        match self {
            TokenList::Input { start, .. } | TokenList::Generated { start, .. } => start,
        }
    }

    pub fn len(self) -> u32 {
        match self {
            TokenList::Input { start, end } | TokenList::Generated { start, end } => end - start,
        }
    }

    pub fn is_empty(self) -> bool {
        self.len() == 0
    }
}

/// The macros the preprocessor provides itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Builtin {
    Line,
    File,
    BaseFile,
    IncludeLevel,
    Counter,
    Date,
    Time,
    Timestamp,
    /// `__has_include` and `__has_include_next`: the operand is a header name.
    HasInclude {
        next: bool,
    },
    /// `__has_attribute`, `__has_c_attribute`, `__has_builtin`, `__has_feature` and
    /// `__has_extension`: the operand is a name.
    Has,
}

impl Builtin {
    /// The builtin reads its operand unexpanded from the tokens after its name.
    pub fn takes_operand(self) -> bool {
        matches!(self, Builtin::HasInclude { .. } | Builtin::Has)
    }
}

impl Builtin {
    /// The builtin's code for [`crate::pp::worker::EventRecord`].
    pub const fn code(self) -> u8 {
        match self {
            Builtin::Line => 0,
            Builtin::File => 1,
            Builtin::BaseFile => 2,
            Builtin::IncludeLevel => 3,
            Builtin::Counter => 4,
            Builtin::Date => 5,
            Builtin::Time => 6,
            Builtin::Timestamp => 7,
            Builtin::HasInclude { next: false } => 8,
            Builtin::HasInclude { next: true } => 9,
            Builtin::Has => 10,
        }
    }

    /// The builtin with code `code`.
    ///
    /// # Panics
    ///
    /// Panics when no builtin has that code.
    pub const fn from_code(code: u8) -> Self {
        match code {
            0 => Builtin::Line,
            1 => Builtin::File,
            2 => Builtin::BaseFile,
            3 => Builtin::IncludeLevel,
            4 => Builtin::Counter,
            5 => Builtin::Date,
            6 => Builtin::Time,
            7 => Builtin::Timestamp,
            8 => Builtin::HasInclude { next: false },
            9 => Builtin::HasInclude { next: true },
            10 => Builtin::Has,
            _ => panic!("no builtin has this code"),
        }
    }
}

/// A macro as the table stores it. Token lists refer to the input stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Macro {
    /// The macro's name.
    pub name: PpToken,
    /// The line of the invocation being expanded; the engine sets it.
    pub invoked_at: u32,
    /// Whether the macro takes an argument list, even an empty one.
    pub function_like: bool,
    /// The parameter names in order. A GNU named variadic parameter (`args...`) is
    /// the last of them; `...` has none.
    pub parameters: TokenList,
    /// The index of the parameter that holds the variable arguments, when there is
    /// one: after the named parameters, and named `__VA_ARGS__` for `...`.
    pub variadic: Option<u32>,
    /// The replacement list.
    pub body: TokenList,
    pub builtin: Option<Builtin>,
}

impl Macro {
    /// The number of parameters a call must name before the variable arguments.
    pub fn named_parameters(self) -> u32 {
        self.parameters.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PpError {
    /// More than [`MAX_FRAMES`] expansions are being rescanned at once.
    ExpansionTooDeep,
    /// More than [`MAX_RUNS`] arguments are being expanded at once.
    ArgumentsTooDeep,
    /// More than [`MAX_VA_OPT`] groups are open in one replacement list.
    VaOptTooDeep,
    /// A macro was invoked with a number of arguments its definition does not allow.
    ArgumentCount { line: u32, expected: u32, got: u32 },
    /// An argument list was not closed within the input.
    UnterminatedArguments { line: u32 },
    /// Two tokens pasted together do not form one preprocessing token.
    InvalidPaste { line: u32 },
    /// `#` or `##` is used in a replacement list in a way the language does not
    /// allow, or a builtin's operand is missing.
    InvalidBody { line: u32 },
    /// The context's storage is full.
    OutOfTokens,
    /// A directive could not be read: a `#define` without a name or with a parameter
    /// list that is not well formed, or a builtin without its operand.
    MalformedDirective { line: u32 },
    /// A controlling expression is not a valid integer constant expression.
    InvalidExpression { line: u32 },
    /// A controlling expression divides by zero in a branch that is evaluated.
    DivisionByZero { line: u32 },
    /// A controlling expression is nested more than [`super::expr::MAX_EXPR_DEPTH`]
    /// deep.
    ExpressionTooDeep { line: u32 },
    /// A controlling expression contains a floating constant.
    FloatingConstant { line: u32 },
    /// A conditional directive structure is not well formed: `#elif`, `#else` or
    /// `#endif` without `#if`, two `#else`, or an `#if` left open at the end of the
    /// file (then the line is the `#if`'s).
    ConditionalStructure { line: u32 },
    /// An `#error` directive in an active region.
    ErrorDirective { line: u32 },
    /// An included file was not found; the host names it in its diagnostic.
    MissingHeader { line: u32 },
    /// More files than a token's `file` can tell apart.
    TooManyFiles,
    /// `#include` nested more than 200 deep.
    IncludeTooDeep { line: u32 },
    /// A directive the language does not define, in an active region.
    UnknownDirective { line: u32 },
}

/// The hash that names a macro: the same arithmetic on every platform, with a final
/// avalanche so that the low bits can index a table.
impl PpError {
    /// The error's kind as a code, and the line it names, zero for one that names
    /// none; a device worker reports both for the host to rebuild the error.
    pub const fn parts(self) -> (u8, u32) {
        match self {
            Self::ExpansionTooDeep => (0, 0),
            Self::ArgumentsTooDeep => (1, 0),
            Self::VaOptTooDeep => (2, 0),
            Self::ArgumentCount { line, .. } => (3, line),
            Self::UnterminatedArguments { line } => (4, line),
            Self::InvalidPaste { line } => (5, line),
            Self::InvalidBody { line } => (6, line),
            Self::OutOfTokens => (7, 0),
            Self::MalformedDirective { line } => (8, line),
            Self::InvalidExpression { line } => (9, line),
            Self::DivisionByZero { line } => (10, line),
            Self::ExpressionTooDeep { line } => (11, line),
            Self::FloatingConstant { line } => (12, line),
            Self::ConditionalStructure { line } => (13, line),
            Self::ErrorDirective { line } => (14, line),
            Self::MissingHeader { line } => (15, line),
            Self::TooManyFiles => (16, 0),
            Self::IncludeTooDeep { line } => (17, line),
            Self::UnknownDirective { line } => (18, line),
        }
    }

    /// The error a worker reported by kind and line. `ArgumentCount` loses its
    /// counts, which only the host's walk reports in full.
    pub const fn from_parts(code: u8, line: u32) -> Option<Self> {
        Some(match code {
            0 => Self::ExpansionTooDeep,
            1 => Self::ArgumentsTooDeep,
            2 => Self::VaOptTooDeep,
            3 => Self::ArgumentCount { line, expected: 0, got: 0 },
            4 => Self::UnterminatedArguments { line },
            5 => Self::InvalidPaste { line },
            6 => Self::InvalidBody { line },
            7 => Self::OutOfTokens,
            8 => Self::MalformedDirective { line },
            9 => Self::InvalidExpression { line },
            10 => Self::DivisionByZero { line },
            11 => Self::ExpressionTooDeep { line },
            12 => Self::FloatingConstant { line },
            13 => Self::ConditionalStructure { line },
            14 => Self::ErrorDirective { line },
            15 => Self::MissingHeader { line },
            16 => Self::TooManyFiles,
            17 => Self::IncludeTooDeep { line },
            18 => Self::UnknownDirective { line },
            _ => return None,
        })
    }
}

pub const fn name_hash(bytes: &[u8]) -> u64 {
    let mut hasher = NameHasher::new();
    let mut index = 0;
    while index < bytes.len() {
        hasher.push(bytes[index]);
        index += 1;
    }
    hasher.finish()
}

/// [`name_hash`] one byte at a time, for a spelling read from memory the caller
/// cannot slice, such as a token's bytes on the device.
#[derive(Clone, Copy)]
pub struct NameHasher {
    hash: u64,
}

impl Default for NameHasher {
    fn default() -> Self {
        NameHasher::new()
    }
}

impl NameHasher {
    pub const fn new() -> Self {
        NameHasher { hash: 0xcbf2_9ce4_8422_2325 }
    }

    pub const fn push(&mut self, byte: u8) {
        self.hash ^= byte as u64;
        self.hash = self.hash.wrapping_mul(0x0000_0100_0000_01b3);
    }

    pub const fn finish(self) -> u64 {
        let mut mixed = self.hash ^ (self.hash >> 33);
        mixed = mixed.wrapping_mul(0xff51_afd7_ed55_8ccd);
        mixed ^= mixed >> 33;
        mixed = mixed.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        mixed ^ (mixed >> 33)
    }
}

/// The name of the parameter that holds `...` arguments.
pub const VA_ARGS: &str = "__VA_ARGS__";
const VA_ARGS_HASH: u64 = name_hash(b"__VA_ARGS__");
const VA_OPT: u64 = name_hash(b"__VA_OPT__");

/// Storage, macro table and byte access of one expansion.
pub trait Context {
    /// The clock the context's operations are timed with, for timing the engine's
    /// own work between them; zero where nothing is timed.
    fn now(&self) -> u64 {
        0
    }
    /// Adds `ticks` to the account of the engine's phase `phase`, one of
    /// [`super::worker::OP_SCAN`] and [`super::worker::OP_STEP`]; nothing where
    /// nothing is timed.
    fn phase(&mut self, _phase: usize, _ticks: u64) {}
    /// Token `index` of the input stream; beyond its end, a token that matches
    /// nothing ([`super::expr::END`]).
    fn input(&mut self, index: u32) -> PpToken;
    /// Appends to the storage of work in progress: arguments as written and
    /// replacement lists under construction.
    fn push(&mut self, token: PpToken) -> Result<(), PpError>;
    /// Token `index` of the work storage.
    fn generated(&self, index: u32) -> PpToken;
    /// Replaces token `index` of the work storage.
    fn replace(&mut self, index: u32, token: PpToken);
    fn generated_len(&self) -> u32;
    /// Appends to the result of the expansion, or to the results of the argument
    /// expansion in progress. The two are kept apart so that a nested run's result
    /// can be told from its work.
    fn emit(&mut self, token: PpToken, argument: bool) -> Result<(), PpError>;
    /// The number of results of argument expansions held so far. They form a stack:
    /// only the run expanding an argument last appends, and its results are dropped
    /// once they have been taken.
    fn arguments_len(&self) -> u32;
    /// Result `index` of the argument expansions.
    fn argument(&self, index: u32) -> PpToken;
    /// Forgets the results from `len` on.
    fn truncate_arguments(&mut self, len: u32);
    /// Forgets the work storage from `len` on: what a nested run left there, which
    /// ended.
    fn truncate_work(&mut self, len: u32);
    /// Stores the bounds of one invocation's arguments, where argument `i` is the
    /// work storage from bound `i` to bound `i + 1`, and returns where they start.
    /// A substitution's nested ones end before it does, so the bounds end as a stack.
    fn store_bounds(&mut self, bounds: &[u32]) -> Result<u32, PpError>;
    /// Bound `index` of the bounds stored at `start`.
    fn bound(&self, start: u32, index: u32) -> u32;
    /// Forgets the bounds stored from `start` on, of a substitution that ended.
    fn drop_bounds(&mut self, start: u32);
    /// The [`name_hash`] of the token's spelling, without spliced line endings.
    fn name_of(&mut self, token: PpToken) -> u64;
    /// Whether two tokens are spelled the same.
    fn same_spelling(&mut self, a: PpToken, b: PpToken) -> bool;
    /// The hash of the name of parameter `index` of a macro's parameter list, as
    /// [`Self::name_of`] computes it. A context may compute a parameter's hash once,
    /// when it stores the list.
    fn parameter_hash(&mut self, parameters: TokenList, index: u32) -> u64;
    /// One token spelled as `left` followed by `right`, placed at `left`; an error
    /// when that spelling is not one preprocessing token.
    fn paste(&mut self, left: PpToken, right: PpToken) -> Result<PpToken, PpError>;
    /// A string literal holding the tokens' spellings separated by single spaces,
    /// placed at `at`.
    fn stringize(&mut self, tokens: TokenList, at: PpToken) -> Result<PpToken, PpError>;
    /// The macro named `name` at the position being expanded.
    fn lookup(&mut self, name: u64) -> Option<Macro>;
    /// The hide set `parent` plus `name`.
    fn hide_add(&mut self, parent: u32, name: u64) -> Result<u32, PpError>;
    fn hide_has(&self, hide: u32, name: u64) -> bool;
    /// The names that both sets hold.
    fn hide_intersect(&mut self, a: u32, b: u32) -> Result<u32, PpError>;
    /// The names of both sets.
    fn hide_union(&mut self, a: u32, b: u32) -> Result<u32, PpError>;
    /// The builtin's value as one token, for the invocation at `at`. `operand` holds
    /// the tokens between the builtin's parentheses, unexpanded, when it takes one.
    fn builtin(&mut self, builtin: Builtin, operand: Option<TokenList>, at: PpToken) -> Result<PpToken, PpError>;
    /// A number token with the decimal spelling of `value`, placed at `at`.
    fn number(&mut self, value: u64, at: PpToken) -> Result<PpToken, PpError>;
}

#[derive(Debug, Clone, Copy)]
struct Frame {
    list: TokenList,
    next: u32,
}

/// What a step of a substitution did: how it goes on, the token after the one it
/// handled when the substitution is to read it next (with its index in the
/// replacement list), and the state it leaves the substitution in.
struct Step {
    flow: Flow,
    ahead: Option<(u32, PpToken)>,
    hot: Hot,
}

/// A substitution's reading position in its replacement list, with the end of the
/// innermost `__VA_OPT__` group it is inside (the whole list when none).
#[derive(Debug, Clone, Copy)]
struct Cursor {
    next: u32,
    group_end: u32,
}

/// The state of a substitution that every step reads. It passes through the steps
/// by value, so that on a GPU it lives in registers: through a reference into the
/// engine's storage, each of its fields was a load from memory at every step.
#[derive(Debug, Clone, Copy)]
struct Hot {
    /// The line of the invocation, which the tokens of the result carry.
    line: u32,
    /// The macro's replacement list and its parameters; whether it takes an argument
    /// list, and which parameter holds the variable arguments.
    body: TokenList,
    parameters: TokenList,
    function_like: bool,
    variadic: Option<u32>,
    /// Where the replacement list is being read, and where the innermost open
    /// `__VA_OPT__` group ends; and how many groups are open.
    cursor: Cursor,
    group_count: u32,
    /// Where the bounds of the arguments are stored in the context: argument `i` is
    /// the generated storage from bound `i` to bound `i + 1` there.
    bounds: u32,
    /// The call left out the variable arguments of a variadic macro. They are then
    /// an empty argument, as one the call supplied empty, except that `, ## args`
    /// drops its comma only for the former.
    variadic_absent: bool,
    out_start: u32,
    hide: u32,
    /// The parameter whose argument a nested run is expanding.
    expanding: u32,
}

impl Hot {
    /// The same state at another reading position.
    fn at(self, cursor: Cursor) -> Self {
        Self { cursor, ..self }
    }
}

/// A replacement list while it is being substituted: the state every step reads,
/// and what a step reads only now and then.
#[derive(Debug, Clone, Copy)]
struct Subst {
    hot: Hot,
    /// The end of the part of the replacement list being read and where to continue
    /// after it: one entry per `__VA_OPT__` group that is open, the whole list at the
    /// bottom. Read when a step leaves a group.
    groups: [(u32, u32); MAX_VA_OPT + 1],
    /// While a nested run expands an argument: the end of the output before it in
    /// the work storage, and where its results begin.
    pending: Option<(u32, u32)>,
}

#[derive(Debug, Clone, Copy)]
struct Run {
    /// Where the run's frames begin in the engine's one frame stack.
    frame_base: usize,
    subst: Option<Subst>,
    /// The run writes the result of the expansion; the others write the storage.
    is_main: bool,
}

/// What a step of a substitution did.
enum Flow {
    Continue,
    Finished,
    /// An argument is to be expanded in a run of its own: the end of the output so
    /// far, and where the run's results begin.
    Nested(u32, u32),
}

/// One expansion over a context.
pub struct Expander<C: Context> {
    context: C,
    /// The frames of every run, the bottom run's first: a run's frames lie above
    /// the frames of the run that started it, and are dropped when it ends. Written
    /// when pushed; the entries below the count are the ones written.
    frames: [MaybeUninit<Frame>; MAX_FRAMES],
    frame_count: usize,
    runs: [MaybeUninit<Run>; MAX_RUNS],
    run_count: usize,
    /// Where a worker's range of the input ends: source tokens from here on are not
    /// read, except as part of an invocation that began before it. `None` reads to
    /// the end of the input.
    source_limit: Option<u32>,
    /// Whether an invocation's parentheses or operand are being read: then the
    /// source is read wherever the invocation leads, past the limit too.
    collecting: bool,
}

impl<C: Context> Expander<C> {
    pub fn new(context: C) -> Self {
        Self {
            context,
            // Nothing below the counts is read before it is written: on a GPU the
            // zeroing of these arrays cost each worker more than its small tasks.
            frames: [const { MaybeUninit::uninit() }; MAX_FRAMES],
            frame_count: 0,
            runs: [const { MaybeUninit::uninit() }; MAX_RUNS],
            run_count: 0,
            source_limit: None,
            collecting: false,
        }
    }

    /// Expands the input tokens `start..end`, stopping before `limit` unless an
    /// invocation carries the reading past it. Returns how far the input was read:
    /// one past the last input token consumed, which may lie past `limit`.
    ///
    /// A worker expanding a range of a longer input calls this with its range's end
    /// as `limit` and the input's end as `end`; the worker for the next range then
    /// starts at the returned position.
    pub fn expand_range(&mut self, start: u32, limit: u32, end: u32) -> Result<u32, PpError> {
        self.source_limit = Some(limit);
        self.expand(TokenList::Input { start, end })?;
        Ok(self.frame(0).next + start)
    }

    pub fn context(&self) -> &C {
        &self.context
    }

    /// The frame at `at`, which was pushed.
    #[inline(always)]
    fn frame(&self, at: usize) -> &Frame {
        unsafe { self.frames[at].assume_init_ref() }
    }

    /// The frame at `at`, which was pushed.
    #[inline(always)]
    fn frame_mut(&mut self, at: usize) -> &mut Frame {
        unsafe { self.frames[at].assume_init_mut() }
    }

    /// The run at `at`, which was started.
    #[inline(always)]
    fn run(&self, at: usize) -> &Run {
        unsafe { self.runs[at].assume_init_ref() }
    }

    /// The run at `at`, which was started.
    #[inline(always)]
    fn run_mut(&mut self, at: usize) -> &mut Run {
        unsafe { self.runs[at].assume_init_mut() }
    }

    pub fn into_context(self) -> C {
        self.context
    }

    /// Expands the tokens of `input` completely. Every token of the result went to
    /// [`Context::emit`].
    pub fn expand(&mut self, input: TokenList) -> Result<(), PpError> {
        self.frames[0].write(Frame { list: input, next: 0 });
        self.frame_count = 1;
        self.runs[0].write(Run { frame_base: 0, subst: None, is_main: true });
        self.run_count = 1;
        while self.run_count > 0 {
            let top = self.run_count - 1;
            let started = self.context.now();
            if self.run(top).subst.is_some() {
                self.substitute(top)?;
                self.context.phase(OP_STEP, self.context.now().saturating_sub(started));
            } else {
                let more = self.scan(top)?;
                self.context.phase(OP_SCAN, self.context.now().saturating_sub(started));
                if !more {
                    self.frame_count = self.run(top).frame_base;
                    self.run_count -= 1;
                }
            }
        }
        Ok(())
    }

    /// Consumes the next token of run `run`: the first token of its topmost frame
    /// that has one. Frames without tokens left are dropped.
    fn next_token(&mut self, run: usize) -> Result<Option<PpToken>, PpError> {
        let base = self.run(run).frame_base;
        while self.frame_count > base {
            let top = self.frame_count - 1;
            let (list, next) = (self.frame(top).list, self.frame(top).next);
            if next < list.len() {
                if self.past_limit(list, next) {
                    return Ok(None);
                }
                self.frame_mut(top).next += 1;
                return Ok(Some(token(&mut self.context, list, next)));
            }
            self.frame_count -= 1;
        }
        Ok(None)
    }

    /// Whether input token `index` of `list` lies at the limit and no invocation is
    /// being read.
    fn past_limit(&self, list: TokenList, index: u32) -> bool {
        match (list, self.source_limit) {
            (TokenList::Input { start, .. }, Some(limit)) => !self.collecting && start + index >= limit,
            _ => false,
        }
    }

    /// The token [`Self::next_token`] would return next, left in place.
    fn peek_token(&mut self, run: usize) -> Result<Option<PpToken>, PpError> {
        for frame in self.frames[self.run(run).frame_base..self.frame_count].iter().rev() {
            let frame = unsafe { frame.assume_init_ref() };
            if frame.next < frame.list.len() {
                let (list, index) = (frame.list, frame.next);
                return Ok(if self.past_limit(list, index) {
                    None
                } else {
                    Some(token(&mut self.context, list, index))
                });
            }
        }
        Ok(None)
    }

    /// Pushes a frame onto the stack; the frames above `run`'s base belong to it,
    /// so this is valid for the top run only.
    fn push_frame(&mut self, run: usize, list: TokenList) -> Result<(), PpError> {
        debug_assert_eq!(run + 1, self.run_count, "only the top run pushes frames");
        if self.frame_count == MAX_FRAMES {
            return Err(PpError::ExpansionTooDeep);
        }
        self.frames[self.frame_count].write(Frame { list, next: 0 });
        self.frame_count += 1;
        Ok(())
    }

    /// Sends a token on: to the result of the expansion from the main run, to the
    /// results of the argument expansion from any other.
    fn output(&mut self, token: PpToken, run: usize) -> Result<bool, PpError> {
        self.context.emit(token, !self.run(run).is_main)?;
        Ok(true)
    }

    /// Handles the tokens of run `run` until a substitution starts in it, or it has
    /// no tokens left, which ends it. The top frame's position stays in hand while
    /// its tokens are read one after another: the frames lie in memory, which on a
    /// GPU is far from the processor.
    fn scan(&mut self, run: usize) -> Result<bool, PpError> {
        let (base, argument) = (self.run(run).frame_base, !self.run(run).is_main);
        while self.frame_count > base {
            let top = self.frame_count - 1;
            let (list, mut next) = (self.frame(top).list, self.frame(top).next);
            while next < list.len() && !self.past_limit(list, next) {
                next += 1;
                let token = token(&mut self.context, list, next - 1);
                let name = if token.is_name() { Some(self.context.name_of(token)) } else { None };
                let macro_ = match name {
                    Some(name) if !self.context.hide_has(token.hide, name) => self.context.lookup(name),
                    _ => None,
                };
                let Some(macro_) = macro_ else {
                    self.context.emit(token, argument)?;
                    continue;
                };
                // The token begins something, and the reading that follows may
                // leave this frame: its position is stored for it.
                self.frame_mut(top).next = next;
                let started = self.context.now();
                let begun = self.begin(run, token, name.unwrap_or(0), macro_);
                self.context.phase(OP_BEGIN, self.context.now().saturating_sub(started));
                return begun;
            }
            self.frame_mut(top).next = next;
            if next < list.len() {
                // The worker's range ends here.
                return Ok(false);
            }
            self.frame_count -= 1;
        }
        Ok(false)
    }

    /// Starts what `token`, the name of `macro_`, begins: a builtin's value, an
    /// object-like macro's replacement, or a function-like macro's invocation when
    /// its name is followed by `(`. Returns `false` when the run ended meanwhile.
    fn begin(&mut self, run: usize, token: PpToken, name: u64, macro_: Macro) -> Result<bool, PpError> {
        if let Some(builtin) = macro_.builtin {
            let operand = if builtin.takes_operand() {
                self.collecting = true;
                let started = self.context.now();
                let operand = self.operand(run, token)?;
                self.context.phase(OP_COLLECT, self.context.now().saturating_sub(started));
                Some(operand)
            } else {
                None
            };
            self.collecting = false;
            let value = self.context.builtin(builtin, operand, token)?;
            let hide = self.context.hide_add(token.hide, name)?;
            let start = self.context.generated_len();
            self.context.push(value.with_hide(hide))?;
            // The value is rescanned like any other replacement.
            self.push_frame(run, TokenList::Generated { start, end: start + 1 })?;
            return Ok(true);
        }
        if !macro_.function_like {
            let hide = self.context.hide_add(token.hide, name)?;
            return self.start_subst(run, macro_, &mut [0; 2], 0, hide, token.line);
        }
        // A function-like macro is invoked only where its name is followed by `(`.
        // The name may be the last token read before a worker's limit, and its
        // argument list the first after it: the reading is part of the invocation.
        self.collecting = true;
        let invoked = matches!(self.peek_token(run)?, Some(paren) if paren.is(TokenKind::LParen));
        if !invoked {
            self.collecting = false;
            return self.output(token, run);
        }
        let started = self.context.now();
        let mut arguments = self.collect_arguments(run, macro_, token)?;
        self.context.phase(OP_COLLECT, self.context.now().saturating_sub(started));
        self.collecting = false;
        let hide = self.context.hide_intersect(token.hide, arguments.closing.hide)?;
        let hide = self.context.hide_add(hide, name)?;
        self.start_subst(run, macro_, &mut arguments.bounds, arguments.count, hide, token.line)
    }

    /// Reads the arguments of an invocation through its closing parenthesis. The
    /// tokens of each argument are copied to the storage as one run: argument `i`
    /// is the storage from `bounds[i]` to `bounds[i + 1]`. The variable arguments of
    /// a variadic macro form one argument, the separating commas included. `f()`
    /// reads one empty argument.
    /// Paths that are warm on a host, where every access is a cache hit, and cold on a
    /// GPU, where their locals would hold registers from the hot path all the while.
    #[cfg_attr(feature = "device", inline(never))]
    fn collect_arguments(&mut self, run: usize, macro_: Macro, opening: PpToken) -> Result<Arguments, PpError> {
        let named = macro_.named_parameters();
        // From the variadic parameter on, commas separate no arguments: they are
        // part of the variable arguments.
        let variadic_from = macro_.variadic;
        let mut arguments = Arguments { bounds: [0; MAX_PARAMS + 2], count: 1, closing: opening };
        self.next_token(run)?; // the opening parenthesis
        arguments.bounds[0] = self.context.generated_len();
        let mut depth = 1u32;
        loop {
            let Some(token) = self.next_token(run)? else {
                return Err(PpError::UnterminatedArguments { line: opening.line });
            };
            if token.is(TokenKind::LParen) {
                depth += 1;
            } else if token.is(TokenKind::RParen) {
                depth -= 1;
                if depth == 0 {
                    arguments.closing = token;
                    arguments.bounds[arguments.count as usize] = self.context.generated_len();
                    if named == 0
                        && variadic_from.is_none()
                        && arguments.count == 1
                        && arguments.bounds[0] == arguments.bounds[1]
                    {
                        arguments.count = 0;
                    }
                    return Ok(arguments);
                }
            } else if token.is(TokenKind::Comma)
                && depth == 1
                && !variadic_from.is_some_and(|from| arguments.count > from)
            {
                arguments.count += 1;
                if arguments.count as usize > MAX_PARAMS {
                    return Err(PpError::ArgumentCount {
                        line: opening.line,
                        expected: MAX_PARAMS as u32,
                        got: arguments.count,
                    });
                }
                arguments.bounds[arguments.count as usize - 1] = self.context.generated_len();
                continue;
            }
            self.context.push(token)?;
        }
    }

    /// Reads the tokens between the parentheses that follow a builtin's name, copied
    /// unexpanded to the storage.
    /// Paths that are warm on a host, where every access is a cache hit, and cold on a
    /// GPU, where their locals would hold registers from the hot path all the while.
    #[cfg_attr(feature = "device", inline(never))]
    fn operand(&mut self, run: usize, name: PpToken) -> Result<TokenList, PpError> {
        match self.next_token(run)? {
            Some(token) if token.is(TokenKind::LParen) => {}
            _ => return Err(PpError::InvalidBody { line: name.line }),
        }
        let start = self.context.generated_len();
        let mut depth = 1u32;
        loop {
            let Some(token) = self.next_token(run)? else {
                return Err(PpError::UnterminatedArguments { line: name.line });
            };
            if token.is(TokenKind::LParen) {
                depth += 1;
            } else if token.is(TokenKind::RParen) {
                depth -= 1;
                if depth == 0 {
                    return Ok(TokenList::Generated { start, end: self.context.generated_len() });
                }
            }
            self.context.push(token)?;
        }
    }

    /// Paths that are warm on a host, where every access is a cache hit, and cold on a
    /// GPU, where their locals would hold registers from the hot path all the while.
    #[cfg_attr(feature = "device", inline(never))]
    fn start_subst(
        &mut self,
        run: usize,
        mut macro_: Macro,
        bounds: &mut [u32],
        count: u32,
        hide: u32,
        line: u32,
    ) -> Result<bool, PpError> {
        let named = macro_.named_parameters();
        macro_.invoked_at = line;
        let absent = match macro_.variadic {
            Some(variadic) => {
                // `...` names no parameter. A GNU named one (`args...`) is the last
                // parameter, and a call may leave it out.
                let may_be_absent = variadic < named;
                let required = named - u32::from(may_be_absent);
                if count < required || count > named + 1 {
                    return Err(PpError::ArgumentCount { line: macro_.name.line, expected: required, got: count });
                }
                if count < named + 1 {
                    // The variable argument ends where the last one collected does,
                    // so that the body sees an empty one for those left out.
                    bounds[variadic as usize + 1] = bounds[count as usize];
                }
                count == required
            }
            None => {
                if count != named {
                    return Err(PpError::ArgumentCount { line: macro_.name.line, expected: named, got: count });
                }
                false
            }
        };
        // The bounds the body reads: those of the arguments collected, and the
        // variable argument's end.
        let last = (count as usize).max(macro_.variadic.map_or(0, |variadic| variadic as usize + 1));
        let stored = self.context.store_bounds(&bounds[..=last])?;
        self.run_mut(run).subst =
            Some(Subst::new(macro_.invoked_at, macro_, stored, absent, hide, self.context.generated_len()));
        Ok(true)
    }

    /// Advances the substitution of run `run` until it is complete or it has started
    /// a nested run. The substitution's state is taken out of `runs` for the while:
    /// every step reads and writes it, and in place it sat in memory far from the
    /// processor, as on a GPU. It returns to `runs` when the substitution pauses.
    fn substitute(&mut self, run: usize) -> Result<(), PpError> {
        let Self { context, runs, frames, frame_count, run_count, .. } = self;
        // The run `run` and the frames below the count were written; see the fields.
        let Some(mut subst) = unsafe { runs[run].assume_init_mut() }.subst.take() else {
            return Ok(());
        };
        if let Some((own_end, results)) = subst.pending {
            // A nested run has expanded an argument. Its work lies after the output
            // so far in the work storage and is dropped, now that the run has ended;
            // the argument's results follow the output, and the whole output is one
            // run again, which the pasting and the final hide set both rely on.
            context.truncate_work(own_end);
            for index in results..context.arguments_len() {
                let token = context.argument(index);
                Self::push_settled(context, subst.hot, token)?;
            }
            context.truncate_arguments(results);
            subst.pending = None;
        }
        // A token of the replacement list read ahead of the substitution's position,
        // and its index there.
        let mut ahead: Option<(u32, PpToken)> = None;
        let mut hot = subst.hot;
        loop {
            let index = hot.cursor.next;
            let current = match ahead {
                Some((at, token)) if at == index => token,
                _ => token(context, hot.body, index),
            };
            let step = Self::step(context, hot, &mut subst.groups, index, current)?;
            match step.flow {
                Flow::Continue => {
                    hot = step.hot;
                    ahead = step.ahead;
                }
                Flow::Finished => {
                    let result = TokenList::Generated { start: hot.out_start, end: context.generated_len() };
                    context.drop_bounds(hot.bounds);
                    unsafe { runs[run].assume_init_mut() }.subst = None;
                    if *frame_count == MAX_FRAMES {
                        return Err(PpError::ExpansionTooDeep);
                    }
                    frames[*frame_count].write(Frame { list: result, next: 0 });
                    *frame_count += 1;
                    return Ok(());
                }
                Flow::Nested(own_end, results) => {
                    subst.pending = Some((own_end, results));
                    subst.hot = step.hot;
                    let nested_list = argument(context, step.hot, step.hot.expanding);
                    let nested = *run_count;
                    if nested == MAX_RUNS {
                        return Err(PpError::ArgumentsTooDeep);
                    }
                    if *frame_count == MAX_FRAMES {
                        return Err(PpError::ExpansionTooDeep);
                    }
                    frames[*frame_count].write(Frame { list: nested_list, next: 0 });
                    *frame_count += 1;
                    *run_count += 1;
                    runs[nested].write(Run { frame_base: *frame_count - 1, subst: None, is_main: false });
                    unsafe { runs[run].assume_init_mut() }.subst = Some(subst);
                    return Ok(());
                }
            }
        }
    }

    /// Handles the token at index `at` of the replacement list, `current` unless
    /// leaving a finished `__VA_OPT__` group moves the position on. Returns what the
    /// step did, and, with its index, the token after the one it handled when the
    /// substitution is to read it next, so that the caller need not read it again.
    fn step(
        context: &mut C,
        mut hot: Hot,
        groups: &mut [(u32, u32); MAX_VA_OPT + 1],
        at: u32,
        current: PpToken,
    ) -> Result<Step, PpError> {
        let mut cursor = hot.cursor;
        // Leaving `__VA_OPT__` groups whose tokens are all read.
        while hot.group_count > 1 && cursor.next >= cursor.group_end {
            let (_, resume) = groups[hot.group_count as usize - 1];
            hot.group_count -= 1;
            cursor.next = resume;
            cursor.group_end = groups[hot.group_count as usize - 1].0;
        }
        let body = hot.body;
        let current = if cursor.next == at { current } else { token(context, body, cursor.next) };
        if cursor.next >= body.len() {
            return Ok(Step { flow: Flow::Finished, ahead: None, hot: hot.at(cursor) });
        }
        cursor.next += 1;
        let after_index = cursor.next;
        let after = if after_index < body.len() { Some(token(context, body, after_index)) } else { None };
        // A name's hash tells a parameter, `__VA_OPT__` and other names apart.
        let hash = if current.is_name() { Some(context.name_of(current)) } else { None };
        let parameter = hash.and_then(|hash| Self::parameter_of(context, hot, current, hash));

        if current.is(TokenKind::HashHash) {
            let Some(right) = after else { return Err(PpError::InvalidBody { line: current.line }) };
            cursor.next += 1;
            let right_parameter = if right.is_name() {
                let hash = context.name_of(right);
                Self::parameter_of(context, hot, right, hash)
            } else {
                None
            };
            return match right_parameter {
                Some(parameter) if argument(context, hot, parameter).is_empty() => {
                    Ok(Step { flow: Flow::Continue, ahead: None, hot: hot.at(cursor) })
                }
                Some(parameter) => Self::glue(context, hot, argument(context, hot, parameter)).map(|flow| Step {
                    flow,
                    ahead: None,
                    hot: hot.at(cursor),
                }),
                None => Self::paste_onto_last(context, hot, right).map(|_| Step {
                    flow: Flow::Continue,
                    ahead: None,
                    hot: hot.at(cursor),
                }),
            };
        }
        if current.is(TokenKind::Hash) && hot.function_like {
            let Some(after) = after else { return Err(PpError::InvalidBody { line: current.line }) };
            if !after.is_name() {
                return Err(PpError::InvalidBody { line: current.line });
            }
            let hash = context.name_of(after);
            let parameter =
                Self::parameter_of(context, hot, after, hash).ok_or(PpError::InvalidBody { line: current.line })?;
            cursor.next += 1;
            let string = context.stringize(argument(context, hot, parameter), current)?;
            Self::push_settled(context, hot, string)?;
            return Ok(Step { flow: Flow::Continue, ahead: None, hot: hot.at(cursor) });
        }
        if let Some(parameter) = parameter {
            let list = argument(context, hot, parameter);
            if after.is_some_and(|after| after.is(TokenKind::HashHash)) {
                // Pasting uses the argument as written.
                return Self::copy(context, hot, list).map(|flow| Step { flow, ahead: None, hot: hot.at(cursor) });
            }
            if list.is_empty() {
                return Ok(Step {
                    flow: Flow::Continue,
                    ahead: after.map(|token| (after_index, token)),
                    hot: hot.at(cursor),
                });
            }
            // The argument is expanded on its own before it is substituted.
            hot.expanding = parameter;
            let (own_end, results) = (context.generated_len(), context.arguments_len());
            return Ok(Step { flow: Flow::Nested(own_end, results), ahead: None, hot: hot.at(cursor) });
        }
        if current.is(TokenKind::Comma) && after.is_some_and(|after| after.is(TokenKind::HashHash)) {
            // GNU: `, ## __VA_ARGS__` drops the comma when the call left out the
            // variable arguments, and otherwise keeps the comma and the arguments
            // apart; an empty argument supplied keeps its comma.
            if let Some(variadic) = hot.variadic
                && cursor.next + 1 < body.len()
            {
                let following = token(context, body, cursor.next + 1);
                let names_variadic = following.is_name() && {
                    let hash = context.name_of(following);
                    Self::parameter_of(context, hot, following, hash) == Some(variadic)
                };
                if names_variadic {
                    cursor.next += 1; // the `##`
                    if hot.variadic_absent {
                        return Ok(Step { flow: Flow::Continue, ahead: None, hot: hot.at(cursor) }); // and the comma is not emitted
                    }
                }
            }
        }
        // `__VA_OPT__` is a keyword in a variadic macro's replacement list only: a
        // decoder rejects it elsewhere, where it is an ordinary identifier.
        if hash == Some(VA_OPT) && hot.variadic.is_some() {
            let variadic = hot.variadic.unwrap_or(0);
            let Some(after) = after else { return Err(PpError::InvalidBody { line: hot.line }) };
            if !after.is(TokenKind::LParen) {
                return Err(PpError::InvalidBody { line: hot.line });
            }
            let close = matching_paren(|index| token(context, body, index), cursor.next, body.len())
                .ok_or(PpError::InvalidBody { line: hot.line })?;
            if !argument(context, hot, variadic).is_empty() {
                if hot.group_count == MAX_VA_OPT as u32 + 1 {
                    return Err(PpError::VaOptTooDeep);
                }
                groups[hot.group_count as usize] = (close, close + 1);
                hot.group_count += 1;
                cursor.next += 1; // into the group
                cursor.group_end = close;
            } else {
                cursor.next = close + 1;
            }
            return Ok(Step { flow: Flow::Continue, ahead: None, hot: hot.at(cursor) });
        }
        Self::push_settled(context, hot, current)?;
        // The token after this one is read next, unless the step moved past it.
        Ok(Step {
            flow: Flow::Continue,
            ahead: after.filter(|_| cursor.next == after_index).map(|token| (after_index, token)),
            hot: hot.at(cursor),
        })
    }

    /// The parameter a token of the replacement list names, when it names one. A
    /// parameter whose name hashes to something other than the token's `hash` is not
    /// it; one whose hash matches is compared by spelling.
    fn parameter_of(context: &mut C, hot: Hot, name: PpToken, hash: u64) -> Option<u32> {
        for index in 0..hot.parameters.len() {
            if context.parameter_hash(hot.parameters, index) == hash {
                let parameter = token(context, hot.parameters, index);
                if context.same_spelling(name, parameter) {
                    return Some(index);
                }
            }
        }
        let variadic = hot.variadic?;
        (variadic == hot.parameters.len() && hash == VA_ARGS_HASH).then_some(variadic)
    }

    fn copy(context: &mut C, hot: Hot, tokens: TokenList) -> Result<Flow, PpError> {
        for index in 0..tokens.len() {
            let token = token(context, tokens, index);
            Self::push_settled(context, hot, token)?;
        }
        Ok(Flow::Continue)
    }

    /// Pastes the first token of `argument` onto the last token of the substitution's
    /// output and appends the rest of the argument.
    /// Paths that are warm on a host, where every access is a cache hit, and cold on a
    /// GPU, where their locals would hold registers from the hot path all the while.
    #[cfg_attr(feature = "device", inline(never))]
    fn glue(context: &mut C, hot: Hot, argument: TokenList) -> Result<Flow, PpError> {
        let mut index = 1u32;
        let first = token(context, argument, 0);
        Self::paste_onto_last(context, hot, first)?;
        while index < argument.len() {
            let token = token(context, argument, index);
            Self::push_settled(context, hot, token)?;
            index += 1;
        }
        Ok(Flow::Continue)
    }

    /// Paths that are warm on a host, where every access is a cache hit, and cold on a
    /// GPU, where their locals would hold registers from the hot path all the while.
    #[cfg_attr(feature = "device", inline(never))]
    fn paste_onto_last(context: &mut C, hot: Hot, right: PpToken) -> Result<(), PpError> {
        let last = context.generated_len();
        if last <= hot.out_start {
            // Nothing has been output yet: the right operand stands alone.
            return Self::push_settled(context, hot, right);
        }
        let left = context.generated(last - 1);
        // The error names the invocation, not the definition the tokens came from.
        let pasted = context.paste(left, right).map_err(|error| match error {
            PpError::InvalidPaste { .. } => PpError::InvalidPaste { line: hot.line },
            error => error,
        })?;
        let pasted = PpToken { line: hot.line, ..pasted };
        let hide = match (left.hide, right.hide) {
            (NO_HIDE, hide) | (hide, NO_HIDE) => hide,
            _ => context.hide_intersect(left.hide, right.hide)?,
        };
        let settled = Self::settle(context, hot, pasted.with_hide(hide))?;
        context.replace(last - 1, settled);
        Ok(())
    }

    /// Sends a token into the substitution's output, settled as [`Self::settle`] does.
    fn push_settled(context: &mut C, hot: Hot, token: PpToken) -> Result<(), PpError> {
        let settled = Self::settle(context, hot, token)?;
        context.push(settled)
    }

    /// A token on its way into the substitution's output: it carries the invocation's
    /// line, and the substitution's hide set joined to its own.
    fn settle(context: &mut C, hot: Hot, token: PpToken) -> Result<PpToken, PpError> {
        let merged = if token.hide == NO_HIDE { hot.hide } else { context.hide_union(token.hide, hot.hide)? };
        Ok(PpToken { line: hot.line, ..token.with_hide(merged) })
    }
}

/// The arguments of one invocation.
struct Arguments {
    bounds: [u32; MAX_PARAMS + 2],
    count: u32,
    /// The token that closed the argument list.
    closing: PpToken,
}

impl Subst {
    fn new(line: u32, macro_: Macro, bounds: u32, variadic_absent: bool, hide: u32, out_start: u32) -> Self {
        let end = macro_.body.len();
        let Macro { body, parameters, function_like, variadic, .. } = macro_;
        Self {
            hot: Hot {
                line,
                body,
                parameters,
                function_like,
                variadic,
                cursor: Cursor { next: 0, group_end: end },
                group_count: 1,
                bounds,
                variadic_absent,
                out_start,
                hide,
                expanding: 0,
            },
            groups: [(end, end); MAX_VA_OPT + 1],
            pending: None,
        }
    }
}

/// Token `index` of a list.
fn token<C: Context>(context: &mut C, list: TokenList, index: u32) -> PpToken {
    match list {
        TokenList::Input { start, .. } => context.input(start + index),
        TokenList::Generated { start, .. } => context.generated(start + index),
    }
}

/// Argument `parameter` of a substitution, as written.
fn argument<C: Context>(context: &C, hot: Hot, parameter: u32) -> TokenList {
    TokenList::Generated { start: context.bound(hot.bounds, parameter), end: context.bound(hot.bounds, parameter + 1) }
}

/// The index of the `)` that closes the `(` at `open`, in a list of `len` tokens.
fn matching_paren(mut token: impl FnMut(u32) -> PpToken, open: u32, len: u32) -> Option<u32> {
    let mut depth = 1u32;
    let mut index = open + 1;
    while index < len {
        let kind = token(index).kind;
        if kind == TokenKind::LParen as u16 {
            depth += 1;
        } else if kind == TokenKind::RParen as u16 {
            depth -= 1;
            if depth == 0 {
                return Some(index);
            }
        }
        index += 1;
    }
    None
}

impl<C: Context + ?Sized> Context for &mut C {
    fn now(&self) -> u64 {
        (**self).now()
    }
    fn phase(&mut self, phase: usize, ticks: u64) {
        (**self).phase(phase, ticks)
    }
    fn input(&mut self, index: u32) -> PpToken {
        (**self).input(index)
    }
    fn push(&mut self, token: PpToken) -> Result<(), PpError> {
        (**self).push(token)
    }
    fn generated(&self, index: u32) -> PpToken {
        (**self).generated(index)
    }
    fn replace(&mut self, index: u32, token: PpToken) {
        (**self).replace(index, token)
    }
    fn generated_len(&self) -> u32 {
        (**self).generated_len()
    }
    fn emit(&mut self, token: PpToken, argument: bool) -> Result<(), PpError> {
        (**self).emit(token, argument)
    }
    fn arguments_len(&self) -> u32 {
        (**self).arguments_len()
    }
    fn argument(&self, index: u32) -> PpToken {
        (**self).argument(index)
    }
    fn truncate_arguments(&mut self, len: u32) {
        (**self).truncate_arguments(len)
    }
    fn truncate_work(&mut self, len: u32) {
        (**self).truncate_work(len)
    }
    fn store_bounds(&mut self, bounds: &[u32]) -> Result<u32, PpError> {
        (**self).store_bounds(bounds)
    }
    fn bound(&self, start: u32, index: u32) -> u32 {
        (**self).bound(start, index)
    }
    fn drop_bounds(&mut self, start: u32) {
        (**self).drop_bounds(start)
    }
    fn name_of(&mut self, token: PpToken) -> u64 {
        (**self).name_of(token)
    }
    fn same_spelling(&mut self, a: PpToken, b: PpToken) -> bool {
        (**self).same_spelling(a, b)
    }
    fn parameter_hash(&mut self, parameters: TokenList, index: u32) -> u64 {
        (**self).parameter_hash(parameters, index)
    }
    fn paste(&mut self, left: PpToken, right: PpToken) -> Result<PpToken, PpError> {
        (**self).paste(left, right)
    }
    fn stringize(&mut self, tokens: TokenList, at: PpToken) -> Result<PpToken, PpError> {
        (**self).stringize(tokens, at)
    }
    fn lookup(&mut self, name: u64) -> Option<Macro> {
        (**self).lookup(name)
    }
    fn hide_add(&mut self, parent: u32, name: u64) -> Result<u32, PpError> {
        (**self).hide_add(parent, name)
    }
    fn hide_has(&self, hide: u32, name: u64) -> bool {
        (**self).hide_has(hide, name)
    }
    fn hide_intersect(&mut self, a: u32, b: u32) -> Result<u32, PpError> {
        (**self).hide_intersect(a, b)
    }
    fn hide_union(&mut self, a: u32, b: u32) -> Result<u32, PpError> {
        (**self).hide_union(a, b)
    }
    fn builtin(&mut self, builtin: Builtin, operand: Option<TokenList>, at: PpToken) -> Result<PpToken, PpError> {
        (**self).builtin(builtin, operand, at)
    }
    fn number(&mut self, value: u64, at: PpToken) -> Result<PpToken, PpError> {
        (**self).number(value, at)
    }
}
