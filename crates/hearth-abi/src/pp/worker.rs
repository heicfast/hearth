//! What the expansion workers of pass C read: the unit as the walk left it, and the
//! storage each worker owns. Decision record `docs/adr/0005-preprocessor-structure.md`.

use crate::Token;
use crate::pp::expand::PpToken;

/// A change to the macro table, as the workers read it: the definition in force at a
/// position is the one of the latest event for the name at or before the position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct EventRecord {
    pub name: u64,
    /// The number of segments the walk emitted before the event.
    pub position: u32,
    /// An [`EventKind`] code.
    pub kind: u8,
    pub function_like: u8,
    /// The index of the parameter holding the variable arguments, or
    /// [`crate::pp::directive::VARIADIC_NONE`].
    pub variadic: u8,
    /// A builtin's [`Builtin`] code, for that kind.
    pub builtin: u8,
    /// The token naming the macro: a `#define`'s name among the unit's tokens, a
    /// builtin's name in the shared spellings.
    pub name_token: PpToken,
    /// The parameter names, as token indices (parameter names lie after the unit's
    /// tokens), and the replacement list, as token indices into the unit's tokens.
    pub parameters: [u32; 2],
    pub body: [u32; 2],
}

/// The kind of an [`EventRecord`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EventKind {
    Undef = 0,
    Define = 1,
    Builtin = 2,
}

impl EventKind {
    /// The kind with code `code`.
    pub const fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => EventKind::Undef,
            1 => EventKind::Define,
            2 => EventKind::Builtin,
            _ => return None,
        })
    }
}

/// An active segment of the unit, as the workers expand it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct SegmentRecord {
    /// The tokens, by index into the unit's tokens.
    pub tokens: [u32; 2],
    /// The file the tokens lie in, for `__FILE__`.
    pub file: u32,
    /// The macro table position of the segment: the number of segments before it.
    pub position: u32,
    /// The include depth of the file, zero for the main file.
    pub depth: u32,
    /// A `#line` mapping in force: lines from `line_from` on are reported from
    /// `line_to` on, in the file named by `name` (a span of the shared spellings)
    /// when `name[1]` is not zero. `line_from` is `u32::MAX` without a mapping.
    pub line_from: u32,
    pub line_to: u32,
    pub name: [u32; 2],
}

/// One entry of the table from macro names to their events: open addressing over
/// `name_slots` slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct NameEntry {
    /// The name's hash, zero for a free slot.
    pub name: u64,
    /// The index of the name's first event in the event list.
    pub first: u32,
    /// How many events the name has, in order of position.
    pub count: u32,
}

/// A span of the shared spellings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Span {
    pub off: u32,
    pub len: u32,
}

/// The bytes after a worker's spelling arena's capacity that its allocation holds,
/// for the paste's lexer to read past a spelling's end.
pub const ARENA_SLACK: u32 = 16;

/// One worker's assignment: the tokens `start..limit` of a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Task {
    pub segment: u32,
    pub start: u32,
    pub limit: u32,
}

/// The kinds of context operation a worker times. A worker reads input tokens
/// ([`OP_INPUT`]), hashes the spelling of a name ([`OP_NAME`]), looks a name up in
/// the macro table ([`OP_LOOKUP`]), adds to, searches and combines hide sets
/// ([`OP_HIDE`]), writes tokens ([`OP_WRITE`]), reads tokens back from the work
/// storage ([`OP_GENERATED`]), reads the results of argument expansions
/// ([`OP_ARGUMENT`]), reads the bounds of arguments and the hashes of parameter
/// names ([`OP_SMALL`]), compares spellings ([`OP_SPELL`]), pastes ([`OP_PASTE`]),
/// stringizes ([`OP_STRINGIZE`]) and stores or drops argument bounds ([`OP_BOUNDS`]).
pub const OP_INPUT: usize = 0;
pub const OP_NAME: usize = 1;
pub const OP_LOOKUP: usize = 2;
pub const OP_HIDE: usize = 3;
pub const OP_WRITE: usize = 4;
pub const OP_GENERATED: usize = 5;
pub const OP_ARGUMENT: usize = 6;
pub const OP_SMALL: usize = 7;
/// Comparing two spellings; pasting; stringizing; storing and dropping the bounds of
/// arguments.
pub const OP_SPELL: usize = 8;
pub const OP_PASTE: usize = 9;
pub const OP_STRINGIZE: usize = 10;
pub const OP_BOUNDS: usize = 11;
/// The engine's own work between the operations, by phase: the scan over a run's
/// frames, reading invocations; and the steps of a substitution.
pub const OP_SCAN: usize = 12;
pub const OP_STEP: usize = 13;
/// Within the scan: starting what a macro's name begins, which collects the
/// invocation's arguments and starts the substitution; and within that, the
/// collecting.
pub const OP_BEGIN: usize = 14;
pub const OP_COLLECT: usize = 15;
/// How many kinds there are.
pub const OP_KINDS: usize = 16;

/// A worker's account of the context operations it ran: the expanding ticks spent
/// in each kind, and how many of each kind ran, indexed by [`OP_INPUT`] to
/// [`OP_STEP`]. What is left of the worker's expanding ticks is the engine's own
/// work. The account lies apart from the worker's result: a host that reads no
/// account downloads none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct WorkerOps {
    pub ticks: [u64; OP_KINDS],
    pub counts: [u32; OP_KINDS],
}

impl WorkerOps {
    pub const ZERO: Self = WorkerOps { ticks: [0; OP_KINDS], counts: [0; OP_KINDS] };
}

/// What a worker reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct WorkerResult {
    /// One past the last token of the segment the worker read; at or past `limit`
    /// when an invocation carried the reading on.
    pub consumed: u32,
    /// How many tokens the worker produced.
    pub output: u32,
    /// How many bytes of the worker's arena the tokens' spellings take.
    pub arena: u32,
    /// The kind and the line of the error that ended the worker, when `Failed` is set.
    pub error: u8,
    pub error_line: u32,
    /// The worker's clock ticks while its engine's storage was set up, and while it
    /// expanded, for the host to see where a worker's time goes. Saturated at
    /// [`u32::MAX`].
    pub init_ticks: u64,
    pub expand_ticks: u64,
    /// The most work-list, argument-result and hide-set entries the worker held at
    /// once, for sizing the storage.
    pub work: u32,
    pub arguments: u32,
    pub hides: u32,
    /// Zero, or a [`WorkerStatus`] flag.
    pub status: u32,
}

impl WorkerResult {
    pub const PENDING: Self = WorkerResult {
        consumed: 0,
        output: 0,
        arena: 0,
        error: 0,
        error_line: 0,
        init_ticks: 0,
        expand_ticks: 0,
        work: 0,
        arguments: 0,
        hides: 0,
        status: WorkerStatus::Pending as u32,
    };
}

/// Why a worker stopped without a result. Every one is reported to the host, which
/// then expands the unit another way or with more storage; none is silent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum WorkerStatus {
    /// The worker has not run.
    Pending = 1,
    /// The work storage was exhausted.
    WorkOverflow = 2,
    /// The output storage was exhausted.
    OutputOverflow = 4,
    /// The argument results storage was exhausted.
    ArgumentsOverflow = 8,
    /// The hide set storage was exhausted.
    HidesOverflow = 16,
    /// The spelling arena was exhausted.
    ArenaOverflow = 32,
    /// The unit needs sequential expansion: it uses `__COUNTER__` or `__has_include`,
    /// whose answers depend on what came before or on the header search.
    Sequential = 64,
    /// The bounds storage was exhausted.
    BoundsOverflow = 256,
    /// The expansion failed with an error that the sequential expansion reports.
    Failed = 128,
}

impl WorkerStatus {
    /// Every flag, in bit order.
    pub const ALL: [Self; 9] = [
        Self::Pending,
        Self::WorkOverflow,
        Self::OutputOverflow,
        Self::ArgumentsOverflow,
        Self::HidesOverflow,
        Self::ArenaOverflow,
        Self::BoundsOverflow,
        Self::Sequential,
        Self::Failed,
    ];

    /// The flags set in the status word of a [`WorkerResult`].
    pub fn flags(status: u32) -> impl Iterator<Item = Self> {
        WorkerStatus::ALL.into_iter().filter(move |flag| status & *flag as u32 != 0)
    }
}

/// The unit and the storage of the expansion workers.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct WorkerParams {
    pub src: *const u8,
    pub tokens: *const Token,
    pub token_count: u32,
    /// The parameter names of the `#define` directives: token index `i` with
    /// `i >= token_count` is `params[i - token_count]`.
    pub params: *const Token,
    pub params_count: u32,
    /// The hash of each parameter name's spelling, as [`WorkerParams::params`] lists
    /// the names.
    pub param_hashes: *const u64,
    pub file_starts: *const u32,
    pub file_count: u32,
    /// Per file: the name as the walk knows it, a span of the shared spellings.
    pub file_names: *const Span,
    /// The spellings every worker reads: the builtins' names, the file names, the
    /// date and time. A worker's own spellings follow them in its arena.
    pub shared: *const u8,
    pub shared_len: u32,
    /// The names the `__has_*` builtins answer true for.
    pub supported: *const u64,
    pub supported_count: u32,
    pub segments: *const SegmentRecord,
    pub events: *const EventRecord,
    pub names: *const NameEntry,
    /// How many entries `names` holds: a power of two, as [`name_slot`] probes.
    pub name_slots: u32,
    pub base_file: Span,
    pub tasks: *const Task,
    pub task_count: u32,
    pub results: *mut WorkerResult,
    /// The workers' accounts of their context operations, one a slot, written
    /// beside the results.
    pub ops: *mut WorkerOps,
    /// How the workers' parts of the arrays below lie. With `strides` one, worker
    /// by worker: element `i` of the worker `slot`'s array is its
    /// `slot * capacity + i`-th element, so that what a worker writes and soon
    /// reads again lies on a few cache lines. Otherwise interleaved: element `i` is
    /// the `i * strides + slot`-th element.
    pub strides: u32,
    /// The work storage, the output, the argument results and the spelling arena,
    /// laid out as [`WorkerParams::strides`] says. Every arena holds
    /// [`ARENA_SLACK`] bytes of slack after its capacity for the paste's lexer.
    pub work: *mut PpToken,
    pub output: *mut PpToken,
    pub arguments: *mut PpToken,
    /// Per worker, `hides_capacity` entries lying worker by worker: the hide sets,
    /// each its number of names and then their hashes in ascending order.
    pub hides: *mut u64,
    /// Per worker: the bounds of the arguments of the substitutions in progress.
    pub bounds: *mut u32,
    pub arena: *mut u8,
    pub work_capacity: u32,
    pub output_capacity: u32,
    pub arguments_capacity: u32,
    pub hides_capacity: u32,
    pub bounds_capacity: u32,
    pub arena_capacity: u32,
    /// The walk's answers to `__has_include` in the unit, sorted by includer then
    /// operand, without duplicates.
    pub has_includes: *const HasIncludeAnswer,
    pub has_include_count: u32,
    /// The names of the builtins whose answers depend on what came before.
    pub counter_name: u64,
    pub has_include_name: u64,
}

/// An answer of `__has_include` or `__has_include_next` in a file, as the walk gave
/// it: the workers cannot search for headers, so they take the walk's answers, which
/// cover every query the walk's expansion met, and report a query outside them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct HasIncludeAnswer {
    /// The hash of the including file's name, as the walk knows it.
    pub includer: u64,
    /// The hash of the operand's spelling: its tokens' spellings in order, a space
    /// before a token that had whitespace before it.
    pub operand: u64,
    pub found: u8,
}

/// The packing of one wave's kept outputs into two contiguous arrays, so that the host
/// downloads them with two copies instead of two per task.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct GatherParams {
    /// The workers' outputs and arenas, laid out as [`WorkerParams::strides`] says
    /// of the workers' storage.
    pub outputs: *const PpToken,
    pub arenas: *const u8,
    pub strides: u32,
    /// What the workers' parts of `outputs` and `arenas` hold: the output capacity,
    /// and the arena capacity with its slack.
    pub output_capacity: u32,
    pub arena_extent: u32,
    /// Per slot of the wave, in order: where its tokens begin in `packed_tokens` and its
    /// spellings in `packed_arena`. The offsets do not decrease, and a slot whose output
    /// is not kept takes the offset of the next kept one, so that a search for the last
    /// slot at or before a position never stops on it.
    pub token_offsets: *const u32,
    pub arena_offsets: *const u32,
    /// Per slot of the wave: how many tokens and bytes it produced.
    pub results: *const WorkerResult,
    pub slots: u32,
    pub packed_tokens: *mut PpToken,
    pub packed_arena: *mut u8,
    /// The threads at work: `token_total` copy a token each, the next `arena_total` a
    /// byte each.
    pub token_total: u32,
    pub arena_total: u32,
}

/// Whether the macro a name stands for at macro table position `position` is
/// function-like: the latest of the name's events at or before the position, found
/// through the table of `names` over `events` as [`worker_data`] groups them.
/// `None` when no definition of the name is in force.
pub fn macro_at(events: &[EventRecord], names: &[NameEntry], name: u64, position: u32) -> Option<bool> {
    let slots = names.len() as u32;
    let mut slot = name_slot(name, slots) as usize;
    let entry = loop {
        let entry = &names[slot];
        if entry.name == name {
            break entry;
        }
        if entry.name == 0 {
            return None;
        }
        slot = (slot + 1) & (slots as usize - 1);
    };
    let events = events.get(entry.first as usize..(entry.first + entry.count) as usize)?;
    // Most names have one event: no search then, which on the device is a chain of
    // a read a step.
    let event = if events.len() == 1 && events[0].position <= position {
        events[0]
    } else {
        let index = events.partition_point(|event| event.position <= position);
        *events.get(index.checked_sub(1)?)?
    };
    match EventKind::from_code(event.kind)? {
        EventKind::Undef => None,
        _ => Some(event.function_like != 0),
    }
}

/// What the kernel that marks where tasks may start reads: the unit's tokens and
/// their source, the segments and the macro table as the workers read them, and
/// where to write one byte per token.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct CutParams {
    pub src: *const u8,
    pub tokens: *const Token,
    pub token_count: u32,
    pub segments: *const SegmentRecord,
    pub segment_count: u32,
    /// The segments' indices in order of their first token: the kernel finds a
    /// token's segment by search, and the walk lists segments as it reaches them.
    pub by_start: *const u32,
    pub events: *const EventRecord,
    pub event_count: u32,
    pub names: *const NameEntry,
    pub name_slots: u32,
    /// One byte per token: 1 where a task may start, at the token.
    pub cuts: *mut u8,
}

/// The slot a name's entry is probed at first: the upper and lower halves of the
/// hash mixed, over the slot count, which is a power of two, so that the probe is a
/// mask: a remainder would be a long sequence on the device, spilling at the
/// kernel's register count. The host fills the table with the same probe, linear
/// probing onward, so that both find every entry.
///
/// # Panics
///
/// When `slots` is not a power of two.
pub fn name_slot(name: u64, slots: u32) -> u32 {
    assert!(slots.is_power_of_two(), "the name table's slot count is a power of two");
    let mixed = name ^ (name >> 29) ^ (name << 31);
    (mixed & u64::from(slots - 1)) as u32
}
