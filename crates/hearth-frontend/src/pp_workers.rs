//! The expansion workers of pass C as the host sees them, without a device: the
//! workers' view of a unit built from the walk, the rule that settles which task's run
//! stands, and the errors. The GPU driver (`pp_gpu.rs`) and the host build of the worker
//! share them, so that the latter is checked under Miri against the walk's expansion.

use core::ops::Range;
use hearth_abi::pp::expand::{NO_HIDE, PpToken, name_hash};
use hearth_abi::pp::worker::{
    EventKind, EventRecord, HasIncludeAnswer, NameEntry, SegmentRecord, Span, Task, WorkerResult, macro_at as macro_in,
    name_slot,
};

use hearth_abi::{Token, TokenKind};

/// The expansion workers' view of the unit, built from the host walk's records.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct WorkerData {
    /// The spellings every worker reads: the builtins' names, then the file names
    /// and the names of `#line` mappings.
    pub shared: Vec<u8>,
    pub file_names: Vec<Span>,
    pub segments: Vec<SegmentRecord>,
    /// The indices of `segments` in order of their first token.
    pub by_start: Vec<u32>,
    pub events: Vec<EventRecord>,
    /// The name table: `name_slots` entries with the slot of each name found by
    /// [`name_slot`] and linear probing.
    pub names: Vec<NameEntry>,
    /// The parameter names of every `#define`, as tokens; an event's `parameters`
    /// range lies after the unit's tokens.
    pub params: Vec<Token>,
    /// The hash of each parameter name in `params`, so that a worker compares a
    /// name to a parameter without reading the parameter's spelling.
    pub param_hashes: Vec<u64>,
    pub supported: Vec<u64>,
    /// The walk's answers to `__has_include`, sorted as the workers search them.
    pub has_includes: Vec<HasIncludeAnswer>,
    pub base_file: Span,
    pub counter_name: u64,
    pub has_include_name: u64,
}

/// Builds the workers' data from the walk: `unit_tokens` is the number of tokens the
/// lexer produced for the unit's files in the walk's order, which is the index space
/// of the device; the walk's own indices count each file's parameter names too and
/// are moved into it. The tasks come from [`tasks`].
pub fn worker_data(
    walk: &crate::pp::HostContext,
    unit_tokens: u32,
    file_starts: &[u32],
) -> std::result::Result<WorkerData, ExpandError> {
    let mut data = WorkerData { shared: walk.arena()[..walk.shared_len() as usize].to_vec(), ..WorkerData::default() };
    let mut push = |bytes: &[u8]| {
        let span = Span { off: data.shared.len() as u32, len: bytes.len() as u32 };
        data.shared.extend_from_slice(bytes);
        span
    };
    data.file_names = walk.file_names().iter().map(|name| push(name.as_bytes())).collect();
    data.base_file = push(walk.base_file_name().as_bytes());
    // The walk's token indices include every earlier file's parameter names.
    let param_counts = walk.file_param_counts();
    let mut params_before = Vec::with_capacity(param_counts.len());
    let mut running = 0u32;
    for count in &param_counts {
        running += *count;
        params_before.push(running);
    }
    let to_unit = |index: u32| {
        let file = walk.file_starts_of(index);
        index - file.checked_sub(1).map_or(0, |previous| params_before[previous])
    };
    let sources = walk.file_sources();
    data.segments = walk
        .segments()
        .iter()
        .map(|segment| {
            let (line_from, line_to, name) = match &segment.line_map {
                Some(map) => {
                    (map.from, map.to, map.name.as_ref().map_or(Span { off: 0, len: 0 }, |name| push(name.as_bytes())))
                }
                None => (u32::MAX, 0, Span { off: 0, len: 0 }),
            };
            SegmentRecord {
                tokens: [to_unit(segment.tokens.start()), to_unit(segment.tokens.start() + segment.tokens.len())],
                file: segment.file as u32,
                position: segment.position,
                depth: segment.depth,
                line_from,
                line_to,
                name: [name.off, name.len],
            }
        })
        .collect();
    let mut by_start: Vec<u32> = (0..data.segments.len() as u32).collect();
    by_start.sort_unstable_by_key(|&index| data.segments[index as usize].tokens[0]);
    data.by_start = by_start;
    for event in walk.events() {
        let mut record = EventRecord {
            name: event.name,
            position: event.position,
            kind: EventKind::Undef as u8,
            function_like: 0,
            variadic: hearth_abi::pp::directive::VARIADIC_NONE,
            builtin: 0,
            name_token: NO_TOKEN,
            parameters: [0; 2],
            body: [0; 2],
        };
        if event.name == 0 {
            return Err(ExpandError::ZeroNameHash);
        }
        match event.kind {
            crate::pp::EventKind::Undef => {}
            crate::pp::EventKind::Define(macro_) => {
                // The walk's tokens count from their own file's start; the device's
                // slab holds every file, so the names move by the file's start there.
                let file = walk.file_starts_of(macro_.parameters.start());
                let first = data.params.len() as u32;
                let names = &walk.tokens()[macro_.parameters.start() as usize
                    ..(macro_.parameters.start() + macro_.parameters.len()) as usize];
                data.params.extend(names.iter().map(|&token| Token { off: token.off + file_starts[file], ..token }));
                data.param_hashes.extend(names.iter().enumerate().map(|(at, token)| {
                    // A walk token's offset is into its own file.
                    let source = sources[walk.file_starts_of(macro_.parameters.start() + at as u32)];
                    name_hash(&source[token.off as usize..(token.off + token.len) as usize])
                }));
                record.kind = EventKind::Define as u8;
                record.function_like = u8::from(macro_.function_like);
                record.variadic = macro_.variadic.map_or(hearth_abi::pp::directive::VARIADIC_NONE, |index| index as u8);
                record.name_token = macro_.name;
                record.parameters = [unit_tokens + first, unit_tokens + first + macro_.parameters.len()];
                record.body = [to_unit(macro_.body.start()), to_unit(macro_.body.start() + macro_.body.len())];
            }
            crate::pp::EventKind::Builtin(macro_) => {
                record.kind = EventKind::Builtin as u8;
                record.function_like = u8::from(macro_.function_like);
                record.builtin = macro_.builtin.map_or(0, |builtin| builtin.code());
                record.name_token = macro_.name;
            }
        }
        data.events.push(record);
    }
    data.supported = walk.supported().to_vec();
    data.has_includes = walk.has_includes();
    // The workers find a name's events through the table, so the events are grouped
    // by name, each group in position order.
    let mut order: Vec<(u64, u32)> =
        data.events.iter().enumerate().map(|(index, event)| (event.name, index as u32)).collect();
    order.sort_unstable();
    let grouped: Vec<EventRecord> = order.iter().map(|(_, index)| data.events[*index as usize]).collect();
    data.events = grouped;
    let mut groups: Vec<NameEntry> = Vec::new();
    for (index, (name, _)) in order.iter().enumerate() {
        match groups.last_mut() {
            Some(last) if last.name == *name => last.count += 1,
            _ => groups.push(NameEntry { name: *name, first: index as u32, count: 1 }),
        }
    }
    let name_slots = ((2 * groups.len()).max(1).next_power_of_two()) as u32;
    data.names = vec![NameEntry { name: 0, first: 0, count: 0 }; name_slots as usize];
    for group in groups {
        let mut slot = name_slot(group.name, name_slots);
        while data.names[slot as usize].name != 0 {
            slot = (slot + 1) % name_slots;
        }
        data.names[slot as usize] = group;
    }
    data.counter_name = name_hash(b"__COUNTER__");
    data.has_include_name = name_hash(b"__has_include");
    Ok(data)
}

/// Whether the macro a name stands for at macro table position `position` is
/// function-like, as the workers find it; `None` when no definition is in force.
pub fn macro_at(data: &WorkerData, name: u64, position: u32) -> Option<bool> {
    macro_in(&data.events, &data.names, name, position)
}

/// Where a task may start among the unit's tokens, as the device's kernel marks
/// them: before every token of an active segment that names a macro in force
/// there, a function-like one only when `(` follows it. A task then begins where
/// an expansion begins, and a heavy invocation does not hold its neighbours'
/// work; a name inside another invocation's arguments marks a start the settling
/// rule passes over. `cuts[t]` is 1 at such a token `t`.
pub fn cuts(tokens: &[Token], slab: &[u8], data: &WorkerData) -> Vec<u8> {
    let mut cuts = vec![0u8; tokens.len()];
    for (segment, record) in data.segments.iter().enumerate() {
        let [start, end] = record.tokens;
        for t in start..end {
            let token = &tokens[t as usize];
            if token.kind != TokenKind::Identifier {
                continue;
            }
            let hash = name_hash(&slab[token.off as usize..(token.off + token.len) as usize]);
            let function_like = match macro_at(data, hash, record.position) {
                Some(function_like) => function_like,
                None => continue,
            };
            let followed = t + 1 < end && tokens[t as usize + 1].kind == TokenKind::LParen;
            if function_like && !followed {
                continue;
            }
            cuts[t as usize] = 1;
            let _ = segment;
        }
    }
    cuts
}

/// The workers' tasks: spans of the segments that end at the next of the unit's
/// [`cuts`] or at the next multiple of `range_len`, whichever comes first. Every
/// task starts at a cut or at a multiple, so that a task the reading passed over
/// starts again where the accepted task before it stopped.
pub fn tasks(data: &WorkerData, cuts: &[u8], range_len: u32) -> Vec<Task> {
    let range_len = range_len.max(1);
    let mut tasks = Vec::new();
    for (segment, record) in data.segments.iter().enumerate() {
        let (start, end) = (record.tokens[0], record.tokens[1]);
        let mut start = start;
        while start < end {
            let aligned = (start / range_len + 1) * range_len;
            let cut = (start + 1..aligned.min(end)).find(|t| cuts.get(*t as usize) == Some(&1));
            let limit = cut.unwrap_or(aligned).min(end);
            tasks.push(Task { segment: segment as u32, start, limit });
            start = limit;
        }
    }
    tasks
}

/// A token of no spelling, for fields an event does not use and for the download
/// buffers of the workers' output.
pub const NO_TOKEN: PpToken = PpToken { off: 0, len: 0, line: 0, kind: 0, file: 0, hide: NO_HIDE, space: false };

/// Storage of one worker, in tokens and bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerCapacity {
    pub work: u32,
    pub output: u32,
    pub arguments: u32,
    pub hides: u32,
    /// Bounds of the arguments of the substitutions in progress, per worker.
    pub bounds: u32,
    pub arena: u32,
}

/// The storage of a wave's workers, sized from what the tasks of the SQLite
/// amalgamation held at once: a 99th percentile of 314 work-list entries and 225
/// output tokens at a range of 256, with the few larger tasks run again over
/// [`WorkerCapacity::large`]. Small storage keeps many workers resident at once.
impl Default for WorkerCapacity {
    fn default() -> Self {
        Self { work: 2048, output: 2048, arguments: 1024, hides: 4096, bounds: 1024, arena: 16 * 1024 }
    }
}

impl WorkerCapacity {
    /// Eight times the default, for the tasks that overflowed their wave's storage and
    /// run again together: nearly all of them.
    pub const fn medium() -> Self {
        Self { work: 1 << 14, output: 1 << 14, arguments: 1 << 13, hides: 1 << 15, bounds: 1 << 13, arena: 128 * 1024 }
    }

    /// The storage of the worker that runs a task overflowing the medium storage alone:
    /// 64 times the default's work, arguments and hide sets, and 32 times its output
    /// and arena.
    pub const fn large() -> Self {
        Self { work: 1 << 19, output: 1 << 19, arguments: 1 << 19, hides: 1 << 20, bounds: 1 << 17, arena: 2 << 20 }
    }
}

/// The workers whose storage the device holds at once: the tasks run in waves of that
/// many, in the order the host lists them. Forty blocks of 256 threads give each of a
/// T4's forty streaming multiprocessors one.
pub const WORKERS: usize = 40 * 256;

/// How many of a wave's overflowing tasks run together again over the medium storage,
/// before any of them runs alone over the largest.
pub const RETRY_WORKERS: usize = 256;

/// The stack each thread of the expansion kernel gets for its calls. The engine is
/// iterative: its depth is the chain from the kernel's entry through a substitution to
/// a worker method and the paste's lexer, a few frames of at most a kilobyte each. The
/// driver's default of one kilobyte did not hold the first call.
pub const WORKER_STACK: usize = 16 * 1024;

/// What became of one task's run.
#[derive(Debug, Clone)]
pub struct Run {
    /// The start the task was run from: its own, or where the task before it
    /// stopped reading.
    start: u32,
    consumed: u32,
    /// Where the run's output lies in the expansion's tokens and spellings, once
    /// fetched; empty before.
    tokens: Range<usize>,
    arena: Range<usize>,
}

impl Run {
    /// The run of a task that started at `start` and read through `consumed`, its
    /// output not fetched yet.
    pub fn new(start: u32, consumed: u32) -> Self {
        Self { start, consumed, tokens: 0..0, arena: 0..0 }
    }

    /// Where the run started and where its reading stopped.
    pub fn span(&self) -> (u32, u32) {
        (self.start, self.consumed)
    }

    /// Gives the run its output, fetched after its report: where it lies in the
    /// expansion's tokens and spellings.
    pub fn set_output(&mut self, tokens: Range<usize>, arena: Range<usize>) {
        self.tokens = tokens;
        self.arena = arena;
    }
}

/// One accepted task's output: where its tokens lie in the expansion's tokens, and
/// its spellings in the expansion's spellings. A token of the spelling arena with an
/// offset at or past the shared spellings' length reads from the task's spellings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskOutput {
    pub tokens: Range<usize>,
    pub arena: Range<usize>,
}

/// How the workers' parts of their storage lie: each worker's contiguous, or
/// interleaved with the others'; see [`hearth_abi::pp::worker::WorkerParams::strides`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Packed,
    Interleaved,
}

impl Layout {
    /// The `strides` of a wave of `workers` workers laid out this way.
    pub fn strides(self, workers: usize) -> u32 {
        match self {
            Layout::Packed => 1,
            Layout::Interleaved => workers.max(1) as u32,
        }
    }
}

/// Why the device workers did not finish a unit.
#[derive(Debug, thiserror::Error)]
pub enum ExpandError {
    #[error("the worker of task {task} (segment {segment}, tokens {start}..{limit}) stopped with status {status:#x}")]
    WorkerStopped { task: usize, segment: u32, start: u32, limit: u32, status: u32 },
    /// A task met `__COUNTER__` or `__has_include`, whose answers depend on what came
    /// before or on the header search. From its segment on, the unit expands in order;
    /// the host walk's output is that expansion.
    #[error("the task (segment {segment}, tokens {start}..{limit}) needs sequential expansion from its segment on")]
    Sequential { segment: u32, start: u32, limit: u32 },
    #[error("the tasks did not settle after {rounds} waves")]
    NotSettled { rounds: usize },
    #[error("a task's range has no tokens")]
    EmptyRange,
    #[error("the device reported nothing for a task run again over the largest storage")]
    MissingReport,
    #[error("{0} threads per block is not a multiple of 32 within 32..=256")]
    Block(u32),
    /// The name table marks free slots by a zero hash, so a name hashing to zero
    /// would vanish from it; the lookup is changed rather than the unit.
    #[error("a macro name hashed to zero, which the name table reserves for free slots")]
    ZeroNameHash,
    #[error(transparent)]
    Lex(#[from] crate::lex::Error),
    #[error(transparent)]
    Gpu(#[from] hearth_gpu::Error),
}

/// Waves after which the tasks are declared unsettled. A unit settles in as many waves
/// as a chain of invocations crosses task boundaries, far below this for any range.
pub const MAX_ROUNDS: usize = 1000;

/// What becomes of a task's run under the settling rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The run started where the accepted task before it stopped reading: its output
    /// is the expansion's.
    Stands,
    /// The reading of the task before it passed over the task's whole range, so the
    /// run produces nothing. It is kept: once the task before it runs again from a
    /// later start, its reading may stop short of this task, which then stands as it
    /// ran, where a dropped run would have had to run again, and may pass over
    /// others in its turn.
    PassedOver,
    /// The run started somewhere else than where the reading stopped before it: the
    /// task runs again from this start.
    Again(u32),
}

/// Judges every task's run; see [`Verdict`]. A task that must run again is assumed to
/// stop at its limit, and the tasks after it in the segment are judged as if it had:
/// most do, and a run that the assumption kept is judged again against where the
/// reading really stopped. A segment whose invocations hold macro names in their
/// arguments then settles in three waves, not one per invocation.
///
/// The tasks of a segment lie together in `tasks`, as [`tasks`] lists them.
pub fn judge(data: &WorkerData, tasks: &[Task], runs: &[Option<Run>]) -> Vec<Verdict> {
    // A release build too: a task list shorter than the runs judges the wrong runs.
    assert_eq!(tasks.len(), runs.len(), "one run per task");
    let mut verdicts = Vec::with_capacity(tasks.len());
    let (mut rest, mut runs) = (tasks, runs);
    while !rest.is_empty() {
        let segment = rest[0].segment as usize;
        let count = rest.partition_point(|task| task.segment as usize == segment);
        let (here, below) = runs.split_at(count);
        let mut expected = data.segments[segment].tokens[0];
        for (task, run) in rest[..count].iter().zip(here) {
            if expected >= task.limit {
                verdicts.push(Verdict::PassedOver);
                continue;
            }
            match run {
                Some(run) if run.start == expected => {
                    expected = run.consumed;
                    verdicts.push(Verdict::Stands);
                }
                _ => {
                    verdicts.push(Verdict::Again(expected));
                    expected = task.limit;
                }
            }
        }
        rest = &rest[count..];
        runs = below;
    }
    verdicts
}

/// The tasks that run again after a wave, each with the start it must run from,
/// with those runs dropped; see [`judge`]. The other runs stay, the passed over ones
/// too.
pub fn unsettled(data: &WorkerData, tasks: &[Task], runs: &mut [Option<Run>]) -> Vec<(usize, Task)> {
    let mut pending = Vec::new();
    for (index, (verdict, task)) in judge(data, tasks, runs).iter().zip(tasks).enumerate() {
        if let Verdict::Again(start) = *verdict {
            runs[index] = None;
            pending.push((index, Task { start, ..*task }));
        }
    }
    pending
}

/// Where every slot of a wave has its output: the sums of the kept outputs before it.
/// A slot whose output is not kept takes the offset of the next kept one, which keeps
/// the offsets from decreasing.
pub fn pack_offsets(results: &[WorkerResult], kept: &[bool]) -> (Vec<u32>, Vec<u32>, u32, u32) {
    let mut tokens = Vec::with_capacity(results.len());
    let mut arenas = Vec::with_capacity(results.len());
    let (mut token_total, mut arena_total) = (0u32, 0u32);
    for (result, &kept) in results.iter().zip(kept) {
        tokens.push(token_total);
        arenas.push(arena_total);
        if kept {
            token_total += result.output;
            arena_total += result.arena;
        }
    }
    (tokens, arenas, token_total, arena_total)
}

/// The tasks whose runs stand, segment by segment, in order; see [`judge`].
pub fn accepted(data: &WorkerData, tasks: &[Task], runs: &[Option<Run>]) -> Vec<Vec<TaskOutput>> {
    let mut segments = vec![Vec::new(); data.segments.len()];
    for ((verdict, task), run) in judge(data, tasks, runs).into_iter().zip(tasks).zip(runs) {
        if let (Verdict::Stands, Some(run)) = (verdict, run) {
            segments[task.segment as usize].push(TaskOutput { tokens: run.tokens.clone(), arena: run.arena.clone() });
        }
    }
    segments
}
