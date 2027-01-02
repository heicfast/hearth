# Architecture

Hearth is a C compiler whose heavy pipeline stages execute as CUDA kernels. The host
reads source, uploads it once, launches the stages in order, and writes the results. All
kernel code is Rust compiled to PTX by rustc; all host code is stable Rust.

## Layering

```
host (stable Rust 1.101)                         device (nightly Rust → PTX)
┌─────────────────────────────┐   bytes    ┌─────────────────────────────────────┐
│ hearthc        CLI          │───────────▶│ scan · tokenize · preprocess ·      │
│ hearth-frontend stages      │            │ index · declare · type bodies       │
│ hearth-bench   measurement  │            │ (each verified against the host's)  │
└──────────────┬──────────────┘            └─────────────────────────────────────┘
               │ launch, copy, time
       ┌───────▼──────────────┐
       │ hearth-gpu  driver   │  libcuda.so.1 loaded at run time
       └──────────────────────┘
```

| Crate | Runs on | Responsibility |
|---|---|---|
| `hearth-device` | GPU | SIMT primitives (warp operations, barriers, shared memory, scoped atomics) and every kernel. `no_std`, allocation-free. |
| `hearth-gpu` | host | Checked bindings to the CUDA driver API: context, module, function, device memory, streams, events. |
| `hearth-frontend` | host | Stage orchestration and the reference implementations used as oracles in differential tests. |
| `hearth-x86` | host | The x86-64 instruction encoder: an instruction's bytes from its operands, every instruction checked against GNU `as` (ADR 0008). |
| `hearth-elf` | host | The ELF64 relocatable object writer: sections, symbols and relocations into the file `ld` links, checked by linking and running (ADR 0009). |
| `hearth-emit` | host | Register allocation (a linear scan over liveness ranges) and the function as AT&T assembly for GNU `as`, with `asm` statements by their constraints: the allocated code's oracle, run against GCC's binaries (`docs/review/2027-01-02-x86-emission.md`). |
| `hearth-codegen` | host | The x86-64 emitter of machine bytes: a function's IR through `hearth-x86` into `hearth-elf`, with the System V ABI's classification of types; every value in a frame slot, `-O0`'s scheme, checked by running against GCC (ADR 0010). |
| `hearth-bench` | host | Benchmark harness; writes machine-readable results. |
| `hearthc` | host | Command-line interface. |
| `xtask` | host | Build orchestration: PTX build, PTX validation with `ptxas`, gates. |

## Pipeline

| Stage | Input → output | Parallelisation |
|---|---|---|
| 1. Scan and tokenize | source bytes → tokens | prefix scan over per-chunk state functions, then one thread per region |
| 2. Preprocess | tokens → preprocessed tokens | directive decode in parallel, one sequential walk per translation unit, expansion in parallel over token ranges (`docs/adr/0005-preprocessor-structure.md`) |
| 3. Structural index | tokens → nesting, brace partners, declarations | prefix sums of the brace depth over blocks, one thread a declaration |
| 4. Declaration pass | tokens → types, layouts, symbol tables | one thread a declaration, the typedefs bound before each known to it; the binding of the declarations in order on the host |
| 5. Parse and type to IR | tokens + declarations → typed tree, IR per function | one thread a body taken from a counter (`hearth_device::body`); the lowering to IR on the host |
| 6. Optimize and allocate registers | IR → IR with assignments | one function at a time on the host |
| 7. Lower to x86-64 | IR → machine code bytes, relocations | one function at a time on the host, through `hearth-x86` |
| 8. Emit ELF64 | machine code, symbols, relocations → object image | one object a unit, through `hearth-elf` |

Stages 1 to 5 have device kernels, each driven and compared with its host model by
`hearth-bench` on a T4; stages 6 to 8 run on the host, and `hearthc -c` runs the host's
passes of every stage. The device's kernels do not yet chain inside the driver: the
lowering over the device's typed records and the resident mode are the open items of
M6 in `docs/ROADMAP.md`.

## Device memory and error model

- Kernels never allocate. The host owns arenas (`hearth_gpu::DeviceBuffer<T>`), passes
  base pointers and capacities as arguments, and keeps them alive until the stage's
  final copy-back has completed.
- Every stage ends by writing a `StageStatus` record to device memory: a flag word plus
  counters (for example number of dropped tokens). The host reads it after synchronising
  and converts any non-zero flag into a typed error. A kernel never truncates output
  silently.
- Internal indices are `u32`. Byte offsets are `u32` in device code, which limits a
  single source slab to 4 GiB; the host rejects larger inputs before upload.

## Stage 1: scan and tokenize

Lexical state is one of fourteen values (normal, backslash, slash, slash then backslash,
line comment, line comment then backslash, block comment, block comment then backslash,
block comment after `*`, block comment after `*` then backslash, string, string after
`\`, character, character after `\`). A carriage return is transparent in the backslash
states, so `\r\n` splices a line inside every context. The per-byte transition is a total
function on these states, so a run of bytes is itself a function from entry state to exit
state: 14 × 4 bits in a `u64`. The machine and the tokenizer are shared code
(`hearth-abi`), used by the device kernels, the host tests and the reference comparison.

Whether the next token starts a line is carried the same way. Every byte has one of three
effects on it (`hearth_abi::lex_state::LineStart`): a newline that is not part of a splice
makes the next token the first of its line, wherever it comes; the first byte of a token
makes the next token not the first; every other byte leaves the state. A comment at the
start of a line therefore leaves the next token the first of the line, and a comment that
spans lines makes the next token the first of its own. Effects compose by letting the
later change win, so a prefix scan over the chunks gives the state at every safe point.

Seven kernels produce the tokens, in launch order:

| Kernel | Grid | Work |
|---|---|---|
| `hearth_lex_scan_chunks` | one thread per 16-byte chunk | chunk function and newline count; block scans give the block totals |
| `hearth_lex_scan_blocks` | one block | exclusive prefixes of the block totals |
| `hearth_lex_safe_points` | one thread per chunk | last whitespace byte in the normal state per chunk, its prefix maximum over the block, newline prefix, line-start effect of the chunk and of the bytes up to its safe point |
| `hearth_lex_safe_blocks` | one block | exclusive prefix of the blocks' largest safe positions; whether the token after each safe point starts a line |
| `hearth_lex_count_tokens` | one thread per chunk | tokens in the chunk's region, reduced per block |
| `hearth_lex_scan_counts` | one block | exclusive token prefix per block |
| `hearth_lex_emit_tokens` | one thread per chunk | walks the regions again and stores the tokens in source order |

Thread `c` tokenizes the bytes after the last safe point before chunk `c` up to and
including its own safe point. Every token belongs to exactly one region and no token is
cut. The last safe point before a chunk is the larger of two stored values (the prefix
of earlier blocks and the prefix inside the block), so no thread searches for it. The
line-start state at that safe point is stored per chunk as well; the chunk holding the
byte before the region is the one whose safe point it is.

A token is 16 bytes: `off: u32`, `len: u32`, `line: u32`, `kind: u16`, `flags: u16`. Kernels
store it with one vector instruction. The counting pass sizes the token buffer exactly
before the emitting pass runs; a buffer that is too small produces an overflow status,
never a truncated stream.

Several files are lexed in one run as a slab: each starts on a chunk boundary and is
followed by at least one newline, so that no chunk spans two files and a line comment or
a backslash at the end of a file ends there. The chunk that starts a file composes the
reset-to-normal function in front of its own, begins the line-start effect afresh and
owns a region from the first byte of the file; line numbers count from one in every file.
A file that ends inside a comment is reported as a warning and affects nothing after it.

Every block scan ends with a barrier after the last read of the warp totals, so that a
kernel may run scans back to back on the same shared memory: without it a warp starting
the next scan overwrote a slot that another warp was still reading for the previous one.

Every intermediate array has a host model (`hearth-frontend/src/model.rs`) that the
benchmark compares with the device's after a run, for single files (`hearth-bench lex
--verify`) and for a slab (`hearth-bench slab --verify`). See
`docs/adr/0004-lexer-structure.md`.

## Stage 2: preprocessor, pass A — directive decoding

The lexer's tokens of the whole translation unit are decoded in three kernels
(`hearth_pp_mark_directives`, `hearth_pp_scan_dir_blocks`, `hearth_pp_decode_directives`):
one thread per token marks every `#` that starts a line and compacts the marks within
its block; one block turns the counts into the list of directives in source order; one
thread per directive then finds the end of the line (the next token that starts a line),
classifies the directive by the hash of its word, and decodes a `#define` with the same
decoder the host uses (`hearth_abi::pp::directive::decode_define`): whether it is
function-like, its parameter names (stored in a slot of `MAX_PARAMS` tokens per
directive, read back through token indices after the unit's own), the variadic parameter
and the replacement list. A malformed `#define` is recorded, not raised: it is an error
only where the walk reaches it in an active region, as in GCC.

`hearth-bench pp-decode` compares the result with the host's `prepare` for every file,
and the Kaggle test mode runs it.

## Stage 2: preprocessor, pass C — expansion workers

The expansion's driver lexes the unit, leaving the tokens on the device, and takes the
directives and the macro table from the walk. The directive pass above is the device's
decoding of the same, measured by its own command; it replaces the walk's in pass B,
and until then it is not part of an expansion's time.

Every segment of active text between directives is cut into tasks: before every token
that the kernel `hearth_pp_cuts` marks, and every `range` tokens. A mark is a token that
names a macro in force in its segment, a function-like one only when `(` follows it
(`hearth_abi::pp::worker::macro_at`, with the host's model of it in
`hearth_frontend::cuts`). An expansion then begins where its task does, and a heavy
invocation does not hold its neighbours' work: on the SQLite amalgamation the heaviest
task holds 2,219 context operations where ranges alone made one of about 10,000.

A task is expanded by one thread of `hearth_pp_expand` with the engine the host walk
uses (`hearth_abi::pp::expand::Expander`), over storage of its own: the work list, the
output, the argument results, the hide sets, the bounds of arguments and a spelling
arena. The macro table reaches the workers as events positioned by segment count: a
definition in force is the latest event for its name at or before the segment's
position, found through an open-addressed name table whose slot count is a power of two,
so that the probe is a mask. `__has_include` is answered from the walk's own answers,
which reach the workers sorted by includer and operand. `__COUNTER__` depends on what
came before: a worker meeting it reports `Sequential`, and the host expands the unit in
order.

A task that meets an invocation may read past its range to the closing parenthesis, so a
task's run stands only when it started where the accepted task before it stopped reading.
A name inside an invocation's arguments marks a start that the reading passes over; the
task produces nothing. The driver runs waves of [`WORKERS`] tasks, and after a wave
judges every segment in one pass (`pp_workers::unsettled`): a task that must run again
is assumed to stop at its limit, and the tasks after it are judged as if it had; a run
that the assumption kept is judged again against where the reading really stopped. A
task whose storage runs short runs again with the wave's other such tasks over storage
eight times the size, and one that overflows again runs alone over the largest. The
workers' blocks are [`BLOCK`] threads unless set otherwise, and their storage may lie
worker by worker or interleaved: the bench varies both (`--block`, `--layout`).

A thread's memory accesses are the stage's cost. The kernel `hearth_probe_clock` reads
the clock around four dependent loads: on a T4 about 1,400 ticks per load of global
memory and 1,800 per load of local memory, with or without a reading between every two,
so the workers' operation counts measure what they claim. Nothing hides the latency but
other warps, and a wave lasts as long as its slowest task. Two rules follow, and the
bench measures each:

- The state a thread works on stays in registers. A scan holds the top frame's position
  while it reads the frame's tokens; a substitution holds its state while it steps
  through the replacement list; the engine's frames and runs are written when pushed,
  never zeroed at the start. Limiting a thread's registers to make room for more warps
  cost more than the warps hid, and a thread nearly alone still spends thousands of
  ticks an operation: the engine's own stack frame is the larger part
  (`docs/review/2027-01-01-pass-c-cost.md`).
- What a thread reads is read once, and what it moves it moves once: a step hands the
  token after the one it handled on to the next; a name is hashed once per step and
  compared with the parameter names' hashes, which the host computed once per
  definition; a worker remembers the file it found last for a token's offset; a nested
  run's scratch is dropped when the run ends, where the output so far was once copied
  around it.

The workers' storage interleaves by default, element `i` of a worker's array being the
`i * strides + slot`-th element of the array. That was meant to let the threads of a
warp reach their elements together; it does not, as the tasks of a warp are independent
and sit at different positions, and the bench found storage lying worker by worker no
faster. The interleaving stays as the default for its one certain gain: a retried
task's output leaves the device through the packing kernel in one transfer.

The device crate has a `host` feature that compiles the worker for the CPU, one thread
at a time; `crates/hearth-frontend/tests/pp_workers_host.rs` runs every task of the gcc
corpus, of `tests/data/macros.c` and of units with headers and `#line` over exactly
sized storage, which Miri checks, compares the expansion with the walk's, runs the
kernel marking the starts thread by thread against the host's model, and checks that
the layout of the storage changes nothing. `hearth-bench pp-expand` compares the
device's expansion with the walk's on a GPU, once per wave size, register limit, block
size and layout asked for, and records what the kernel needs of a thread and of a
multiprocessor, and each wave's slowest worker with its operation counts.

The clock a kernel ran at is part of its time. A GPU raises its clock from idle towards
its boost clock under sustained work, over seconds, and the expansions of a unit finish
before it rises far: started on an idle T4 they run at 585 MHz, and a run of two
seconds' GPU work ends near 850 MHz. So the bench brings the GPU to a named state
before it times an expansion (`--clock cold`, `warm` or the default `any`): loaded with
the lexing kernels until the clock stops rising, or left idle until it stops falling.
The expansion itself is no load for that purpose, as its transfers and its host's work
leave the GPU idle for more of its time than not. Every timed expansion's record
carries the clock read before and after it, by the device's PCI name, which is the name
`nvidia-smi` knows it by; a number without its clock state is from a GPU whose clock
was rising. The host a session runs on differs as well, and the phases of transfers
and launches move with it: times compare within a run.

## Stage 3: structural index

The index of a translation unit is what the later passes navigate by: the brace nesting
before every token, the partner of every brace, and the external declarations, each with
the `{` of its function body when it defines one (`hearth_abi::index`). The rules are
those of the grammar's outermost level and need no knowledge of names: a `;` outside
every brace ends a declaration unless it stands alone, and a `}` closing a brace outside
every other ends one when what follows it can begin a declaration, or is nothing, or is
the `;` that ends it. A declarator, an initializer or an attribute after the `}` of a
member list does not. What follows is read past any attribute list or assembler name.
An identifier that begins a declaration cannot be told from the declarator of the type a
brace closed unless a `;`, `,`, `=`, `[` or `:` follows it: then it is taken for the
latter.

Eight kernels build it (`hearth_device::index`), each launched with the grid the passes
before it make necessary, their counts read by the host between the groups:

1. `hearth_index_scan`, one block per 256 tokens: the brace delta of each token, scanned
   within the block into the local exclusive prefix and the block's total.
2. `hearth_index_blocks`, one block: the totals scanned again into the nesting before
   each block, in steps of 256 blocks.
3. `hearth_index_place`: the nesting placed on every token, and the tokens that may end
   a declaration counted within each block the same way.
4. `hearth_index_candidate_blocks` and `hearth_index_candidates`: the candidates
   compacted, each token finding its place from the block sums.
5. `hearth_index_starts`: for each candidate that ends a declaration, the token its
   declaration begins at: after the end before it.
6. `hearth_index_declarations`, one block in steps of 256 candidates: the declarations
   written in order by a scan over the candidates that end one, an empty one left out,
   each with its function's body by `hearth_abi::index::function_body`.
7. `hearth_index_braces`, one thread a declaration and one for the tokens outside every
   declaration: the partners of the braces written with a stack of the open ones, and a
   `}` without a `{`, a `{` without a `}`, nesting beyond 256 or tokens outside every
   declaration flagged in the status word.

The host's model of the same rules (`hearth_frontend::index::model`) is the oracle:
`hearth-bench index` runs the kernels on a unit and compares nesting, partners,
declarations and status with the model's, timing every kernel.

## Stage 4: declarations read and bound

The grammar of `hearth_abi::declare` reads each external declaration's tokens into
records: its specifier list, its declarators as layers from the name outward, each with
the pointers before it and the array and function suffixes after it, the member and
enumerator lists of the types it defines, its parameter lists, its initializer's tokens
and its attributes. A declarator's parentheses are ambiguous without the typedefs in
scope, so the host reads the declarations in order with the typedefs bound before each
known to it (`hearth_frontend::declare::Unit`), recording where each was bound for the
device, which will read every declaration at once.

The binding pass (`hearth_abi::bind`) folds the declarations in order of position over
a `Tables` trait: the grammar's records by index, and the tables the pass builds — types,
members, parameters, enumerators and the names bound as typedefs, tags, constants and
symbols. A specifier list resolves to a base type; a declarator derives its type from
the base through its layers, from the outermost in; a structure or union is laid out as
its members resolve (`hearth_abi::types::layout`, the x86-64 System V rules with GCC's
bit-field allocation, `packed`, `aligned`, `_Alignas` and `mode`); an enumeration's
enumerators are valued as they are read. Constant expressions — array bounds, bit-field
widths, enumerator values, static assertions — are read by `hearth_abi::expr` and
evaluated through the tables themselves. The attributes a declaration carries are read
for what they bind: `packed`, `aligned` and `mode` for the layout, `weak`, `weakref`,
`alias` and `section` for the symbol, and `asm("...")` for its name in the object file.
Two declarations of a name must agree in kind and type; a typedef's, a tag's or an enumerator's redefinition is reported, as are
members of incomplete type, arrays of incomplete element type and objects of incomplete
type. The host's tables (`hearth_frontend::bind`) are vectors and maps; the rules are
written once for the device's open-addressed tables.

The oracle of the pass is GCC: the host test generates a static assertion for every
size, offset and enumerator value bound and compiles them with the unit. On the SQLite
amalgamation with glibc's headers all 5,825 hold.

The bodies follow in two passes (`hearth_abi::body`, `hearth_abi::sema`). The statement
grammar reads a function's tokens into a statement table: compound statements, the
selections and loops, a `switch` with its cases, `goto` and labels, declarations among
statements (read by the declaration grammar into its own records), expression
statements and inline assembly kept as its tokens; every statement records the tokens
it was read from, and a block's opening and closing tell the context so that the names
a block declares are known only within it. The semantic pass then builds a typed tree
beside the parse tree, bottom-up: a typed node carries its type, whether it is an
lvalue, and the parse node's kind with its operands re-indexed into the typed tree.
Every conversion C applies is a node of its own — the lvalue conversion (a read),
the decay of an array or function designator to a pointer, the integer promotions,
the usual arithmetic conversions, the conversions of an assignment, an argument or a
`return` — so that nothing in the typed tree is implicit; the statements keep their
places, with their typed operands beside them. The scopes of a body are a log: a name
means its last entry, a block's end truncates the log to where the block began, and
the tables' lookups (typedefs, tags, enumerator values) see the log before the unit's
bindings, so the same declaration grammar resolves a block's declarations as it
resolves the unit's. Block declarations are bound by the binding pass with a block
scope; their initializers are typed with them. GCC's builtins are predeclared, the
atomic and sync families typed by what their pointer argument points to. The pass
reports what does not type: an unbound name, an assignment to something that is not a
modifiable lvalue, a conversion the language does not have, a call that does not match
its prototype, a `goto` to no label.

The oracle of the typing pass is GCC's `typeof`: the host test writes the unit again
with a static assertion after every statement, asking GCC whether `typeof` gives each
expression the type Hearth typed it, and compiles the result. On the SQLite
amalgamation all 163,847 assertions hold (expressions holding a bit-field excepted,
as GCC's `typeof` does not take them; the layout oracle covers those members).

The initializers follow (`hearth_abi::init`): each object of static storage duration
that has one is written as its image, a frame per aggregate on a stack the writer owns
— an array's frame carrying its element type, a structure's its members — with an
initializer's items taken into the frames' slots in turn: a braced item opens a list of
its own, an unbraced one descends into sub-aggregates until a scalar takes it, a
designator moves the list's cursor to the slot it names and the items after it follow
that slot, a string fills a character array whole, and a bit-field is written into its
bits. The values are integer constants by `hearth_abi::expr`, floating constants and
address constants read here: an address is a relocation against a symbol — by its
assembler name where `asm("...")` gives one — or against a string the data holds, with
an integer offset scaled by the pointed-to type. The writer runs without an image and
data as the dry run that counts the elements an initializer gives an array of unknown
size. Its oracle is GCC's object file: the host compiles the unit and compares every
initialized object's bytes (`objcopy`) and relocation (`readelf`) with Hearth's; on the
amalgamation 98 objects and 650 relocations agree.

A `static` object declared in a function body has static storage duration and is
written the same way: the typing pass, binding the declaration, hands it to the host
with its initializer, and the host writes it while the object's scope is open (its
initializer may name it). The objects of bodies carry private names, `name.N`, numbered
as GCC numbers them — measured, as GCC's rule is nowhere written: a symbol's private
name is taken when GCC builds the name index of its symbol table, which it walks
newest first, and a body's static object enters the table when the expression that
first reads it is gimplified — the right operand of a plain assignment before the
object stored into, an index before the array indexed, the address of an array passed
to a call after the call's other arguments — the objects a body has that no expression
reads after them (a body's nested blocks before its own objects, both in reverse order
of the source), each body after the one before it. The pass records the uses in that
order (`sema::Context::{static_used, static_used_last}`) and the host numbers the
objects from the last of them. The oracle is GCC's object file again: 104 objects of
the amalgamation's bodies, 1,418 relocations, all labelled and byte-for-byte as GCC's
(`tests/init.rs`).

On the device (`hearth_device::body`) the same grammar reads a body into a region of
global memory laid out by the body's token count alone before anything is read
(`hearth_abi::body::Layout`): every record is read from at least one token, so each of
the nineteen tables — the statements and their links, the expressions and their tokens,
the arguments of the calls, the scope log and the marks of its open blocks, the block
declarations and the declaration grammar's eleven tables — holds at most as many records
as the body has tokens, and a thread that needs more reports `OutOfStorage` for the body
rather than writing past it. A thread takes a body from one counter and reads it whole;
what a name is bound to is decided as on the host, the body's own declarations innermost,
then the unit's typedef names. The unit's bound tables are uploaded whole
(`hearth_abi::sema::UnitTables`), with the host's maps as open-addressed tables
(`hearth_abi::bind::Names`); their records come before the body's own in every index
of a table the two share — the declaration grammar's, the types, the members, the
parameters and the enumerators — so that an index means the same record to the body's
grammar, to the semantic pass and to the host. The region holds the typed tree beside
the parse tree, the log of the body's bindings and the types the typing binds; a
table's capacity follows from the tokens, two parse nodes per token where the pass
parses an initializer's expression again. After reading a body the thread types it
with the host's pass (`hearth_abi::sema::type_body`), bound in depth by the stack the
driver gives the thread (`hearth_frontend::body_gpu::GpuBodyReader::typing_depth`: 48
levels under the 512 KB the kernel is designed for, fewer under less, which the reader
measures once by the sizes the driver takes); a static object of
the body is recorded for the host to write, its initializer checked by the writer as
the host writes it. The host brings its records to the body's indices when it
compares (`hearth_frontend::body_gpu`). A region holds each table at its capacity; a
second kernel (`hearth_body_pack`) copies the records each table holds, as the
lengths say, into one buffer in the order of the bodies, which is what the host
downloads: 13 MiB of the amalgamation's records against the 389 MiB of its regions.

## Toolchain constraints

Recorded in `docs/adr/0001-toolchain-split.md`: host code on stable Rust, device code on
a pinned nightly, compiled by a build script into PTX and loaded through the driver. The
PTX is built for one `target-cpu` (default `sm_75`, the T4 used for validation); other
GPUs use the driver's JIT with the `sm_70` baseline build.
