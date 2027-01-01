# ADR 0005: Preprocessor as token-stream passes with a sequential skeleton and speculative parallel expansion

Date: 2027-01-01 · Status: accepted

## Context

Stage 2 takes the lexer's token streams and produces the token stream of the translation
unit after preprocessing: directives executed, inactive regions removed, comments
removed, macros expanded, every token still carrying the file and line it came from.

Preprocessing is sequential by nature: which tokens are active at a point depends on
every directive before it, and a macro invocation may consume the tokens that follow
it (an argument list, or a function-like macro name produced by an expansion that
picks up a `(` from the source). A design that ignores this produces wrong output on
rare inputs. The design below makes the sequential part as small as the directives
and runs everything else in parallel with an explicit, complete rule for the
interactions across parallel boundaries.

The preprocessor's output is tokens, not text: the stages after it consume tokens, so
nothing is lexed twice. The reference project writes preprocessed text and lexes it
again.

## Decision

**Inputs.** Every file of the translation unit's upload set is lexed once. The files
are placed in one source slab, each starting on a 16-byte boundary and padded with
newlines, so that no lexer chunk spans two files; the chunk scan restarts at a file
start. Tokens refer to the slab; the file table maps an offset to its file.

**Pass A — directive decode (parallel).** For every file, the tokens whose line begins
with `#` are grouped into directives (up to the next token that starts a line) and
classified: `define` (with parameter list and replacement range, function-like when
`(` follows the name without whitespace), `undef`, `include`, `include_next`,
`if`, `ifdef`, `ifndef`, `elif`, `else`, `endif`, `line`, `pragma`, `error`,
`warning`, and the null directive. An include name is taken from the raw text of the
line (`"…"` or `<…>`), or from the line's tokens when the name is computed.

**Pass B — skeleton walk (one thread per translation unit).** The walk follows the
directives of the main file in order with a conditional stack and an include stack:
skipped groups are skipped by nesting depth; the expression of every `#if` and
`#elif` that is reached is expanded and evaluated with the macro table as it stands
at that directive; `#include` enters the included file's directive list (a file
included again is walked again, with `#pragma once` and include guards recorded per
file); `#define` and `#undef` append events to the macro table in preprocessing
order. The walk emits:

1. **Segments** of a file's tokens that are active and outside directives, in
   preprocessing order, each with the file, the line mapping in force (`#line`) and
   the macro table position at its start.
2. **The macro table**: per macro name, the chain of definitions and undefinitions
   with the position of each, so that the definition in force at any position is
   found by one lookup.
3. **Diagnostics** for the directive structure itself (unterminated `#if`, `#else`
   without `#if`, `#error` text, a missing header).

The walk reads directives only; it touches no other token. A header that is not in
the upload set is reported by name; the host adds the file and the walk is repeated.

**Pass C — expansion (parallel over segments).** A lookup pass marks every identifier
whose name is defined anywhere in the translation unit; the other tokens are known to
be copied unchanged. The segments are cut into ranges and one worker takes each
range. A worker walks its range from an empty state: tokens between marked
identifiers are copied in bulk; a marked identifier is looked up in the table at its
position and either copied (not defined there) or expanded. Expansion follows the
hide-set algorithm (Prosser's, the one behind the standard's examples): argument
lists are collected, arguments are expanded before substitution except next to `#`
and `##`, stringizing and pasting are applied, the macro's name joins the hide set of
the result, and the result is rescanned together with the following tokens. The
worker may read past the end of its range to complete an argument list or a rescan;
it never writes another worker's output.

Each worker reports the last source token it consumed. Workers are accepted in
order: a worker's output is valid when the previous accepted worker consumed nothing
of its range; otherwise the worker runs again from the first unconsumed token, and
the same check is applied to its successor. The first worker always starts at a
segment start. The outputs of the accepted workers are concatenated in order.

Every worker uses the same expansion code as pass B and the host, over an abstract
token source. An expansion that exceeds the documented limits (nesting depth,
generated tokens per invocation) stops with a diagnostic; nothing is truncated.

**Builtins.** `__FILE__`, `__LINE__`, `__DATE__`, `__TIME__`, `__TIMESTAMP__`,
`__COUNTER__`, `__BASE_FILE__`, `__INCLUDE_LEVEL__`, `__has_include`,
`__has_include_next`, `__has_attribute`, `__has_c_attribute`, `__has_builtin`, and
the predefined macros of the target, which the host supplies as definitions at the
start of the table. The timestamp is supplied by the host so that output is
reproducible.

**Header search.** The host supplies the include search paths (quoted, angled, after
the including file's directory). Name resolution is one shared function over the
file table, used by the walk and by the host when it assembles the upload set. The
host chooses that set by a textual scan of `#include` lines in every file it has;
this is only a guess at which files will be needed, never an input to a
preprocessing decision, and the walk's missing-header report completes the set when
the guess is wrong.

## Alternatives considered

- **Preprocessed text as the stage output.** The reference project's shape. It costs
  a second lex of everything that survives, and the tokens of the parser then have no
  better locations than the text has.
- **One sequential walk over all tokens.** Correct by construction, but about a
  million tokens per translation unit on one thread is tens of milliseconds.
- **Expanding each invocation independently and concatenating.** Wrong whenever an
  invocation consumes following tokens: an argument list crossing the invocation's
  line, or an expansion ending in a function-like macro name followed by `(` in the
  source.
- **Computing safe cut points before expanding.** Deciding whether an expansion
  reaches across a position requires the expansion itself, so the decision would cost
  as much as the speculative run and would still need the repair path.

## Consequences

The work that must be sequential is proportional to the number of directives, not to
the size of the file: about twelve thousand directives in the SQLite amalgamation.

The parallel part is correct for every input. Its speed depends on how often a
worker's expansion reads into the next range, which is frequent where argument lists
are long and ranges are short; the range size is chosen from measurements, and the
degraded case is a sequential execution with identical output.

The stage's output keeps locations through macro expansion, so diagnostics of later
stages can name the invocation's line.

## Verification

1. The expansion and evaluation code is shared between the host and the device and
   is unit-tested against the examples of the C standard (6.10.3.5) and the known
   hide-set cases.
2. The host run of the stage is compared with `gcc -E` on the corpora: the tokens of
   Hearth's output against the tokens its own lexer finds in `gcc`'s output.
3. The GPU run is compared token by token with the host run of the same snapshot,
   including the intermediate arrays (directives, segments, macro table), on the
   Kaggle T4, before any performance figure is reported for the stage.
4. The reference project's preprocessing of the same input is measured in the same
   session for the comparison in `docs/BENCHMARKS.md`.

## Relation to the reference project

The reference project's preprocessor header describes a whole-file scan with
directive pre-decoding, a per-unit sequential pass and a tiled expansion pass with
Bloom filters. Hearth's passes were designed for this project from the semantics of
the language: tokens rather than text as the carrier, a table with positions instead
of filters, the consumed-token rule for parallel boundaries, and one expansion
implementation shared by the host, the sequential walk and the parallel workers. No
source, table or constant is taken from the reference project.

## Record of the implementation order (2027-01-01)

Pass A is implemented and compared with the host on the T4 (`hearth-bench pp-decode`).
The passes that follow are built in the order that keeps every step checkable on the
device:

1. **The macro table as data.** The walk appends events in preprocessing order: for a
   `#define`, the directive record's index; for an `#undef`, the name. Every event
   carries its position, the number of segments emitted before it. A lookup at a
   position finds the latest event of the name at or before it. Per name the events
   are sorted by construction. A table of names to event ranges (open addressing,
   `2 * names` slots) serves both the device workers and the host.
2. **Pass C with the walk on the host.** The segments and the table come from the host
   walk; the device workers expand ranges of segments with the shared engine over a
   device `Context`, and their output is compared token by token with the host's
   expansion. This validates the device storage of the engine (work storage, results,
   hide sets, spelling arena, builtins) before the walk runs on the device.
3. **Pass B on the device.** One thread walks the directives with the same engine and
   writes segments and events; both arrays are compared with the host walk's.

The worker's engine state (`Expander`: 32 runs with a substitution each, 256 frames)
is about 18 KB and lives in local memory on the device; its cost is measured in step 2
before any of it is moved to global memory.
