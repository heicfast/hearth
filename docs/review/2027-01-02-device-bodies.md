# Review: function bodies read on the device (2027-01-02)

Change: `hearth_abi::body` (`Records`, `Layout`, `Bound`, `ScopeEntry`, the kernel's
`Body`, `Status` and `BodyParams`, the error codes a device reports), `hearth_abi::declare`
(`DeclareErrorKind::{code, from_code}`, and `DeclareParams::pack` on them),
`hearth_device::body` (the kernel `hearth_body_read` and its thread body),
`hearth_frontend::body_gpu` (`GpuBodyReader`, the comparison with the host's records),
`hearth-bench`'s `body` command, the notebook's `body-sqlite` steps, the tests
`crates/hearth-frontend/tests/body_gpu.rs`, and the documents that record them.

Reviewed from the points of view the quality policy names. The oracle is the host's
grammar: the kernel's thread body, run over host arrays as the kernel runs on the
device, must read every record of every body as the host's grammar reads it. On the
SQLite amalgamation all 2,544 bodies agree — every statement, link, expression, token
span, argument, block declaration and declaration record. The device run on a T4 is
in the notebook's test mode and is recorded when it completes.

## Correctness

**Method.** The host reads every body into its unit-wide tables and notes each body's
ranges; the device's thread body reads the same bodies into regions laid out by the
token count; the host's records are brought to the body's own indices and compared
record for record. A unit built for the grammar's forms (labels, `goto`, `switch`,
loops, a `for` that declares, a typedef in a block, casts, `sizeof` of a type,
`offsetof`) and the amalgamation are both compared.

**What the comparison needed.** The device's tables are the body's own, indices from
zero; the host's are the unit's. Bringing the host's records to the body is the test's
work, and the first comparisons found only gaps in that rebase (a label's statement, the
expression base, `offsetof`'s specifier list, a specifier list's member range), never a
difference in what the device read.

**A defect found on the way.** `DeclareParams::pack` wrote a declaration error's kind as
the enumeration's raw number, whose first value is 0, while `unpack` reads 0 as "no
error": a declaration the device could not read at its first token would have been
reported as read. Both now use one code pair, and a test packs and unpacks every kind.

**The device run of the declaration kernels.** The T4 run `20270101T213506Z-a1-test`
passed the memory checker and read `tests/data/macros.c` once as the host does, then
reported the typedef table full on every later reading. The thread bodies run over host
arrays read the unit three times in a row without a fault, so the cause is on the
device's side and is not found yet; the launcher now clears the error words before each
reading (a kernel writes one only for a declaration that does not read) and names the
declaration, its error, the names the table holds and its capacity, so that the next run
identifies it.

**Bounds.** A region holds at most one record per token in each table; the proof is that
every record is read from at least one token. A thread that reaches a table's end
reports `OutOfStorage` for its body and writes nothing past it. The marks of open blocks
are the one exception the context cannot report: `open_scope` has no error to return,
and its bound is proved — every mark is a compound statement's, and each has a `{`
token — so reaching it is a trap, as every broken invariant is on the device.

## Performance

The thread body reads the amalgamation in 47 ms against the host grammar's 25 ms: a
name is hashed where it is read, as the declaration kernels do, rather than looked up
in a table of names, and the records are written to global memory rather than to
vectors that grow. The regions take 198 MiB for the amalgamation by the token-count
bounds; tighter bounds per table are a measurement to make once the kernel runs on a
T4.

## Security

The kernel addresses its regions by hand: every index is checked against the layout's
capacity before a write, and the memory checker runs it on a T4 before its timings are
taken. The per-thread stack is a quarter of a megabyte: the body grammar recurses to
256 statements and the expression grammar to 256 operands, with frames of at most 720
bytes as `ptxas -v` reports, and the driver's default is a sixteenth of that.

## API ergonomics

`hearth_abi::body::Layout::of(tokens)` lays a region out; the device's `body_thread`
and the kernel `hearth_body_read` read the bodies a `BodyParams` names;
`hearth_frontend::body_gpu::{GpuBodyReader, host_bodies, differences}` upload, launch,
download and compare. A consumer of the device's records reads them by the body's own
indices with `Layout`.

## Benchmark methodology

`tests/body_gpu.rs` in release mode with `HEARTH_SQLITE` naming the amalgamation; the
timings are of one thread on the host and are not the device's. The device's are
`hearth-bench body`'s: the upload, the kernel and the download of twenty readings under
load, on record with the clock readings around them.

## Addendum: the first run on a T4

The run `20270101T222633Z-a3-test` (`hearth-bench body` under the memory checker)
failed: the kernel's stores of 8-byte records faulted, 65 of them, every one at an
address 4 bytes off a multiple of 8, and the launch failed. The host's run of the same
thread body had passed because x86 stores an 8-byte record at any address, and the
device does not. The regions of two bodies began one after another at the byte
`Layout::bytes` named, which the sizes of the 4-byte tables left a multiple of neither
8 nor of the alignment of the records after them: each table began at an aligned offset
within its region, and the region itself did not.

`Layout::of` now aligns every table to the alignment of its record
(`Records::align`) and rounds a region's size up to the greatest of them
(`Layout::ALIGN`), so that regions packed one after another each begin aligned. The
tests `every_table_starts_aligned_whatever_the_body_and_its_place` (bodies of 1 to
6,000 tokens, packed) and `a_regions_tables_do_not_overlap` hold the property.

The rerun, `20270101T224013Z-a1-test`, passed: twenty steps of twenty, the memory
checker's summary "0 errors" over the kernel's reading of all 2,544 bodies, and no
record differing from the host's. Under the checker the kernel takes 5.0 ms a reading
and the download of the 391 MiB of regions 340 ms: the download, not the reading, is
what the pass costs, and the tables are to be compacted where they were written before
they are downloaded.
