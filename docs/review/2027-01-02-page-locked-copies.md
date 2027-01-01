# Review: page-locked memory for the stages' copies (2027-01-02)

A review of the changes that bring `hearth_gpu::PinnedBuffer`,
`hearth_frontend::Staging` and `PinnedSlice` into the lexer's and the expansion's
copies, against the five checklists of `docs/QUALITY_POLICY.md`, by the change's
author, after the measurements in `results/20270101T180110Z-a3-bench` and
`results/20270101T181939Z-a3-bench` had corrected two of its premises. No human
reviewer took part.

## Correctness

- `PinnedBuffer<T>`'s two constructors make every element valid before the buffer is
  a slice: `alloc_pinned` writes a value the caller names into each, and
  `alloc_pinned_uninit` gives `[MaybeUninit<T>]`. The slice views therefore hold for
  every buffer the type can be built as; the fields are private, so no third way
  exists. The `Copy` bound the first version put on the views was dropped for this
  reason: `MaybeUninit` is not `Copy`, and the validity comes from the constructors,
  not from the element type.
- A copy that lands in uninitialised memory exposes only the prefix it wrote:
  `DeviceBuffer::download_prefix_uninit` writes `out.len()` elements, and the
  `assume_init` is over that prefix alone.
- The driver's page-locked memory begins at a page boundary, which the allocation
  checks against the element type's alignment; a type aligned beyond it is refused
  with its memory freed. No type in the crates is.
- `Staging` hands a buffer out in a `PinnedSlice` and takes it back when the slice is
  dropped; a copy made while a slice is still out locks a buffer of its own, so two
  outputs of one lexer never share memory. The slot is a `Mutex` so that the lexer
  stays `Send`; a poisoned lock is opened rather than propagated, since it guards a
  buffer and a duration.
- A copy that fails after the buffer was taken returns the buffer to the slot before
  the error propagates (`receive`), and a growth frees the old buffer before the new
  one is locked, so no more pages are locked than the largest copy needs.
- Checked on the T4 (`results/20270101T175350Z-a3-test`): `lex --verify` and
  `slab --verify` on the corpus, `pp-decode`, `pp-expand` on `macros.c` and the
  corpus under compute-sanitizer's memcheck, and `index`, all with 0 differences; the
  two unit tests of the buffers run there and say so where no device is.

## Performance

The first premise, that pageable transfers cost 18 ms of a 58 ms call, was wrong by
its own run: the expansion's packed outputs were 3.7 ms of it, in transfers of a
megabyte. The second, that page-locked memory is cheaper wherever a copy crosses the
bus, was corrected by `hearth-bench transfer` (`results/20270101T181939Z-a3-bench`):

| Size | Ordinary h→d | Ordinary d→h | Page-locked, either way | Locking, once | Host copy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 KiB | 0.03 ms | 0.03 ms | 0.01 ms | 1.2 ms | 0.00 ms |
| 256 KiB | 0.07 ms | 0.08 ms | 0.03 ms | 0.9 ms | 0.02 ms |
| 1 MiB | 0.29 ms | 0.30 ms | 0.09 ms | 0.9 ms | 0.61 ms |
| 4 MiB | 0.70 ms | 1.01 ms | 0.35 ms | 2.1 ms | 2.9 ms |
| 16 MiB | 2.49 ms | 3.82 ms | 1.3 ms | 9.1 ms | 11.6 ms |

A transfer through page-locked memory is three times as fast; locking is paid once
per buffer; and a copy on the host costs more than the transfer it replaces at a
megabyte, more still when the target's pages are new (the 4 and 16 MiB rows include
faulting them in). The decisions follow:

- The lexer's tokens are handed out where they land (`PinnedSlice`): no host copy, and
  a lock once per buffer size. Into a fresh vector, the driver settles each page on
  the way, which is what made an 18 MB input's tokens cost 64 ms to read.
- The lexer's slab is copied into page-locked memory and uploaded from there:
  `slab_copy` 2.65 ms against 4.06 ms through ordinary memory, the copy included.
- A wave's packed outputs go back to the direct copy into the expansion's arrays, warm
  from the expansion before: through page-locked memory the detour cost a host copy
  the transfer did not pay back (`packed` 3.7 ms a call before, 4.7 with it).
- Page-locked buffers are never made for a single copy: the lock costs more than the
  transfer it would save.

The steady call of the expansion (`expand-sqlite-warm`, 10,240 workers, blocks of 32,
interleaved) is 41.0 ms in `20270101T181939Z-a3-bench` against 48.4 ms in
`20270101T143951Z-a2-bench`. The 6 to 8 ms of that call which no part recorded were
the host allocator's: the comparison of the call before made a spelling per token,
688,156 of them, and freed them, and the next allocation paid for their
consolidation. `DeviceShapes` compares with one buffer, and the time is gone.

## Security

No new input path, dependency or privilege. Two driver entry points are resolved
like the others, `cuMemAllocHost_v2` and `cuMemFreeHost`, and the memory they lock is
bounded by the sizes of the copies the stages make. The Kaggle runner refuses a
credential in any file of a snapshot, as before.

## Benchmark methodology

- `results/20270101T152818Z-a3-bench` measured `tests/data/realistic.c` under every
  step named for the amalgamation: the input was chosen from a list that did not
  name it, and no baseline dataset asked for it. Those steps' figures are of that
  file, not of the amalgamation, and compare with nothing. A test or bench session
  now fetches the amalgamation and fails without it.
- The `lex` step's single call is a first call through fresh buffers: it carries the
  locking of page-locked memory, which later calls do not pay. `locked_ns` names it
  apart from the copies, and `hearth-bench transfer` is the measurement to reason
  from about a copy.
- A session's snapshot leaves `results/` out: the runs are the repository's evidence,
  not a session's input.

## Interface

`PinnedBuffer<T>` is a slice by `Deref`, so the existing `upload` and `download`
methods take it unchanged. `Staging::receive` returns the elements themselves and
`upload_from` performs the upload, so no caller handles the page-locked memory.
`LexOutput::tokens` and `BenchRun::tokens` are a `PinnedSlice<Token>`, which reads as
`[Token]`; `Decoded::tokens` stays a vector, as the record is built on the host too.

## Disposition

Fixed in the commits that add this record. Two decisions above were reversed by the
next measurement, `results/20270101T194747Z-a3-bench`, and both are recorded here:

- A wave's outputs do go through page-locked memory after all — not by way of a host
  copy but by landing in the expansion's own array, a `Lease` the preprocessor keeps
  from one call to the next: the copies fell from 3.9 to 1.4 ms and the faulting of
  fresh arrays from 2.1 to 0.1 ms. The staging copy was the wrong shape of the right
  idea; the array itself was the place.
- The slab is laid out in page-locked memory directly, each byte written once, instead
  of being built in a vector and copied: 3.5 ms against 4.7. The first version filled
  the whole buffer with newlines before writing the files over most of it, which
  wrote the source twice; it now fills the padding between the files only.

The run's record says that the device declaration reader's step was skipped by name:
it fails on the T4 in its author's run as in this one, and is not this work's. Open
after this record, in `docs/ROADMAP.md`: the 20 ms of the call besides the kernels,
and the engine's scan.
