# Review: the expansion workers of pass C

Date: 2027-01-01. Scope: `hearth_pp_expand` and its `WorkerContext`
(`crates/hearth-device/src/pp.rs`), the worker records (`hearth-abi/src/pp/worker.rs`),
the host driver (`hearth-frontend/src/pp_gpu.rs`, `pp_workers.rs`), the `host` feature of
the device crate and `hearth-bench pp-expand`. Reviewed before the merge of commits
`ddc8046`..`3d6d510`; results in `results/20270101T030113Z-a1-test`.

## Correctness

- The engine is the host walk's (`hearth_abi::pp::expand::Expander`); the worker only
  supplies storage and the unit's records, so the question is whether the worker's
  `Context` means what the host's does. The host build of the worker, run task by task
  over exactly sized storage, reproduces the walk's expansion on the gcc corpus at
  ranges 1, 3, 8 and 64, on `macros.c` at 1..4096, and on units with headers and
  `#line`/`#undef` (`pp_workers_host`); Miri finds no undefined behaviour in the macro
  forms, the headers and the `#line` unit.
- Three defects were found and fixed by that test: a task the reading passed over kept
  its run and was emitted; the walk's arena spellings were read with the workers'
  offset convention (the walk's offsets are absolute, the workers' count from the end of
  the shared spellings); and the worker's generated tokens took `space: false` where the
  walk keeps the invocation's spacing.
- Device tokens now carry file-relative offsets, as the host's do; a device token's
  offset used to be absolute in the slab, which the comparison read as a file offset.
- The acceptance rule drops the runs of passed-over and unsettled tasks, so that only
  runs that stand reach the output.
- The GNU comma rule was wrong for a variable argument supplied empty: gcc keeps the
  comma then and drops it only when the call left the variable arguments out. Both forms
  are in the gcc corpus now.

## Security

- `Speller::next` recursed once per spliced line ending inside a token, a depth the
  input chooses; on the device it overflowed the thread's stack on the first call (the
  function's frame alone was 1072 bytes against the driver's 1024-byte default). It is a
  loop now.
- A macro name hashing to zero would vanish from the name table, whose free slots are
  marked by zero; the host reports it as `ExpandError::ZeroNameHash` instead.
- Every storage a worker writes is checked before the write and reported through a
  `WorkerStatus` flag; nothing is truncated silently.

## Performance

- `Expander::new` initialises about 22 KB of local memory per task (32 runs of about
  560 bytes with their `bounds` arrays, 256 frames), and the kernel's frame is 43 KB.
  For units of hundreds of tokens this is invisible next to launch and synchronisation
  (4–9 ms per call on the T4); for the SQLite amalgamation it is to be measured and then
  reduced, most likely by sizing the engine for the workers.
- With `range` 8, 31 tasks took 9 waves on `macros.c`: every invocation crossing a task
  boundary costs a wave. Ranges aligned to positions outside invocations (which pass B
  can mark) would remove most re-runs.
- The driver synchronises after every wave and downloads each task's output and arena
  separately (one `cuMemcpyDtoH` per task per wave); batching into contiguous device
  arrays with one copy per wave is the next change once the output is consumed on the
  device by pass D rather than downloaded.

## Benchmark methodology

- The expansion is timed with host wall time around launch and synchronisation, split
  into the unit's decode and upload, the kernel and the downloads; the first call
  includes the context's stack-size change and module warm-up. All expansion figures in
  the roadmap cite `results/20270101T030113Z-a1-test`, whose `expand64` and
  `expand-input` steps ran without the memory checker; `expand8` runs under it and its
  time is not the expansion's.
- The T4 comparison is device against host walk on the same unit, with the walk itself
  checked against `gcc -E` for `macros.c` and the corpus; the device's result is thereby
  tied to gcc's.

## API

- `WorkerParams` is `repr(C)`, `Copy`, and passed by value; the host's driver and the
  host build's test fill the same struct, so a layout change breaks one of them at
  compile time only if a field is renamed, which the test's exhaustive initialiser
  ensures.
- `pp_workers` holds the device-independent half (the workers' view of a unit, the
  acceptance rule, the errors) and is public so that tests share it with the driver;
  `worker_data` takes the slab's file starts because the walk's tokens count from their
  own file.
- `Context::stack_size`/`set_stack_size` wrap `cuCtxGetLimit`/`cuCtxSetLimit`; the
  driver sets `WORKER_STACK` (16 KiB) before the first expansion, and the kernel's
  doc comment states the bound on its call depth.
