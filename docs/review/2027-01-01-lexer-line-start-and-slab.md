# Review: line-start state, block scan barrier, slab lexing, include_next

Date: 2027-01-01 · Scope: `hearth-abi` state machine (`lex_state.rs`, `LexParams`),
`hearth-device` lexer kernels (`lex/mod.rs`, `lex/scan.rs`), `hearth-frontend` lexer
stage, host model and tests, `hearth-bench slab`, the Kaggle notebook's test mode, and
the preprocessor's header resolution and `#warning`.
Reviewer: the author, against the checklists of `docs/QUALITY_POLICY.md`. No independent
human review has taken place.

## Correctness

- **Fixed and validated on a T4.** The first-on-line flag of a region's first token was
  derived by scanning backwards over whitespace, which cannot see a comment. It is now a
  scanned effect of the byte stream, like the lexical state. `results/20270101T004718Z-a1-test`:
  0 mismatching tokens and 0 differing arrays on the four corpus inputs.
- **Fixed and validated on a T4.** A backslash inside a block comment body had no state,
  so a spliced newline there would have counted as a line break. The state machine has
  fourteen states.
- **Fixed; T4 validation in `results/` of the run labelled `scan-barrier-slab`.** Every
  block scan now ends with a barrier after its reads. Before, a kernel running two scans
  on the same shared slots could read a slot already rewritten by the next scan; the T4
  showed one block total as 1 instead of 24576 (`results/20270101T005554Z-a1-test`). The
  hazard was present in every earlier validated run and lost nowhere else.
- **Fixed on the host; T4 validation pending as above.** Files laid out as a slab: a
  file-start chunk resets the lexical state and the line-start effect and owns a region
  from the file's first byte; a file that ends inside a comment is a warning. The host
  test that walks slab regions with their modelled entry state found the model taking
  the entry state before the reset; the kernels were not affected.
- **Fixed, differential test against gcc.** `#include_next` in a file that no search
  directory holds searches from the first directory (gcc's rule for the primary file,
  confirmed by the test for a file included by its path). `pp_check` on
  `/usr/include/limits.h` and on the SQLite amalgamation with the system headers is
  identical to `gcc -E` (687,903 tokens, 147 files).
- **Added.** `#warning` is recorded with line, file and text; it was dropped silently.
- **Open.** An unterminated string or character literal at the end of a file is lexed
  as ending at the newline, as the reference lexer does, without the diagnostic gcc
  gives. Recorded under the diagnostics item of M2.
- **Open.** The token comparison of the slab check is per file against the reference
  lexer; the padding bytes between files are not compared to anything, since they hold
  no token by construction.

## Performance

- The first version of the line-start scan tripled the safe-point kernel's time
  (13–24 µs → 67–94 µs on the corpus inputs) because its second chain of state
  comparisons kept the compiler from unrolling the per-byte loop, and made the block
  kernel scan once per block (about 2 ms projected for the SQLite input). One table
  lookup per byte for the state and the effect, and a two-level scan of the effects,
  brought the kernel back to 12–18 µs (`results/20270101T005554Z-a1-test`). The trailing
  barrier of every scan costs one `bar.sync` per scan; its cost on the SQLite input is
  to be read from the next bench run.
- `file_at` is a binary search over the file table per thread in three kernels. For a
  translation unit of a few hundred files that is nine cached loads; to be measured
  when stage 2 runs on real header sets.

## Security

- The file table is read through raw pointers in the kernels under the documented
  invariant that the first offset is zero and every offset is on a chunk boundary; the
  host builds the table (`Slab::new`) and nothing else writes it. A table that does not
  start at zero would make `file_at` subtract one from zero; the invariant is stated on
  the field and checked by the slab test's layout.
- The slab's total size is checked against the lexer limit before upload; a file whose
  padding would overflow `u32` cannot exist because each file is at most the limit.

## Benchmark methodology

- Kernel timings are medians of 20 driver-measured iterations after a one-second warm-up,
  with the GPU clock recorded per sample; all samples of the runs cited ran at 1590 MHz.
- The comparison of the three runs in this review uses the same account, the same GPU
  type and the same inputs, in test mode.

## API ergonomics

- `GpuLexer::lex` keeps its single-file form; `lex_slab` and `bench_slab` take a `Slab`
  that the caller builds once. `LexOutput` carries the slab so that offsets can be
  mapped to files.
- `Header.directory` is `Option<String>`: `None` states directly that the file was found
  by no search directory, which is what `#include_next` needs to know.
