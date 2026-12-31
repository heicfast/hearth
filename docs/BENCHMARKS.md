# Benchmarks

This document records measurements and how they were taken. No number appears here
without a result directory under `results/` that contains the raw samples.

## Methodology

- **Hardware.** NVIDIA T4 (Turing, `sm_75`) on Kaggle, two GPUs per session; every
  result records the device name, compute capability, driver version and the kernel
  module's target architecture.
- **Toolchain.** Rust `1.101.0` for the host and `nightly-2026-12-29` for the kernels;
  the versions are read from the compilers during the run and stored in the report.
- **Inputs.** Committed C sources under `tests/data/`, optionally repeated to reach a
  target size (`--tile`). Repetition keeps the token mix realistic.
- **Timing.** For each input the harness first runs the stage once and records the
  upload, kernel and download times of that call. It then runs the stage
  `--iterations` times with warm buffers and records the wall time of the kernel
  launches plus synchronisation for every iteration. The report keeps all samples; the
  summary reports the median and the best sample and the throughput they imply.
- **Correctness.** In test mode the GPU token stream is compared token by token with the
  host reference lexer, and every intermediate array the kernels write is compared with
  a host model of the pipeline; both are part of the report. A benchmark from a run with
  mismatches is invalid and must not be cited.
- **Attribution.** Each run ships a snapshot identity with the source; the kernel reports
  the identity it read and the runner fails when it differs, so a result is always tied
  to the commit it names.
- **Comparisons.** A comparison against another compiler is only valid when both ran on
  the same device in the same session on the same input. Where inputs cannot be made
  identical, the difference is stated next to the numbers.

## Results

### 2026-01-01 — Lexer, first verified run (`results/20261231T212655Z-a2-test/`)

Environment: Tesla T4 (`sm_75`, 40 SMs), driver 580.178.04 (CUDA 13.0), kernels compiled
for `sm_75` as PTX ISA 7.0 and JIT-compiled by the driver; host rustc `1.101.0`
(4fe83d837), kernels rustc `1.103.0-nightly` (543beefeb); commit `e34f92c`.

Input `tests/data/boundary.c`, 4,065 bytes, 397 tokens, 20 timed iterations:

| Measure | Time |
|---|---|
| Single call: upload | 1,175 µs |
| Single call: six kernel launches with two synchronisations | 2,562 µs |
| Single call: download | 69 µs |
| Single call: total | 3,806 µs |
| Warm iteration (six launches, one synchronisation), median of 20 | 1,242 µs |
| Warm iteration, best | 1,238 µs |

Correctness in the same run: 0 of 397 tokens differ from the reference lexer, and every
intermediate array (per-chunk transition functions and newline counts, block
compositions, safe points, region token counts, block totals) equals the host model.

These times are not a throughput result. The input contains a 2,500-byte line without
whitespace, which one thread tokenizes with dependent byte loads; that region and the
launch overhead dominate at this size. Throughput measurements on 64 KiB to 16 MiB of
realistic code are the next step and will be recorded separately.

### 2026-01-01 — Lexer throughput, 70 KB to 18 MB (`results/20261231T215513Z-a2-bench/`)

Same environment as above (commit `e1026d4` after `9d49fe5` content; the record names the
exact commit). Input `tests/data/realistic.c` repeated N times; 20 iterations each; all
runs verified with 0 mismatching tokens and no stage differences.

| Repeat | Bytes | Tokens | Median kernel time | Best | Throughput (median) | Single call |
|---|---|---|---|---|---|---|
| 1 | 70,952 | 16,516 | 299 µs | 298 µs | 0.24 GB/s | 612 µs |
| 4 | 283,808 | 66,064 | 346 µs | 345 µs | 0.82 GB/s | 1.11 ms |
| 16 | 1,135,232 | 264,256 | 830 µs | 824 µs | 1.37 GB/s | 2.88 ms |
| 64 | 4,540,928 | 1,057,024 | 2.48 ms | 2.48 ms | 1.83 GB/s | 18.8 ms |
| 256 | 18,163,712 | 4,228,096 | 9.50 ms | 9.49 ms | 1.91 GB/s | 69.4 ms |

"Kernel time" is the wall time of the six launches with one synchronisation, warm
buffers; "single call" includes upload, the two synchronisations of the first call and
the download. At the largest size the stage emits 445 million tokens per second.

The corpora in the same run: `boundary.c` 1.37 ms (its unterminated comment makes the
last region 2.6 KB long), `boundary_offsets.c` (67,752 bytes, 17 blocks) 224 µs,
`comments_literals.c` 258 µs, `whitespace_runs.c` 2.51 ms (one 3,000-byte whitespace-free
line, tokenized by one thread).

Reading: throughput settles near 1.9 GB/s, under one percent of the T4's memory
bandwidth, so the stage is bound by latency in the byte-at-a-time walker and not by
bandwidth. Per-kernel driver timing is added next to decide where to optimize.

### 2026-01-01 — Lexer optimization series (18 MB, `realistic.c` ×256, medians of 20)

Per-kernel driver timings in µs; all runs verified with 0 mismatching tokens. Between
sessions the scan kernels vary by up to 2× at this size (thermal and clock state of
the rented GPU), so only changes within one kernel family are compared across rows.

| Run | Commit | scan_chunks | safe_points | count_tokens | emit_tokens | Whole stage, median (best) |
|---|---|---|---|---|---|---|
| `20261231T220136Z` per-kernel baseline | `8ed443d` content | 991 | 945 | 3,232 | 5,593 | 10.9 ms (9.1 ms) |
| `20261231T220853Z` register cache behind a shared reference | `6d5d48f` | 484 | — | 23,579 | 24,359 | 49.0 ms (46.0 ms) |
| `20261231T221447Z` cache owned by the walker, helpers inlined | `ae7f32e` | 567 | 568 | 4,811 | 6,616 | 12.7 ms (9.6 ms) |
| `20261231T222128Z` byte loads in the walkers, 64-bit keyword key, splice probe at `\` only | `fa002d0` | 962 | 946 | 2,527 | 4,226 | 8.8 ms (8.8 ms) |
| `20261231T222647Z` further: no line tracking while counting, successor byte on demand | `f2217e3` | 923 | 907 | 2,716 | 4,483 | 9.2 ms (9.2 ms) |
| `20261231T224150Z` vector token store, hashed keyword lookup | `ca26ce5` | 989 | 967 | 2,899 | 4,129 | 9.1 ms (4.6 ms) |


What the series established:

- The two region walkers (`count_tokens`, `emit_tokens`) hold about 77% of the stage.
  Probes at 4.5 MB (`20261231T223216Z`, `20261231T224150Z`): region lookup 12 µs; walk
  without stores 444 → 380 µs; walk with stores 777 → 568 µs. The walkers are bound by
  instruction issue, not by memory latency: a register cache of vector loads made them
  1.2–1.5× slower while it nearly halved the pure scan loops.
- Each token was written with three scattered stores; it is now one vector store. Every
  identifier compared its key with all 37 keywords; a compile-time-verified hash does it
  in one step.
- Two changes (skipping line tracking while counting, fetching the successor byte on
  demand) made no difference beyond session noise.
- The stage still walks every byte twice. Removing one pass is the next structural step.

### 2026-01-01 — Comparison with the reference compiler's lexing stages

Runs `results/20261231T231830Z-a2-bench/` (Hearth commit `3b27809`) and
`results/20261231T232421Z-a2-bench/` (commit `11a8c0a`, after the specialized comment
and literal skipping). The reference compiler (`gpucc`, commit `15c7fcf`, built with nvcc 13.2 for `sm_75`, Arch D)
and Hearth ran on the same T4 in the same session. Its `--profile` output reports the
DFA scan (`DFA`) and the tokenization (`Tok`) separately; both are listed.

| Input | Reference: bytes lexed | DFA + Tok | Hearth: bytes lexed | Median (best) |
|---|---|---|---|---|
| `realistic.c` | 60 KB after its preprocessor | 0.04 + 0.30 = 0.34 ms (0.05 + 0.32 = 0.37 ms) | 70,952 raw | 0.14 ms (0.19 ms) |
| `sqlite3.c` (SQLite 3.47.2 amalgamation, 9,195,458 bytes) | 2.58 MB after its preprocessor | 0.16 + 1.26 = 1.42 ms (0.25 + 1.54 = 1.79 ms) | 9,195,458 raw | 13.1 ms (14.0 ms); best 6.5 ms |

Input difference, stated: the reference lexes the output of its own preprocessor, which
strips comments and expands macros (9.2 MB become 2.58 MB, 645,353 tokens); Hearth
lexes the raw file (1,127,737 tokens) because its preprocessor is a later milestone.
Per byte of what each side lexes, the reference runs at 1.4–1.8 GB/s and Hearth at
0.66–0.70 GB/s median on this file (1.4–1.6 GB/s in its best iterations), against about
2 GB/s on Hearth's realistic corpus.

Reading: on the small input Hearth's whole stage is faster than the reference's two
lexing stages; on SQLite the reference's lexer is several times faster per byte when
Hearth's median is compared, and equal per byte when Hearth's fastest iterations are.
Hearth's iterations of this file fall into two groups exactly 2 ms apart in ratio,
which is the signature of a change in the GPU's clock during the run rather than of
the input; the reference reports one measurement per stage, taken in whatever clock
state its process found. The clock state of every iteration is therefore recorded
from the runs of 2027-01-01 on (`run.json`, `bench_clock_mhz`); until that record
exists, the size of the gap is not settled.

The reference's host link step fails on inputs without `main`, so its exit code is 1
although its GPU stages completed and the profile was printed; its complete SQLite
pipeline in these sessions: preprocess 62–98 ms, declarations 29–48 ms, sort 35 ms,
parse to IR 34–50 ms, register allocation 4–5 ms, lowering 8–11 ms, ELF 0.7 ms; GPU
total 0.2 s.

### Earlier runs of the same day

The result directories before the run above record failures on the way to it: the driver
rejecting an unterminated PTX image (`20261231T201442Z`), a deadlocked warp shuffle
(`20261231T202509Z`, superseded after about 13 minutes), a stale dataset version
(`20261231T205332Z`), and the progressive localization of two scan defects through the
per-stage comparison (`20261231T205831Z` onward). They are kept as the record of how the
GPU budget was spent; none of their timings is citable.
