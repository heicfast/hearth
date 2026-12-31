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

### Earlier runs of the same day

The result directories before the run above record failures on the way to it: the driver
rejecting an unterminated PTX image (`20261231T201442Z`), a deadlocked warp shuffle
(`20261231T202509Z`, superseded after about 13 minutes), a stale dataset version
(`20261231T205332Z`), and the progressive localization of two scan defects through the
per-stage comparison (`20261231T205831Z` onward). They are kept as the record of how the
GPU budget was spent; none of their timings is citable.
