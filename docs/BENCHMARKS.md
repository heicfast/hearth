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
  host reference lexer; the number of mismatching tokens is part of the report. A
  benchmark from a run with mismatches is invalid and must not be cited.
- **Comparisons.** A comparison against another compiler is only valid when both ran on
  the same device in the same session on the same input. Where inputs cannot be made
  identical, the difference is stated next to the numbers.

## Results

No GPU measurement has been recorded yet. The first result will be added when the
Kaggle run described in `docs/SOP.md` completes for the lexer stage.
