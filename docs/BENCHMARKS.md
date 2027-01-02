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
lexing stages. On SQLite the comparison depends on the GPU's clock during Hearth's
iterations, which the earlier runs did not record; the next section settles it.

The reference's host link step fails on inputs without `main`, so its exit code is 1
although its GPU stages completed and the profile was printed; its complete SQLite
pipeline in these sessions: preprocess 62–98 ms, declarations 29–48 ms, sort 35 ms,
parse to IR 34–50 ms, register allocation 4–5 ms, lowering 8–11 ms, ELF 0.7 ms; GPU
total 0.2 s.

### 2027-01-01 — The GPU's clock during a run, and the order of inputs

Run `results/20261231T233532Z-a3-bench/` (commit `062296e`): two inputs of the same
size in one session, with the clock, power and throttle state of the T4 sampled every
200 ms beside the benchmark and the clock of every iteration looked up from it
(`run.json`: `clocks`, `bench_clock_mhz`). Both inputs: 0 mismatches.

| Input | Bytes | Clock of all 20 iterations | Median | Kernels: count / emit |
|---|---|---|---|---|
| `sqlite3.c` (measured first) | 9,195,458 | 930 MHz | 8.41 ms | 3.65 / 3.99 ms |
| `realistic.c:128` (measured second) | 9,081,856 | 1590 MHz | 1.88 ms | 0.59 / 0.79 ms |

The clock log of the benchmark step shows the device raising its clock under load in
steps: one row at 300 MHz (reported as idle), one at 585 MHz, six at 930 MHz, then
1575 and 1590 MHz, with no throttle reason reported. In the earlier runs of this file
the iterations fell into two groups a factor of two apart (13.1 ms and 6.5 ms); that
factor is the clock, not the input. The reference compiler measures each stage once,
in the clock state its process finds, which at the start of a process is the low one.

Reading of the comparison above with the clock known: at 930 MHz Hearth lexes the raw
SQLite file in 8.4 ms; scaled by the clock to 1590 MHz that is 4.9 ms, or 1.9 GB/s,
above the reference's 1.4–1.8 GB/s for the stages that lex its preprocessed 2.58 MB.
The benchmark now warms the device before its first input so that every input is
measured in the sustained clock state; the direct measurement is in the next section.

What remains is a difference between the two inputs at the same clock. The probes ran
at 1590 MHz on both: the counting walk takes 1.84 ms on `sqlite3.c` and 0.59 ms on
`realistic.c:128` for the same number of bytes, and the search for the regions'
starts took 98 µs against 15 µs. The latter had a cause and is fixed (the next
section); the former is open. The files differ in composition: 44% of the SQLite
file's bytes are comments against 12% in the generated corpus, which has 24%
whitespace against 15%, and the corpus carries 2.1 million tokens against 1.1
million.

### 2027-01-01 — Region starts in constant time; the comparison at the sustained clock

Run `results/20261231T235341Z-a2-bench/` (commit `14c1b5b`), after two changes: the
search for a region's start became two loads (a prefix maximum over the safe
positions, see ADR 0004) and the benchmark warms the device for one second before
its timed iterations. Both inputs: 0 token mismatches and 0 differences in the
eleven intermediate arrays the host models.

| Input | Bytes | Clock of all 20 iterations | Median | Count / emit walk |
|---|---|---|---|---|
| `sqlite3.c` | 9,195,458 | 1590 MHz | 4.77 ms | 2.05 / 2.24 ms |
| `realistic.c:128` | 9,081,856 | 1485 MHz (power cap) | 2.19 ms | 0.69 / 0.92 ms |

The probe of the region-start search takes 19 µs on the SQLite file (98 µs before)
and 21 µs on the generated corpus: the walk-back through comment text is gone. The
seventh kernel costs 10 µs.

Reading against the reference (section above): measured directly at 1590 MHz,
Hearth lexes the raw 9.2 MB file at 1.93 GB/s; the reference lexes its preprocessed
2.58 MB at 1.44–1.82 GB/s on the same device. The two lex different inputs, and
Hearth's figure includes the comments and inactive text that the reference's
preprocessor removed first. The per-byte difference between the two inputs of the
table remains (the counting walk: 1.73 ms against 0.61 ms in the probes of this
session) and is recorded as open.

### Earlier runs of the same day

The result directories before the run above record failures on the way to it: the driver
rejecting an unterminated PTX image (`20261231T201442Z`), a deadlocked warp shuffle
(`20261231T202509Z`, superseded after about 13 minutes), a stale dataset version
(`20261231T205332Z`), and the progressive localization of two scan defects through the
per-stage comparison (`20261231T205831Z` onward). They are kept as the record of how the
GPU budget was spent; none of their timings is citable.

### 2027-01-01 — The expansion at a sustained clock, against the reference compiler

`hearth-bench pp-expand` brings the GPU to a named clock state before it times an
expansion (`--clock cold`, `warm` or the default `any`): the expansion itself leaves the
GPU idle for more of its time than not, and a T4 raises its clock only under sustained
work, so the state is reached with the lexing kernels alone. Every variant's record
carries the clock read before and after each timed call (`clock` in the variant, by the
device's PCI name). The notebook runs the reference compiler in the cold and the warm
state as well (`run.json`: `comparison`), loading the GPU with Hearth's lexing before
the warm run.

`results/20270101T115239Z-a2-bench`, one session, the SQLite amalgamation, 0 differences
in every variant:

| Compiler and clock state | Upload | Preprocessing | Lexing the result | Download | Whole |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference, idle GPU at 375 MHz, rising while it runs | 3.36 ms | 143.75 ms | 1.50 ms | 3.41 ms | 152 ms |
| Hearth, idle GPU at 585 MHz | | 82.5 ms | | | 82.5 ms |
| Reference, sustained at 1590 MHz | 2.80 ms | 49.25 ms | 1.10 ms | 2.43 ms | 55.6 ms |
| Hearth, sustained at 1590 MHz | | 50.5 ms | | | 50.5 ms |

Hearth's figure is the whole expansion from the walk's output: the lexing of the unit on
the device (7 ms), the marks (0.7), the kernels (14 to 17 by wave size), the download of
the outputs (14) and the host's work and transfers (14). The reference's preprocessing
kernel alone is 49.25 ms. The two preprocessors are not compared token for token: the
reference's output is 2.58 MB of text that its lexer reads again, Hearth's is 688,156
tokens checked against the host walk. The session's host was faster than the one of
`20270101T110326Z-a2-bench`, where the same work took 133 ms from an idle GPU: times
compare within a run.

The phases of the expansion before the kernels are timed apart in the record from
`20270101T124015Z-a2-bench` on (`slab`, `lex`, `plan`, `tables` in `steady_ns`), and the
kernel's own work between its operations by phase (`op_ticks` from index `OP_SCAN` on):
the scan over a run's frames is 55% of a task's ticks, the steps of a substitution
34%, the timed operations a tenth. From the next commit the scan's starting of an
invocation (`OP_BEGIN`) and its collecting of the arguments (`OP_COLLECT`) are timed
apart as well; no run has carried them yet.

### 2027-01-01 — The engine's work by operation

`results/20270101T133829Z-a2-bench` is the first run whose record carries the engine's
ticks by operation, the four phases of a scan apart (`op_ticks` and `ops` in each
variant). The SQLite amalgamation, 688,156 tokens, 0 differences in every variant. The
share of each operation in the ticks a variant's kernels spent, on a GPU sustained at
1590 MHz, a wave of 10,240 tasks in blocks of 32 threads (the cold run, at 585 MHz, and
the other waves and blocks differ from these shares by at most two points):

| Operation | Share | Ticks |
| --- | ---: | ---: |
| Scanning a substitution's replacement list for names and `#` | 56.9% | 54,353 M |
| Starting an invocation: the name's macro looked up, the frame pushed | 17.1% | 16,331 M |
| Stepping to the next token of the replacement list | 9.7% | 9,290 M |
| Collecting the invocation's arguments | 7.2% | 6,883 M |
| Reading a token of the input | 3.3% | 3,193 M |
| Writing a token to the output | 1.7% | 1,668 M |
| Reading a name | 1.5% | 1,438 M |
| Looking up a macro's definition | 0.9% | 867 M |
| The rest: the hide set, the generated and bounded token, the spelling, the paste and the stringizing | 1.7% | 1,607 M |

The whole of a scan, the first four rows, is 91% of the engine's ticks, and the
operations on tokens the remaining 9%. The expansion read the input 1,080,410 times and
wrote 1,174,721 tokens, for an output of 688,156; the scan works once over every token
of every replacement list, which is where the emitted tokens come from. What the scan
does with each of them is the engine's cost, and it is where the next change of the
engine goes.

The same variant's steady call took 51.1 ms: the upload 16.7, the lexing and the
reading back of its result 9.1, the plan and the tables 1.2, the marks 0.7, the kernels
16.9 and the download of the outputs 13.7. The transfers of the source up and the
outputs down are 30 ms of the 51, at the rate of a pageable transfer; the kernels are
a third of the call.

### 2027-01-01 — The production expansion, the index on the device, and register limits

`results/20270101T143951Z-a2-bench` is the first run of the workers built without their
operation counting (`--no-count`): the figures are of the code a compile runs. The SQLite
amalgamation, 688,156 tokens, 0 differences in every variant, on a GPU sustained at
1590 MHz (`expand-sqlite-warm`, the steady call):

| Workers a wave, block, layout | Upload and lexing | Kernels | Download and host work | Whole call |
| --- | ---: | ---: | ---: | ---: |
| 10,240, 32 threads, interleaved | 34.6 ms | 14.9 ms | 13.7 ms | 58.0 ms |
| 10,240, 32 threads, packed | 27.4 ms | 14.4 ms | 11.8 ms | 48.4 ms |
| 32,768, 32 threads, interleaved | 26.6 ms | 12.4 ms | 11.1 ms | 44.8 ms |
| 32,768, 32 threads, packed | 27.3 ms | 11.9 ms | 10.7 ms | 44.6 ms |

The reference compiler in the same clock state took 49.25 ms for its preprocessing
kernel and 55.6 ms with its transfers (`20270101T115239Z-a2-bench`; this session's host
was slower than that one's, so the whole-call figures do not compare across the two
sessions, and the kernels' do within a margin). Hearth's kernels are a quarter of the
reference's; the rest of Hearth's call is the host's: the upload of the source, the
lexing and the reading back of the lexed tokens, and the per-wave work between the
kernels. From an idle GPU the packed call takes 73.3 ms, its kernels 32.5.

The operation counting costs the kernels about 2.5 ms: the same variants took 16.9 and
16.3 ms with it (`20270101T133829Z-a2-bench`).

**Register limits** (`expand-sqlite-registers`, waves of 10,240, 20,480 and 40,960 tasks
over blocks of 256 threads): the kernel as the assembler lays it out holds 255 registers
a thread, 11,440 bytes of local memory, and one block a multiprocessor. Assembled under
a limit of 128 registers it holds 11,872 bytes of local memory and two blocks a
multiprocessor, and its time is 18.6, 16.5 and 16.1 ms; under 96, 19.4, 17.7 and
17.6 ms; under 64, 21.0, 19.5 and 23.4 ms. Every limit makes it slower: what the extra
resident threads hide is less than what the spills cost. The engine's cost is not
waiting that more threads would hide; it is the traffic through the local frame, which
the limits only grow.

**The structural index on the device** (`index-sqlite`, the same run): the kernels'
index equals the host's model on the amalgamation — 688,156 tokens, 7,073 declarations,
2,544 of them functions — and takes 46.7 ms, against the model's 18.5 ms on the host.
Two kernels hold 40 of the 46: `hearth_index_declarations` (31.0 ms) and
`hearth_index_braces` (9.3 ms), each one block reading the unit's tokens in order, a
thread at a time. The seven others take 0.4 ms together. Both are made parallel in the
next change: the partner of a `}` is the last `{` before it at the same nesting, which
the nesting array answers block by block, and a function's body is found among the
declaration's top-level tokens alone, by the partners.

`results/20270101T143951Z-a1-bench` ran the same steps on `tests/data/realistic.c`, as
the amalgamation's download failed there; its index of that file agrees with the model's.

The parallel index's first passing run is `results/20270101T152818Z-a3-bench` (the
T4 at 585 MHz, `tests/data/realistic.c`, 16,516 tokens in 65 blocks): the device's index
equals the model's, 252 declarations, in 0.47 ms, of which the eleven kernels take
0.18 ms together; the model's on the host takes 0.18 ms. The amalgamation's timing with
these kernels awaits a run that fetches it.

### 2027-01-02 — Copies through page-locked memory; the steady call at 37 to 43 ms

`results/20270101T184656Z-a3-bench` (the workers without their operation counting). The
T4 host's copies, by `hearth-bench transfer` — the median of 20 copies through memory
the host allocated as ordinary, through memory locked for the device, and the cost of
the lock, once per buffer:

| Size | Ordinary, h→d | Ordinary, d→h | Page-locked, either way | Locking, once |
| --- | ---: | ---: | ---: | ---: |
| 64 KiB | 0.03 ms | 0.03 ms | 0.01 ms | 1.2 ms |
| 256 KiB | 0.07 ms | 0.08 ms | 0.03 ms | 1.0 ms |
| 1 MiB | 0.29 ms | 0.31 ms | 0.09 ms | 0.9 ms |
| 4 MiB | 0.70 ms | 1.02 ms | 0.33 ms | 2.2 ms |
| 16 MiB | 2.49 ms | 3.89 ms | 1.3 ms | 10.3 ms |

A transfer through page-locked memory runs at 12 GB/s at every size, three times the
rate through ordinary memory; the lock costs a millisecond up to a megabyte and half a
millisecond per megabyte beyond. The lexer therefore keeps its buffers page-locked from
one call to the next and hands its tokens out where they lie (`PinnedSlice`), and copies
the slab into page-locked memory before uploading it. The first call through fresh
buffers pays the lock, which the record names apart (`locked_ns`); a later call over the
same buffers does not.

The lexer's whole call on an 18 MB input (4,228,096 tokens; `bench`, `realistic.c:256`),
before (`20270101T143951Z-a2-bench`) and after:

| | Upload | Kernels | Download | Lock, once | Whole call |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before, tokens into a fresh vector | 10.05 ms | 4.44 ms | 63.75 ms | — | 78.25 ms |
| After, first call | 16.17 ms | 4.16 ms | 40.86 ms | 42.18 ms | 61.19 ms |
| After, the copies without the lock | 14.8 ms together | 4.16 ms | | — | 19.0 ms |

Into a fresh vector the driver settles each page of the target on the way, which is
what the download cost; the kernels ran at the GPU's idle clock in both runs' `bench`
step, and are not the sustained figures above.

The expansion of the SQLite amalgamation, 688,156 tokens, 0 differences in every
variant, on a GPU sustained at 1590 MHz (`expand-sqlite-warm`, the steady call). The
kernels took the same time as in `20270101T143951Z-a2-bench` on the same settings
(14.5 against 14.4 ms; 12.0 against 11.9), so the whole calls compare:

| Workers a wave, block, layout | Before | After | Of the after: kernels | transfers and host |
| --- | ---: | ---: | ---: | ---: |
| 10,240, 32 threads, interleaved | 58.0 ms | 43.0 ms | 15.0 ms | 28.0 ms |
| 10,240, 32 threads, packed | 48.4 ms | 41.5 ms | 14.6 ms | 27.0 ms |
| 32,768, 32 threads, interleaved | 44.8 ms | 38.9 ms | 12.6 ms | 26.3 ms |
| 32,768, 32 threads, packed | 44.6 ms | 37.3 ms | 12.0 ms | 25.3 ms |

Three changes account for the difference. The bench's comparison of each call made a
spelling per token, 688,156 allocations and frees, and the next call's first allocation
paid the allocator for consolidating them: 6 to 8 ms of every steady call, located in
`20270101T180110Z-a3-bench` as the time before the layout and gone once the comparison
holds one buffer (`collected_ns`, zero in every variant of the two runs after). The
slab's copy to the device runs through page-locked memory: 2.6 ms against 4.1. The
reference compiler was not attached to this session, so the comparison with it stands
as the `2027-01-01` section records it; the steady call is now 37 to 43 ms against its
55.6 ms in that session, whose host was the faster.

## The declaration pass on the host (2027-01-02)

The SQLite amalgamation preprocessed as gcc's headers leave it (688,156 tokens), read
and bound by the host in a release build of this sandbox; the GCC oracle generated from
the bound tables and compiled with `gcc -std=gnu99 -fsyntax-only`.

| Measure | Value |
|---|---|
| Declarations read (`hearth_frontend::declare`) | 7,115 in 30.3 ms, 0 errors |
| Declarations bound (`hearth_frontend::bind`) | 7,115 in 4.4 ms, 0 errors |
| Symbols / types / members / parameters / enumerators | 5,873 / 8,652 / 2,708 / 14,748 / 377 |
| Static assertions generated and accepted by GCC | 5,825, 0 rejected |
| Static initializers written (`hearth_frontend::init`) | 98 objects, 242 strings, 650 relocations in 1.3 ms, 0 errors |
| Objects and relocations byte-for-byte GCC's object file (`gcc -c`, `readelf`, `objcopy`) | 98 and 650, 0 differ |
| Static objects of function bodies written (`hearth_frontend::init::block_objects`) | 104 objects (103 initialized), 1,418 relocations, 0 errors |
| Static objects of bodies byte-for-byte GCC's object file, private names included | 104 and 1,418, 0 differ |
| Function bodies read (`hearth_frontend::declare::Unit::read_body`) | 2,544 bodies, 73,646 statements in 21 ms, 0 errors |
| Function bodies typed (`hearth_abi::sema`), the bodies' static objects written as they are bound | 2,544 bodies, 374,186 typed nodes, 104 static objects in 57 ms (53 ms without the objects), 0 errors |
| Expression types judged by GCC's `typeof` (`tests/sema_gcc.rs`) | 163,847 static assertions over 2,527 bodies, 0 rejected |
| Declarations read by the device's kernels on a T4 (`hearth-bench declare`, `tests/data/macros.c`, under the memory checker; `results/20270101T221522Z-a2-test`) | 23 declarations: counting 1.4 ms, writing 2.2 ms per reading; 20 readings, 0 records differ |
| Function bodies read by the device's thread body over host arrays (`hearth_device::body`, `tests/body_gpu.rs`) | 2,544 bodies in 55 ms (the host's grammar: 25 ms); 389 MiB of regions; 0 records differ from the host's |
| Function bodies typed by the device's thread body over host arrays (`hearth_device::body`, `tests/body_gpu.rs`) | 2,544 bodies, 374,186 typed nodes, 104 static objects in 202 ms (the host's pass: 86 ms); 0 typed nodes, types or static objects differ from the host's |
| The records of the amalgamation's bodies as the device writes them, and packed for the download (`hearth_device::body::pack_thread`) | 389 MiB in the regions at the bodies' token capacities; 13 MiB packed as the tables' lengths say, read back identical |
| Function bodies read by the device's kernel on a T4 (`hearth-bench body`, `results/20270101T224013Z-a1-test`, under the memory checker) | 2,544 bodies, 303,964 records: the kernel 5.0 ms a reading, the download of the 391 MiB of regions 340 ms; 0 errors, 0 records differ from the host's |

The assertions cover the `sizeof` of every complete structure, union and enumeration by
tag and by typedef, the `offsetof` of every named member that is not a bit-field, the
`sizeof` of every typedef and object of known size, and the value of every enumerator.


## The passes over the amalgamation on a T4 (2027-01-02)

Run `20270102T052721Z-a3-bench` (`hearthjpg`, T4, commit `7cc1101`, kernel 432.6 s):
the host's tests, the release build, and the GPU steps in the bench mode's order, on
the SQLite amalgamation as gcc's headers leave it (688,156 tokens, 2,544 bodies).

| Step | Result |
|---|---|
| Host tests (`cargo test --workspace`, the encoder's oracle among them) | 206.6 s, exit 0 |
| Release build of the workspace | 97.1 s, exit 0 |
| Lexing benchmarks (`bench`, 8 inputs, 20 iterations, verified) | 12.3 s, exit 0 |
| Probe of the region walkers | 2.9 s, exit 0 |
| Clock probes | 0.8 s, exit 0 |
| Page-locked transfers | 1.1 s, exit 0 |
| Expansion of `counter.c` | 3.5 s, exit 0 |
| Index over the amalgamation | 6.6 s, exit 0; 688,156 tokens, 7,072 declarations, 2,544 functions, 11.0 ms of kernel time |
| Declarations over the amalgamation | 8.9 s, exit 0; 118,498 records, 42.4 ms of host time |
| Function bodies over the amalgamation | **exit 1 in 7.3 s: `cuMemAlloc_v2 failed: CUDA_ERROR_OUT_OF_MEMORY (2)`** |

The body pass's regions are 804 bytes a token (28 tables, the typed records four a
token and the expressions and spans two), 553 MiB for the amalgamation's bodies; the
T4 has 16 GiB. A refusal at that size is a sizing fault or an allocation the pass
does not need, and the error did not say which size was refused: from commit
`d08d462`'s successor a refused allocation reports the bytes asked for and the memory
the device had left (`hearth_gpu::Error::Allocation`), and the next bench run measures
it. The type pass and the lowering over the amalgamation wait on it.


## The body pass over the amalgamation fills a T4 (2027-01-02)

Run `20270102T074914Z-a3-bench` (`heicjpg`, T4, commit `026fa45`, kernel 472 s of
its 7,100 s on the queue and the run) and the test run `20270102T080751Z-a1-test`
(`umar0x`, the same commit, 275 s): the host's tests, the release build and the GPU
steps of the bench and the test modes, both ending at the body pass.

| Step (bench mode) | Result |
|---|---|
| Host tests (`cargo test --workspace`) | 255.5 s, exit 0 |
| Release build of the workspace | 96.7 s, exit 0 |
| Lexing benchmarks (8 inputs, 20 iterations, verified) | 12.3 s, exit 0 |
| Region probe, clock probe, page-locked transfers, `counter.c` expansion | 2.9 / 0.9 / 1.1 / 3.7 s, exit 0 |
| Index over the amalgamation | 7.0 s, exit 0; 688,156 tokens, 7,072 declarations, 2,544 functions, 11.2 ms of kernel time at 585 MHz |
| Declarations over the amalgamation | 9.0 s, exit 0; 118,498 records, 45.8 ms of host time at 1,590 MHz |
| Function bodies over the amalgamation | **exit 1 in 7.3 s: `cuMemAlloc_v2 of 24 bytes failed: CUDA_ERROR_OUT_OF_MEMORY (2); the device then had 2/14911 MiB free`** |

The test mode (host tests 264.5 s, build 102.5 s, the lexing steps, the index in
29.5 s and the declarations in 34.4 s over `macros.c`, 0 records differing from the
host's) ends at the body pass under the memory checker with the same refusal: 0
errors reported before it.

The refusal is of 24 bytes with 2 MiB of 14,911 left: the body pass fills the
device. Its regions are 804 bytes a token, 553 MiB for the amalgamation's bodies, so
something in the pass allocates more than twenty times that — a region per body or
per thread block sized by the capacity of the largest, or an allocation the loop
never gives back. The type pass and the lowering over the amalgamation wait on it.

## The emitted code's running time against GCC's `-O0` (2027-01-02)

`tools/perf/speed.py`: five loop-heavy programs (an integer loop, recursive `fib(30)`,
a floating loop, a memory sum over 64 KiB, a loop passing and returning 8-byte
structures by value), each compiled by `gcc -std=gnu99 -O0` and by `hearthc -c`
(the allocated scheme, linked with gcc), run alternately five times after a warm run,
the medians compared, the printed checksums required equal. Host of this sandbox,
release build of `hearthc` at the commit named:

| Program | GCC `-O0` | Hearth `-O0` | Hearth / GCC |
|---|---|---|---|
| `intloop` | 85.7 ms | 83.9 ms | 0.98 |
| `fib` | 7.4 ms | 6.4 ms | 0.87 |
| `doubleloop` | 56.8 ms | 54.6 ms | 0.96 |
| `memsum` | 55.7 ms | 55.9 ms | 1.00 |
| `structs` | 115.5 ms | 113.8 ms | 0.99 |
| Geometric mean | | | **0.96** |

With the optimizer tier 1 (`hearthc -O1`: a call to a small function of the unit
takes that function's records; `docs/review/2027-01-02-x86-emission.md`), the same
five programs in the same run, GCC's column measured alongside. The first measurement
of this table was taken with the pass failing to recognise a parameter, so that an
inlined body read its parameter from a slot of the caller's frame that nothing had
written (`docs/review/2027-01-02-main-correctness.md`); why these five programs'
checksums still agreed was not investigated. The table is the pass corrected, measured
on the same kind of host:

| Program | GCC `-O0` | Hearth `-O1` | Hearth / GCC |
|---|---|---|---|
| `intloop` | 82.7 ms | 81.1 ms | 0.98 |
| `fib` | 6.6 ms | 6.0 ms | 0.91 |
| `doubleloop` | 57.1 ms | 34.3 ms | 0.60 |
| `memsum` | 56.9 ms | 56.0 ms | 0.98 |
| `structs` | 115.5 ms | 81.5 ms | 0.71 |
| Geometric mean | | | **0.82** |

`fib` is recursive and nothing in it is taken; `intloop` and `memsum` call nothing in
their loops. The two loops with a call per iteration run at three-fifths and
two-thirds of GCC's `-O0` time. GCC's own `-O1` is not the reference here: it is an
optimizer of another order, and the tier has one pass.

Before the structure changes of the same session (`structs` copied each returned value
through a temporary and a call to `memcpy`), the means were 1.00 and 1.11 for
`structs`; an earlier run of the same binaries measured 0.97 and 1.12. The sandbox is
shared, so single runs move by a few percent; the direction is stable over the runs.

## The code's size over the corpus (2027-01-02)

The 178 programs of `crates/hearth-frontend/tests/common/programs.rs`, each emitted to
assembly by the allocated scheme (`hearthc -c --emit asm`; the emission test's
`TEXT=<dir>` hook writes every program's assembly under its hash), assembled by GNU
`as --64` and summed by `size -A`'s `.text`; `gcc -std=gnu99 -O0` on the same sources
for the reference. Host measurements of this sandbox, by commit:

| Emitter | Corpus `.text` | Ours over GCC's `-O0`, per program (min / median / max) |
|---|---|---|
| `cea99fe`, before the selection | 63,548 bytes | not measured per program |
| Addresses folded | 48,373 bytes | 1.16× / 2.64× / 5.22× |
| and single-use loads | 46,994 bytes | not measured per program |
| and integer constants as immediates | 41,162 bytes | 1.08× / 2.37× / 4.45× |
| and the lowering's constant fold and unwritten records | 37,989 bytes | 1.08× / 2.28× / 3.74× |
| and displacements folded into addresses | 36,486 bytes | 1.08× / 2.20× / 3.43× |
| `gcc -std=gnu99 -O0`, the 178 | 17,224 bytes | |
| `gcc -Os`, the 178 | 1,505 bytes | |

The corpus then grew to 196 programs (`84935db`, the builtins' lowering); over those,
by the emitter:

| Emitter, 196 programs | Corpus `.text` | Ours over GCC's `-O0`, per program (min / median / max) |
|---|---|---|
| `2f1e992` | 42,286 bytes | median not measured; the largest 5.21× |
| A direct call names its function; its address's record is unwritten | 39,542 bytes | 1.02× / 2.04× / 4.94× |
| The registers saved are those instructions written hold | 38,366 bytes | 1.00× / 1.97× / 4.83× |
| A result takes the register of the operand that dies at it, its range extended | 34,856 bytes | 0.88× / 1.78× / 4.50× |
| No unsigned four-byte widening; machine results inherit | 34,807 bytes | 0.88× / 1.78× / 4.40× |
| A call's result prefers `%rax`; `cltq` | 34,225 bytes | 0.87× / 1.74× / 4.35× |
| The defining instruction is not within a value's range | 32,265 bytes | 0.83× / 1.63× / 4.15× |
| `leave` for the move and the pop | 31,089 bytes | 0.81× / 1.56× / 4.04× |
| A comparison in place; no extension of a narrow return; the red zone for a leaf | 30,123 bytes | 0.80× / 1.51× / 3.96× |
| Small objects moved inline; a structure returned into its object | 29,926 bytes | 0.80× / 1.51× / 3.96× |
| `gcc -std=gnu99 -O0`, the 196 | 20,001 bytes | |

The corpus then grew to 207 programs (the whole unit's reductions, `17edc73` and
after); over those, by the emitter:

| Emitter, 207 programs | Corpus `.text` | Ours over GCC's `-O0` |
|---|---|---|
| Branches on the comparison; displacements in the operands | 29,609 bytes | 1.34× |
| `gcc -std=gnu99 -O0`, the 207 | 22,119 bytes | |

## The SQLite shell, whole (2027-01-02)

The amalgamation of SQLite 3.47.2 and its shell, each compiled by `hearthc --emit
assembly` at `-O0` and at `-O1`, assembled by GNU `as --64` and linked with gcc
(`-ldl -lpthread -lm`) into a shell; the reference is `gcc -std=gnu99 -O0` over the
same two files, linked the same way. Two scripts run through each shell — a short
one (version, a table, inserts, an ordered select, aggregates, an update, an
integrity check, an index and its query plan, a recursive CTE of 100,000 rows) and a
heavier one (20,000 rows inserted through a recursive CTE, an index, aggregates,
a `LIKE` scan, a 90-term Fibonacci CTE, an integrity check): the outputs are
identical, 11 and 15 lines. The running times are medians of seven alternating
runs of each shell on each script. Host of this sandbox, release build of `hearthc`:

| | GCC `-O0` | Hearth `-O0` | Hearth `-O1` |
|---|---|---|---|
| `sqlite3.c` compiled | 3.3 s | 2.9 s | 3.0 s |
| `shell.c` compiled | 0.8 s | 1.8 s | 1.9 s |
| `sqlite3.o` `.text` | 929,999 bytes | 1,239,795 bytes | 1,245,207 bytes |
| The shell's `.text` | 1,160,462 bytes | 1,579,502 bytes | 1,584,926 bytes |
| Instructions in `sqlite3.o` | 246,878 | 310,173 | not counted |
| The short script | 63 ms | 76 ms | 76 ms |
| The heavy script | 76 ms | 89 ms | 88 ms |

The code is 1.34 of GCC's `-O0` size over the amalgamation and 1.36 over the
shell, and runs at 1.2 of its time. Before the two selections the instruction mix
showed — a member's offset added to its pointer in an instruction of its own, a
comparison's result compared with zero again before a branch — the shell ran at
1.6 of GCC's time with 360,831 instructions in `sqlite3.o`; the first measurement
that ran to the end (before the fallthrough of a branch's arm was taken) was 1.7. The compile time was 3.9 of GCC's before the fold's two passes were made
linear (`HEARTH_PROFILE` named them: 11.7 s of the 12 s in the emitter were the
selection's dead-record pass, which rescanned every record per round, and the pass
over registers more than one record defines); it is now 0.9 of GCC's for the
amalgamation, the same as the slotted scheme's (2.4 s), which does no analysis.

The method, with the amalgamation in a directory of its own:

```sh
scripts/sqlite_differential.sh target/release/hearthc scratch/sqlite-src 7
```

Every step passed the four emission oracles (the text and the corpus run as GCC's
binaries, the bytes are `as`'s byte for byte, the object of the bytes links and runs
for 280 programs). The method:

```sh
TEXT=/tmp/text cargo test -p hearth-emit --test text the_lowering_s_programs
cd /tmp/text && for f in *.s; do as --64 -o /tmp/o.o "$f" && size -A /tmp/o.o | awk '$1==".text"{t+=$2} END{print t}'; done | awk '{s+=$1} END{print s}'
for f in *.c; do gcc -std=gnu99 -O0 -c -o /tmp/g.o "$f" && size -A /tmp/g.o | awk '$1==".text"{print $2}'; done | awk '{s+=$1} END{print s}'
```
