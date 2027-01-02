# Research plan — Hearth as a measurement

Hearth is a C compiler whose front end runs on NVIDIA GPUs. The engineering brief is
in `MASTER_PROMPT.md`; this document is the research brief: what is claimed, how each
claim is measured, what has been measured so far, and what is not yet known. Every
number here names the record it comes from (`results/<run>/`, `docs/BENCHMARKS.md`);
a claim without a record is a question, not a result.

## The problem

A C compiler's front end — preprocessing, lexing, parsing, semantic analysis — is
work over text whose parts depend on each other (a macro's expansion, a name's
declaration) but whose bulk is independent: a quarter of a million lines of one
translation unit (the SQLite amalgamation) are typed by one thread in a traditional
compiler, because the grammar is sequential and the data structures are pointers.
A GPU is a poor place for a sequential grammar and a good place for work that can be
made independent: scanning every byte at once, expanding a macro's uses in every
file at once, typing thousands of function bodies at once when each body's
declarations are known.

The reference project (`kkleemon/gpucc`) shows the first half of this: a CUDA
compiler that lexes and preprocesses on an RTX 3090 and reports compiling the Linux
kernel's translation units about 49 times faster than `gcc -j32`, with binaries
2 to 7 times slower than GCC's optimised output. Its author's criticism of it, which
is the brief for Hearth: one instruction set, one platform, no optimisation, and
code that is already unreadable.

## Questions

1. **Throughput.** How many bytes per second does a GPU front end process, end to
   end, against a multicore host running the traditional compiler on the same
   input — counting the transfers to and from the device and the host's own work,
   not only the kernels' time?
2. **Scaling.** How does the time grow with the input (one file of 70 KB to a slab of
   18 MB; one translation unit to a project of 700) and with the device (a T4 of
   40 streaming multiprocessors to the host's 2 to 4 cores)? Where is the fixed
   cost that a small input cannot amortise?
3. **Correctness.** Does the GPU's output equal a reference's for every token, every
   declaration, every type, every instruction of IR — not for a sample but for the
   whole of a real unit? What does it cost to verify this on every run?
4. **Whole-program quality.** When the back end exists: does a program Hearth built
   do what the same program built by `gcc -O0` does, instruction for instruction's
   worth of behaviour, and how long does each take to build? Does the Linux kernel
   built with Hearth boot?
5. **Energy and cost.** Joules per megabyte of a GPU front end against a host's; the
   GPU-seconds that a Kaggle T4 hour buys against a CPU core-hour. Not measured yet.

## Hypotheses, and what would refute each

- **H1. The front end's steady-state time is bounded by the host's transfers and
  bookkeeping, not by the GPU's work.** Predicts that page-locked transfers and
  keeping buffers across calls reduce the time per call more than any kernel
  optimisation, once the kernels are a minority of the call. *Status:* supported
  so far — with the kernels' time unchanged, the lexer's whole call on 18 MB went
  from 78 ms to 19 ms once the tokens are handed out where they lie and the
  one-time lock of the buffers is set apart, and the expansion's steady call on the
  amalgamation from 44.6–58.0 ms to 37.3–43.0 ms (`results/20270101T184656Z-a3-bench`,
  `docs/BENCHMARKS.md`, 2027-01-02). *Refuted by:* a run where the kernels' time is
  more than half of a call at a sustained clock after the transfers are optimised
  further.
- **H2. The GPU front end is faster than the reference GPU compiler at the same
  clock, at equal correctness.** *Status:* supported on the T4 host at 1590 MHz for
  the expansion (Hearth 32.5–36.2 ms against gpucc's preprocessing 48.9 ms in the
  same session, Hearth's output verified against the host's expansion; gpucc's
  is not verified) and for raw lexing (1.93 GB/s against 1.4–1.8 GB/s per byte
  each side lexes). *Refuted by:* a same-session run with the opposite ordering,
  or a difference in the outputs.
- **H3. Throughput grows with the input until the device is saturated, and the
  fixed cost per call is a few milliseconds.** *Status:* measured from 70 KB to
  18 MB (`results/20261231T215513Z-a2-bench`): the lexer's end-to-end time on
  18 MB is about 19 ms excluding the one-time lock of the buffers, and the
  per-call fixed cost (uploads, launches, downloads) is a few milliseconds.
  *Refuted by:* a small input whose time is dominated by anything else.
- **H4. A GPU front end's whole-build advantage is largest for projects of many
  small translation units, where a traditional compiler's parallelism is bounded
  by the host's cores.** *Status:* not measurable until the back end exists; the
  harness that will measure it exists (`tools/realworld/`: SQLite as one large
  unit, BusyBox as 744 calls, zlib as 56, Lua as 36, the kernel as about 2,500
  objects).
- **H5. A `-O0` code generator fed by the GPU's IR produces the behaviour `gcc -O0`
  produces, instruction for instruction's worth.** *Status:* the lowering's
  meaning is checked by an interpreter of the IR against GCC on 207 programs
  (`crates/hearth-frontend/tests/lower_run.rs`); the encoder is checked against
  GNU `as` on 2,841 spellings and `mfence`; the object writer is checked by linking and
  running; and the emitter that joins them compiles the same 207 programs and 13
  whole units to objects whose programs print what `gcc -O0`'s do
  (`tests/emit_run.rs`, `tests/emit_unit.rs`, ADR 0010). Emission found three
  defects of the lowering the interpreter had hidden, and the real projects
  sixteen more: zlib 1.3.1's 15 units, 33 of Lua 5.4.7's 34, and SQLite 3.47.2's
  amalgamation and shell whole — `sqlite3` built from Hearth's two objects prints
  what `gcc -O0`'s and `gcc -O2`'s builds print on a workload of joins, window
  functions, CTEs, JSON, triggers and transactions, in 5.6 s against 1.2 s and
  0.34 s on 200,000 rows. The IR is the host's here: the device's lowering is not
  started.

## Method

- **Every measurement is a run with a record.** `results/<UTC timestamp>-<account>-<kind>/`
  holds the JSON of the bench, the GPU's clocks sampled at 200 ms, the
  environment, the commit, and the verifier's verdict. `docs/BENCHMARKS.md`
  quotes runs by name.
- **The clock is part of the result.** A T4 boosts and throttts; a number without
  the SM clock is a number without units. Runs report the clock's range and the
  throttle reasons; comparisons are made at the same sustained clock (1590 MHz)
  or from the same cold state.
- **Correctness is verified in the run that measures.** `hearth-bench` compares
  every intermediate array the kernels write with the host's model for the same
  input; a difference fails the run. Against the reference compilers (GCC's
  preprocessor, GCC's static assertions for layouts and sizes, an interpreter of
  the IR), verdicts are generated and committed (`tests/gcc_verdicts.rs`,
  `tests/preprocessor_vs_gcc.rs`).
- **The traditional way is measured the same way.** The real-world harness times
  every compiler call of GCC and clang through a shim on the `PATH`, on the same
  pinned sources, and checks the result by the project's own smoke command; the
  kernel is booted in QEMU to a marker its first user process prints.
- **Hardware is borrowed, not owned.** Three Kaggle accounts give two T4s each for
  30 GPU-hours a week; the runner (`tools/kaggle/run.py`, `kaggle/hearth_run.py`)
  ships a snapshot of the source, builds the toolchain in the kernel, runs the
  steps, and ships the records back. GitHub runners measure the host side.

## What has been measured

| Measurement | Device / host | Result | Record |
| --- | --- | --- | --- |
| Lexer, end to end, 18 MB of C | T4 / 2 cores | 78.25 ms before, 19.0 ms after page-locked buffers (the kernels 4.4 ms in both); 0 of 4,228,096 tokens differ from the reference lexer | `results/20270101T184656Z-a3-bench` |
| Preprocessor expansion, steady call, 8.5 MB amalgamation | T4 / 2 cores, 1590 MHz | 37.3–43.0 ms; 32.5–36.2 ms against gpucc's preprocessing 48.9 ms in the same session | `results/20270101T184656Z-a3-bench`, `results/20270101T200122Z-a2-bench` |
| Copies | T4 host | 12 GB/s page-locked against 3.5–4 GB/s pageable; locking ≈0.9 ms up to 1 MB, ≈0.5 ms per MB beyond | `results/20270101T184656Z-a3-bench` |
| GCC and clang on real projects | ubuntu-24.04 runner, 4 cores | SQLite `-O0` 3.4 s / `-O2` 20.2 s wall (3 calls); zlib 1.9–2.7 s (56 calls); Lua 0.9–2.3 s (36 calls) | artifacts of workflow run 53258093189 |
| BusyBox 1.37.0, gcc `-O2`, 744 calls | this sandbox, 2 cores | 79 s wall | local run, 2027-01-02 |
| Linux 6.12.6 defconfig + QEMU boot | ubuntu-24.04 runner | the second run of the workflow measures it | pending |

## What is not known

- The time of the declaration pass, the body pass and the lowering on the device at
  a sustained clock on a unit the size of the amalgamation, in the same run as
  their verification: the declaration and body passes exist and are verified on the
  host, and the body kernel reads and types the amalgamation on a T4 under the memory
  checker, but a run that times them at a sustained clock has not completed yet (the
  body pass's regions filled the device until commit `2f1e992`; the rerun is pending).
- A whole-build number for Hearth: units of zlib, Lua and SQLite compile on the host
  (`hearthc -c`), but no project has been built whole through its own build system
  with Hearth as the compiler, and the compiler's time per project against `gcc` on the
  same host has not been recorded. The amalgamation's `hearthc -c` takes 7.2 s on the
  sandbox's two cores, of which the front end's passes are about 0.2 s: the rest is
  not yet attributed.
- Whether the T4's PCIe transfer of the source (12 GB/s page-locked) is the floor
  for a single unit, or whether a pipeline of overlapping transfers and kernels
  lowers it.
- The energy per byte (H5's second half): no power measurement has been made.

## How a result is written up

A claim goes into this document with its record's name and the conditions under
which it was measured: the device, the host, the clock, the account's quota state,
the commit. A number that moves when the conditions move is reported with its range,
and the direction of the movement is explained by a measurement, not a guess.
