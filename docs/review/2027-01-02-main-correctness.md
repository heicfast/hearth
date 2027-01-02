# Review: the main branch's correctness on 2027-01-02, and what a fresh checkout found

The review was performed by the author against the five checklists of
`docs/QUALITY_POLICY.md`, after a fresh clone of `main` at `0fe3704` was built and its
gates run on a new sandbox. No human reviewer took part.

## What prompted it

The previous session's status reported that all gates passed on the tree it left,
with three commits unpushed. The sandbox that held that tree was recycled before the
next session; the only record is GitHub. The first gates run of the fresh checkout
could not complete (the sandbox's disk filled), and the first complete one found
the failures below — in the last commit's own test, which that session could not
have seen pass.

## Findings and dispositions

### Correctness (systems engineer)

1. **Blocking, fixed.** The optimizer tier's inline pass (`hearth-emit/src/inline.rs`)
   never recognised a parameter: the lowering writes a parameter's `Local` record with
   `PARAMETER | index` in `bits`, and the pass compared `bits` with the plain index
   range, so no parameter matched, the body kept its own frame-slot loads, and an
   inlined body read the caller's unwritten slots. `hearthc -O1` on
   `static int twice(int x) { int y = x * 2; return y + 1; }` printed `2` for
   `twice(1) + twice(2)` where `8` is right. The pass's unit test passed because it
   built its records with `bits = 0`, a form the lowering never writes. Fixed: the
   record is read by its flag, the index is the parameter table's own, and the unit
   test's records carry the flag. A second defect hid behind the first: the parameter
   was looked up at `first + index` once the index was absolute, and the lookup's `?`
   returned `None` without a word, which left every call in place — a silent refusal,
   which the policy forbids. The driver's test now covers both.
2. **Blocking, fixed.** The allocated emitter bound every function as a global symbol
   (`hearth-frontend/src/codegen.rs`: `global: true` at both sites). Two units each
   defining `static int helper(int)` would have failed to link, and the default
   `hearthc -c` is the allocated emitter. The binding now follows the symbol's
   storage class; the driver's test links two such units and reads `nm`.
3. **Fixed.** An encoding failure of any kind was reported as `bytes::Error::Asm`
   (the `encode` result was `.ok()`-ed and the `None` interpreted later). The `Asm`
   refusal alone keeps the function without bytes, for the assembly path; every other
   error is the function's own, named.
4. **Fixed.** The `%h` modifier of an `asm` template indexed a four-element array by
   the register's number: a register above `d` panicked. It is a typed `Unsupported`
   now.
5. **Open, recorded.** The `body` kernel over the amalgamation filled a T4 (the
   previous session's last three runs). Commit `2f1e992` measures the driver's stack
   reservation and sizes the limit from it; no run has validated it on hardware. The
   next Kaggle runs are that validation.

### Performance (GPU engineer)

6. **Fixed.** The byte emitter wrote `R_X86_64_GOTPCREL` (9) where the assembler
   writes `R_X86_64_REX_GOTPCRELX` (42) for `mov r64, [rip + sym@GOTPCREL]`; without
   the relaxable kind the linker keeps a GOT indirection for every external object
   the unit reads, in every unit of a program. The relocation kind is the assembler's
   now, and a test reads the object's relocation table as `readelf` reads it — the
   earlier comparison had mapped the two kinds to one name.
7. **Re-measured.** The `-O1` figures in `docs/BENCHMARKS.md` were produced by the
   broken pass. Measured again after the fix on this sandbox (`tools/perf/speed.py`,
   `--optimize 1`): the geometric mean of Hearth's time over GCC's `-O0` is 0.82 over
   the five programs (0.60, 0.71, 0.91, 0.98, 0.98), with every checksum equal; at
   `-O0` it is 0.96. The table stands with these numbers.

### Security (security researcher)

8. **Checked, no finding.** The three Kaggle tokens are repository secrets
   (`KAGGLE_API_TOKEN_1..3`) and were re-encrypted into the store this session; the
   snapshot's secret scan (`tools/kaggle/run.py`) is unchanged; no secret is in the
   tree. The `unsafe` blocks touched by this batch are none.

### Methodology (researcher)

9. **Blocking, fixed.** The GitHub workflow's verification step chose the newest
   results directory with `ls -d results/*/ | sort | tail -1`, and `results/baseline/`
   sorts after every run's: every `test` run of the workflow read a directory with no
   `run.json` and failed on that, whatever the run had found. It selects by the run
   directories' stamp now.
10. **Fixed.** A run whose kernel executed another snapshot was recorded in
    `results/quota-log.jsonl` with its Kaggle status `COMPLETE`; its GPU time is
    spent, so it is logged, but its `status` is `MISMATCH` now and the service's
    status is kept beside it as `kaggle_status`. The tooling test that encoded the
    old behaviour is changed to the new contract.
11. **Fixed.** Eight sessions were lost to the container's network during toolchain
    setup, which had no retry (`rustup-init`, the two `rustup toolchain install`s,
    the CUDA fetch). Each is retried three times, as the amalgamation's download
    already was.
12. **Noted.** `docs/SOP.md` documented a `--corpus` flag the runner does not have.

### Interface (API design)

13. **Fixed.** `wait_for_dataset`'s status line had a conditional expression that
    parsed as `(state or error) if stderr else 'pending'`: a status with no error
    printed `pending`. The line prints the state, else the first line of the error,
    else `pending`.
14. **Fixed.** Documentation that contradicted the code: the README's opening
    ("nothing is compiled to object code yet"), its status table's "not yet on the
    GPU" for the declaration and body passes, `docs/ARCHITECTURE.md`'s pipeline table
    (stages 4–7 as "one warp per…", and "stages 1, 2 and 3 are implemented"), the
    status lines of ADR 0007, 0008 and 0009, and `docs/RESEARCH.md`'s "no real
    project has been compiled". Each states what the code does at this commit.

## What the review did not cover

The device kernels are unchanged by this batch and were not run on hardware; the
`body` pass's stack fix is the subject of the next run. The optimizer's figures are
from one sandbox with shared cores and are reported as a geometric mean over five
programs, as the benchmark document records.
