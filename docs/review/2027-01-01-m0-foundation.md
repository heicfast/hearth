# Review: M0 foundation

Date: 2027-01-01 · Scope: repository, governance, `hearth-abi`, `hearth-gpu`,
`hearth-device` primitives and lexer kernels, `hearth-frontend` lexer stage and
reference lexer, `hearth-bench`, `hearthc`, CI and Kaggle runner.
Reviewer: the author, against the checklists of `docs/QUALITY_POLICY.md`. No independent
human review has taken place.

## Correctness

- **Fixed.** The "first token on line" flag originally followed physical lines, which
  would have made a `#` after a spliced line a directive. It now follows logical lines;
  a newline inside a spliced line or inside a block comment does not start a line.
- **Fixed.** An unterminated string or character literal consumed its terminating
  newline, so the following token lost its starts-line flag. The newline is now left to
  the whitespace handling.
- **Fixed.** Four expectations in the reference lexer's tests were wrong (`1..2` is one
  preprocessing number, `==!=` is two tokens, two physical lengths miscounted). The
  lexer was right; the tests now state the specified behaviour.
- **Open until the first GPU run.** The kernels have been compiled and assembled for
  `sm_75` with no warnings and reviewed by reading, but have not executed. The
  differential test on the device is the acceptance criterion of M1.

## Performance

- Each scan kernel performs two block scans (composition and sum) with two barriers
  each. Fusing them would halve the barrier count; deferred until measured.
- A region's start is found by walking backwards through chunks without safe points.
  The walk is one step for ordinary source and long only for whitespace-free runs;
  `tests/data/boundary.c` contains a 2.5 KB whitespace-free line to measure that case.
- Token emission writes each thread's tokens contiguously, which is not coalesced across
  a warp. Measured before changing.

## Security

- Credentials: environment and repository secrets only; the runner scans every file it
  uploads for credential patterns and refuses to ship a match; CI scans history.
- Kernels: every output array is capacity-checked; the token buffer is sized from the
  device count and the host rejects counts above the capacity.
- `unsafe` invariants are stated on each function; host code contains `unsafe` only in
  the driver layer and the one kernel-launch call.

## Methodology

- The benchmark keeps every sample and records the environment. A result is valid only
  with zero verification mismatches.
- The single-call timing includes allocation on its first run; repeated runs use warm
  buffers. Both are reported and labelled.

## Interface

- `DeviceBuffer` checks lengths on every copy; `download_prefix` serves the token
  collection without unchecked code.
- The driver layer makes the context current per operation, so handles are `Send` and
  `Sync` and the host can become multi-threaded without redesign.
