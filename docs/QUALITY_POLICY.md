# Quality Policy

This policy defines what "done" means in Hearth. It is enforced by tooling wherever a
rule can be checked mechanically, and by recorded review where it cannot.

## 1. Gates a change must pass

| Gate | Tool | When |
|---|---|---|
| Formatting | `cargo fmt --check` | every commit |
| Lint | `cargo clippy --all-targets -- -D warnings` | every commit |
| Host tests | `cargo test --workspace` | every commit |
| Device code | builds to PTX with the pinned nightly and assembles with `ptxas` for the target architecture with no errors and no warnings | every commit |
| GPU tests | differential tests against the reference implementation on a T4 | every change that touches `hearth-device` or `hearth-gpu` |
| Dependencies | `cargo deny check` (advisories, licenses, sources) | every push |
| Secrets | `gitleaks` over the full history | every push |
| Benchmark | `hearth-bench` run on T4, result committed under `results/` | every change intended to affect performance |

A change that fails a gate is not merged. There is no "fallback" path around a gate.

## 2. Code rules

- Library code returns `Result`; it does not panic. `unwrap`, `expect`, `panic!`,
  `unreachable!` and `todo!` are allowed only inside `#[cfg(test)]` modules and in the
  `main` function of binaries.
- Every `unsafe` block or function carries a `# Safety` comment stating the invariant the
  caller must uphold. Device kernels are `unsafe` by nature; their invariants are stated
  once at the kernel entry point.
- Public items are documented with what they guarantee, not with a restatement of the
  signature. Private items are documented only when the intent is non-obvious.
- Error types are enums with one variant per failure mode that a caller can act on.
- Integer widths are explicit (`u32`, `u64`); `usize` appears only at host/device
  boundaries and array indexing.
- Device code is `no_std`, allocation-free, and takes raw pointers plus lengths; all
  capacity limits are checked and reported through the error flag described in the
  architecture document.
- No code, comments or identifiers are copied from the reference project.

## 3. Evidence rules

- A number in `docs/BENCHMARKS.md` must trace to a file under `results/` that records:
  date, git commit, GPU model, driver version, toolchain versions, input corpus, sample
  count, and all raw samples.
- Comparisons against the reference project run on the same machine, in the same session,
  on the same inputs. If the inputs cannot be made identical, the difference is stated
  next to the numbers.
- Every external fact carries a source (URL and retrieval date) or the command that
  reproduced it. Facts that could not be verified are labelled as such.

## 4. Review points of view

Each change is reviewed against five checklists before merge. Reviews are recorded in
`docs/review/` with the findings and what was done about each. Unless a review record
names a human reviewer, the review was performed by the author against the checklist and
is labelled accordingly.

- **Correctness (systems engineer):** boundary conditions, overflow, aliasing, error
  propagation, resource release on every path, behaviour on malformed input.
- **Performance (GPU engineer):** memory access coalescing, shared-memory bank conflicts,
  occupancy, launch configuration, register pressure, redundant global traffic, measured
  rather than assumed improvements.
- **Security (security researcher):** every `unsafe` invariant, untrusted input handling,
  integer truncation, supply chain (pinned dependencies, lock file, advisory check),
  secret handling.
- **Methodology (researcher):** controlled comparisons, sample counts, warm-up, outlier
  handling, statistical reporting, reproducibility.
- **Interface (API design):** minimal public surface, naming, error ergonomics,
  documentation accuracy.

## 5. Definition of done for a milestone

A milestone is complete when its acceptance criteria in `docs/ROADMAP.md` are met, every
gate in section 1 passes on `main`, the benchmark results are committed, a review record
exists, and `README.md` reflects the new state.
