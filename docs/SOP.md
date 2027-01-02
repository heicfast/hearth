# Standard Operating Procedure

The loop below is followed for every unit of work. Steps that produce artefacts name the
artefact so that work can be resumed after any interruption.

## 1. Select and plan

1. Read `docs/MASTER_PROMPT.md`, `docs/QUALITY_POLICY.md` and the current milestone in
   `docs/ROADMAP.md`.
2. Choose the smallest item that moves the milestone forward. Write its acceptance
   criteria in the issue or the commit body before writing code.
3. If the item involves a design decision that is not already recorded, write an
   architecture decision record under `docs/adr/` first.

## 2. Implement

1. Work on a branch named `<milestone>/<topic>` (for example `m1/lexer-scan`).
2. Write the failing test first where a test is possible: unit test, differential test
   against the reference implementation, or a committed corpus in `tests/data/`.
3. Implement the minimum that passes, then refactor.

## 3. Local gates

Run from the repository root. The script refuses to continue after the first failure.

```sh
python3 tools/cuda/fetch_cuda.py          # once: nvcc and ptxas into ~/.cache/hearth/cuda
export HEARTH_PTXAS=~/.cache/hearth/cuda/bin/ptxas
cargo run -p xtask -- gates               # fmt, clippy, host tests, device build + ptxas
```

Requirements: Rust `1.101.0`, the nightly dated in `rust-toolchain.toml` files, and the
CUDA toolkit components fetched by `python3 tools/cuda/fetch_cuda.py` (only `nvcc`,
`ptxas` and runtime headers are needed; no GPU is required for these gates).

## 4. GPU validation

```sh
python3 tools/kaggle/run.py --account 2 --mode test
python3 tools/kaggle/run.py --account 2 --mode bench
```

The runner snapshots the working tree, uploads it as a private Kaggle dataset, pushes a
notebook with two T4 GPUs, waits for completion, and downloads the logs and result files
into `results/<run-id>/`. Each run consumes GPU quota; batch changes so that one session
validates as much as possible. A kernel queued for more than ten minutes is pushed again,
as Kaggle has no cancel for a queued kernel and a push supersedes it; the run record
counts the pushes (`pushes`), and a session that finds every account queued for an hour
records the wait in the benchmark entry rather than spending more of the day on it.
The bench mode measures the SQLite amalgamation among its inputs: it fetches the pinned
release, or takes the copy a `HEARTH_SQLITE` environment variable names, whose `sqlite3.c`
must have the digest the notebook pins.

## 5. Analyse

1. Compare results with the previous run of the same benchmark.
2. Record the outcome in `docs/BENCHMARKS.md` with a link to the result directory.
3. If a regression appears, fix it before starting new work.

## 6. Review

Walk the five checklists in `docs/QUALITY_POLICY.md`. Write
`docs/review/<date>-<topic>.md` listing each finding and its disposition. Fix everything
marked as blocking before merging.

## 7. Commit and merge

1. Commit messages follow Conventional Commits (`feat:`, `fix:`, `perf:`, `test:`,
   `docs:`, `build:`, `ci:`) with a body that explains why.
2. Push the branch. Confirm the CI workflow is green on GitHub.
3. Merge with a fast-forward or squash; `main` is always releasable.

## 8. Account for compute

Append the session duration from the Kaggle log to `results/quota-log.jsonl` so that the
remaining GPU budget is known before the next session is scheduled.
