# Review: first GPU verification of the lexer (2027-01-01)

Scope: everything pushed to `main` on 2027-01-01 between the first Kaggle attempt and
the first run with zero mismatching tokens (`e34f92c`).

## Findings and disposition

| # | Point of view | Finding | Disposition |
|---|---|---|---|
| 1 | Security | A kernel session that deadlocks holds its GPU until the platform reclaims it; the first hang cost about 13 minutes. | Fixed: `hearth-bench` aborts and names the stage when it exceeds a limit; the notebook kills the GPU step after 15 minutes. |
| 2 | Correctness | `cuModuleLoadDataEx` received a PTX image without a NUL terminator and read past it (`CUDA_ERROR_INVALID_PTX`). | Fixed in `hearth-gpu::Context::load_module`, with tests for both image kinds and for an interior NUL. |
| 3 | Process | The device crate was built for `sm_70` while reports claimed `sm_75`: an empty `CARGO_ENCODED_RUSTFLAGS` outranks `RUSTFLAGS`. `ptxas` accepted the result for any `-arch`, so nothing failed. | Fixed; the build script now checks the `.target` line of the generated PTX. The same override made xtask run device clippy with stable cargo; fixed by removing the outer cargo's variables in every nested process. |
| 4 | Correctness | A warp shuffle with a full member mask sat in a branch that lane 0 never took; the warp deadlocked on the T4. | Fixed: the shuffle runs on every lane and the value is selected afterwards. |
| 5 | Process | The kernel was pushed before the new dataset version was processed and ran the previous source, so one run tested stale code without any indication. | Fixed: the runner waits for the dataset, ships a snapshot identity and fails when the kernel reports another one. The affected result directory is annotated. |
| 6 | Correctness | `shfl.sync` carried `0x1f1f` as the mode operand; the segment field must be 0 for a full warp, so every shuffle returned the caller's own value. | Fixed per NVIDIA's own encoding; recorded in the project notes. Found only by comparing every intermediate array with a host model on the GPU. |
| 7 | Correctness | Both block scans omitted the preceding warps' prefix for lanes 1 to 31. | Fixed; the same per-stage comparison showed it as soon as finding 6 was fixed. |
| 8 | Correctness | `--` was classified as `++`; the tokenizer only ever ran on a device and had no host test. | Fixed; the tokenizer now lives in `hearth-abi`, shared by host and device, with unit tests and a differential test against the reference lexer. |
| 9 | Process | `permissions` on a workflow step made GitHub reject the whole file; every push produced a failed run. | Fixed: result commits run in their own job with `contents: write`. |
| 10 | Scientist | The first timing (1.24 ms median for 4 KB) is dominated by launch overhead and one pathological region and says nothing about throughput. | Recorded as such in `docs/BENCHMARKS.md`; not cited as a result. |

## Blocking

None open. Findings 1 to 9 are fixed and covered by tests, a build-time check or a
runner check; finding 10 is a stated limitation.

## Notes for the next unit of work

- The walker reads one byte per dependent load. For regions of a few hundred bytes this
  is fine; a 2,500-byte whitespace-free line costs about a millisecond on one thread.
  Measure realistic inputs before deciding whether to load 16 bytes at a time.
- The counting kernels must not depend on the token capacity; this is now the case and
  is checked by the first-call path of every run.
