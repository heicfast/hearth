# Review: lexer hardening and optimization series (2026-01-01, second part)

Scope: commits from the first verified run (`e34f92c`) to the comparison tooling
(`2102056`): generated corpora, scaled benchmarking, per-kernel timing, the optimization
series and the baseline tooling.

## Findings and disposition

| # | Point of view | Finding | Disposition |
|---|---|---|---|
| 1 | Correctness | With more than one block, the kernels wrote the block totals only for the block holding the last chunk; `boundary.c` (255 chunks) could not reveal it. | Fixed; every block writes its own totals. Caught by the generated multi-block corpus on the GPU (`20261231T213340Z`). |
| 2 | Correctness | A smaller input after a larger one failed with a size mismatch because the grow-only source buffer demanded an exact upload length. | Fixed with a prefix upload; the failure message no longer lists stage differences that belong to the previous input. |
| 3 | Process | A kernel pushed right after a dataset version attached the previous version although the status reported ready; one run tested stale code. The identity check flagged it. | Fixed: one dataset per run with cleanup of stale datasets; the identity check remains as the guard. |
| 4 | Process | The benchmark's failure path compared stale arrays with a new model; misleading output. | Fixed: intermediate arrays are compared only after a kernel status. |
| 5 | Correctness | A capacity limit did not bind the capacity the kernels see once the buffer had grown, and a fresh process reported a size mismatch before the overflow. | Fixed; the probe now passes (`20261231T221447Z`, `overflow-probe.log`) and clears its limit afterwards. |
| 6 | Performance | A register cache behind a shared reference put the tokenizer in local memory; the walkers ran 4–8× slower. `ptxas -v` showed the stack frame and the non-inlined calls. | Reverted for the walkers (byte loads), kept for the scan kernels; helpers forced inline; the cache shape is documented in the project notes. |
| 7 | Performance | Each token took three scattered stores; each identifier compared against 37 keywords with 128-bit arithmetic. | One vector store per token; 64-bit key with a compile-time-verified hash. Walk without stores 444 → 380 µs at 4.5 MB. |
| 8 | Scientist | Two plausible optimizations (no line tracking while counting, successor byte on demand) changed nothing beyond session noise; scan kernels vary up to 2× between sessions at 18 MB. | Kept (they remove work) but recorded as not measurable; comparisons are made within one session or by probe. |
| 9 | Process | The baseline build linked without the runtime libraries of the redistributable archives. | Fixed with a library search path; the build is a CPU-only session, so it costs no GPU budget. |
| 10 | Documentation | ADR 0004 described an earlier design (eight states, three kernels). | Rewritten to the implemented design, with a statement on prior art and the reference project. |

## Blocking

None open.

## Notes for the next unit of work

- The walkers hold about 77% of the stage and walk every byte twice. The remaining
  structural option is a single walk with slack storage and a compaction pass; its
  arithmetic (saves the count pass, adds a bandwidth-bound pass and memory proportional
  to the input) is in the benchmark document and should be decided against the baseline
  numbers.
- Token stores remain scattered in time because lanes diverge; staging a block's tokens
  in shared memory costs occupancy and was not tried.
