# Architecture

Hearth is a C compiler whose heavy pipeline stages execute as CUDA kernels. The host
reads source, uploads it once, launches the stages in order, and writes the results. All
kernel code is Rust compiled to PTX by rustc; all host code is stable Rust.

## Layering

```
host (stable Rust 1.101)                         device (nightly Rust → PTX)
┌─────────────────────────────┐   bytes    ┌─────────────────────────────────────┐
│ hearthc        CLI          │───────────▶│ scan · tokenize · preprocess ·      │
│ hearth-frontend stages      │            │ index · declare · parse · regalloc ·│
│ hearth-bench   measurement  │            │ lower · emit ELF                    │
└──────────────┬──────────────┘            └─────────────────────────────────────┘
               │ launch, copy, time
       ┌───────▼──────────────┐
       │ hearth-gpu  driver   │  libcuda.so.1 loaded at run time
       └──────────────────────┘
```

| Crate | Runs on | Responsibility |
|---|---|---|
| `hearth-device` | GPU | SIMT primitives (warp operations, barriers, shared memory, scoped atomics) and every kernel. `no_std`, allocation-free. |
| `hearth-gpu` | host | Checked bindings to the CUDA driver API: context, module, function, device memory, streams, events. |
| `hearth-frontend` | host | Stage orchestration and the reference implementations used as oracles in differential tests. |
| `hearth-bench` | host | Benchmark harness; writes machine-readable results. |
| `hearthc` | host | Command-line interface. |
| `xtask` | host | Build orchestration: PTX build, PTX validation with `ptxas`, gates. |

## Pipeline

| Stage | Input → output | Parallelisation |
|---|---|---|
| 1. Scan and tokenize | source bytes → tokens | prefix scan over per-chunk state functions, then one thread per region |
| 2. Preprocess | tokens → expanded text | per translation unit with shared header cache |
| 3. Structural index | tokens → brace match table | depth prefix sum, radix sort |
| 4. Declaration pass | tokens → types, layouts, symbol tables | one warp per translation unit |
| 5. Parse to IR | tokens + declarations → IR per function | work stealing, one warp per function, giant functions split |
| 6. Optimize and allocate registers | IR → IR with assignments | one warp per function |
| 7. Lower to x86-64 | IR → machine code bytes, relocations | one warp per function |
| 8. Emit ELF64 | machine code, symbols, relocations → object image | one block per translation unit |

Only stage 1 is implemented at the time of writing; see `docs/ROADMAP.md`.

## Device memory and error model

- Kernels never allocate. The host owns arenas (`hearth_gpu::DeviceBuffer<T>`), passes
  base pointers and capacities as arguments, and keeps them alive until the stage's
  final copy-back has completed.
- Every stage ends by writing a `StageStatus` record to device memory: a flag word plus
  counters (for example number of dropped tokens). The host reads it after synchronising
  and converts any non-zero flag into a typed error. A kernel never truncates output
  silently.
- Internal indices are `u32`. Byte offsets are `u32` in device code, which limits a
  single source slab to 4 GiB; the host rejects larger inputs before upload.

## Stage 1: scan and tokenize

Lexical state is one of eight values: normal, line comment, block comment, block comment
after `*`, string, string after `\`, character literal, character literal after `\`. The
per-byte transition is a total function on these states, so a run of bytes is itself a
function from entry state to exit state. Eight states need three bits each; a function
is 24 bits and fits in a `u32`.

1. `scan_chunks`: thread `c` reduces its 16-byte chunk to `func[c]` and the block
   performs an inclusive scan of these functions; the block's total is written to
   `block_func[]`.
2. `scan_blocks`: one block turns block totals into exclusive prefixes.
3. `find_regions`: with entry states known, thread `c` records the last whitespace byte
   in the normal state in its chunk (`safe[c]`), or "none".
4. `tokenize`: thread `c` owns the bytes after the latest safe point before `c` up to and
   including `safe[c]`. It walks the bytes with the same transition function, so comments
   and literals are skipped exactly as the scan classified them, and emits tokens through
   warp-level compaction.

A token is eight bytes: `offset: u32`, `kind: u8`, `flags: u8`, `len: u16`. Tokens are
ordered by offset within each warp's batch and batches are ordered by warp; the host or
the next stage sorts by offset if strict order is required (one radix pass).

## Toolchain constraints

Recorded in `docs/adr/0001-toolchain-split.md`: host code on stable Rust, device code on
a pinned nightly, compiled by a build script into PTX and loaded through the driver. The
PTX is built for one `target-cpu` (default `sm_75`, the T4 used for validation); other
GPUs use the driver's JIT with the `sm_70` baseline build.
