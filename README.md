# Hearth

Hearth is a C compiler whose pipeline runs on NVIDIA GPUs, written in Rust. It is
pre-alpha software: a C unit compiles end to end on the host to an ELF object that GNU
`ld` links and that prints what `gcc -O0`'s build prints — SQLite's amalgamation, zlib,
Lua and 33 of Lua's 34 units among them — while the GPU runs the lexer, the
preprocessor's expansion, the structural index, the declaration pass and the typing of
function bodies, each verified against its host model on a T4. The stages do not yet
chain on the GPU inside `hearthc`: `hearthc -c` runs the host's passes, and
`hearth-bench` drives the device's; see `docs/ROADMAP.md`.

The kernels are Rust compiled to PTX by rustc; the host side is stable Rust that loads
the CUDA driver at run time. The design and its constraints are recorded in
`docs/ARCHITECTURE.md` and the decision records under `docs/adr/`; the research
brief, with every measurement's record, is `docs/RESEARCH.md`.

## Status

| Stage | State |
|---|---|
| Lexical scan and tokenization on the GPU | implemented; token stream verified identical to the host reference lexer on the boundary corpus on an NVIDIA T4 (first run 2027-01-01) |
| Preprocessor, directive decoding on the GPU | implemented; equal to the host's decoding on every corpus input on a T4 |
| Preprocessor, macro expansion on the GPU | implemented over a host walk; the SQLite amalgamation (688,156 output tokens) expands identically to the host walk on a T4, 0 differences in every run since `20270101T084710Z`. Against the reference compiler in one session on a T4 (`results/20270101T115239Z-a2-bench`): 82.5 ms against 152 ms started on an idle GPU, and 50.5 ms against 55.6 ms at a sustained clock, each including its transfers; the reference's preprocessing kernel alone takes 49.3 ms there. Since then the steady call has fallen to 31.7 to 34.8 ms at the same settings (`results/20270101T194747Z-a3-bench`, with no reference compiler attached: `docs/BENCHMARKS.md` has both). The host walk that prepares the expansion is not yet on the GPU |
| Structural index on the GPU | implemented: the nesting of every token, the partner of every brace and the external declarations with their function bodies, by eight kernels; the host's model of it is tested and indexes the SQLite amalgamation into 7,116 declarations, and the notebook compares the device's index with the model on a T4 (first run pending) |
| Declaration pass | declarations read on the host by the grammar of `hearth_abi::declare` and bound by `hearth_abi::bind` into types, layouts and symbols; on the SQLite amalgamation with glibc's headers GCC accepts the 5,825 generated static assertions of every size, member offset and enumerator value bound; the static initializers are written as object images, and the 98 initialized objects and 650 relocations of the amalgamation are byte-for-byte GCC's object file. The device reads the declarations in parallel too, and a T4 run under the memory checker found no record differing from the host's (`results/20270101T224013Z-a1-test`) |
| Semantic analysis of function bodies | every statement of C99 read (`hearth_abi::body`) and every expression typed with each implicit conversion made an explicit node (`hearth_abi::sema`); on the SQLite amalgamation 2,544 bodies type in 53 ms without an error, and GCC's `typeof` confirms the type of all 163,847 expressions the oracle asserts (`tests/sema_gcc.rs`). The device reads the statements and expressions of bodies too, one thread a body (`hearth_device::body`), and types them with the same pass over the unit's tables: its thread body, run over host arrays, reads and types all 2,544 bodies exactly as the host does; on a T4 the kernel reads them under the memory checker without an error |
| Code generation and ELF emission | the x86-64 instruction encoder (`crates/hearth-x86`, 2,841 spellings checked byte for byte against GNU `as`, and `mfence`), the ELF64 object writer (`crates/hearth-elf`, linked with GCC's objects and run in its tests), the register allocator and assembly emitter (`crates/hearth-emit`: a linear scan, `asm` statements by their constraints, 93 programs run against GCC's binaries) and the emitter of machine bytes (`crates/hearth-codegen`, ADR 0010) are in: a C unit's object is written end to end on the host (`hearth_frontend::codegen::object`), and the 207 programs of the lowering corpus and 13 whole units print what `gcc -O0`'s do. The same emitter compiles all 15 of zlib 1.3.1's units (its `example` test passes with GCC's output, `minigzip` compresses byte for byte as GCC's build does), 33 of Lua 5.4.7's 34 (the interpreter linked from them passes Lua's own test suite as GCC's build runs it), and SQLite 3.47.2's amalgamation and shell whole: `sqlite3` built from Hearth's two objects prints byte for byte what `gcc -O0`'s and `gcc -O2`'s builds print on a workload of joins, window functions, CTEs, JSON, triggers and transactions. The bytes are `-O0`'s shape, every value in its frame slot — the allocator's code reaches them when the two are joined; an optimiser is not written, and in the byte emitter inline `asm`, `__int128` and `long double` are refused with an error until they are. The device reads and types the bodies in `hearth-bench` (above); the lowering reads the host's records until the device's lowering is written; see `docs/ROADMAP.md` |
| Real projects built and compared with the traditional way | `tools/realworld/` builds SQLite, BusyBox, zlib and Lua with GCC and clang on GitHub's runners, times every compiler call, and boots the Linux kernel in QEMU; the baseline is recorded, Hearth's builds join when the emitter covers them |

## Requirements

- Linux x86-64 with an NVIDIA driver. No CUDA toolkit is needed to run.
- To build: Rust `1.101.0`, the nightly pinned in `crates/hearth-device/rust-toolchain.toml`,
  and `ptxas` from NVIDIA's redistributable archives:

  ```sh
  python3 tools/cuda/fetch_cuda.py
  export HEARTH_CUDA_PREFIX=~/.cache/hearth/cuda
  export HEARTH_PTXAS=$HEARTH_CUDA_PREFIX/bin/ptxas
  cargo build --release
  ```

## Use

```sh
target/release/hearthc info                 # GPU, driver and kernel module
target/release/hearthc lex file.c           # tokens from the GPU lexer
target/release/hearthc verify file.c        # GPU lexer against the reference lexer
target/release/hearthc -c file.c -o file.o  # the unit to an object: registers allocated,
                                           # bytes through the encoder, linked by gcc
target/release/hearthc -c file.c --emit slotted -o file.o   # every register in a slot: -O0's scheme
target/release/hearthc -c file.c --emit asm -o file.s       # the assembly GNU as takes
target/release/hearthc -c file.c -O1 -o file.o               # the optimizer tier 1: a call to a small
                                                           # function of the unit takes that function's records
target/release/hearth-bench lex --input file.c --iterations 50 --verify
cargo run -p xtask -- gates                 # every gate a change must pass
```

The whole unit is the strongest check: SQLite 3.47.2's amalgamation and shell,
compiled at `-O0` and `-O1`, assembled and linked, print byte for byte what GCC's
`-O0` build prints on the same SQL, at 1.2 of its running time
(`docs/BENCHMARKS.md`).
## Development

`docs/MASTER_PROMPT.md` is the standing brief, `docs/QUALITY_POLICY.md` defines done,
and `docs/SOP.md` is the working loop. GPU validation runs on Kaggle through
`tools/kaggle/run.py` or the `gpu (kaggle)` GitHub workflow; every run is logged in
`results/quota-log.jsonl` and its raw data is committed under `results/`.

## License

MIT. See `LICENSE`.
