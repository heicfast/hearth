# Roadmap

Each milestone lists what must be true before it is considered complete. Dates are set
only when a milestone starts; nothing here is a promise of schedule.

## M0 — Foundation

- [x] Repository, governance documents, decision records.
- [x] Stable/nightly toolchain split enforced by `rust-toolchain.toml` files.
- [x] `hearth-gpu`: driver bindings with typed errors; context, module, memory, launch, timing.
- [x] `hearth-device`: SIMT primitives (warp vote/shuffle, barriers, shared memory, scoped atomics and fences, read-only loads, wide stores).
- [x] Build script compiles the device crate to PTX; `ptxas` validates it for `sm_75`.
- [x] CI on GitHub: format, lint, host tests, device build, secret scan, dependency audit.
- [x] Kaggle runner: snapshot → dataset → notebook → results, with a quota log and a
      check that the kernel ran the uploaded snapshot.

## M1 — GPU lexer

- [x] Token stream identical to the host reference lexer on `tests/data/boundary.c`
      (first verified run `results/20261231T212655Z-a2-test`, 0 of 397 tokens differ).
- [x] The same on a generated corpus: every token form placed at every offset inside a
      chunk, unterminated literals, nested comment endings, digraphs, whitespace-free
      runs longer than a chunk (`results/20261231T215513Z-a2-bench`).
- [x] Throughput measured on T4 for 64 KiB … 16 MiB inputs, warm and cold, with sample
      counts and raw data committed (`docs/BENCHMARKS.md`).
- [x] The reference project's lexing stage measured on the same T4 in the same session,
      with the input difference stated (`docs/BENCHMARKS.md`, comparison section).
- [x] Hearth's lexer measured at the GPU's sustained clock on SQLite's source and
      compared per byte with the reference's lexer on the same device: 1.93 GB/s against
      1.44–1.82 GB/s (`docs/BENCHMARKS.md`), with the input difference stated.
- [ ] The counting walk is three times slower per byte on the SQLite file than on the
      generated corpus at the same clock; find why or record it as a property of the
      input.
- [x] No silent truncation: a token buffer that is too small produces an overflow error
      (`results/20261231T221447Z-a2-bench`, `overflow-probe.log`); inputs beyond the
      length limit are rejected before any launch.

## M2 — Preprocessor on the GPU

Design: `docs/adr/0005-preprocessor-structure.md`. The expansion, the decoding of
directives and the evaluation of controlling expressions are shared code; the host
walk is the reference for the GPU passes.

- [x] Macro expansion with hide sets (object-like, function-like, variadic,
      `__VA_OPT__`, the GNU comma rule), stringification and token pasting: the host
      output matches `gcc -E` token by token on the corpus
      (`crates/hearth-frontend/tests/preprocessor_vs_gcc.rs`).
- [x] Conditional compilation (`#if`, `#ifdef`, `#ifndef`, `#elif`, `#else`, `#endif`)
      with controlling expressions evaluated by the rules of C, verified against
      `gcc -E` on the same corpus, for one file.
- [x] Includes: header search through directories the host supplies, `#pragma once`,
      include guards, `#include_next` (also from a file found by no directory), the
      walk over several files. With gcc's predefined macros and include directories,
      the SQLite amalgamation with the system headers expands to the same 687,903
      tokens from 147 files as `gcc -E` (`hearth-frontend --example pp_check`).
- [x] `#line`, `__FILE__`, `__INCLUDE_LEVEL__`, `#error` as an error with its line,
      `#warning` recorded with line, file and text.
- [ ] The predefined macros of the target; the diagnostic for an unterminated literal.
- [x] Every file of a translation unit lexed as one slab, each file a region start and
      restarting the lexical state; `hearth-bench slab --verify` on the corpus in the
      Kaggle test mode.
- [x] The directive pass on the T4, equal to the host's decoding on every input of the
      test mode (`hearth-bench pp-decode`, `results/20270101T013442Z-a1-test`).
- [x] The expansion workers on the T4: `hearth-bench pp-expand` matches the host walk
      token for token on `tests/data/macros.c` (ranges 8 and 64) and on the test mode's
      input, with compute-sanitizer's memcheck clean (`results/20270101T030113Z-a1-test`:
      9.0 ms for 247 tokens in two waves, 4.2 ms for 359 tokens in one). The worker is
      checked on the host under Miri against the walk (`pp_workers_host`).
- [x] `__has_include` answered on the device from the walk's table of answers, sorted
      by includer and operand (`results/20270101T071057Z-a1-test`).
- [x] The stage measured on a T4 on the SQLite amalgamation and compared with the
      reference's preprocessing in the same session: 0 differences at task ranges 64,
      256 and 1024 in every run named in `docs/review/2027-01-01-pass-c-cost.md`.
      Steady 243 ms against the reference's 80.75 ms (`20270101T082336Z-a2-bench`); on
      2027-01-02, 32.5 to 36.2 ms against 48.9 ms at a sustained clock and 63.3 against
      138.8 ms from an idle GPU (`20270101T200122Z-a2-bench`).
      Tasks are cut where expansions begin (the kernel `hearth_pp_cuts`), the
      per-wave judgement settles in two rounds, the substitution's state is held in
      registers, and both compilers are timed in a named clock state
      (`--clock`): at a sustained 1590 MHz, 50.5 ms against the reference's 55.6 ms
      including its transfers, its preprocessing kernel alone 49.3 ms; from an idle
      GPU, 82.5 against 152 ms (`20270101T115239Z-a2-bench`). The runs and what each
      changed are in the review record.
- [x] The engine's work by operation, measured on the T4 (`results/20270101T133829Z-a2-bench`):
      the scan of a substitution's replacement list is 91% of the engine's ticks, the
      operations on tokens 9%; `docs/BENCHMARKS.md` has the table.
- [ ] The engine's scan, which holds those 91%: 57% in the scan of a token of the list
      for a name or a `#`, 17% in the starting of an invocation, 10% in the step to the
      next token and 7% in the collecting of the arguments.
- [x] The copies through page-locked memory where they repeat (`hearth_gpu::PinnedBuffer`,
      `hearth_frontend::Staging`): the lexer's tokens land in a buffer it keeps and hands
      out where they lie, and its slab is uploaded from page-locked memory; a transfer
      through it is three times as fast as through ordinary memory, and the lock is paid
      once per buffer (`hearth-bench transfer`, `docs/BENCHMARKS.md`). The bench's
      comparison no longer allocates a spelling per token, which the next call paid for:
      the steady call of the amalgamation is 37 to 43 ms against 44.6 to 58.0 ms
      (`results/20270101T184656Z-a3-bench`).
- [x] The expansion's outputs in page-locked memory (`hearth_frontend::Lease`): the
      device's copy appends to an array kept from one call to the next, and the slab is
      written once into the buffer the upload reads. The steady call of the amalgamation
      is 31.7 to 34.8 ms at the settings above, its kernels 12 to 14.4 of it
      (`results/20270101T194747Z-a3-bench`).
- [ ] The rest of the call besides the kernels, 20 ms: the lexing's launches and counter
      reads (2.4 ms), the per-wave host work (3 to 4 ms), the worker data (1 ms), the
      reports and retries (1.5 ms), and the slab's copy (3.5 ms).
- [ ] The skeleton walk (pass B) on the device, its segments and events compared with
      the host walk's.
- [x] `__COUNTER__` units expanded in order by the host when a worker reports
      `Sequential`: the bench reports the host's expansion as a variant taken by the
      host, with where the workers stopped, and the notebook's `expand-counter` step
      checks `tests/data/counter.c`. The step awaits its first run.

## M3 — Structural index and declaration pass

- [x] The structural index (`hearth_abi::index`, `hearth_device::index`,
      `hearth_frontend::index`): the brace nesting of every token by prefix sums over
      blocks, the partner of every brace, the external declarations cut at the `;` and
      the `}` that end them, and the body of each function definition. The host's model
      of it is tested on units built for its rules (`tests/index.rs`) and indexes the
      SQLite amalgamation into 7,116 declarations, 2,544 of them functions; the
      notebook compares the device's index with the model under the memory checker and
      on the amalgamation. The old style of function definition is not indexed.
- [x] The declarations read: the grammar of `hearth_abi::declare` reads every external
      declaration's specifiers, declarators with their layers, member and enumerator
      lists, parameter lists and initializers into records, with the typedefs bound
      before each declaration known to it. The host reads the amalgamation's 7,115
      declarations without an error in 14 ms (`tests/declare.rs`); the device reads
      them in parallel next, each declaration asking the typedef table.
- [x] The binding pass (`hearth_abi::bind`, `hearth_frontend::bind`): every declaration
      resolves in order of position into the unit's type table, member layouts with
      bit-fields by the x86-64 System V rules, enumerator values, array bounds, function
      prototypes and symbols; static assertions evaluate; declarations that disagree are
      reported. The GCC oracle: the host test generates a static assertion for every
      size, member offset and enumerator value bound — 5,825 on the amalgamation — and
      GCC accepts all (`tests/bind.rs`, release build: 7,115 declarations read in 30 ms
      and bound in 4.4 ms). The record model the pass needed is in ADR 0006.
- [x] Static initializers (`hearth_abi::init`, `hearth_frontend::init`): every
      initialized object of static storage duration is written as its image by C11 6.7.9
      — brace-enclosed lists, flat items reaching into sub-aggregates, designators and
      the items after them, strings filling character arrays, bit-fields in their bits,
      unions — with the addresses it holds recorded as relocations against the symbols,
      their assembler names, and the strings; an initializer completes an array of
      unknown size, and a tentative definition of one is an array of one element, as GCC
      takes it. The GCC oracle compiles the unit and compares every object's bytes and
      every relocation with `readelf` and `objcopy` (`tests/init.rs`): on the
      amalgamation, 98 objects and 650 relocations agree (release build: 1.3 ms).
- [x] The bindings the attributes give (`weak`, `weakref`, `alias("...")`,
      `section("...")`) are read into the symbol by GCC's rules — an alias is no
      definition and names a symbol the unit defines, a weak reference has internal
      linkage, no definition of internal linkage is weak — and checked against the
      symbol table of GCC's object file (`tests/symbol.rs`).
- [ ] The device kernel that reads the declarations in parallel with the typedef table,
      compared with the host on a T4. The contexts run on the host over the
      amalgamation's 7,115 declarations (`tests/declare_gpu.rs`, 34 ms); the first T4
      run with the stack limit (`results/20270101T184714Z-a2-test`) passed memcheck and
      showed the host never uploading the per-file starts of the source slab, so the
      device read every file's bytes from offset 0 — fixed; the rerun
      `results/20270101T221522Z-a2-test` reads the unit as the host does twenty times
      under the memory checker (its first reading once failed on a stale error word,
      which the launcher now clears before each reading). Its first run
      `20270101T222633Z-a3-test` faulted on 8-byte stores 4 bytes off alignment: a
      region's size was not a multiple of the records' alignment, so the region after
      it began misaligned; `Layout::of` now aligns every table and rounds a region's
      size up (`docs/review/2027-01-02-device-bodies.md`). The rerun
      `20270101T224013Z-a1-test` passed whole: 0 errors, no record differing.

## M4 — Parser to IR

- [x] The statement grammar of C99 with the GNU extensions the amalgamation uses
      (`hearth_abi::body`): every body of the amalgamation reads (2,544 bodies, 73,646
      statements, 21 ms; `tests/body.rs`). Block scopes are a log the parser and the
      typing pass share, so a block's typedefs, objects, enumerators and tags shadow the
      outer names and vanish with the block.
- [x] The semantic pass (`hearth_abi::sema`): every expression of a body typed, every
      implicit conversion a node of its own (`Convert::{Lvalue, Decay, Promote,
      Arithmetic, Assign}`), statements keeping their typed operands; block
      declarations bound through the binding pass with their initializers typed; calls
      checked against prototypes; GCC's builtins predeclared, the atomic and sync
      families typed by their pointer argument. On the amalgamation: 2,544 bodies,
      374,186 typed nodes, 53 ms, no error (`tests/sema.rs`).
- [x] The GCC oracle for types (`tests/sema_gcc.rs`): the unit is written again with
      `_Static_assert(__builtin_types_compatible_p(typeof(<expression>), <hearth's
      type>), "")` after every statement and GCC judges it — 163,847 expressions of the
      amalgamation agree, all of them. The oracle found six defects before it passed:
      the `LL` suffix typed as `long`, `__builtin_offsetof`'s node spanning only the
      member designator, the usual arithmetic conversions choosing unsigned for two
      signed types of equal width, a qualified array's decay losing the element's
      qualifiers, the conditional's composite pointer type, and the overflow builtins'
      `_Bool` result.
- [x] The statements and expressions of bodies read on the device
      (`hearth_device::body`): one thread a body taken from a counter, each body's
      records in a region of global memory its token count lays out
      (`hearth_abi::body::Layout`), its indices the body's own. The kernel's thread
      body run over host arrays reads all 2,544 bodies of the amalgamation exactly as
      the host's grammar does — every statement, link, expression, token span,
      argument and declaration record (`tests/body_gpu.rs`; 389 MiB of regions). On a
      T4 the kernel reads them in 5 ms under the memory checker, and the download of
      the regions takes 340 ms: the tables are to be compacted before the download.
- [x] The bodies typed on the device: the semantic pass (`hearth_abi::sema`) over the
      records the thread read, with the unit's bound tables uploaded whole
      (`hearth_abi::sema::UnitTables`) — their records come before each body's own in
      every index, so a type or a declarator is one number on the device whatever table
      holds it. The kernel's thread body, run over host arrays, types all 2,544 bodies
      of the amalgamation exactly as the host does: 374,186 typed nodes, their
      arguments and operands, every type, member, parameter and enumerator the typing
      binds, the 104 static objects with their numbers (`tests/body_gpu.rs`; 202 ms
      against the host's 86 ms). A body the typing fails is reported with the kind and
      the token, and the host names the error by typing it again; a body nested deeper
      than a thread's stack holds is reported `TooDeep`; the amalgamation's bodies nest
      at most 24. The kernel is designed for half a megabyte of stack, 48 levels
      (`hearth_frontend::body_gpu::TYPE_DEPTH`); the driver tells the most a thread may
      have in no other way than by refusing more, so the reader measures it once
      (`hearth_gpu::Context::largest_stack_size`) and its depth follows from the stack
      the driver gave, which every reading records. A T4's driver refused a megabyte
      (`20270102T003620Z-a2-test`) and half a megabyte under the memory checker
      (`20270102T011549Z-a1-test`). The pass's reading of a
      statement expression's value was corrected on the way: it was typed again outside
      the block's scope, so a declaration inside the expression was unbound. The T4 run
      of the typing kernel is in the notebook's test and bench modes.
- [x] `va_arg`'s list operand typed by GCC's rule: the type `__builtin_va_list` names,
      or a pointer to its element; a type that is incomplete is refused
      (`tests/gcc_verdicts.rs`, 12 units).
- [x] Variably modified types typed with their bounds: an array whose bound is not an
      integer constant expression, declared in a block, has the bound's typed node for
      its record, evaluated where the type is declared (a typedef's where the typedef
      is, as a run of GCC's compiled program measures); `sizeof` of it is not a
      constant; an object of it has automatic storage and no initializer but an empty
      one; a parameter's bound is not evaluated and the parameter is adjusted as an
      array's (`tests/gcc_verdicts.rs`, 22 units; `tests/body_gpu.rs`;
      `docs/review/2027-01-02-variably-modified.md`). A structure member with such a
      bound, which GCC accepts as an extension, is refused; a jump into the scope of a
      variably modified type (C11 6.8.6.1) is not checked yet.
- [ ] Compound literals are typed with their initializer
      lists, as GCC's `typeof` agrees (`tests/sema_gcc.rs`).
- [x] The operands of `asm` statements read and typed: the statement's template, output
      and input operands with their names and constraints, clobbers, labels and
      qualifiers are read by the body grammar where its tokens were kept, and the
      semantic pass types each operand by GCC's rules, measured on 46 units it compiles
      or rejects and Hearth types or reports the same way (`tests/gcc_verdicts.rs`;
      `docs/review/2027-01-02-asm-operands.md`). A string literal reader's resume
      past an escape was corrected on the way (`tests/init.rs`).
- [x] The typedef names of a declaration found whatever it declares: the grammar pushes
      a declaration's specifier list after the records of a structure it defines, and
      the kernel that finds the typedef names looked for it among the first 64 records,
      so every declaration of a structure with 64 or more members — `struct sqlite3`,
      190 — failed the declaration step of the T4 benchmark
      (`20270102T003624Z-a3-bench`). The kernel now puts each init-declarator's name into
      the table as the grammar pushes it, from the specifier list that says `typedef` on
      (`docs/review/2027-01-02-declare-typedef-names.md`); its stack frame fell from
      15.7 KB to 4.4 KB.
- [x] The `static` objects of function bodies written as the unit's are, as the
      typing pass binds them (`hearth_frontend::init::block_objects`): 104 in the
      amalgamation, 103 with an initializer, their images, sections and 1,418
      relocations GCC's object file's (`tests/init.rs`). Their private names follow
      GCC's numbering, which the oracle measures: a static object of a body is numbered
      when the expression that first reads it is gimplified — the right operand of an
      assignment before the object stored into, an index before the array, the address
      of an array passed to a call after the other arguments — the objects of a body
      no expression reads after them, a body's nested blocks before its own objects;
      a statement without a side effect and the operand of `sizeof` read nothing.

## M5 — Lowering to an IR, register allocation and x86-64

The design: `hearth_abi::lower` walks a body's typed tree over the body's tables, as
the typing pass does, and writes the function's IR into the body's region as flat
records — virtual registers, typed instructions, labels — so that the thread that
types a body can lower it on the device, and the host downloads the IR with the packed
records. The host then allocates registers and emits x86-64. The semantics of `-O0`:
every local object in its frame slot, every expression temporary a virtual register,
every call by the System V AMD64 ABI. The IR is the optimizer's input (M7).

- [x] The IR (`hearth_abi::ir`): one record an instruction — its operation, the type of
      its result, and its operands — with the operations `Const`, `Local` (a frame slot
      by its binding), `Symbol`, `String`, `Load`, `Store`, `Bin` and `Fbin` (integer
      and floating arithmetic), `Cmp`, `Un`, `Convert`, `Call` (its arguments linked
      `IrArg`s), `Ret`, `Br`, `Jmp`, `Label`, `Memcpy` (a structure's), `Alloca` and
      `Free` (a variably modified object's storage), `Temp`, `VaArg`, and `Asm` (its
      operands, clobbers and labels linked `IrAsm`s, its template a string constant).
- [x] The lowering of the typed tree (`hearth_abi::lower`): every expression kind
      with its conversion nodes; the statements, with a `switch` as a chain of
      comparisons and a `goto` to the label's statement; calls with their arguments in
      order; a structure assigned by `Memcpy`, returned and passed by its address;
      an `asm` statement's operands, clobbers and labels; a variably modified object's
      bound evaluated and its storage taken from the stack for its block; a statement
      expression's value; a label a statement's index, or a number above the
      statements' for the lowering's own places.
- [x] The lowering's meaning, measured: `tests/lower_run.rs` runs each of its
      programs's IR in an interpreter of the records and runs the program as GCC
      compiles it at `-O0`, and the two results must be one — 196 programs over the
      integer and floating conversions, pointers and their arithmetic, bit-fields in
      their storage units, aggregates and every shape of initializer, compound
      literals, statement expressions, variably modified objects in loops, the
      `static` objects of bodies, and the control flow's corners; and two emitters
      run the same programs — `hearth-emit` as assembly for GNU `as`
      (`tests/emit.rs`), `hearth-codegen` as machine bytes (`tests/emit_run.rs`) —
      which found three defects the interpreter had hidden (ADR 0010). `va_arg` and
      `asm` are checked by their records (`tests/lower.rs`) and `va_arg` by emission.
- [x] The x86-64 encoder (`hearth-x86`, ADR 0008): the bytes of the integer and the
      scalar floating instructions from their operands, with the fields a branch, a
      rip-relative operand or a symbol's address leaves to the emitter; 2,841
      spellings checked byte for byte against GNU `as` in its oracle tests.
- [x] Register allocation (`hearth_emit::regalloc`): liveness by a backward flow over
      the body's branches, so a loop's back edge keeps a register live; a linear scan
      over the ranges; nothing live in a register an instruction in its range changes
      — a call's, an `asm` statement's or a `memcpy`'s take every register the caller
      preserves, a division's `%rax` and `%rdx`, a shift's `%rcx`, a `va_arg`'s
      `%rax`; spill slots in the frame (`tests/allocate.rs`).
- [x] x86-64 emission as assembly (`hearth_emit::text`, AT&T text for GNU `as`, the
      allocated code's oracle; the machine bytes are `hearth-codegen`'s below): the frame below the saved
      registers and aligned to 16 bytes; the
      integer operations of 8, 16, 32 and 64 bits and the SSE2 operations of `float`
      and `double`; the conversions among them, an unsigned 64-bit integer to
      floating in halves; calls with the arguments classified by eightbytes, staged
      when a register is read and written, the variadic `%al`, the stack arguments;
      the returns in `%rax`/`%rdx`, `%xmm0`/`%xmm1` or through the hidden pointer;
      `va_start` and `va_arg`; variably modified objects' storage under their scope;
      `asm` statements with their operands' registers chosen by their constraints
      (the classes `r`, `q`, `a`-`d`, `S`, `D`, `x`, `m`, `g`, `p`, the immediates,
      matching numbers, `=` and `+`, `&`), the template's references (`%[name]`,
      `%N`, the labels of an `asm goto`, the modifiers `w`, `k`, `q`, `b`, `h`, `c`,
      `n`, `P`, `%%`, `%=`, `%{`, `%|`, `%}`), the clobbers' registers saved and
      restored (`docs/review/2027-01-02-x86-emission.md`).
- [x] Differential testing against GCC's binaries: `hearth-emit/tests/text.rs`
      compiles each of its 93 programs — the arithmetic and conversions, pointers,
      arrays and structures, bit-fields, variably modified objects, calls with
      structures in registers and in memory, variadic functions, `asm` statements —
      by Hearth and by `gcc -O0`, runs both, and requires the same output; then
      the corpus the lowering and both emitters share
      (`hearth-frontend/tests/common/programs.rs`), and eleven programs with the
      unit's objects of static storage duration, which `hearth_emit::data` places.
- [ ] Differential testing over a corpus of units beyond the shared corpus (the
      amalgamation's own shell among them): compiled by Hearth and by `gcc -O0`,
      both run, their outputs compared; the long double, the unions passed by
      registers, the `-mno-sse` corners.
- [x] x86-64 emission as machine bytes through the encoder (`hearth-x86`) into an
      ELF object (`hearth-codegen`, ADR 0010): the frame aligned to 16 bytes, the
      integer operations of 8, 16, 32 and 64 bits and the SSE2 operations of `float`
      and `double`, the conversions among them, calls with the variadic `%al` and the
      stack arguments, arguments and returns of structures by registers and by
      memory, `va_start`/`va_arg`, a frame pointer for storage taken from the stack.
      Every virtual register in its frame slot, `-O0`'s scheme, without the register
      allocation; `asm` statements are a typed `Unsupported` here.
- [x] A unit's object, `hearth_frontend::codegen::object`: every function body typed,
      lowered and emitted, the static objects of the unit and of its bodies placed
      with their initializers (the bodies' under the private names GCC gives them),
      the string constants in `.rodata`; linked by `gcc -no-pie` with GCC's objects.
- [x] The emitter's decisions are records of instructions (`hearth_emit::inst`: what
      it does, its operands in the encoder's order, where a branch or a call goes),
      which the text writer renders; the rewrite measured against the assembly of
      the 227 programs of the emission test before it.
- [x] The records of `hearth-emit` encoded through `hearth-x86`
      (`hearth_emit::bytes`): the branches in their shortest form as `as` lays them
      out, the addresses left to the object writer; for every function of the 230
      programs of the emission test the bytes `as` makes of the text and the encoder
      makes of the records agree byte for byte, relocations included.
- [x] The two emitters joined: the bytes of `hearth-emit` written into the object
      `hearth-elf` makes (`hearth_emit::object`), linked by `gcc` with the library
      and run against GCC's binaries — 278 programs — so that the bytes `ld` links
      carry the allocated code.
- [ ] `asm` statements in the byte emitter, and `__int128` and `long double` there.
- [ ] The System V ABI's corners: unions and bit-fields as arguments, `_Bool`,
      `long double` (x87), `-mno-sse`, the kernel code model.

## M6 — ELF64 emission, driver, daemon

- [x] The ELF64 relocatable object writer (`hearth-elf`, ADR 0009): sections, symbols
      in the ABI's order and the x86-64 relocations, with `.note.GNU-stack`; linked
      by GNU `ld` with GCC's objects into programs whose output is checked, and read
      by `readelf` as written.
- [x] Objects accepted by GNU `ld`: every program of the corpus and the whole units
      link with GCC's objects and print what GCC's do (ADR 0010).
- [x] The driver `hearthc -c file.c -o file.o`: the file preprocessed as `gcc -E`
      does, its declarations read and bound, every body read, typed and lowered, the
      registers allocated, the instructions encoded and the object written — or
      `--emit slotted` for the scheme with every register in a slot, `--emit asm` for
      the assembly GNU `as` takes; a refused unit is diagnostics at `file:line:column`
      with the source line and a caret, and no object is written
      (`hearthc/tests/compile.rs`: the objects link and run as GCC's binaries);
      `--standard` names the standard gcc's predefines and headers follow, `gnu17`
      by default, gcc's own. The bodies are read, typed and lowered on the host: the device reads and types
      them in the benchmark, and the lowering does not read the device's records yet.
- [ ] The device's typed bodies lowered: the lowering reads the records the device
      wrote, so that `hearthc -c` runs the front end's passes on the GPU.
- [ ] The resident mode.
## M7 — Optimizer tier and diagnostics

- [x] The operands carry what the instructions read: frame, string and unit-defined
      addresses folded into the loads and stores through them; a single-use load read
      by its one reader from its place; integer constants as immediates, with the
      immediate shift; a constant displacement folded into an address; instructions
      nothing reads left unwritten (`hearth-emit`, ADR 0010's selection step).
- [x] The lowering folds integer constants — operations, conversions and the
      identities — leaving a division by zero, an overflowing quotient and a shift
      past the width to the instructions (`hearth_abi::fold`). The corpus's text is
      36,486 bytes against 63,548 before (GCC's `-O0`: 17,224).
- [x] The allocation coalesces: a copy, an operation or a conversion whose operand
      dies at it takes the operand's register, the operand's range extended to the
      result's end (`hearth-emit`, `regalloc::allocate`); a call names its function
      and reads no register; the saved registers are those instructions written hold.
      A call's result takes the ABI's return register, the defining instruction is
      not within a value's range, `cltq` and `leave` are the short forms, a
      comparison with a constant reads its first operand in place, a leaf keeps
      its frame in the red zone. The 196-program corpus: 30,123 bytes against
      42,286 (GCC's `-O0`: 20,001), the median program 1.51× GCC's, the smallest
      below it; the median program's sequence is GCC's own.
- [x] The optimizer tier 1 (`hearthc -O1`, `hearth-emit`'s `inline`): a call to a
      straight-line, leaf function of the unit of at most 32 records takes the
      function's records, the parameters read as the arguments, a value in memory
      returned by renaming the call's result to the returned address; repeated until
      no call is taken. Five loop-heavy programs run at 0.81 of GCC's `-O0` time by
      geometric mean, against 0.96 without the pass.
- [x] The whole unit on the allocated path: SQLite 3.47.2's amalgamation and shell
      compiled by `hearthc --emit assembly` at `-O0` and `-O1`, assembled and linked,
      print byte for byte what GCC's `-O0` build prints on two SQL scripts; the
      shell is 1.36 of GCC's `-O0` size and runs at 1.2 of its time (the instruction
      mix against GCC's named the two selections: a member's displacement in the
      operand, a branch on its comparison). Nine defects the unit found are fixed,
      each with a corpus program that failed first (`docs/review/2027-01-02-x86-emission.md`).
- [ ] More of the tier: a value loaded again within a block kept in its register;
      a body with branches taken, its labels renumbered; source-mapped diagnostics
      with recovery; the lowering's `||` and `&&` of a comparison compared with zero
      once more; `__OPTIMIZE__` at `-O1`, which glibc's headers read for their
      `extern inline` functions.

## Real-world validation

The measure of the whole is a build of a real project that works, against the
traditional way on the same host (`tools/realworld/`, workflow `real-world.yml`;
the sources pinned by sha256, every compiler call timed through a shim, the result
checked by the project's own smoke command).

- [x] The baseline: SQLite, BusyBox, zlib and Lua built with GCC and clang at `-O0` and
      `-O2` on GitHub's runners; the Linux kernel 6.12.6 built defconfig and booted
      in QEMU's emulation with a static BusyBox as init, to its first user process
      (`HEARTH_BOOT_OK uptime=...`). The records are the artifacts of the workflow's
      runs.
- [ ] A Hearth build of each target in the same matrix, with the smoke command's
      verdict and the objects' sizes beside GCC's. Counts of 2027-01-02, per file on
      the host with glibc's headers (`hearthc -c`, the slotted emitter): **zlib 1.3.1,
      15 of 15 units** — `example` passes with GCC's build's output, and
      `minigzip`'s compression of `trees.c` is byte for byte GCC's. **Lua 5.4.7, 33
      of 34 units** — `lvm.c` alone is refused, for GCC's computed goto — and the
      interpreter linked with GCC's `lvm.o` passes Lua's own test suite as GCC's
      build runs it (22 of the 24 files of `all.lua` print the same bytes; `math`
      and `sort` differ in time-seeded random values and timings alone, `files`
      fails at the same line on the runner). Seven defects the two found are fixed,
      each with a program in the corpus that failed first: a frame rounded to 16
      before its outgoing area was added; a pointer difference divided unsigned; an
      unsigned 64-bit integer below 2^63 converted to floating through no
      conversion; two bodies' static objects of one name as one object; a structure
      passed by value as its address; `__builtin_signbit` shifting a floating
      register as an integer; and a call naming an undeclared function is the
      gnu modes' implicit declaration, `int name()`, with a warning (`--standard`
      says the mode; C99 and later refuse it). **SQLite 3.47.2: the amalgamation
      (260,493 lines, 2,544 bodies, 7.2 s) and its shell (33,362 lines) compile
      whole**, and `sqlite3` linked from the two objects prints byte for byte what
      `gcc -O0`'s and `gcc -O2`'s builds print on a 95-line SQL workload — joins,
      aggregates, `HAVING`, subqueries, recursive CTEs, window functions, JSON,
      date and string functions, transactions with rollback, triggers, views,
      type affinities, `PRAGMA integrity_check` — and on a 200,000-row workload
      (insert, index, group, sort, join, update). Its time there is 5.64 s against
      `gcc -O0`'s 1.21 s and `gcc -O2`'s 0.34 s (best of three): every value still
      goes through its frame slot, which the allocation tier removes — on the
      allocated path the shell runs at 1.2 of `gcc -O0`'s time (M7). The amalgamation
      found nine more defects, each with a program that failed first: a value that is
      no lvalue but of a `const` type (`(const u8 * const)p`) lowered as a place; a
      structure defined in a member declaration with several declarators bound once
      per declarator; `__extension__` before an expression; `__func__`,
      `__FUNCTION__` and `__PRETTY_FUNCTION__` undeclared; a string literal written
      across spliced lines; `__atomic_load_n`, `__atomic_store_n` and
      `__sync_synchronize` lowered as calls to functions nothing defines (now an
      aligned load, a store and `mfence`; the read-modify-write forms are refused
      until their locked instructions are written); `__builtin_add_overflow` and
      its kin as such calls too (now the operation's flag at eight bytes, the wide
      result against its truncation below); a structure passed by value from a
      member or an element passed as its address (the new `Op::Object`); a
      parameter's record in the parameter table colliding with a local's
      init-declarator, the two sharing a slot (the parameter's binding keeps its
      flag); and a function defined inside a function, GNU C's nested function,
      read as a declaration and a block (now refused with its diagnostic). Open:
      Lua's last unit (computed goto), BusyBox through `hearthc`, inline `asm`
      for the kernel.
- [ ] The kernel built with Hearth and booted the same way; its build's compiler time
      against `gcc -j$(nproc)` at the same host and the same clocks.
- [ ] The binaries' quality: a program built by Hearth against `gcc -O0` on a
      benchmark of its own behaviour (not only its build time) — the time of SQLite's
      test suite, of zlib's compression of a corpus, of the kernel's boot.
