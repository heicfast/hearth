# 0009 — ELF64 objects: the file `ld` links, written by Hearth and checked by running it

## Status

Accepted on 2027-01-02 and implemented in `crates/hearth-elf`: relocatable x86-64
objects that GNU `ld` links with GCC's objects into programs whose output is known,
and `readelf` reads as written. The emitter that will feed it is not started.

## Context

M6's first item is "objects accepted by GNU `ld`". An object file is a format, not a
compiler problem: a header, a table of sections, a table of symbols and tables of
relocations, with a handful of rules the linker and the loader rely on — the local
symbols before the global ones, the stack marked non-executable, the addends of
rip-relative relocations, the alignment of every section's bytes in the file.

Writing it apart from the emitter, as the encoder is apart (`hearth-x86`, ADR 0008),
keeps each verifiable on its own. The encoder's oracle is `as`; the writer's oracle
is the linker and the running program: an object whose bytes came from the encoder,
linked with an object GCC compiled, must produce the output the C says. If the
object were malformed — a symbol in the wrong place in the table, a relocation
pointing one byte off, a stack note missing — `ld` would reject it or the program
would crash, and the test would say so.

## Decision

### A writer over sections, symbols and relocations

`hearth-elf` is `no_std` with `alloc` and no dependency. An `Object` holds the
emitter's sections (`.text`, `.data`, `.rodata`, `.bss` and anything else the unit
needs), the symbols the unit defines or uses, and the relocations that tie a field of
a section's bytes to a symbol. The writer adds what every object carries: the null
section and symbol, `.note.GNU-stack` (so that the linked program's stack is not
executable), `.symtab` with `.strtab`, one `.rela.<section>` per section that has
relocations, and `.shstrtab`.

### What the ABI asks, and what the tests pin

- **Symbols in the ABI's order.** The null symbol first, then the local ones, then the
  global and the weak ones; `.symtab`'s `sh_info` is the index of the first non-local
  symbol, the null symbol's index 0 included — `ld` rejects the object otherwise
  ("local symbol at index 0 (>= sh_info of 0)"), which the first run of the tests
  showed.
- **Relocations with their addends.** The x86-64 relocation types the emitter needs
  are `R_X86_64_PC32` (a `lea` or a `mov r, [rip + sym]`: the field holds
  `S + A − P`, so the addend is the field's distance from the instruction's end, −4
  for a four-byte field that ends the instruction), `R_X86_64_PLT32` (a call),
  `R_X86_64_64`, `R_X86_64_32`, `R_X86_64_32S` and `R_X86_64_GOTPCREL`. The
  relocation's offset is from the section's start, which is the emitter's arithmetic
  to get right: the field's place within its instruction plus the instruction's place
  within the function plus the function's place within the section.
- **An index that names nothing is an error.** A symbol in a section that does not
  exist, a relocation naming a symbol that does not exist or a field that runs past
  its section's end, an alignment that is not a power of two: each is a typed
  `Invalid` that says what was wrong; nothing is written for it.

### The oracle is the linker and the program

The tests write an object whose instruction bytes are the encoder's, link it with a
`main` GCC compiles, run the program and compare its output:

- a function the encoder wrote (`mov eax, 42; ret`) called from `main`;
- a global read through a rip-relative operand, changed by `main`, read again;
- a call to a function another object defines, through a `PLT32` relocation;
- a string in `.rodata` written through libc's `write`, with the stack aligned to
  16 bytes at the call — a leaf function of two instructions would not align it, and
  the test keeps the frame that does, as the emitter must;
- an object in `.bss` whose address a function returns, written and read by `main`;
- `readelf` lists the sections, the symbols' types, bindings and sizes and the
  relocations as written, and `ld -r` combines the object with GCC's;
- the header's fields are the ABI's, read from the bytes;
- the local symbols precede the global ones in `readelf -s`.

## Consequences

- The emitter has somewhere to put its bytes: a section to append to, symbols to
  define and the fixups of ADR 0008 to turn into relocations.
- A malformed object is caught by `ld` or by a crash in the test, before any
  real-world build tries to link it. The two mistakes the first run found — the
  first-global index and a field's offset — are the kind the emitter will make too,
  and the tests now show them by name.
- The host tests need GCC (for the other object and the link), GNU `ld` and
  `readelf`, which the development host and the GitHub runners have; the Kaggle
  image is checked at the next run, as for the encoder's `as`.
- What is left for M6: the emitter that fills an `Object` from a function's IR, the
  driver that writes the file, a `.comment`-style identification, DWARF line
  information for diagnostics, and the comparison of a real unit's object with
  `gcc -c`'s section by section.
