# Review: `asm` statements lowered, and GCC's verdicts on their syntax (2027-01-02)

Change: `hearth_abi::ir` (`Op::Asm`, `Ir::{template, qualifiers, assembling}`, the
record `IrAsm` and its constructors), `hearth_abi::lower` (`asm_operands`,
`asm_clobbers`, `asm_labels`, `link`; the `Stmt::Asm` arm), the host's `Unit`
(`asm: Vec<IrAsm>`, `push_asm`, `asm`, `set_asm`), `hearth_abi::sema` (`Markers`,
`asm_constraint` reading the whole constraint; a label named twice or named by an
input), `hearth_abi::body` (`assembly`: a `goto` has its four colons), and the tests
`tests/lower.rs` and `tests/gcc_verdicts.rs` (63 `asm` units, 17 new).

## Correctness

**The record.** An `asm` statement is one instruction whose `bits` hold its template's
string constant and its qualifiers, and whose three lists hold what the emitter runs
the template with: the operands, the clobbers and the labels. The lists are linked
entries of one record type, `IrAsm { value, constraint, name, next }`, as a call's
arguments are linked `IrArg`s — a statement's operands may hold calls of their own, so
the operands' values are registers defined before the instruction and the list only
names them. An operand's `value` is a register: the address of an output's object,
which the emitter stores the output's register to after the template, or an input's
value — the address of its object when its constraint takes memory alone, as the
typing pass made such an operand an lvalue. The constraint is a string constant of the
unit, the symbolic name the hash the typing pass compares names by. A label's entry
is the index of the labeled statement, which is its number in the IR.

**Why the emitter does not see the typed tree.** The IR is to be written on the
device and downloaded as records; nothing in it may point back into the typed tree.
So the template, the constraints and the clobbers are string constants, and the names
are hashes, as the rest of the records name things.

**The verdicts.** A batch of 124 `asm` statements was compiled by GCC 14.2
(`gcc -S -std=gnu99`) and compared with Hearth's parser and typing pass. Three rules
were missing, and are now typed as GCC judges them:

- `asm goto` has its four colons; without the last, GCC reports the `)` it expected a
  `:` before. The labels list itself is not empty (GCC: "expected identifier").
- An operand's `=` or `+` stands at the first byte of its constraint and nowhere else:
  an output's `"=r,=m"`, `"=+r"`, `"+r,+r"` and an input's `"r=,r"` are errors, as
  `"r"(x)` as an output and `"=r"(x)` as an input were. The constraint is read whole,
  a chunk at a time, as it may be longer than the reader's buffer.
- A `goto`'s labels are named once each among the labels and the inputs' symbolic
  names; GCC 14 lets an output's name repeat a label's (`[lab]"+r"(x)` with label
  `lab` compiles), and so does Hearth.

What GCC judges in its backend — the constraints' classes ("impossible constraint in
'asm'", "inconsistent operand constraints"), the matching constraints' numbers, the
template's `%`-codes and the clobbers' register names (`rax`, `rbx`, `xmm0`, `mm0`,
`r8`, `r15`, `flags`, `cc`, `memory`, `rsp`, `esp` are names; `e`, `x`, `0`, `""`,
`dirflag`, `rip`, `r15d`, `st`, `AX` are not) — is the emitter's to judge when it
assigns the operands' registers (M5), as it is GCC's when it expands the statement.

**A warning is not a verdict.** A constraint whose class does not take its operand, as
`"Z"(f)` or `"Z"(1.5)`, draws a warning from the front end and an error from the
backend; the front end's rule is the marker's position alone, and the backend's is
left to the emitter.

## Performance

One instruction and one entry per operand, clobber or label: nothing is allocated per
statement beyond the records, and the string constants are the unit's, deduplicated.

## Security

The constraint and the template are decoded by the string reader, which reports a
malformed or wide literal as an error; the emitter will treat every byte of the
template as text to write into the assembly, as GCC does, and the clobbers' names are
matched against the target's registers, never used as text.

## API ergonomics

`IrAsm::operand`, `::clobber` and `::label` name the three kinds of entry so that a
reader does not meet `NO_REG`-filled fields it must interpret; `Ir::assembling` is
the constructor, `Ir::template` and `Ir::qualifiers` the readers.
