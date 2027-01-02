# Review: the operands of `asm` statements, read and typed (2027-01-02)

Change: `hearth_abi::body` (`Stmt::Asm` carries the template's tokens, the output and
the input operands as lists in the argument table, the clobbers' and the labels' tokens
and the qualifiers; the grammar reads them; `BodyErrorKind::DuplicateAsmQualifier`),
`hearth_abi::expr` (`Expr::AsmOperand`; the string literal reader returns where it
stopped), `hearth_abi::sema` (the operands typed and checked: seven error kinds), the
device comparison (`hearth_frontend::body_gpu`), and the tests `tests/sema.rs`,
`tests/gcc_verdicts.rs`, `tests/body_gpu.rs`, `tests/init.rs`.

## Correctness

**The grammar** is GCC's (`Extended Asm`, the C syntax):

```
asm-qualifiers? ( template : outputs : inputs : clobbers : labels ) ;
```

with `asm`, `__asm__` or `__asm`; the qualifiers `volatile`, `__volatile__`,
`__volatile`, `inline`, `__inline__`, `__inline` and `goto` before the parentheses,
each once; the template and each constraint one or more string literals, which
concatenate; an operand `[name] constraint (expression)`, its name optional; the
clobbers string literals; the labels identifiers, allowed only with `goto`. GCC takes
no qualifier within the parentheses (measured: `asm(volatile "")` is rejected).

**The rules, measured on GCC 14.2** (`gcc -S -std=gnu99`, the assembler not run, as
the template's text is the assembler's to judge):

| Construct | GCC's verdict | Hearth's |
|---|---|---|
| an output that is not an lvalue | `lvalue required in ‘asm’ statement` | `NotAnLvalue` |
| an output of a `const` type, an array of `const` elements included | `read-only variable used as ‘asm’ output` | `AsmReadOnlyOutput` |
| an output of array, structure or bit-field type | accepted | accepted |
| an output whose constraint lacks `=` or `+` | `output operand constraint lacks ‘=’` | `AsmOutputConstraint` |
| an input whose constraint has `=` or `+` | `input operand constraint contains ‘=’` | `AsmInputConstraint` |
| an input of `void` type | `invalid use of void expression` | `WrongOperand` |
| an input whose constraint is memory alone and whose expression has no address | `memory input 0 is not directly addressable` | `AsmInputNotAddressable` |
| an input with `rm`, `m,g` or `g` and a constant expression | accepted | accepted |
| two operands of one name | `duplicate ‘asm’ operand name` | `AsmDuplicateOperand` |
| a template's `%[name]` no operand has | `undefined named operand` | `AsmUnknownOperand` |
| a template's `%[name` without `]` | `missing close brace for named operand` | `AsmUnterminatedName` |
| a qualifier twice | `duplicate ‘asm’ qualifier` | `DuplicateAsmQualifier` |
| a label the function does not define | `label used but not defined` | `UnknownLabel` |

Forty-six units, one construct each, are compiled by GCC and typed by Hearth; the
verdicts agree (`tests/gcc_verdicts.rs`). The oracle is one of acceptance: it does not
judge a type, as `typeof` cannot name an operand's; the types are the expression's
own, as the pass types them everywhere else, and the kernel's thread body types the
statements as the host does (`tests/body_gpu.rs`: outputs, inputs, a memory output of
a static object, a `goto` with its label, operands within a statement expression).

**Memory operands.** An input whose every alternative is a memory class (`m`, `o`, `V`,
`<`, `>`) is addressed, not loaded, so its expression must be an lvalue and its typed
node is the lvalue's; a constraint with an alternative of another class is a value, as
GCC takes it in a register or as a constant. The letters are read with the escapes
decoded, a chunk at a time, as the template is for its `%[name]` references.

**A defect found on the way.** The reader of string literals decodes 64 bytes at a
time, and its four callers went on from as many bytes as it had written; an escape
takes more bytes than it writes, so a literal longer than a chunk with an escape in
the first chunk was read on from the wrong byte. The image of a 215-byte literal came
out 219 bytes (GCC's object file is the oracle, `tests/init.rs`); the reader now
returns the byte it stopped at. A hexadecimal escape with more digits than a `u64`
holds wrapped in debug builds; it now sums with wrapping, as a character's value is
the digits' low bits.

## Performance

The operand nodes are read with the statement, as a call's arguments are: one node and
one argument entry an operand in tables the body's region already holds. `Stmt` grew
from 40 to 56 bytes for the statement's own fields, `Expr` not at all; the regions of the amalgamation's bodies,
where `asm` does not occur, grow by as much per statement record, and the packing
kernel leaves the unused records on the device.

## Security

The template and the constraints are read as the string literal reader reads a literal,
within a fixed buffer and never past the literal; a name in the template is hashed as
it is read, not stored, so a template cannot make the pass hold a buffer of its size.
An operand's records are checked to be the statement's own before they are typed.

## API

`Stmt::Asm` is a record where a token range was: the code generator will read the
operands' typed nodes through the argument table, the constraints' and the template's
tokens from the statement. `Expr::AsmOperand` is a node the grammar of statements
reads and the grammar of expressions never does; the pass reports one outside its
statement as `Unsupported`.

## Methodology

The rules were measured before they were written: sixty-seven small units compiled with GCC
alone fixed the verdicts, and the test compiles its units again at every run, so a
GCC that changes a rule names the unit. The device's typing is compared with the
host's over host arrays; its run on a T4 is the notebook's test and bench modes.
