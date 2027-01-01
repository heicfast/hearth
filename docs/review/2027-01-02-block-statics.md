# Review: the static objects of function bodies (2027-01-02)

Change: `hearth_abi::sema` (`Context::{static_object, static_used, static_used_last,
uses}`, the pass's count of discarded and unevaluated contexts, the body's scope opened
while the body is typed), `hearth_frontend::{declare, init}` (the bodies' static objects
written while bound, their use order and block tree kept, `block_objects` labelling
them), the tests `crates/hearth-frontend/tests/init.rs` (the amalgamation's and a unit's
bodies compared with GCC's object file, private names strict) and `tests/sema.rs`, and
the documents that record them.

Reviewed from the points of view the quality policy names. The oracle that carries the
weight is GCC's object file: every `static` object of every body — initialized or not —
must be found under the label Hearth gives it, with the same binding, size, section and
bytes, and the same relocations; and every object GCC places must be one of Hearth's.
On the SQLite amalgamation 104 objects and 1,418 relocations agree; a unit built for
the numbering rule (23 objects) agrees too.

## Correctness

**The rule, measured.** GCC numbers the private name of a symbol from one counter
(`langhooks.cc`, `lhd_set_decl_assembler_name`) when it builds the name index of its
symbol table, which it walks newest first (`cgraph.h`, `register_symbol` prepends).
A body's static object enters the table when the expression that first reads it is
gimplified, so its number is taken in reverse order of first use. Sixty small units
compiled with GCC alone fixed the order of use; the rules they measure are:

| Construct | Order GCC measures |
|---|---|
| `a = b` | `b` before `a`: the store's object enters the table when the statement is built |
| `a += b` | `a` before `b`: the left operand is read first |
| `a[i]`, `s.x[i]`, `p[i]` | the index before an array, a pointer before its index |
| `a[i] = b`, `s.x = b`, `*p = b` | the indexes and pointers of the left operand, `b`, then the array or structure stored into; `p` before `b` for `*p` |
| `f(n, arr, k)` with `arr` an array | `n`, `k`, then `arr`: an address that is a constant of the IL enters when the call is built |
| `sizeof x`, the operand of a static initializer | no use |
| a statement whose value is discarded | no use, unless something in it has a side effect or decides control flow (`a && b;`, `a ? b : c;`) |
| a body's objects no expression reads | after the ones read, nested blocks before the body's own, both in reverse order of the source |

The amalgamation exercises all of these (`sqlite3VdbeAddOpList(v, ArraySize(ops), ops,
iLn)`, `&zKeyText[aKeyword[i].i]`, `return (void *)outOfMem;`) and agrees object for
object.

**Defects found by the oracle before it passed, each reproduced on a small unit:**

| Defect | Symptom | Fix |
|---|---|---|
| Every occurrence counted | numbers beyond the count of objects | `static_used` records the first use only |
| Re-indexing after a move | a moved use kept its index | the tail of the use order is re-indexed from the move's position |
| A move without a bound | `delays[i]` in a later statement moved `delays` after `totals`, read between | a move applies to the uses recorded since the construct began (`uses()`) |
| Every static argument an address | a scalar argument moved after an array's | only an array that decays and `&object` are addresses |
| Unread objects numbered first | `dummy` and the unit's unread objects off by a body's reads | the body's block tree, closed with the body, numbers them after its reads |
| The body's scope never closed | body-level objects had no block | the pass opens the body's scope and closes it after the body |

**Limits.** The order is measured on GCC 14 at `-O0`, the oracle's compiler; it is not
a rule of the language, and a future GCC may number otherwise — the oracle would then
name the label, and the rule is corrected by measurement, not by guessing.

## Performance

The bodies' objects are written while their declarations are bound, by the writer the
unit's objects use. Measured with the two test binaries run alternately eight times:
the pass types the amalgamation in 53.2 ms without the objects and 57.4 ms with them,
of which writing the 103 initialized objects is about 3 ms and recording the uses the
rest. The use order is a vector with an index per object; a move re-indexes the uses
after its position, which a body's few static objects keep short. The block tree keeps
only the blocks that declare a static object or contain one that does.

## Security

An object's label is formed from its name and a number, never from tokens: the number
is a `usize` printed, the name the unit's spelling. The oracle's directories are the
test's own and removed after it.

## API ergonomics

`sema::Context::static_object` is called as a body's `static` object is bound, with its
initializer, as the unit's writer needs it; `static_used` and `static_used_last` record
what the pass sees, and `init::block_objects` labels the objects once the bodies are
typed. The host keeps the block tree of the body being typed through the scope hooks
the pass already called.

## Benchmark methodology

`tests/init.rs` in release mode with `HEARTH_SQLITE` naming the amalgamation; GCC 14.2
compiles the same unit with `-std=gnu99 -c`; `readelf` and `objcopy` read its object
file. The bodies are typed in the order of their declarations, as the unit's driver
will.
