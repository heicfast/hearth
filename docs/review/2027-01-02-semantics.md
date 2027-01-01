# Review: the semantic pass over function bodies (2027-01-02)

Change: `hearth_abi::sema` (the typed tree), `hearth_abi::body` (block scopes told to
the context), `hearth_abi::expr` (linked arguments of a call, `Expr::Convert`, the
`LL` suffix, `__builtin_offsetof`'s span, `string_length`, the evaluator's `sizeof` of
an expression and `offsetof`), `hearth_abi::bind` (`bind_record` with a block scope,
`named_type` and `unqualified` made public), the host's scope log, typed tables,
resolver and builtin table (`hearth_frontend::{declare, bind}`), the tests
`crates/hearth-frontend/tests/sema.rs` and `tests/sema_gcc.rs`, and the documents that
record them. A device defect found by the T4 run is fixed in the same commit: the host
did not upload the per-file starts of the source slab.

Reviewed from the points of view the quality policy names. The oracle that carries the
weight is GCC's `typeof`: the unit is written again with a static assertion after every
statement, `_Static_assert(__builtin_types_compatible_p(typeof(<expression>),
<hearth's type>), "")`, and GCC compiles it. On the SQLite amalgamation with glibc's
headers all 163,847 assertions hold over 2,527 bodies; 17 bodies hold no expression the
oracle can name (enumeration, structure and union types without a tag, and expressions
holding a bit-field, which GCC's `typeof` does not take — the layout oracle of the
binding pass covers those members).

## Correctness

**Method.** Two small units built for the rules — promotions, the usual arithmetic
conversions, pointer arithmetic and comparisons, null pointer constants, member access
through pointers, string literals, casts to `void`, compound assignments, calls with
conversions, `switch`, a `for` that declares, blocks, labels — and the amalgamation.
Every expression the pass types is judged. The oracle found six defects before it
passed, each reproduced on GCC alone first:

| Defect | Symptom | Fix |
|---|---|---|
| The `LL` suffix | `2251799813685248LL` typed `long` | the suffix fixes `long long` whatever the value; a value beyond it is unsigned (`0xfffffffffc000000LL`) |
| `__builtin_offsetof` | the node's tokens were the member designator alone | a shadowed `start` named the designator's; the node spans the call |
| The usual arithmetic conversions | `long long + long` typed `unsigned long long` | the unsigned type is chosen only when the lower-ranked operand is unsigned and the signed one has no more width |
| A qualified array's decay | `volatile u32 a[]` decayed to `u32 *` | the qualifiers of the array qualify the element the pointer points to |
| The conditional's composite type | `const char * ? char *` typed `char *` | a pointer to the pointee with the qualifiers of both; `void *` when either points to it |
| The overflow builtins | `__builtin_add_overflow` typed `int` | `_Bool`, as GCC declares it |

Two more came from the amalgamation's errors rather than the oracle: the arguments of
a call nested in another call's list were ranged, not linked, so the outer call counted
the inner's (`e(x, g(1, 2), y)` had six arguments); and a `volatile` lvalue was taken
for a `const` one. The parse-time scope log was added when `int T;` inside a block was
read as a typedef name: the grammar answers whether a name is a typedef's from the
log, where an object declared in the block shadows the typedef.

**The typed tree.** Every conversion is a node: `Convert::Lvalue` reads an lvalue or
drops the qualifiers of a value; `Decay` turns an array or a function designator into a
pointer; `Promote` and `Arithmetic` are the integer promotions and the usual arithmetic
conversions; `Assign` is the conversion of an assignment, an argument or a `return`.
The compound assignments compute the operation on the left operand's value and convert
the result back. The oracle checks each node's own type, so the operand conversions are
judged through the results they produce.

**What the pass rejects.** An unbound name; a typedef's name used as a value; the
address of something that is not an lvalue, of a bit-field, or of an object declared
`register`; an assignment to a `const`, array, function or incomplete lvalue; a
non-scalar where a scalar must be; a floating-point value where an integer must be;
operands that do not go together (a pointer with a floating-point value, pointers to
incompatible types); a conversion the language does not have; a call of a non-function
or with arguments that do not match a prototype; a `return` of the wrong kind; a
`goto` to a label the body does not have; a `case` that is not an integer constant.

## Performance

2,544 bodies, 374,186 typed nodes in 52 ms in release mode on the host, after 21 ms to
read the statements. The scope log is searched from its end, which a body's few hundred
names make short; the label search walks the body's statements per `goto`, which the
amalgamation's few labels make negligible. Both are the device's design too (a region
of a thread's arena, searched the same way).

## Security

The pass recurses over statements and expressions with an explicit budget
(`sema::MAX_DEPTH` = 1,024 frames), so that a body nested to exhaust the host's stack
is reported as `TooDeep` instead of overflowing it. A name the pass cannot bind is an
error, never a guess; a builtin Hearth does not know is unbound, not assumed. The
oracle's source is written to a directory of the test's own and removed after.

## API ergonomics

`sema::type_body(tables, function, body)` and `sema::type_expression(tables, root)` are
the entry points; `sema::Context` names what a host or the device provides: the
binding pass's tables and the body's, a typed-node table with linked arguments, the
statements' typed operands, the scope log, and the reading of a statement expression's
statements and an initializer's expression as the pass reaches them. The host's `Unit`
implements it beside `Tables` and `body::Context`.

## Benchmark methodology

The numbers are from `tests/sema.rs` and `tests/sema_gcc.rs` in release mode with
`HEARTH_SQLITE` naming the amalgamation and `HEARTH_SEMA_STEP=1` judging every body;
the oracle compiles one 18 MB unit in 2 s. The T4 run `20270101T184714Z-a2-test`
(complete, memcheck clean) shows the device kernels reading wrong names; the cause is
the host's missing upload, fixed here; the rerun `results/20270101T221522Z-a2-test`
reads the unit as the host does twenty times under the memory checker.
