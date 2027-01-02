# Review: the lowering's meaning, measured against GCC (2027-01-02)

Change: `hearth_abi::lower` (the statements read their typed operands; an `if` with an
`else` has an `else` label and its end after it; pointer arithmetic and pointer
increments are scaled by the pointed-to type's size; a bit-field is read and written in
the type-aligned unit that holds it, and read by bringing its last bit to the unit's
first; braced initializers zero the object and fill it through a stack of aggregate
frames with brace elision, designators and excess items as GCC treats them; a string
literal item fills the array it is written for; a conditional's arms move their values
into its result with the new `Op::Copy`; a statement expression evaluates its last
statement as its value; a string literal and a compound literal are places; `p->m`
looks the member up in the pointed-to type; unary `+` is its promotion; a branch's
fall-through label is in the operand `Ir::otherwise()` reads), `hearth_abi::ir`
(`Op::Copy`), the tests `tests/lower_run.rs` (new), `tests/lower.rs`, and
`tools/kaggle/run.py` (a queued kernel is pushed again after ten minutes).

## Why an interpreter

The first lowering tests compared instruction counts and a short exact sequence; a
lowering that read the wrong typed node — a statement's parse index for its typed
operand — passed them. The new test gives the records a meaning: a small interpreter
holds every object in one memory and every value in a register of its record's type,
as the emitter will, and runs the function. The same program is compiled by GCC at
`-O0` and run, and the two results must be equal. Each of the 181 programs is one
line of C and a vector of arguments; GCC's verdict is read at test time, so a newer
GCC re-measures the set.

## Correctness: what the interpreter found

- **Statements' operands.** `if`, `while`, `do`, `for`, `switch` and `case` were
  lowering the statement's parse-tree index as a typed node: `while (s < n)` became a
  branch on an unrelated record. The typing pass records the typed operands of every
  statement; the lowering reads them now.
- **`if` with `else`.** The true arm jumped to the end label, which stood before the
  else: the arm fell into the else. The else has its own label and the end follows it.
- **Pointer arithmetic.** `p + 1` added one byte, `p++` one byte, `p - q` was a byte
  count. The address arithmetic is in bytes now: the integer operand is converted to
  the address type and multiplied by the element's size, a pointer's difference is
  divided by it.
- **Bit-fields.** A field was read from the byte of its first bit as a whole unit of
  its type, reading past the object when the field began mid-unit (`unsigned a : 4;
  int b : 5; unsigned c : 23`: `c` begins at bit 9), and the read shifted the wrong
  way, so a negative field read as positive. The unit is the type-aligned one holding
  the field's first bit; a field that unit does not hold whole (a packed structure's)
  is reported as unsupported, not misread.
- **Initializers.** `{ 0 }` for `int[2][2]` became a copy from a constant; a braced
  sub-object's completion advanced its parent twice, skipping the next member; a
  designator after the in-order items were exhausted was never applied; a union's
  designator always named the first member; a string literal item descended into the
  `char[3]` it should fill; zeroing stored four-byte words past a two-byte object; an
  excess item was evaluated where GCC never evaluates one. All are as GCC measures
  them: the object is zeroed, then filled.
- **Conditional arms.** An arm whose value was not the last instruction emitted (a
  nested conditional) was reported unsupported; each arm now moves its value into the
  result register with `Op::Copy`.
- **Statement expressions** returned a typed node's index as a register; the last
  statement's value is evaluated as the expression's value.

The interpreter itself was wrong twice in ways worth recording: a floating number
cannot hold `u64::MAX`, so the bitwise operations are done on the bits as they stand,
and a signed right shift starts from the sign-extended value.

## What the programs leave out

Five programs were removed from the set: `(x += 2) + (x *= 3)`, `++x + ++x + x`,
`x++ + x++ + x`, `*p++ + *++p` and `-INT_MIN` modify or overflow without a sequence
point or outside the type's range, so GCC's result is one of many and no oracle.
Calls, `va_arg` and `asm` are not run by the interpreter: `tests/lower.rs` checks
their records, and the emitter's own differential run (against `gcc -O0` binaries)
judges them.

## Performance

The IR grows by one `Copy` per conditional arm and by the zeroing before a braced
initializer; both are the `-O0` semantics GCC emits too, and M7 removes them.

## Security

A bit-field the lowering cannot place in one unit is a typed error, not a read past
the object. The interpreter is test code and is not shipped.

## The runner's queue rule

Kaggle has no cancel for a queued kernel; a push supersedes the queued version.
`wait_for_kernel` pushes again after `QUEUE_LIMIT` seconds queued and the run record
counts the pushes. A test drives it with a clock and a kernel that stays queued.
Today's queue held three accounts for an hour; the runs are recorded as they finish.
