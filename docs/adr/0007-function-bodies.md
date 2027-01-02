# 0007 — Function bodies: a typed tree with the conversions made explicit

## Status

Accepted on 2027-01-02 and implemented on the host: the statement grammar
(`hearth_abi::body`), the typed tree (`hearth_abi::sema`) and the `typeof` oracle, all
over the SQLite amalgamation. The device pass, one thread a body, followed the same
day (`hearth_device::body`): its thread body run over host arrays reads and types all
2,544 bodies of the amalgamation exactly as the host does, and on a T4 the kernel reads
them under the memory checker without an error (`results/20270101T224013Z-a1-test`).

## Context

The bodies are the bulk of a unit — 2,544 of the amalgamation's declarations and nearly
all of its tokens — and each depends on nothing but the declarations before its function
and its own statements. The declaration pass gives every function a type and a symbol;
the body pass gives every expression of the body a type and every statement its place.

What a body adds over the declarations read so far:

- **Scopes.** A block declares objects, typedefs, enumerations, tags and labels that
  shadow the outer ones and vanish at the block's end. A name means its innermost
  declaration; a label is seen across the whole function.
- **Types of expressions.** The integer promotions, the usual arithmetic conversions,
  the decay of arrays and functions to pointers, the conversions of assignments,
  arguments and returns, and the lvalue conversions — the rules of C 6.3.
- **Statements.** The selections and loops of C99, `switch` with its cases, `goto` and
  labels, declarations among statements, and inline assembly kept as its tokens with
  its operands read.
- **Objects of the body.** Automatic objects, `static` objects with their initializers
  (constant, as at file scope), `register`, and the parameters.

The decision of ADR 0006 holds: the rules are written once in `hearth_abi`, over
contexts that stand for the storage, and tested on the host against GCC before the
device runs them.

## Decision

### One parser for the statements, the expression grammar for the expressions

`hearth_abi::body` reads a function's tokens into a statement table and an expression
table: the expression grammar of `hearth_abi::expr` reads each expression into the
parse nodes it already produces for initializers, and the statement grammar reads the
statements around them into nodes — a compound statement, the selections and loops, a
`switch` with its cases, jumps and labels, a declaration (read by the declaration
grammar into its own records), an expression statement and inline assembly as a token
range. Every node records the tokens it was read from, for diagnostics and for the
oracle. The parser's recursion is explicit, as the declaration grammar's is: the
statements open at a point are a stack the context provides.

### The types follow in a pass over the nodes

The typed tree is a second table a function owns: for every parse node, a typed node
`Typed { ty, lvalue, node }` — the parse node's kind with its operands re-indexed into
the typed tree — and a conversion node `Expr::Convert(kind, operand)` wherever C
converts, with the kinds `Lvalue` (a read), `Decay`, `Promote`, `Arithmetic` and
`Assign`; the node's own `ty` is the type converted to, the operand's its type before.
The pass walks the parse tree and builds the typed one bottom-up, resolving names
through the scopes. The statements keep their places in the statement table, each with
its typed operands beside it (`Operands`); the arguments of a typed call, and the typed
items of an initializer, are linked entries of their own table, as a call nested in an
argument list appends entries of its own between the outer call's. It reports what does not type: an
operand of the wrong kind, an assignment to something that is not an lvalue, a
conversion that does not exist, a name that is not bound.

The typed tree is the IR of `-O0` code generation: every operand's type and storage
size are known, every conversion is a node, and nothing is implicit. An optimizer tier
later may fold the conversions away; the tree itself is the reference semantics.

### Scopes are a log, looked up from the end

The bindings of a function are kept as a log: each declaration appends its name and
symbol with the depth of the scope it was declared in, and a block's end truncates the
log to where the block began. A name resolves to the last entry of the log with that
name — innermost wins, and a shadowed outer declaration is found again once the inner
scope ended. Labels live in the function's own log, seen across the body. The host
keeps a vector per function; the device thread keeps a region of its arena. No hash
table is needed for the lookup's correctness, and the device needs no concurrent table:
two bodies never share a binding.

### What the pass checks against GCC

For every expression node of every body of a unit, the host test writes an assertion
into a copy of the function, after the statement the expression is in:

    _Static_assert(__builtin_types_compatible_p(typeof(<the expression's tokens>), <the type as the pass typed it>), "");

`typeof` does not evaluate its operand, so an expression with side effects is not
repeated, and the assertion stands where the names mean what they meant. A type the
pass gets wrong is a defect, and GCC says so. The values are not checked this way:
they are checked when code generation runs (ADR 0006's differential test, M5), by
programs compiled by both compilers and compared on their output.

### One thread a body, as the bodies' sizes are shared out

A block takes a body, reads and types it, and takes the next: the bodies differ a
hundredfold in size, so a grid of blocks each taking bodies from one counter keeps the
streaming multiprocessors busy. A body's arena is sized by its token count before the
launch, as the preprocessor's workers' were. The host runs the same pass in one thread
per body and compares the typed trees.

## Consequences

- The typed tree has no implicit conversion; `-O0` code generation reads it straight,
  and the optimizer's transformations are checked against it.
- The scopes' log makes shadowing and block exit local operations on a vector, with no
  global state to clear between bodies on the device.
- The type oracle needs the tokens of each node, which the parser records; the
  assertions grow the unit they are written into, which stays a test artifact.
- Statement expressions, compound literals and VLAs are read with the expressions they
  contain; a variable-length array's type is complete within the block but cannot be
  an initializer's or a `sizeof` at file scope.
