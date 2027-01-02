# Review: function bodies typed on the device

Commit range: the body kernel's thread body types each body after reading it, with the
unit's bound tables uploaded; the typed trees are compared with the host's.
Reviewers' points of view: senior developer, senior scientist, senior security
researcher. Reviewed before the push.

## Correctness

The device runs the host's own pass: `hearth_abi::sema::type_body` is compiled into
the kernel over a context (`hearth_device::body::Reading`) that implements the
binding pass's tables, the expression grammar's context and resolver, the body
grammar's context and the semantic pass's context. Nothing of the pass is written
twice; what the device adds is where the records live: the unit's tables as uploaded
(`hearth_abi::sema::UnitTables`), the body's in its region, one index space per table
with the unit's records first. `Region::unit_part` is the one place that names which
tables have a unit's part and how long it is; a record below the count is the unit's,
above it the body's.

Evidence: `tests/body_gpu.rs` runs the thread body over host arrays and compares, for
every body of the amalgamation, the typed nodes and the parse nodes they were read
from, the typed arguments, the statements' operands, the typed arguments of the
initializers, the types, members, parameters and enumerators the typing bound, the
static objects with their numbers, the parse tables as the typing left them, and what
typing came to: 2,544 bodies, 374,186 typed nodes, 104 static objects, no difference.
A unit written for the review exercises block typedefs, structures and enumerations
defined in blocks, block statics read in an order other than their declaration's,
designated initializers, statement expressions with declarations, function pointers
with `(void)` and variadic parameter lists, casts, `offsetof`, labels and `switch`.

Defects found and fixed on the way:

- The host's pass typed the last expression of a statement expression a second time,
  outside the block's scope, to take its value: a declaration inside the expression
  was unbound at that point (`({ int t = 2; t + 1; })` failed). The value is now the
  one the block's typing recorded in the last statement's operands.
- The device's reservation of members and parameters kept the last index it pushed as
  the range's start, so every function type's parameters were read one past their
  range; and a reservation of none pushed one record, shifting the parameters of
  every `(void)` function pointer declared in a body after it.
- A static object never read, moved to the end of the uses by `static_used_last`, added
  to its sentinel; the host returns early, and the device now does too.
- The parse tables' capacity of one record per token was too small for the typing,
  which parses an initializer's expression again: two per token, measured at 1.44 on
  the amalgamation.

The initializer writer's bound was the image's length, so that a check without an
image could not see an excess initializer; the bound is now the object's type
(`hearth_abi::init::check`), and the device checks a static object's initializer as
the host writes it.

## Robustness

The pass recurses over nested statements and expressions, and a device thread's stack
is what the host gives it. As `ptxas -v` reports the kernel's frames for sm_75, a
level takes at most 10 KB (a block declaration's binding is 7.9 KB), so the depth a
thread may type is a quotient of the stack (`hearth_frontend::body_gpu::TYPE_DEPTH`,
101 under the megabyte the host sets, half a megabyte: the most a T4's driver takes, as its refusal of a
megabyte in `20270102T003620Z-a2-test` showed); the pass takes the limit from its
context (`hearth_abi::sema::Context::depth_limit`), the host's remaining 1,024. A body nested
beyond the limit is reported `TooDeep` at the token where the pass stopped, and the
host types it; `a_body_nested_beyond_a_thread_s_depth_is_reported_as_too_deep` holds
both sides of the limit. A typing error is reported with its kind's number and token;
the host names the error by typing the body again, the error's payload (a name, a
message) being the host's to render.

## Security

The kernel's writes are bounded by the layout's capacities, checked before every
append; a table that is full stops the body with `OutOfStorage`. The unit's tables are
read through `UnitTables`, whose counts come from the host's snapshot of the unit
before any body's records join its tables (`unit_counts`); a count taken after a
body's typing would name the body's records as the unit's and index past them. The
kernel runs under the memory checker on a T4 before its timings are taken.

## API ergonomics

`hearth_frontend::body_gpu::GpuUnit::upload` uploads the unit once; `UnitInput`
names what a run reads; `GpuBodyReader::read` returns the regions, the lengths and
the statuses; `host_typed_bodies` types the bodies on the host from the unit's own
tables, one at a time, and keeps each body's typed tables as it typed it;
`typed_differences` compares. `hearth-bench body --typing` times it on a device.

## Benchmark methodology

`tests/body_gpu.rs` in release mode with `HEARTH_SQLITE` naming the amalgamation; the
timings are of one thread on the host and are not the device's. The device's are
`hearth-bench body --typing`'s on a T4: the upload of the unit's tables, the kernel
and the download of twenty runs under load, with the clock readings around them; the
memory checker runs the kernel before them.
