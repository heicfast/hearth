# Review: variably modified types, and `va_arg`'s list (2027-01-02)

Change: `hearth_abi::types` (`VARIABLE`, `VARIABLE_SIZE`, `NO_BOUND`,
`Type::variable_array`, `Type::is_variable`), `hearth_abi::bind` (`Tables::
{runtime_bound, set_runtime_bound}`, `is_constant`; an array bound that is not an
integer constant expression makes a variably modified type where the typing pass
recorded its bound), `hearth_abi::sema` (`type_bounds`: the bounds of a block
declaration's and of a `sizeof`'s or `_Alignof`'s type are typed before the binding;
`VlaInitialized`, `VlaStorage`; `va_arg`'s list by GCC's rule; the size of a variably
modified type is not a constant), `hearth_abi::expr` (`sizeof` of such a type does not
evaluate), the host's `Unit` and the device's `Reading` (the bounds by suffix), and
the tests `tests/sema.rs`, `tests/gcc_verdicts.rs`, `tests/body_gpu.rs`.

## Correctness

**The type.** An array whose bound is not an integer constant expression is a variably
modified type (C11 6.7.5.2): its element count is `VARIABLE`, its size `VARIABLE_SIZE`
until the bound is evaluated, and its `record` is the typed node of its bound — the
node the code generator will evaluate where the type is declared — or `NO_BOUND` when
the bound is not evaluated there, as a parameter's is not. The element type, its size
and alignment are the type's own, so `sizeof a[0]` of `int a[n][3]` is a constant and
`sizeof a` is not.

**Where the bound is evaluated.** Measured on GCC 14 at `-O0` (`vla1.c`): a typedef's
bound is evaluated where the typedef is declared — `int n = 1; typedef int A[n]; n = 2;
A a; sizeof a` is 4 — so the typedef's type carries the typedef's bound node, and an
object of the typedef's type is sized from it. A direct declarator's bound is
evaluated at the object's declaration, with its side effects (`int a[n++]`).

**The rules, measured on GCC** (`gcc -S -std=gnu99`), twenty-two units in
`tests/gcc_verdicts.rs`:

| Construct | GCC's verdict | Hearth's |
|---|---|---|
| `int a[n];`, `sizeof a`, `sizeof(int[n])`, `_Alignof(int[n])` | accepted, `sizeof` not constant | accepted; `case sizeof a:` is `BadCase` |
| `int a[n] = { 1 };` | `variable-sized object may not be initialized except with an empty initializer` | `VlaInitialized`; `= {}` accepted |
| `static int a[n];`, `extern int a[n];` | `storage size of 'a' isn't constant` | `VlaStorage` |
| `static int (*p)[n];` | accepted | accepted |
| `int a[1.5];` | `size of array has non-integer type` | `NotInteger` |
| `int a[n][m];` with `m` undeclared | `‘m’ undeclared` | `Unbound` |
| a parameter `int a[n]`, `int (*p)[n]` | accepted; adjusted | accepted; adjusted as an array's |
| a typedef of one at file scope | `variably modified at file scope` | the bound is not constant |
| a member of a structure with such a bound | accepted (an extension) | the bound is not constant |

**The device.** The kernel's thread body keeps the bounds in sixteen slots by suffix
and types them as the host does; a body with a variable array, a two-dimensional one
whose outer bound varies, a typedef of one, a pointer to one and a `sizeof` of one is
typed over host arrays as the host types it (`tests/body_gpu.rs`). A declaration with
more than sixteen varying dimensions is reported `OutOfStorage`.

**`va_arg`.** The first operand has the type `__builtin_va_list` names, or is a
pointer to its element: GCC takes both and refuses any other (`first argument to
‘va_arg’ not of type ‘va_list’`); the type is complete or `WrongOperand`. Twelve units
agree. The operand's typed node is the decayed pointer's, as the array's value is.

**Found on the way.** The layout of a bit-field multiplied its type's size by eight
without a check; a variably modified type cannot be a bit-field's, and the product
saturates regardless.

## Performance

A constant bound costs what it did: one evaluation of the constant. A varying bound is
typed once, before the binding, and its typed node is found by a search of at most
sixteen slots on the device and of the body's bounds on the host. The amalgamation
declares no variably modified type; its oracle suites are unchanged.

## Security

The bound's expression is parsed by the body's expression grammar within the suffix's
tokens and typed by the pass with its depth limit; its typed node is recorded under
the suffix's index, which the grammar assigned. A type's size of `VARIABLE_SIZE` is
never multiplied: `sizeof` of such a type is not evaluated, and the places that
multiply a size saturate.

## API

`Type::record` names an array's bound for a variably modified type, as it names a
structure's members and a function's parameters. `Tables::runtime_bound` and
`set_runtime_bound` are the binder's and the typing pass's meeting point; the unit
binding pass, which binds the file scope, records none, so a varying bound there is the
error it was.

## Methodology

The constructs were measured on GCC before they were typed, and the test compiles its
units at every run. The size of a typedef's bound was measured by running the compiled
program, not by reading the standard's words. What is not measured is a jump into the
scope of a variably modified type, which C11 6.8.6.1 forbids: the pass does not check
it yet, and the roadmap names it.
