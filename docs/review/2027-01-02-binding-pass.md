# Review: the binding pass (2027-01-02)

Change: commit `792de06` and its follow-up — `hearth_abi::bind`, the record-model
changes in `hearth_abi::declare`, the kind order of `hearth_abi::types`, the host tables
`hearth_frontend::bind` over `hearth_frontend::declare::Unit`, the tests
`crates/hearth-frontend/tests/bind.rs`, and the documents that record them.

Reviewed from the points of view the quality policy names: correctness, performance,
security, benchmark methodology, API ergonomics. The reviewer is the author; the oracle
that carries the weight is GCC, not the reading.

## Correctness

**Method.** The host test generates a static assertion for every size, member offset and
enumerator value the pass binds and compiles the unit with them under
`gcc -std=gnu99 -fsyntax-only`. Eleven small units built for the rules run the same
check, and the SQLite amalgamation with glibc's headers runs it whole: 5,825 assertions,
none rejected.

**Defects the oracle and the tests found, all fixed before the merge:**

| Defect | Found by | Fix |
|---|---|---|
| A function declarator's suffix range and layer range took in the parameter declarators nested in its parameter list | the amalgamation's first binding (`tmpnam(char s[20])`) | a declarator's layers are reserved before its suffixes are read; a parameter list is recorded before its parameters |
| A union's member range took in the members of a structure defined inline in it, laying them out twice and reporting `struct InLoop` redefined | the amalgamation (`WhereLevel`) | a member list and a parameter list count their separators and reserve their range before they are read |
| The binder's own parameter and member ranges took in the ranges of nested function pointer parameters and inline structures | `sqlite3_exec` reported as conflicting with itself | `Tables::reserve_members` and `Tables::reserve_params` reserve before resolving |
| Attributes recorded as a table range included those of nested declarators | design review of the above | attributes are a chain per owner |
| `__int128`'s kind indexed past the basic types, giving a derived type's size | a unit test | the extended basic kinds precede the derived kinds, so a basic type's kind is its index |
| The qualifiers after a `*` qualified the pointee, and a layer's pointers applied from the right | a unit test (`char *const *`) | pointers apply from the left; the qualifiers wrap the pointer type |
| `typedef unsigned long X;` was read as a specifier list without a declarator | a unit test on redefinitions | `Specifiers::names_a_type` counts `long`, `short`, `signed` and `unsigned` |
| A static assertion's condition was read as a comma expression with its message | a unit test | `ExprParser::assignment_expression`, without the comma operator |
| `void` counted as a complete member type because `sizeof(void)` is one | a unit test | `Type::is_complete`: not `void`, not a function, a known size |
| `__attribute__((mode(__word__)))` was ignored, sizing glibc's `register_t` as `int` | the amalgamation's one rejected assertion | the `mode` attribute gives an integer type its width; `vector_size` is reported |
| `(void)` did not mark a prototype | a unit test | the flag follows the list's shape |

**Known limits, each reported as a typed error rather than passed over:** `typeof` of an
expression, `_Complex`, `__auto_type`, `vector_size`, a 128-bit constant expression, an
enumeration value beyond 64 bits. **Known limits not yet reported:** a `#pragma pack`
in effect (the preprocessor keeps the directive; the pass does not read it), the
`weak`, `alias` and `section` bindings (recorded as attributes, not yet bound), and an
initializer that would complete an array's type (the array stays of unknown size, and a
`sizeof` of it is an error rather than a wrong number). These are the roadmap's open
items of the pass.

## Security

The pass indexes tables with record indices the grammar produced and names with hashes
of token spellings; nothing indexes by a value read from the unit directly. The one scan
over tokens by position, the matching `)` of an attribute's operand, is bounded by the
attribute's own token range and reports a cut-short group rather than reading past it.
The GCC oracle writes only under the process's own temporary directory and removes it.

## Performance

The host binds 7,115 declarations in 4.4 ms after reading them in 30 ms (release build,
this sandbox, one run — recorded in `docs/BENCHMARKS.md` as such). Types that are not
records are deduplicated by value in a hash map, so a type declared many times is one
record. The pass is written over `Tables` with no allocation of its own, so the device
implementation chooses the storage; its parallel form is the next design question and
is not claimed here.

## Benchmark methodology

One number is reported, from one run of a release build in the development sandbox; it
places the pass against the pipeline's 45 ms and is not a comparison with the reference
compiler, which has no comparable pass published.

## API ergonomics

`hearth_abi::bind::bind_declaration` takes the tables and the declaration's number and
reports each declarator's type through a caller's sink, so the host owns the result
storage and the `#![no_std]` crate owns the rules. `Tables` has grown with the pass's
needs; two methods the pass no longer calls (`member_count`, `param_count`) were removed
at this review. The context trait of the grammar gained four `set_*` methods for the
reserved ranges; every implementation is in this repository and was updated.
