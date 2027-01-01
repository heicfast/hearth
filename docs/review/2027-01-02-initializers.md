# Review: static initializers (2027-01-02)

Change: `hearth_abi::init` (the writer), `hearth_abi::expr::string` (the chunked
decoder), the binding pass's completion of arrays of unknown size and assembler names
(`hearth_abi::bind`), the zero-width bit-field rule of `hearth_abi::types::layout`, the
host data pass `hearth_frontend::init`, the tests `crates/hearth-frontend/tests/init.rs`
and the documents that record them. A follow-up in the same commit binds `weak`,
`weakref`, `alias` and `section` into the symbol (`tests/symbol.rs`, against the symbol
table of GCC's object file): the rules are GCC's, each measured before it was written —
an alias is no definition, so an object's is declared `extern` while a function's
declaration needs no keyword; a weak reference has internal linkage; a definition of
internal linkage is not weak; an alias names a symbol the unit defines, which the
unit's end checks, as the target may be declared later.

Reviewed from the points of view the quality policy names. The oracle that carries the
weight is GCC's object file: for every initialized object the bytes of its image and
every relocation in it, read with `objcopy` and `readelf` from the unit compiled with
`gcc -std=gnu99 -c`.

## Correctness

**Method.** Five units built for the rules and the SQLite amalgamation with glibc's
headers: 98 objects and 650 relocations of the amalgamation agree, 43 objects and 16
relocations across the small units, and every object GCC initializes is one of
Hearth's, except the 99 of function bodies, which the bodies will read. The rules the
oracle settled, each measured on GCC before it was written:

| Rule | GCC's behaviour, as measured |
|---|---|
| `int g[];` at file scope | an array of one element, which a later declaration completes |
| `char a[2] = "abc";` | cut to the array, a warning |
| `{ .m = 11, 12, 13 }` where `m` is the first member | `12` and `13` go to the members after `m` |
| `{ .arr = 10, 11 }` where `arr` is `int[2]` | `arr[0] = 10`, `arr[1] = 11` |
| `{ .arr = {10}, 11 }` | `11` goes to the member after `arr` |
| `unsigned : 0` in a packed structure | ends the storage unit at the type's boundary, not the next byte |
| `&x + 1`, `"abc" + 1`, `(int*)&x + 1` | address constants, scaled by the pointed-to type |
| `int stat(...) __asm__("stat64");` | relocations name `stat64` |

**Defects the oracle and the tests found, all fixed before the merge:** a bit-field's
offset added twice at its write; a member of structure type not descended into because
the descent was guarded on the member record being absent; a braced item after a
designator taken as the next slot of the designated object instead of as the object's
own list; an array frame's element type passed where its array type was wanted; an
item's tokens running past the closing brace of their list; a string's content read
from its opening quote; a `_Bool` written as the value given rather than as zero or
one; a zero-width bit-field packed to the next byte; an assembler name recorded but
never bound; a tentative array definition reported instead of completed; and the
decoder's end-of-literal contract, whose wrong reading by the caller hung the writer —
the contract is now "fewer bytes than the buffer means the literal is whole".

**Known limits, each reported as a typed error:** a `long double` constant (read as a
`double` it would lose precision), a string of wide characters, a range designator, a
member designator by an expression, a compound literal, an initializer nested deeper
than 64 aggregates. **Known limits of the model:** a floating constant converted to an
integer out of the integer's range takes the least value, as x86-64's conversion gives
it, where C leaves it undefined. **Not yet read:** the initializers of objects of
function bodies (M4), which GCC names with a number after a dot.

## Security

The writer indexes its frame stack by a depth it bounds at 64, the image by offsets it
checks against the image's length before every write, and the type and member tables by
indices the binding pass produced. An assembler name is hashed as it is read, 256
bytes at most, into no buffer. The strings of a dry run are not registered. The oracle
writes under a temporary directory of its own and removes it; it runs `gcc`, `readelf`
and `objcopy` on files it wrote itself.

## Performance

The amalgamation's 98 objects are written in 1.3 ms in a release build of this sandbox,
one run, recorded in `docs/BENCHMARKS.md` as such. The writer allocates nothing: a
frame stack of 64 entries, a 64-byte decode buffer, and the tables it is given.

## Benchmark methodology

The number places the writer beside the pipeline's 30 ms of reading and 4.4 ms of
binding; the reference compiler publishes no comparable measure.

## API ergonomics

`initialize` takes the tables, a `Data`, the object's type, its initializer record and
the image; `element_count` takes the tables, the element type and the initializer, and
is what the binding pass calls to complete an array. `Data` has three methods: a
string is appended byte by byte, a relocation recorded with its offset, target and
addend. `Target::Symbol` carries a symbol's link-time name, the assembler name where
one was written, so the host that emits the object file needs nothing else.
