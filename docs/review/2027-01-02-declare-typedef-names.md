# Review: the typedef names a declaration declares, found on the device (2027-01-02)

Change: `hearth_device::declare` (`Typedefing` keeps the last declarators in a ring and
puts each init-declarator's name into the shared table as the grammar pushes it, from
the specifier list that says `typedef` on), `crates/hearth-frontend/tests/declare_gpu.rs`
(the kernel threads' typedef errors checked as the host checks them; a unit with a
structure of 90 members and a typedef declaring 70 names).

## The failure

The declaration step of the T4 benchmark (`results/20270101T192913Z-a3-bench`,
`results/20270102T003624Z-a3-bench`) ended every reading with
`TypedefsDidNotEnter { declaration: 1310, error: OutOfStorage, names: 476 }`. Declaration
1310 is `struct sqlite3 { ... };`, 190 members.

The cause is in the order the grammar pushes records, not in the device. `Parser::specifiers`
pushes a specifier list's record when the list ends, so a structure's own record follows
its members' (`hearth_abi::declare`, the end of `specifiers`); the declaration's own
record is its 191st. The kernel that finds the typedef names kept the first 64 records
of each table by index and looked the declaration's record up among them: not found,
`OutOfStorage`. Any declaration whose own specifier list follows 64 or more records —
a structure with 64 members — failed, on the host as on the device.

The test of the kernel threads over host arrays did not see it: it ran the typedef
threads and read the error words of the counting and writing threads, which write over
them. With the error words of the typedef pass checked, the committed kernel fails that
test on the amalgamation; the first declaration it fails is the first in the threads'
order whose own specifier list follows 64 records with the names the threads before it
have entered, which is another than the device's, whose threads run at once.

## Correctness

**The rule.** A declaration's specifier list says whether the declaration is a typedef
declaration, and the grammar pushes it after the records of a structure it defines and
before its declarators (`declaration`: `specifiers`, then the loop that pushes each
init-declarator). So the kernel learns that the declaration is a typedef before any of
its init-declarators is pushed, and an init-declarator's name is known when it is pushed.
Each name goes into the table at once: nothing is held, and a declaration declares its
typedefs however many there are. The old kernel could declare at most 64.

**The declarator of an init-declarator.** An init-declarator names its declarator's index;
the declarator is the record the grammar pushed just before, unless the init-declarator
has an initializer with compound literals, each of which pushes a declarator of its own.
A typedef cannot have an initializer, so for a well-formed unit the declarator is among
the last 64 kept; a unit with a typedef of 65 compound literals in one initializer is
not C, and the host rejects it.

**A nested list that says `typedef`.** Only a declaration's own specifier list may take
a storage class: a member's or a parameter's cannot. The first list to say `typedef` is
the declaration's.

**A declaration that does not read.** Its names, if its list said `typedef`, are in the
table; they are names it declares. The kernel is launched until the table grows no more,
and a declaration that reads with an error for want of a name reads again with it.

**Measured.** The kernel threads over host arrays read the amalgamation's 7,071
declarations (7,072 by the index) with the host's records and no typedef error; a unit with `struct large`
of 90 members, a typedef of an anonymous structure of 90 members declaring 70 names,
and 70 declarations using them reads as the host reads. On the device: the T4 runs
recorded in `docs/BENCHMARKS.md` after this change.

## Performance

The kernel's stack frame fell from 15,728 to 4,400 bytes (`ptxas -v -arch=sm_75`): one
ring of 64 declarators replaces three rings, and the frame was the parser's recursion
and the rings. Nothing else changed in the kernel's work.

## Security

The table is written by compare-and-swap at slots within its capacity; a name's slot is
`name % capacity`, probed cyclically at most `capacity` times. The ring is indexed by
`index % 64` with `index < pushed` checked before. The error word of a declaration
whose name the table could not take reaches the host as `OutOfStorage`, as before.

## Methodology

The diagnosis was made on the host, where the kernel's thread body runs over host
arrays, with the amalgamation as the input; the fix is verified there and by the gates,
and its device verification is the T4 benchmark's declaration step, which this failure
blocked.
