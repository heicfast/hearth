# Review: a second reading of the binding pass (2027-01-02)

An author's review of the binding pass as committed in `792de06` and `189d942`,
against the five checklists of `docs/QUALITY_POLICY.md`, by a second implementation
of the same pass that GCC had corrected: every case that implementation got wrong was
stated against this one in `crates/hearth-frontend/tests/bind_review.rs`, with GCC
14.2's answer taken in the same process. No human reviewer took part.

## Correctness

- **Finding.** `extern int e; static int e;` was accepted; GCC 14.2 rejects a `static`
  declaration after one with external linkage (`-std=gnu99`), while the reverse order
  is sound. *Fix.* `BindErrorKind::StaticAfterExternal` in `bind_name`.
- **Finding.** `int x = 1; int x = 2;` was accepted: a name's declarations merged their
  definitions without asking whether two of them initialized the object, and a
  tentative definition (`int x; int x;`, which GCC accepts) could not be told from an
  initialized one by `definition` alone. *Fix.* `Symbol::initialized`; a second
  initializer, as a second body, is a `Redefinition`.
- **Finding.** `int f(void, int);` and a parameter of an incomplete type were
  accepted. *Fix.* The adjustment of a parameter's type requires the type to be
  complete once adjusted (`BindErrorKind::IncompleteParameter`).
- **Finding.** A flexible array member as a structure's only member was accepted; GCC
  rejects it ("flexible array member in a struct with no named members"). *Fix.* In
  `define_record`.
- **Finding (design).** The merging of a name's declarations — a rule of C — lived in
  the host's `Tables::bind_symbol`, where the device's fold would have had to
  duplicate it. *Fix.* `hearth_abi::bind::bind_name` composes the declarations
  together before the context stores the record; the host's implementation is an
  upsert.
- Checked and found right: the qualifiers after a `*` qualify the pointer; a typedef
  of a pointer qualified is a qualified pointer; a qualified type's size follows its
  target's completion; the members of anonymous structures and unions; flexible array
  members at the end; the bits each bit-field occupies, against GCC's; a function
  pointer's parameters kept to itself; `()` no prototype and `(void)` one; an
  enumeration's width by its values; the storage, prototype and definition a name's
  declarations give it together.

## Performance, security, methodology, interface

No change: the fixes are rules, each a comparison more in a path the pass already
walks; no new input path, dependency or table. The review's rejections are pinned to
GCC's own messages, so a premise that GCC does not share fails the test rather than
the pass.

## Disposition

Every finding is fixed in the commit that adds this record. Open after it, in
`docs/ROADMAP.md`: the fold on the device, initializers, `typeof(expression)`,
`_Atomic`, and the 128-bit arithmetic of the constant evaluator.
