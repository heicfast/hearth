# 0006 — Declarations and parsing: one grammar for the host and the device

## Status

Accepted on 2027-01-01. The declaration pass (stage 4) is built as described here,
with the record model the binding pass needed recorded below; stage 5 is next.

## Context

The preprocessor leaves a unit as preprocessed tokens with their structural index
(`hearth_abi::index`): the nesting before every token, the partner of every brace, the
external declarations in order, and the body of each function definition. What follows
turns them into types, symbols and an intermediate representation of every function.

Three properties of C shape the work:

- External declarations bind names in order: a typedef, an enum constant or a struct tag
  declared earlier is visible to every declaration after it, and two declarations of one
  name must agree. The binding of names is a sequential fold over the declarations.
- What a declaration *says* depends on nothing but its own tokens and the names bound
  before it: the declaration-specifiers, declarators, initializers and member lists can
  be parsed independently of one another, given the names so far.
- A function body depends on the declarations before it and on nothing in any other
  body. The bodies are the bulk of a unit — 2,544 of the amalgamation's 7,116
  declarations, and nearly all of its tokens — and are independent of one another.

The preprocessor's engine (`hearth_abi::pp::expand`) is one implementation of its rules
that the host walk and the device workers both run, through a `Context` trait that
stands for the storage. The host build is the oracle the device is compared with, and
runs under Miri. The lexer and the preprocessor took that shape and it has held: the
rules are written once, tested on the host without a GPU, and the device side is only
storage and launches.

## Decision

### One grammar, two contexts

The grammar of declarations and expressions lives in `hearth_abi::declare` and
`hearth_abi::expr`, the binding rules in `hearth_abi::bind`, all `#![no_std]` and
allocation-free, as recursive-descent parsers and a fold generic over a `Context` or
`Tables` trait. The context provides the tokens (the unit's tokens and the index), the
names bound so far, the arenas the parser writes nodes to, and the error sink. The host
context is a `Vec`-backed arena; the device context is a region of global memory with a
capacity, per thread or per warp. The parser writes nodes as indices into the arenas,
never references, and never recurses on the host stack: its own stack of open
constructs is an array the context provides, so that nesting is bounded by storage and
not by a thread's stack. A context whose storage runs short reports it, and the caller
runs the unit again with more: the rule the expansion workers already follow.

### Stage 4, the declaration pass

1. **Parsing the declarations, in parallel.** One thread a declaration reads its tokens
   into a declaration node: storage class, type specifiers with the member lists and
   enumerator lists they contain, qualifiers, attributes (skipped and kept as token
   ranges), each declarator with its pointers, arrays, parameter lists and the token
   range of its initializer. Nothing is looked up in this step but the tokens: a
   typedef name is recognized later. The nodes go to an arena sized by the unit's token
   count, which bounds them.
2. **Binding, in order.** One thread folds the declaration nodes in order: it resolves
   each type specifier against the typedefs and tags so far, completes the member
   lists into layouts (size, alignment, offsets, bit-field allocation as the System V
   ABI lays them out), evaluates enumerator values and array bounds as constant
   expressions, and binds each declarator's name: an object, a function with its
   signature, a typedef, an enumerator, a tag. Two declarations of one name must
   agree; a disagreement is an error with both positions. The result is the unit's
   type table and symbol table, in device memory, which every function body reads.
3. **Initializers.** An initializer is parsed with its declarator's type: braces nest
   by the type's structure, designators name members and elements, and the constant
   expressions of an object with static storage duration are evaluated here; the
   initializers of automatic objects are expressions of the body's scope and are parsed
   with it. Built as `hearth_abi::init`: the writer keeps a frame per aggregate it is
   inside, and an item goes to the next slot the frame on top offers — a braced item
   opens a list of its own, an unbraced one descends into sub-aggregates until a scalar
   takes it, and a designator moves the cursor to the slot it names, the items after it
   following that slot as GCC has them follow it. The same writer without an image
   counts the elements an initializer gives an array of unknown size.

The fold is sequential and cheap: thousands of declarations against millions of tokens.
It runs on one device thread, as the skeleton walk of the preprocessor does.

### Stage 5, parsing the bodies

One thread a function definition parses its body's statements and expressions into the
arena, with the type table and the names bound before the function: every expression
node carries its type, with the conversions C applies made explicit — the integer
promotions, the usual arithmetic conversions, the decay of arrays and functions to
pointers, the conversions of assignments, arguments and returns, and the lvalue
conversions. Labels, `goto`, `switch` cases and the initializers of automatic objects
are resolved within the body. Inline assembly is kept as its token range with its
operands parsed. A function whose arena runs short is parsed again over a larger one.

The arena of a function is sized from its body's token count: a node for a token at
most, and a few words a node. A unit's arenas are laid out in one device allocation by
a prefix sum over the body sizes.

### The host as the oracle, and gcc as the oracle of the oracle

The host context runs the same parser in the tests: the amalgamation and the corpus
parse to the same nodes on both sides, compared as the expansions are. What the nodes
*mean* — layouts, enumerator values, offsets, the types of expressions — is checked
against GCC, the reference compiler the project measures itself by:

- For every struct and union of a unit, a generated program prints `sizeof` and the
  `offsetof` of every member, and the fold's layout must agree, bit-fields included.
- For enumerator values, array bounds and the values of static initializers, the same.

A difference is a defect in Hearth unless GCC's behaviour is an extension Hearth does
not claim; the record of each comparison names the units it ran on.

### The record model, as the binding pass required it

The binding pass exposed what a declaration's records must guarantee, since the
declarators nested in a parameter list, and the structures defined inline in a member
list, push records of their own while the declaration around them is still being read:

- **A list reserves its range before it is read.** A member list's and a parameter
  list's records stand together: the parser counts the list's separators at the list's
  own depth, reserves as many empty records, and fills them as it reads. The binding
  pass reserves the ranges of its own tables the same way, as a parameter's type may
  hold a function whose parameters would else stand among the outer function's.
- **A declarator's layers are reserved before its suffixes are read**, and a parameter
  list is recorded before its parameters, each completed once read; a layer's suffix
  range counts the suffixes it reads alone.
- **Attributes are a chain per owner.** An attribute record holds its tokens and the
  attribute written before it for the same declaration, specifier list or declarator:
  a table range could not tell a parameter's attributes from its function's.
- **A declarator's pointers apply from the left**, the leftmost being the innermost
  level of indirection, and its suffixes from the right; the qualifiers after a `*`
  qualify the pointer type, not its target.

### What the pass checks against GCC

The host test generates a static assertion for every size, member offset and enumerator
value the pass binds — on the SQLite amalgamation with glibc's headers, 5,825 of them
for 7,115 declarations — and compiles them with GCC. Every disagreement found this way
was a defect: parameter-list records attributed to the function around them, member
ranges counting a nested structure's members twice, `__int128`'s kind indexing past the
basic types, a qualifier after a `*` applied to the pointee, `typedef unsigned long X`
read as a declaration without a declarator, and glibc's `register_t`, whose
`__attribute__((mode(__word__)))` the pass now honours.

The initializers are checked against GCC's object file: the host compiles the unit and
compares each initialized object's bytes and relocations. On the amalgamation, 98
objects and 650 relocations agree. The rules GCC applied that the writer follows: a
tentative definition of an array of unknown size is an array of one element, which a
later declaration may complete; a string longer than its array is cut to it; the items
after a designator continue inside the designated object, then after it; a bit-field of
width zero ends its storage unit at its declared type's boundary, packed or not; an
address constant may have an integer added, scaled by the pointed-to type; and a symbol
with an assembler name is relocated against that name, as glibc's `stat` is against
`stat64`.

## Consequences

- The rules are written once and tested without a GPU; the device code is storage and
  launches, measured on a T4 against the host.
- The parser's recursion is explicit, so the device kernels hold no hidden stack:
  what a thread uses is in its context, and a unit too large for a context is a
  reported condition, not a fault.
- Stage 4's fold is on one thread; its cost is the number of declarations, not of
  tokens. Should it come to matter, the fold's independence within a declaration's own
  tokens is what a finer parallelism would use.
- The intermediate representation is a typed syntax tree with explicit conversions,
  enough for `-O0` code generation and a sound base for an optimizer tier later; the
  decision on that tier's IR is deferred to it.
