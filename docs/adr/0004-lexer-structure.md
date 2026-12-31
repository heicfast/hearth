# ADR 0004: Two-pass parallel lexer with safe-point regions

Date: 2027-01-01 · Status: accepted

## Context

C tokens cannot be split at arbitrary byte positions: identifiers, numbers, operators,
string literals and comments all cross fixed chunk boundaries. A parallel lexer must
discover the lexical state at every chunk boundary before any thread can tokenize.

## Decision

1. Each 16-byte chunk is reduced to a state-transition function over the eight lexical
   states (normal, line comment, block comment, block comment after `*`, string, string
   after `\`, character, character after `\`), encoded in 24 bits.
2. Function composition is associative, so a parallel prefix scan over chunks yields the
   entry state of every chunk in three kernels: block scan, scan of block totals, apply.
3. With entry states known, each chunk records its last whitespace byte that lies in the
   normal state (a safe point). Thread `c` tokenizes the bytes after the latest safe
   point at or before chunk `c-1` up to and including the safe point of chunk `c`. Every
   token therefore belongs to exactly one region and no token is cut.

## Consequences

Correctness does not depend on input shape. Work per thread is bounded by the longest
run of bytes without safe whitespace; generated code with very long whitespace-free lines
is measured separately and, if it matters, handled by a prefix-maximum pass later.
