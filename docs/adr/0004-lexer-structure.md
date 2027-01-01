# ADR 0004: Two-pass parallel lexer with safe-point regions

Date: 2027-01-01 · Status: accepted (revised 2027-01-01 after the first verified GPU run and again after the line-start fix)

## Context

C tokens cannot be split at arbitrary byte positions: identifiers, numbers, operators,
string literals, comments and line splices cross fixed chunk boundaries. A parallel
lexer must discover the lexical state at every chunk boundary before any thread can
tokenize, and it must produce tokens in source order with correct line numbers.

## Decision

1. **State machine.** Fourteen lexical states: normal, backslash, slash, slash then
   backslash, line comment, line comment then backslash, block comment, block comment
   then backslash, block comment after `*`, block comment after `*` then backslash,
   string, string after `\`, character, character after `\`. A carriage return is
   transparent in the backslash states, so `\` followed by `\r\n` splices a line
   inside every context, including comments, without a separate pre-pass. The machine
   lives in `hearth-abi` and is the same code on the host and the device.

   Whether the next token starts a line is a second, two-valued state carried beside
   it. Every byte has an effect on it (`lex_state::line_start_effect`): a newline that
   is not part of a splice sets it, the first byte of a token clears it, every other
   byte leaves it. Effects compose by letting the later change win. A comment is not a
   token, so a comment at the start of a line leaves the next token the first of the
   line and a comment that spans lines makes the next token the first of its own. The
   first T4 run after the reference lexer adopted this rule failed on ten tokens, all
   of them first on a line after a comment: the emitting kernel still derived the flag
   by scanning back over whitespace, which cannot see a comment
   (`results/20270101T003217Z-a1-test`). The state is now scanned, not derived.

2. **Chunk reduction.** Each 16-byte chunk is reduced to its state-transition function,
   a map from each of the 14 entry states to an exit state: 14 × 4 bits in a `u64`.

3. **Prefix scan by composition.** Function composition is associative, so a prefix
   scan over the chunk functions yields the entry state of every chunk regardless of
   where chunk boundaries fall. The scan is two-level: a Hillis–Steele scan inside each
   warp with warp shuffles, then a scan of the warp totals through shared memory, in
   blocks of 256 threads. A third kernel scans the block totals so that inputs of any
   size are covered.

   Every scan ends with a barrier once every thread has read the warp totals. The
   first version ended with the reads, and a kernel that ran two scans on the same
   slots (newline counts and safe positions, later also the line-start effects)
   let a warp that began the second scan write a slot that another warp was still
   reading for the first. The host model caught it on a T4 as one block's total of
   24576 read as 1 (`results/20270101T005554Z-a1-test`); the tokens happened to be
   right because the chunk-level prefix covered it. The hazard had been in every
   validated run before.

4. **Safe points and regions.** With the entry state known, each chunk records its
   last whitespace byte that lies in the normal state (its safe point). Thread `c`
   tokenizes the bytes after the latest safe point at or before chunk `c-1` up to and
   including the safe point of chunk `c`. Every token therefore belongs to exactly one
   region and no token is cut; a chunk without a safe point owns nothing. The latest
   safe point before a chunk is found through stored prefix maxima: the safe-point
   kernel scans the positions within each block and a further kernel prefixes the
   block maxima, so the start of a region is two loads. (Until 2027-01-01 each thread
   walked back chunk by chunk, which cost as much as the comment before it: comment
   text holds no safe points, and the SQLite amalgamation begins with a comment block
   of thousands of lines.)

   A region is entered with the line-start state at the safe point it starts after.
   The safe-point kernel records, per chunk, the effect of the chunk's bytes and the
   effect up to its safe point; the block kernel scans the chunk effects into prefixes
   and stores the state at every safe point. The chunk holding the byte before a
   region has that byte as its own safe point, so the emitting kernel reads one entry.
   The line number of the region is counted from the chunk's newline prefix.

   A file boundary is a harder region start: the chunk that begins a file owns from
   the first byte of the file, whatever the file before ended in, and its function
   is composed after one that maps every state to the normal state. Files are laid
   out with at least one newline of padding to a chunk boundary.

5. **Count, then emit.** A kernel counts the tokens of every region without writing
   them; a block scan turns the counts into output offsets; the host sizes the token
   buffer from the total; a second kernel walks the regions again and writes the
   tokens in source order. Both walks run the same shared tokenizer.

6. **Verification at every stage.** The host computes every intermediate array (chunk
   functions, newline counts, block compositions, safe points, line-start states,
   region token counts, block totals) from the same state machine and the reference
   lexer, and the benchmark compares each array with the device's after a run. On the
   host, every region is also walked with its modelled entry state and the tokens are
   compared with the reference lexer, so the entry states are checked before a GPU run.
   The final token stream is compared token by token with the reference lexer.

## Alternatives considered

- **Split only at whitespace.** Cheaper, but a string or comment containing a space
  would be cut; the state machine is what makes whitespace safe.
- **One kernel with grid synchronization.** Fewer launches, but every launch after the
  first would depend on cooperative launch limits and the whole grid; separate kernels
  keep each step independently checkable.
- **Emit during the counting pass with an upper-bound buffer.** Removes one walk, but
  the upper bound (one token per non-whitespace byte) is 16 times the real count for
  ordinary code, which costs more memory traffic than the second walk costs.

## Consequences

Correctness does not depend on the input shape. Work per thread is bounded by the
longest run of bytes without safe whitespace; a 2,500-byte line without whitespace costs
about a millisecond on one thread of a T4, which dominates small inputs and is
measured separately. Ordinary code lines are far shorter than a chunk's worth of such
runs, so this affects pathological inputs first.

Each warp shuffle must be reached by every lane named in its member mask, and its mode
operand must encode a single 32-lane segment; both rules are documented at the
primitives in `crates/hearth-device/src/simt.rs`.

## Relation to prior work and to the reference project

Reducing text to transition functions and scanning them is the established way to
parallelize finite-state lexing, and the reference project (`gpucc`) uses a variant of
it. Hearth's lexer was designed and written for this project: a different state set
(the reference's lexer header declares nine states, 32-byte chunks and 128-thread blocks
and builds on CUB), a 16-byte chunk and 256-thread blocks, hand-written scans, the
safe-point region scheme with a separate counting pass, and a host model of every
intermediate array. No source, table or constant was taken from the reference project;
it serves only as a baseline for measurement.
