# Master Prompt

This is the standing brief for the Hearth project, kept in the repository so that every
working session starts from the same instructions. Credentials that accompanied the
original brief are deliberately omitted; they live only in secret stores.

Read this document at the start of every session and again before every commit.

## Objective

Build **Hearth**: a from-scratch, production-grade C compiler whose pipeline runs on
NVIDIA GPUs, written in Rust, intended to surpass the reference project
(`kklemon/gpucc`, CUDA C++) on every measurable parameter: compile throughput,
generated-code quality, correctness, diagnostics, resource use, portability and
maintainability.

Nothing is copied from the reference project. Its published descriptions are used only
to understand what has been done and what must be beaten.

## Standing rules

1. **Quality bar.** Code, tests and documentation are written to the standard of a
   senior Rust systems engineer: idiomatic, minimal, measured, with comments only where
   the reason for a decision is not visible in the code. Decorative comments, restated
   signatures, buzzwords and filler are defects.
2. **No fallbacks, no silent degradation.** Every failure is a typed error that reaches
   the caller. No `unwrap` outside tests, no `todo!`, no "temporary" paths, no untested
   branches merged to `main`.
3. **No hallucination.** Every external fact (toolchain version, API behaviour, hardware
   property, benchmark figure) must be either cited with a retrievable source or produced
   by a command that is committed to the repository. Uncertainty is stated, never papered
   over.
4. **Verify frequently.** Formatting, linting, unit tests and the GPU test suite run
   before every merge. Any change that touches a kernel is validated on real hardware
   before its results are reported.
5. **Measure before claiming.** A performance statement is only made with a committed,
   machine-readable result that records the environment it was measured in.
6. **Plan, then execute.** Work proceeds milestone by milestone with written acceptance
   criteria; artefacts link to each other (roadmap → design record → code → tests →
   results).
7. **Review from several points of view.** Before a change is merged it is reviewed for
   correctness, performance, security, benchmark methodology and API ergonomics, and the
   review is recorded.
8. **Latest versions, pinned.** Dependencies and toolchains are the newest stable
   releases at the time of adoption and are pinned exactly. Where a stable toolchain
   cannot do the job (GPU target), the constraint is documented in an architecture
   decision record rather than hidden.
9. **Secrets never enter the repository.** Tokens are supplied through environment
   variables or secret stores only.
10. **Honest status.** The README and roadmap state exactly what works, what is
    unverified and what is missing.

## Compute budget

- CPU: GitHub-hosted runners (Linux), and Kaggle CPU sessions (4 vCPUs, ~31 GB).
- GPU: Kaggle sessions with two NVIDIA T4 GPUs (`sm_75`), 30 GPU-hours per account per
  week across three accounts. Every GPU session is logged with its duration.
- A GPU session has a 12-hour ceiling; a run that would exceed it is split.

## First milestone sequence

1. Foundation: repository, governance, CI, GPU execution loop, CUDA driver layer,
   device-side primitives.
2. GPU lexer with differential testing against a reference lexer and a benchmark against
   the reference project on identical hardware.
3. GPU preprocessor, then declaration analysis, parser to IR, register allocation,
   x86-64 lowering, ELF emission, driver and daemon.
