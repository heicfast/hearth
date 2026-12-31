# ADR 0002: Own CUDA driver bindings instead of a runtime crate

Date: 2027-01-01 · Status: accepted

## Context

The host must load PTX, allocate device memory and launch kernels. This needs about
twenty functions of the CUDA driver API, which is stable across driver releases and does
not require the CUDA toolkit at run time. Existing Rust crates wrap it together with a
large surface of types and abstractions that this project does not need.

## Decision

`hearth-gpu` declares the driver functions it uses, loads `libcuda.so.1` with
`libloading` at run time, and exposes a small checked API: context, module, function,
device buffer, stream, event. Every driver call is checked and converted to a typed
error.

## Consequences

No toolkit installation is needed to run; the NVIDIA driver alone is sufficient. The
project owns the correctness of about twenty declarations, which are covered by a
conformance test that runs on a real GPU.
