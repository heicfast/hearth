# ADR 0001: Stable Rust for host code, pinned nightly for device code

Date: 2027-01-01 · Status: accepted

## Context

The project requires the newest stable Rust everywhere it can be used. Kernels for
NVIDIA GPUs are compiled with rustc's `nvptx64-nvidia-cuda` target. That target is Tier 2
but, as of Rust 1.101, is documented as requiring a nightly toolchain: the
`extern "ptx-kernel"` ABI, inline assembly on the architecture, and the NVPTX intrinsics
module are all unstable features. The only stable-toolchain alternative, NVIDIA's
cuda-oxide backend, is described by NVIDIA as early-stage and requires compute capability
8.0, which excludes the T4 GPUs used for validation.

Source: <https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html>
(retrieved 2026-12-30); <https://developer.nvidia.com/blog/introducing-cuda-rust-two-tracks-for-writing-gpu-kernels>
(retrieved 2026-12-30).

## Decision

- Host crates build with stable Rust `1.101.0`, pinned in the root `rust-toolchain.toml`.
- The device crate builds with `nightly-2026-12-29`, pinned in its own
  `rust-toolchain.toml`, and is compiled by the host build script into PTX.
- The nightly is advanced only together with a full GPU test run, and the new pin is
  recorded in the changelog of the commit that moves it.

## Consequences

The set of nightly features used is kept to a named list in the device crate root so
that stabilization progress can be checked mechanically. When the features stabilize,
the device crate moves to stable with no design change.
