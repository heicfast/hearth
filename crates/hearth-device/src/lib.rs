//! GPU kernels of Hearth, compiled to PTX for `nvptx64-nvidia-cuda`.
//!
//! Nightly features in use (decision record `docs/adr/0001-toolchain-split.md`):
//! `abi_ptx` for kernel entry points, `asm_experimental_arch` for inline PTX,
//! `stdarch_nvptx` for the thread-index and barrier intrinsics.

#![cfg_attr(not(feature = "host"), no_std)]
#![cfg_attr(not(feature = "host"), feature(abi_ptx))]
#![cfg_attr(not(feature = "host"), feature(asm_experimental_arch))]
#![cfg_attr(not(feature = "host"), feature(stdarch_nvptx))]

pub mod body;
pub mod declare;
#[cfg(not(feature = "host"))]
pub mod index;
#[cfg(not(feature = "host"))]
pub mod lex;
pub mod pp;
#[cfg(not(feature = "host"))]
pub mod simt;
#[cfg(feature = "host")]
#[path = "simt_host.rs"]
pub mod simt;

/// The worker's context, for tests of the host build.
#[cfg(feature = "host")]
pub use pp::WorkerContext;

/// Kernels cannot unwind; a panic aborts the kernel with a device trap so that the host
/// observes an error instead of a hang.
#[cfg(not(feature = "host"))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { core::arch::nvptx::trap() }
}
