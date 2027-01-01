//! GPU kernels of Hearth, compiled to PTX for `nvptx64-nvidia-cuda`.
//!
//! Nightly features in use (decision record `docs/adr/0001-toolchain-split.md`):
//! `abi_ptx` for kernel entry points, `asm_experimental_arch` for inline PTX,
//! `stdarch_nvptx` for the thread-index and barrier intrinsics.

#![no_std]
#![feature(abi_ptx)]
#![feature(asm_experimental_arch)]
#![feature(stdarch_nvptx)]

pub mod lex;
pub mod pp;
pub mod simt;

/// Kernels cannot unwind; a panic aborts the kernel with a device trap so that the host
/// observes an error instead of a hang.
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { core::arch::nvptx::trap() }
}
