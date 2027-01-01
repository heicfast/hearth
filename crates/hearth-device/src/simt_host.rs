//! The host build's stand-ins for the thread indexing and the source reads of
//! [`crate::simt`], which exists in this form only for the device target. A kernel runs
//! one thread at a time, at the position the caller sets, so that tests run it under
//! Miri against the host's reference.

use std::cell::Cell;

thread_local! {
    static POSITION: Cell<(u32, u32, u32, u32)> = const { Cell::new((0, 0, 1, 1)) };
}

/// The position of the thread being run: its block, its index in the block, the
/// block's size and the grid's size.
pub fn position() -> (u32, u32, u32, u32) {
    POSITION.get()
}

/// Runs `body` as the thread `thread` of block `block`, in a grid of `grid` blocks of
/// `block_dim` threads, and restores the position of the host thread afterwards.
pub fn as_thread<T>(block: u32, thread: u32, block_dim: u32, grid: u32, body: impl FnOnce() -> T) -> T {
    POSITION.set((block, thread, block_dim, grid));
    let value = body();
    POSITION.set((0, 0, 1, 1));
    value
}

#[inline(always)]
pub fn thread_idx() -> u32 {
    position().1
}

#[inline(always)]
pub fn block_idx() -> u32 {
    position().0
}

#[inline(always)]
pub fn block_dim() -> u32 {
    position().2
}

/// The host build's stand-in for the device's clock counter: it advances by one per
/// call, so that tests can check the readings' order and nothing else.
pub fn clock64() -> u64 {
    static TICKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    TICKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Source text as the kernels read it: one byte at a time by index.
#[derive(Clone, Copy)]
pub struct DeviceSource {
    ptr: *const u8,
}

impl DeviceSource {
    /// # Safety
    ///
    /// `ptr` must address the whole input.
    #[inline(always)]
    pub unsafe fn new(ptr: *const u8) -> Self {
        Self { ptr }
    }
}

impl hearth_abi::tokenizer::Source for DeviceSource {
    #[inline(always)]
    unsafe fn byte(&mut self, index: u32) -> u8 {
        unsafe { *self.ptr.add(index as usize) }
    }
}

/// Source text the kernel itself wrote during this launch; on the host every read is
/// coherent, so this is [`DeviceSource`].
pub type CoherentSource = DeviceSource;

/// The host build's stand-in for the device's eight-byte compare-and-swap: one thread
/// runs at a time, so the read and the write need no atomicity.
///
/// # Safety
///
/// `address` must point to writable memory.
pub unsafe fn atomic_cas_u64(address: *mut u64, expected: u64, desired: u64) -> u64 {
    let old = unsafe { *address };
    if old == expected {
        unsafe { address.write(desired) };
    }
    old
}
