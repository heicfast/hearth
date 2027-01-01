//! SIMT primitives for the `nvptx64-nvidia-cuda` target.
//!
//! Each function maps to one PTX instruction or special register. Upstream Rust has no
//! intrinsics for warp operations, shared memory or scoped atomics on this target, so
//! they are expressed as inline PTX. Memory ordering is explicit and GPU-scoped: a
//! kernel in this crate never needs system-scope visibility, and the system-scope
//! operations that `core::sync::atomic` emits cost extra barrier instructions.

use core::arch::nvptx::{_block_dim_x, _block_idx_x, _grid_dim_x, _syncthreads, _thread_idx_x};
use hearth_abi::Token;

/// Every lane participates in warp operations unless a kernel documents otherwise.
pub const FULL_MASK: u32 = 0xffff_ffff;

/// Mode operand of `shfl.sync.idx`: one 32-lane segment, source lane clamped to 0..=31.
/// The high byte is the mask of lane-id bits kept from the calling lane; with the full
/// warp in one segment it is zero. A mask of 31 would hand every lane its own value.
const IDX_SEGMENT: u32 = 0x1f;
/// Mode operand of `shfl.sync.up`: one 32-lane segment, no lower bound on the source lane.
/// Lanes whose source would fall below lane 0 receive their own value.
const UP_SEGMENT: u32 = 0;

#[inline(always)]
pub fn thread_idx() -> u32 {
    unsafe { _thread_idx_x() }
}

#[inline(always)]
pub fn block_idx() -> u32 {
    unsafe { _block_idx_x() }
}

#[inline(always)]
pub fn block_dim() -> u32 {
    unsafe { _block_dim_x() }
}

#[inline(always)]
pub fn grid_dim() -> u32 {
    unsafe { _grid_dim_x() }
}

#[inline(always)]
pub fn lane() -> u32 {
    thread_idx() & 31
}

/// # Safety
///
/// Every lane in `mask` must reach the call.
#[inline(always)]
pub unsafe fn shfl(mask: u32, value: u32, source: u32) -> u32 {
    let out: u32;
    unsafe {
        core::arch::asm!(
            "shfl.sync.idx.b32 {0}, {1}, {2}, {3}, {4};",
            out(reg32) out,
            in(reg32) value,
            in(reg32) source,
            const IDX_SEGMENT,
            in(reg32) mask,
            options(nostack, nomem),
        );
    }
    out
}

/// # Safety
///
/// Every lane in `mask` must reach the call.
#[inline(always)]
pub unsafe fn shfl_up(mask: u32, value: u32, delta: u32) -> u32 {
    let out: u32;
    unsafe {
        core::arch::asm!(
            "shfl.sync.up.b32 {0}, {1}, {2}, {3}, {4};",
            out(reg32) out,
            in(reg32) value,
            in(reg32) delta,
            const UP_SEGMENT,
            in(reg32) mask,
            options(nostack, nomem),
        );
    }
    out
}

/// # Safety
///
/// Every lane in `mask` must reach the call.
#[inline(always)]
pub unsafe fn shfl_up_u64(mask: u32, value: u64, delta: u32) -> u64 {
    let lo = unsafe { shfl_up(mask, value as u32, delta) };
    let hi = unsafe { shfl_up(mask, (value >> 32) as u32, delta) };
    u64::from(hi) << 32 | u64::from(lo)
}

/// # Safety
///
/// Every lane in `mask` must reach the call.
#[inline(always)]
pub unsafe fn shfl_u64(mask: u32, value: u64, source: u32) -> u64 {
    let lo = unsafe { shfl(mask, value as u32, source) };
    let hi = unsafe { shfl(mask, (value >> 32) as u32, source) };
    u64::from(hi) << 32 | u64::from(lo)
}

/// # Safety
///
/// Every lane in `mask` must reach the call.
#[inline(always)]
pub unsafe fn ballot(mask: u32, predicate: bool) -> u32 {
    let out: u32;
    unsafe {
        core::arch::asm!(
            "{{ .reg .pred p; setp.ne.u32 p, {1}, 0; vote.ballot.sync.b32 {0}, p, {2}; }}",
            out(reg32) out,
            in(reg32) predicate as u32,
            in(reg32) mask,
            options(nostack, nomem),
        );
    }
    out
}

/// # Safety
///
/// Every thread of the block must reach the call.
#[inline(always)]
pub unsafe fn barrier() {
    unsafe { _syncthreads() };
}

/// Read-only load through the texture cache. The caller guarantees that no thread
/// writes `address` for the duration of the kernel.
///
/// # Safety
///
/// `address` must point to readable global memory.
#[inline(always)]
pub unsafe fn load_nc_u8(address: *const u8) -> u8 {
    let out: u32;
    unsafe {
        core::arch::asm!(
            "{{ .reg .b64 a; .reg .b16 t; cvta.to.global.u64 a, {1}; ld.global.nc.u8 t, [a]; cvt.u32.u16 {0}, t; }}",
            out(reg32) out,
            in(reg64) address as usize as u64,
            options(nostack, nomem),
        );
    }
    out as u8
}

/// Sixteen bytes through the read-only cache, as four words. `address` must be
/// 16-byte aligned and the 16 bytes must be allocated, even when only a prefix of them
/// belongs to the input: the lexer rounds its source buffer up to a multiple of 16 for
/// this reason.
///
/// # Safety
///
/// `address` must point to 16 allocated, 16-byte-aligned, read-only bytes.
#[inline(always)]
pub unsafe fn load_nc_u32x4(address: *const u8) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        core::arch::asm!(
            "{{ .reg .b64 p; cvta.to.global.u64 p, {4}; ld.global.nc.v4.u32 {{{0}, {1}, {2}, {3}}}, [p]; }}",
            out(reg32) a,
            out(reg32) b,
            out(reg32) c,
            out(reg32) d,
            in(reg64) address as usize as u64,
            options(nostack, nomem),
        );
    }
    [a, b, c, d]
}

/// Byte `index` (0..16) of a group loaded with [`load_nc_u32x4`].
#[inline(always)]
pub fn word_byte(words: &[u32; 4], index: u32) -> u8 {
    let word = match index >> 2 {
        0 => words[0],
        1 => words[1],
        2 => words[2],
        _ => words[3],
    };
    (word >> ((index & 3) * 8)) as u8
}

/// Source text in device memory, read one byte at a time through the read-only cache.
/// Walkers measured faster with plain byte loads than with a register cache: they are
/// bound by instruction throughput, and consecutive bytes hit the cache anyway.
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
        unsafe { load_nc_u8(self.ptr.add(index as usize)) }
    }
}

/// Source text the kernel itself wrote during this launch, read coherently: the
/// read-only path of [`DeviceSource`] may serve bytes cached before the writes.
#[derive(Clone, Copy)]
pub struct CoherentSource {
    ptr: *const u8,
}

impl CoherentSource {
    /// # Safety
    ///
    /// `ptr` must address the whole input.
    #[inline(always)]
    pub unsafe fn new(ptr: *const u8) -> Self {
        Self { ptr }
    }
}

impl hearth_abi::tokenizer::Source for CoherentSource {
    #[inline(always)]
    unsafe fn byte(&mut self, index: u32) -> u8 {
        unsafe { self.ptr.add(index as usize).read() }
    }
}

/// # Safety
///
/// `address` must point to readable, 4-byte-aligned global memory that is not written
/// during the kernel.
#[inline(always)]
pub unsafe fn load_nc_u32(address: *const u32) -> u32 {
    let out: u32;
    unsafe {
        core::arch::asm!(
            "{{ .reg .b64 a; cvta.to.global.u64 a, {1}; ld.global.nc.u32 {0}, [a]; }}",
            out(reg32) out,
            in(reg64) address as usize as u64,
            options(nostack, nomem),
        );
    }
    out
}

/// # Safety
///
/// `address` must point to readable, 8-byte-aligned global memory that is not written
/// during the kernel.
#[inline(always)]
pub unsafe fn load_nc_u64(address: *const u64) -> u64 {
    let out: u64;
    unsafe {
        core::arch::asm!(
            "{{ .reg .b64 a; cvta.to.global.u64 a, {1}; ld.global.nc.u64 {0}, [a]; }}",
            out(reg64) out,
            in(reg64) address as usize as u64,
            options(nostack, nomem),
        );
    }
    out
}

/// Writes a 16-byte record with one vector store. Writing a `Token` field by field
/// takes three scattered stores per token, which measured as expensive as the whole
/// walk that produced it.
///
/// # Safety
///
/// `address` must point to 16 writable, 16-byte-aligned bytes.
#[inline(always)]
pub unsafe fn store_v4_b32(address: *mut Token, a: u32, b: u32, c: u32, d: u32) {
    unsafe {
        core::arch::asm!(
            "{{ .reg .b64 p; cvta.to.global.u64 p, {4}; st.global.v4.b32 [p], {{{0}, {1}, {2}, {3}}}; }}",
            in(reg32) a,
            in(reg32) b,
            in(reg32) c,
            in(reg32) d,
            in(reg64) address as usize as u64,
            options(nostack, nomem),
        );
    }
}

/// Stores `token` at `address` with one vector instruction.
///
/// # Safety
///
/// `address` must point to 16 writable, 16-byte-aligned bytes.
#[inline(always)]
pub unsafe fn store_token(address: *mut Token, token: Token) {
    let Token { off, len, line, kind, flags } = token;
    unsafe { store_v4_b32(address, off, len, line, u32::from(kind as u16) | u32::from(flags) << 16) }
}

/// Relaxed, GPU-scoped fetch-add. Returns the previous value.
///
/// # Safety
///
/// `address` must point to writable, 4-byte-aligned memory in global or shared space.
#[inline(always)]
pub unsafe fn atomic_add(address: *mut u32, value: u32) -> u32 {
    let old: u32;
    unsafe {
        core::arch::asm!(
            "atom.relaxed.gpu.add.u32 {0}, [{1}], {2};",
            out(reg32) old,
            in(reg64) address as usize as u64,
            in(reg32) value,
            options(nostack),
        );
    }
    old
}

/// Relaxed, GPU-scoped compare-and-swap. Returns the previous value.
///
/// # Safety
///
/// `address` must point to writable, 4-byte-aligned memory in global or shared space.
#[inline(always)]
pub unsafe fn atomic_cas(address: *mut u32, expected: u32, desired: u32) -> u32 {
    let old: u32;
    unsafe {
        core::arch::asm!(
            "atom.relaxed.gpu.cas.b32 {0}, [{1}], {2}, {3};",
            out(reg32) old,
            in(reg64) address as usize as u64,
            in(reg32) expected,
            in(reg32) desired,
            options(nostack),
        );
    }
    old
}

/// Relaxed, GPU-scoped compare-and-swap of eight bytes. Returns the previous value.
///
/// # Safety
///
/// `address` must point to writable, 8-byte-aligned memory in global or shared space.
#[inline(always)]
pub unsafe fn atomic_cas_u64(address: *mut u64, expected: u64, desired: u64) -> u64 {
    let old: u64;
    unsafe {
        core::arch::asm!(
            "atom.relaxed.gpu.cas.b64 {0}, [{1}], {2}, {3};",
            out(reg64) old,
            in(reg64) address as usize as u64,
            in(reg64) expected,
            in(reg64) desired,
            options(nostack),
        );
    }
    old
}

/// Relaxed, GPU-scoped bitwise or. Returns the previous value.
///
/// # Safety
///
/// `address` must point to writable, 4-byte-aligned memory in global or shared space.
#[inline(always)]
pub unsafe fn atomic_or(address: *mut u32, value: u32) -> u32 {
    let old: u32;
    unsafe {
        core::arch::asm!(
            "atom.relaxed.gpu.or.b32 {0}, [{1}], {2};",
            out(reg32) old,
            in(reg64) address as usize as u64,
            in(reg32) value,
            options(nostack),
        );
    }
    old
}

/// Relaxed, GPU-scoped maximum of unsigned words. Returns the previous value.
///
/// # Safety
///
/// `address` must point to writable, 4-byte-aligned memory in global or shared space.
#[inline(always)]
pub unsafe fn atomic_max(address: *mut u32, value: u32) -> u32 {
    let old: u32;
    unsafe {
        core::arch::asm!(
            "atom.relaxed.gpu.max.u32 {0}, [{1}], {2};",
            out(reg32) old,
            in(reg64) address as usize as u64,
            in(reg32) value,
            options(nostack),
        );
    }
    old
}

/// Relaxed, GPU-scoped minimum of unsigned words. Returns the previous value.
///
/// # Safety
///
/// `address` must point to writable, 4-byte-aligned memory in global or shared space.
#[inline(always)]
pub unsafe fn atomic_min(address: *mut u32, value: u32) -> u32 {
    let old: u32;
    unsafe {
        core::arch::asm!(
            "atom.relaxed.gpu.min.u32 {0}, [{1}], {2};",
            out(reg32) old,
            in(reg64) address as usize as u64,
            in(reg32) value,
            options(nostack),
        );
    }
    old
}

/// Orders all prior memory accesses of the calling thread before subsequent accesses of
/// every thread on the device. Equivalent to `__threadfence()` in CUDA C++.
#[inline(always)]
pub fn thread_fence() {
    unsafe { core::arch::asm!("membar.gl;", options(nostack)) };
}

/// Pauses the calling thread for approximately `ns` nanoseconds.
#[inline(always)]
pub fn nanosleep(ns: u32) {
    unsafe { core::arch::asm!("nanosleep.u32 {0};", in(reg32) ns, options(nostack, nomem)) };
}

/// Device-wide clock counter; the rate is `clock_rate_khz` from the device properties.
#[inline(always)]
pub fn clock64() -> u64 {
    let out: u64;
    unsafe { core::arch::asm!("mov.u64 {0}, %clock64;", out(reg64) out, options(nostack, nomem)) };
    out
}

/// What two readings of the clock differ by, per thread, averaged over the rounds:
/// back to back; with a multiply and an add on a register between them; around four
/// dependent loads of global memory and around four of local memory; and around the
/// same loads with a reading between every two of them. The last two tell whether
/// the readings themselves change what they measure.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct ClockProbe {
    pub rounds: u32,
    /// Indices into `chain` in a scattered order: the loads chase one after another,
    /// every thread through its own cache lines.
    pub chain: *const u32,
    /// A power of two: the entries of `chain`.
    pub chain_mask: u32,
    /// Six `u64` per thread.
    pub deltas: *mut u64,
}

/// Measures the clock's readings; see [`ClockProbe`]. Launch with any block size.
///
/// # Safety
///
/// `deltas` must address six `u64` per thread of the launch, and `chain` must hold
/// `chain_mask + 1` entries forming a cycle that `chain_mask` masks the indices of.
#[cfg(not(feature = "host"))]
#[unsafe(no_mangle)]
pub extern "ptx-kernel" fn hearth_probe_clock(p: ClockProbe) {
    unsafe fn chase(chain: *const u32, mask: u32, mut at: u32, thread: u32) -> u32 {
        for _ in 0..4 {
            at = unsafe { *chain.add((at as usize + thread as usize * 128) & mask as usize) };
        }
        at
    }
    let t = block_idx() * block_dim() + thread_idx();
    let (mut sums, mut x) = ([0u64; 6], u64::from(t));
    // The local chain: forty entries far apart in a local array, each holding the
    // index of the next.
    let mut local = [0u32; 40 * 64];
    for k in 0..40 {
        local[k * 64] = ((k + 7) % 40) as u32;
    }
    let mut at = 0u32;
    unsafe fn local_chase(local: *mut u32, mut at: u32) -> u32 {
        for _ in 0..4 {
            at = unsafe { *local.add(at as usize * 64) };
        }
        at
    }
    for _ in 0..p.rounds {
        let (a, b) = (clock64(), clock64());
        sums[0] = sums[0].wrapping_add(b.wrapping_sub(a));
        let c = clock64();
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let d = clock64();
        sums[1] = sums[1].wrapping_add(d.wrapping_sub(c));
        at = (at + 1) & p.chain_mask;
        let e = clock64();
        at = unsafe { chase(p.chain, p.chain_mask, at, t) };
        let f = clock64();
        sums[2] = sums[2].wrapping_add(f.wrapping_sub(e));
        at = (at + 1) & p.chain_mask;
        let g = clock64();
        for _ in 0..4 {
            at = unsafe { *p.chain.add((at as usize + t as usize * 128) & p.chain_mask as usize) };
            x ^= clock64();
        }
        let h = clock64();
        sums[3] = sums[3].wrapping_add(h.wrapping_sub(g));
        let i = clock64();
        at = unsafe { local_chase(local.as_mut_ptr(), at % 40) };
        let j = clock64();
        sums[4] = sums[4].wrapping_add(j.wrapping_sub(i));
        let k = clock64();
        for _ in 0..4 {
            at = unsafe { *local.as_mut_ptr().add(at as usize * 64) };
            x ^= clock64();
        }
        let l = clock64();
        sums[5] = sums[5].wrapping_add(l.wrapping_sub(k));
    }
    // The chain and the products are used, or the compiler leaves them out.
    unsafe {
        let out = p.deltas.add(6 * t as usize);
        for (k, sum) in sums.iter().enumerate() {
            *out.add(k) = sum / u64::from(p.rounds) + ((u64::from(at) ^ x) & 1);
        }
    }
}

/// Identifier of the streaming multiprocessor the calling thread runs on.
#[inline(always)]
pub fn smid() -> u32 {
    let out: u32;
    unsafe { core::arch::asm!("mov.u32 {0}, %smid;", out(reg32) out, options(nostack, nomem)) };
    out
}

core::arch::global_asm!(".shared .align 16 .b8 HEARTH_SMEM_U64[2048];", ".shared .align 16 .b8 HEARTH_SMEM_U32[1024];",);

/// Number of `u64` slots in the per-block scratch shared by the scan helpers.
pub const SMEM_U64_SLOTS: usize = 256;
/// Number of `u32` slots in the per-block scratch shared by the scan helpers.
pub const SMEM_U32_SLOTS: usize = 256;

/// # Safety
///
/// Only valid inside a kernel; the returned memory is shared by the threads of one
/// block and is not initialised.
#[inline(always)]
pub unsafe fn smem_u64() -> *mut u64 {
    let mut generic: u64 = 0;
    unsafe {
        core::arch::asm!(
            "mov.u64 {0}, HEARTH_SMEM_U64; cvta.shared.u64 {0}, {0};",
            inout(reg64) generic,
            options(nostack, nomem),
        );
    }
    generic as *mut u64
}

/// # Safety
///
/// Only valid inside a kernel; the returned memory is shared by the threads of one
/// block and is not initialised.
#[inline(always)]
pub unsafe fn smem_u32() -> *mut u32 {
    let mut generic: u64 = 0;
    unsafe {
        core::arch::asm!(
            "mov.u64 {0}, HEARTH_SMEM_U32; cvta.shared.u64 {0}, {0};",
            inout(reg64) generic,
            options(nostack, nomem),
        );
    }
    generic as *mut u32
}
