//! Block-wide prefix scans used by the lexer kernels.
//!
//! All functions require that every thread of the block calls them with a block size
//! that is a multiple of the warp size. Threads without work pass the operator's
//! identity so that they still take part in the shuffles and barriers.
//!
//! The exclusive prefix of a lane has two parts: everything before its warp, and the
//! lanes before it inside its warp. Lane 0 has none of the second part.
//!
//! The scan ends with a barrier after every thread has read the warp totals. Without
//! it, a warp that starts the next scan of the kernel could write the same slots
//! while another warp still reads them for this one: on the T4 that turned one
//! block's total of 24576 into 1 (`results/20270101T005554Z-a1-test`).
//!
//! Every warp shuffle here is executed by all 32 lanes of its warp: the hardware waits
//! for each lane named in the member mask, so a shuffle that some of those lanes never
//! reach deadlocks the warp. Values that only some lanes need are selected after the
//! shuffle, never by skipping it.

use hearth_abi::lex_state::LineStart;

use crate::simt::{
    FULL_MASK, barrier, block_dim, shfl, shfl_u64, shfl_up, shfl_up_u64, smem_u32, smem_u64, thread_idx,
};

/// A value that a block-wide scan can carry: an associative operator with an
/// identity, and the warp shuffles that move it between lanes.
pub trait ScanItem: Copy {
    const IDENTITY: Self;
    /// The earlier operand combined with the later one.
    fn combine(earlier: Self, later: Self) -> Self;
    /// The value held `delta` lanes lower; the calling lane's own when there is none.
    unsafe fn shuffle_up(value: Self, delta: u32) -> Self;
    /// The value held by the lane before the calling lane; the calling lane's own on
    /// lane 0.
    unsafe fn shuffle_previous(value: Self) -> Self;
    /// Shared memory for the warp totals.
    unsafe fn store_total(slot: u32, value: Self);
    unsafe fn total(slot: u32) -> Self;
}

/// The prefixes of one thread's value over the block.
pub struct Scan<T: ScanItem> {
    /// The operand and everything before it in the block.
    pub inclusive: T,
    /// Everything before the operand in the block.
    pub exclusive: T,
    /// The whole block.
    pub total: T,
}

#[inline(always)]
fn warp_layout() -> (u32, u32, u32) {
    let t = thread_idx();
    (t & 31, t >> 5, block_dim() >> 5)
}

/// Prefix scan of `value` over the block.
pub unsafe fn block_scan<T: ScanItem>(value: T) -> Scan<T> {
    unsafe {
        let (lane, warp, warps) = warp_layout();
        let mut inclusive = value;
        let mut delta = 1;
        while delta < 32 {
            let other = T::shuffle_up(inclusive, delta);
            if lane >= delta {
                inclusive = T::combine(other, inclusive);
            }
            delta <<= 1;
        }
        if lane == 31 {
            T::store_total(warp, inclusive);
        }
        barrier();
        if warp == 0 {
            let mut w = if lane < warps { T::total(lane) } else { T::IDENTITY };
            let mut delta = 1;
            while delta < 32 {
                let other = T::shuffle_up(w, delta);
                if lane >= delta {
                    w = T::combine(other, w);
                }
                delta <<= 1;
            }
            if lane < warps {
                T::store_total(lane, w);
            }
        }
        barrier();
        let warp_prefix = if warp == 0 { T::IDENTITY } else { T::total(warp - 1) };
        let total = T::total(warps - 1);
        let neighbour = T::shuffle_previous(inclusive);
        let in_warp = if lane == 0 { T::IDENTITY } else { neighbour };
        let exclusive = T::combine(warp_prefix, in_warp);
        barrier();
        Scan { inclusive: T::combine(exclusive, value), exclusive, total }
    }
}

/// Prefix sums of `u32` values.
impl ScanItem for u32 {
    const IDENTITY: Self = 0;

    #[inline(always)]
    fn combine(earlier: Self, later: Self) -> Self {
        earlier.wrapping_add(later)
    }

    #[inline(always)]
    unsafe fn shuffle_up(value: Self, delta: u32) -> Self {
        unsafe { shfl_up(FULL_MASK, value, delta) }
    }

    #[inline(always)]
    unsafe fn shuffle_previous(value: Self) -> Self {
        unsafe { shfl(FULL_MASK, value, ((thread_idx() & 31) + 31) & 31) }
    }

    #[inline(always)]
    unsafe fn store_total(slot: u32, value: Self) {
        unsafe { *smem_u32().add(slot as usize) = value }
    }

    #[inline(always)]
    unsafe fn total(slot: u32) -> Self {
        unsafe { *smem_u32().add(slot as usize) }
    }
}

/// Prefix maxima of `u32` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Max(pub u32);

impl ScanItem for Max {
    const IDENTITY: Self = Max(0);

    #[inline(always)]
    fn combine(earlier: Self, later: Self) -> Self {
        Max(earlier.0.max(later.0))
    }

    #[inline(always)]
    unsafe fn shuffle_up(value: Self, delta: u32) -> Self {
        Max(unsafe { shfl_up(FULL_MASK, value.0, delta) })
    }

    #[inline(always)]
    unsafe fn shuffle_previous(value: Self) -> Self {
        Max(unsafe { shfl(FULL_MASK, value.0, ((thread_idx() & 31) + 31) & 31) })
    }

    #[inline(always)]
    unsafe fn store_total(slot: u32, value: Self) {
        unsafe { *smem_u32().add(slot as usize) = value.0 }
    }

    #[inline(always)]
    unsafe fn total(slot: u32) -> Self {
        Max(unsafe { *smem_u32().add(slot as usize) })
    }
}

/// Prefixes of the line-start effects: the last byte that changed the state decides.
impl ScanItem for LineStart {
    const IDENTITY: Self = LineStart::Keep;

    #[inline(always)]
    fn combine(earlier: Self, later: Self) -> Self {
        earlier.then(later)
    }

    #[inline(always)]
    unsafe fn shuffle_up(value: Self, delta: u32) -> Self {
        LineStart::from_code(unsafe { shfl_up(FULL_MASK, value.code(), delta) })
    }

    #[inline(always)]
    unsafe fn shuffle_previous(value: Self) -> Self {
        LineStart::from_code(unsafe { shfl(FULL_MASK, value.code(), ((thread_idx() & 31) + 31) & 31) })
    }

    #[inline(always)]
    unsafe fn store_total(slot: u32, value: Self) {
        unsafe { *smem_u32().add(slot as usize) = value.code() }
    }

    #[inline(always)]
    unsafe fn total(slot: u32) -> Self {
        LineStart::from_code(unsafe { *smem_u32().add(slot as usize) })
    }
}

/// Prefixes under composition of the chunk transition functions, first operand
/// applied first.
impl ScanItem for u64 {
    const IDENTITY: Self = super::state::IDENTITY;

    #[inline(always)]
    fn combine(earlier: Self, later: Self) -> Self {
        super::state::then(earlier, later)
    }

    #[inline(always)]
    unsafe fn shuffle_up(value: Self, delta: u32) -> Self {
        unsafe { shfl_up_u64(FULL_MASK, value, delta) }
    }

    #[inline(always)]
    unsafe fn shuffle_previous(value: Self) -> Self {
        unsafe { shfl_u64(FULL_MASK, value, ((thread_idx() & 31) + 31) & 31) }
    }

    #[inline(always)]
    unsafe fn store_total(slot: u32, value: Self) {
        unsafe { *smem_u64().add(slot as usize) = value }
    }

    #[inline(always)]
    unsafe fn total(slot: u32) -> Self {
        unsafe { *smem_u64().add(slot as usize) }
    }
}
