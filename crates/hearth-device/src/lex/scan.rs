//! Block-wide prefix scans used by the lexer kernels.
//!
//! All functions require that every thread of the block calls them with a block size
//! that is a multiple of the warp size. Threads without work pass the operator's
//! identity so that they still take part in the shuffles and barriers.

use crate::simt::{
    FULL_MASK, barrier, block_dim, shfl, shfl_u64, shfl_up, shfl_up_u64, smem_u32, smem_u64,
    thread_idx,
};

pub struct Scan32 {
    pub exclusive: u32,
    pub total: u32,
}

pub struct Scan64 {
    pub exclusive: u64,
    pub total: u64,
}

#[inline(always)]
fn warp_layout() -> (u32, u32, u32) {
    let t = thread_idx();
    (t & 31, t >> 5, block_dim() >> 5)
}

/// Inclusive prefix sum of `value` over the block.
pub unsafe fn block_scan_sum(value: u32) -> Scan32 {
    unsafe {
        let (lane, warp, warps) = warp_layout();
        let mut inclusive = value;
        let mut delta = 1;
        while delta < 32 {
            let other = shfl_up(FULL_MASK, inclusive, delta);
            if lane >= delta {
                inclusive = inclusive.wrapping_add(other);
            }
            delta <<= 1;
        }
        let totals = smem_u32();
        if lane == 31 {
            *totals.add(warp as usize) = inclusive;
        }
        barrier();
        if warp == 0 {
            let mut w = if lane < warps {
                *totals.add(lane as usize)
            } else {
                0
            };
            let mut delta = 1;
            while delta < 32 {
                let other = shfl_up(FULL_MASK, w, delta);
                if lane >= delta {
                    w = w.wrapping_add(other);
                }
                delta <<= 1;
            }
            if lane < warps {
                *totals.add(lane as usize) = w;
            }
        }
        barrier();
        let warp_prefix = if warp == 0 {
            0
        } else {
            *totals.add(warp as usize - 1)
        };
        let previous = if lane == 0 {
            warp_prefix
        } else {
            shfl(FULL_MASK, inclusive, lane - 1)
        };
        Scan32 {
            exclusive: previous,
            total: *totals.add(warps as usize - 1),
        }
    }
}

/// Inclusive prefix (by function composition, first operand applied first) of `value`
/// over the block.
pub unsafe fn block_scan_compose(value: u64) -> Scan64 {
    unsafe {
        let (lane, warp, warps) = warp_layout();
        let mut inclusive = value;
        let mut delta = 1;
        while delta < 32 {
            let other = shfl_up_u64(FULL_MASK, inclusive, delta);
            if lane >= delta {
                inclusive = super::state::then(other, inclusive);
            }
            delta <<= 1;
        }
        let totals = smem_u64();
        if lane == 31 {
            *totals.add(warp as usize) = inclusive;
        }
        barrier();
        if warp == 0 {
            let mut w = if lane < warps {
                *totals.add(lane as usize)
            } else {
                super::state::IDENTITY
            };
            let mut delta = 1;
            while delta < 32 {
                let other = shfl_up_u64(FULL_MASK, w, delta);
                if lane >= delta {
                    w = super::state::then(other, w);
                }
                delta <<= 1;
            }
            if lane < warps {
                *totals.add(lane as usize) = w;
            }
        }
        barrier();
        let warp_prefix = if warp == 0 {
            super::state::IDENTITY
        } else {
            *totals.add(warp as usize - 1)
        };
        let previous = if lane == 0 {
            warp_prefix
        } else {
            shfl_u64(FULL_MASK, inclusive, lane - 1)
        };
        Scan64 {
            exclusive: previous,
            total: *totals.add(warps as usize - 1),
        }
    }
}
