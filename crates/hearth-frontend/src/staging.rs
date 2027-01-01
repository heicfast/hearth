//! Page-locked host memory that the stages copy the device's output into.
//!
//! A copy into ordinary host memory is staged by the driver through page-locked
//! buffers of its own, a piece at a time, and runs at a fraction of the bus's speed. A
//! copy into page-locked memory is the transfer itself. The stages keep their
//! page-locked buffers from one call to the next, so that the lock is paid once, and
//! copy from them into the arrays they return.

use std::sync::Arc;

use hearth_gpu::{Context, PinnedBuffer};

/// A page-locked buffer that grows with what is copied into it, kept between calls.
pub struct Staging<T: Copy> {
    buffer: PinnedBuffer<T>,
}

impl<T: Copy> Staging<T> {
    /// One element, set to `initial`: nothing is locked until the first copy.
    pub fn new(context: &Arc<Context>, initial: T) -> hearth_gpu::Result<Self> {
        Ok(Self { buffer: context.alloc_pinned(1, initial)? })
    }

    /// Room for `len` elements, in a buffer twice the size once it has grown: a buffer
    /// that grew once usually grows again, and each time locks new pages. A buffer
    /// that grows is a new one, every element of it `initial`: a copy fills the whole
    /// room it asked for, so nothing of the old one is kept.
    pub fn ensure(&mut self, context: &Arc<Context>, len: usize, initial: T) -> hearth_gpu::Result<&mut [T]> {
        if len > self.buffer.len() {
            self.buffer = context.alloc_pinned(len.max(2 * self.buffer.len()), initial)?;
        }
        Ok(&mut self.buffer[..len])
    }
}

#[cfg(test)]
mod tests {
    use super::Staging;

    /// Needs a device: where there is none, the test says so and returns.
    #[test]
    fn a_staging_buffer_grows_and_fills_its_new_room() {
        let Ok((context, _module)) = hearth_gpu::open_device(0) else {
            eprintln!("no CUDA device: the staging buffer was not exercised");
            return;
        };
        let mut staging = Staging::new(&context, 7u32).expect("one element");
        assert_eq!(staging.ensure(&context, 0, 7).expect("no room"), &[]);
        assert_eq!(staging.ensure(&context, 3, 7).expect("three elements"), &[7, 7, 7]);
        staging.ensure(&context, 3, 7).expect("three elements").copy_from_slice(&[1, 2, 3]);
        assert_eq!(staging.ensure(&context, 5, 9).expect("five elements"), &[9; 5]);
        staging.ensure(&context, 5, 9).expect("five elements")[4] = 5;
        assert_eq!(staging.ensure(&context, 2, 0).expect("two elements"), &[9, 9]);
        assert_eq!(staging.ensure(&context, 4, 0).expect("four elements"), &[9, 9, 9, 9]);
        // Twice the size: six elements for five, so the sixth is room.
        assert_eq!(staging.ensure(&context, 6, 0).expect("six elements"), &[9, 9, 9, 9, 5, 9]);
    }
}
