//! Page-locked host memory that the stages copy the device's output into.
//!
//! A copy into ordinary host memory is staged by the driver through page-locked
//! buffers of its own, a piece at a time, and runs at a fraction of the bus's speed. A
//! copy into page-locked memory is the transfer itself. The lock is the cost: the
//! driver locks the pages when the memory is allocated, which the first copy through
//! a buffer pays and later copies do not, so the stages keep their buffers from one
//! call to the next and grow them with what they hold.

use std::mem::MaybeUninit;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hearth_gpu::{Context, DeviceBuffer, PinnedBuffer};

/// A page-locked buffer that receives the device's output, or holds the host's data
/// for the device, and grows with what it carries.
pub struct Staging<T> {
    buffer: PinnedBuffer<MaybeUninit<T>>,
    /// How long locking the memory of the buffer took, when it last grew.
    locked: Duration,
}

impl<T> Staging<T> {
    /// One element: nothing beyond a page is locked until the first copy.
    pub fn new(context: &Arc<Context>) -> hearth_gpu::Result<Self> {
        Ok(Self { buffer: context.alloc_pinned_uninit(1)?, locked: Duration::ZERO })
    }

    /// How long the last growth of the buffer took: the driver locking its pages.
    /// Zero when the buffer did not grow.
    pub fn locked(&self) -> Duration {
        self.locked
    }

    /// Room for `len` elements, in a buffer twice the size once it has grown: a
    /// buffer that grew once usually grows again, and each growth locks new pages.
    fn ensure(&mut self, context: &Arc<Context>, len: usize) -> hearth_gpu::Result<&mut [MaybeUninit<T>]> {
        if len > self.buffer.len() {
            let started = Instant::now();
            self.buffer = context.alloc_pinned_uninit(len.max(2 * self.buffer.len()))?;
            self.locked = started.elapsed();
        } else {
            self.locked = Duration::ZERO;
        }
        Ok(&mut self.buffer[..len])
    }

    /// Copies the first `len` elements of `from` into the buffer, as one transfer,
    /// and returns them: the device's elements, readable until the next copy here.
    pub fn receive(
        &mut self,
        context: &Arc<Context>,
        from: &DeviceBuffer<T>,
        len: usize,
    ) -> hearth_gpu::Result<&mut [T]> {
        let room = self.ensure(context, len)?;
        from.download_prefix_uninit(room)?;
        // SAFETY: the copy wrote every element of the prefix.
        Ok(unsafe { room.assume_init_mut() })
    }
}

impl<T: Copy> Staging<T> {
    /// Copies `data` into the buffer and returns it, for a transfer to the device
    /// from page-locked memory: readable until the next copy here.
    pub fn stage(&mut self, context: &Arc<Context>, data: &[T]) -> hearth_gpu::Result<&mut [T]> {
        let room = self.ensure(context, data.len())?;
        room.write_copy_of_slice(data);
        // SAFETY: every element of the prefix was written above.
        Ok(unsafe { room.assume_init_mut() })
    }
}

#[cfg(test)]
mod tests {
    use super::Staging;

    /// Needs a device: where there is none, the test says so and returns.
    #[test]
    fn a_staging_buffer_grows_and_carries_copies_both_ways() {
        let Ok((context, _module)) = hearth_gpu::open_device(0) else {
            eprintln!("no CUDA device: the staging buffer was not exercised");
            return;
        };
        let device = context.alloc::<u32>(6).expect("device memory");
        let mut staging = Staging::new(&context).expect("one element");
        assert_eq!(staging.locked(), std::time::Duration::ZERO);
        device.upload(&[1, 2, 3, 4, 5, 6]).expect("an upload");
        assert_eq!(staging.receive(&context, &device, 0).expect("no room"), &[]);
        assert_eq!(staging.receive(&context, &device, 3).expect("three elements"), &[1, 2, 3]);
        let first_lock = staging.locked();
        assert!(first_lock > std::time::Duration::ZERO, "a growth locks pages");
        assert_eq!(staging.receive(&context, &device, 3).expect("three elements"), &[1, 2, 3]);
        assert_eq!(staging.locked(), std::time::Duration::ZERO, "no growth, no lock");
        assert_eq!(staging.receive(&context, &device, 5).expect("five elements"), &[1, 2, 3, 4, 5]);
        assert_eq!(staging.receive(&context, &device, 6).expect("six elements"), &[1, 2, 3, 4, 5, 6]);
        assert_eq!(staging.receive(&context, &device, 2).expect("two elements"), &[1, 2]);
        let staged = staging.stage(&context, &[7, 8, 9]).expect("three elements");
        staged[2] = 10;
        device.upload_prefix(staged).expect("an upload from the buffer");
        let mut read = [0u32; 3];
        device.download_prefix(&mut read).expect("a download");
        assert_eq!(read, [7, 8, 10]);
        assert_eq!(staging.receive(&context, &device, 4).expect("four elements"), &[7, 8, 10, 4]);
        assert_eq!(staging.locked(), std::time::Duration::ZERO, "four fit in six");
        assert!(staging.receive(&context, &device, 7).is_err(), "beyond the device buffer");
    }
}
