//! Page-locked host memory that the stages copy the device's output into.
//!
//! A copy into ordinary host memory is staged by the driver through page-locked
//! buffers of its own, a piece at a time, and runs at a third of the speed; into
//! memory the host has just allocated it is slower still, as the driver settles each
//! page on the way. A copy into page-locked memory is the transfer itself. The lock
//! is the cost: the driver locks the pages when the memory is allocated, which the
//! first copy through a buffer pays and later copies do not, so the stages keep their
//! buffers from one call to the next, grow them with what they hold, and hand their
//! contents out where they lie rather than copying them on.

use std::mem::{ManuallyDrop, MaybeUninit};
use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use hearth_gpu::{Context, DeviceBuffer, PinnedBuffer};

/// A page-locked buffer that receives the device's output, or holds the host's data
/// for the device, and grows with what it carries. Its buffer is out in a
/// [`PinnedSlice`] or a [`Lease`] while their elements are read, and back in the
/// staging between copies.
pub struct Staging<T> {
    slot: Arc<Mutex<Slot<T>>>,
}

struct Slot<T> {
    /// The buffer, while no copy's elements are out in the host's hands.
    buffer: Option<PinnedBuffer<MaybeUninit<T>>>,
    /// How long locking the memory took when the buffer last grew; zero when the
    /// last copy found the buffer large enough.
    locked: Duration,
}

impl<T> Staging<T> {
    /// One element: nothing beyond a page is locked until the first copy.
    pub fn new(context: &Arc<Context>) -> hearth_gpu::Result<Self> {
        Ok(Self {
            slot: Arc::new(Mutex::new(Slot { buffer: Some(context.alloc_pinned_uninit(1)?), locked: Duration::ZERO })),
        })
    }

    /// How long the last growth of the buffer took: the driver locking its pages.
    /// Zero when the buffer did not grow.
    pub fn locked(&self) -> Duration {
        slot(&self.slot).locked
    }

    /// Copies the first `len` elements of `from` into page-locked memory, as one
    /// transfer, and returns them where they lie: readable until the [`PinnedSlice`]
    /// is dropped, when its buffer returns here for the next copy. A copy made while
    /// an earlier slice is still out takes a buffer of its own.
    pub fn receive(
        &self,
        context: &Arc<Context>,
        from: &DeviceBuffer<T>,
        len: usize,
    ) -> hearth_gpu::Result<PinnedSlice<T>> {
        let mut buffer = take(&self.slot, context, len)?;
        if let Err(error) = from.download_prefix_uninit(&mut buffer[..len]) {
            put_back(&self.slot, buffer);
            return Err(error);
        }
        Ok(PinnedSlice { buffer: ManuallyDrop::new(buffer), len, slot: Arc::clone(&self.slot) })
    }
}

impl<T: Copy> Staging<T> {
    /// Copies `data` into page-locked memory and from there into the start of `to`:
    /// the transfer to the device runs at the page-locked speed, and the buffer
    /// stays here for the next copy.
    pub fn upload_from(&self, context: &Arc<Context>, data: &[T], to: &DeviceBuffer<T>) -> hearth_gpu::Result<()> {
        let mut buffer = take(&self.slot, context, data.len())?;
        let room = &mut buffer[..data.len()];
        room.write_copy_of_slice(data);
        // SAFETY: every element of the prefix was written above.
        let copied = to.upload_prefix(unsafe { room.assume_init_mut() });
        put_back(&self.slot, buffer);
        copied
    }
}

impl Staging<u8> {
    /// Lays `parts` out in page-locked memory, each at its offset in a buffer of
    /// `total` bytes whose other bytes are `fill`, and uploads the whole into the
    /// start of `to`: a slab of files is written once on the host and crosses to the
    /// device at the page-locked speed. The parts are in order of their offsets.
    pub fn upload_parts(
        &self,
        context: &Arc<Context>,
        fill: u8,
        total: usize,
        parts: &[(&[u8], usize)],
        to: &DeviceBuffer<u8>,
    ) -> hearth_gpu::Result<()> {
        let mut buffer = take(&self.slot, context, total)?;
        let whole = &mut buffer[..total];
        // SAFETY: every byte is written below before any is read: the fill over the
        // whole, then every part over its range.
        let whole = unsafe { whole.assume_init_mut() };
        let mut end = 0;
        for &(part, at) in parts {
            whole[end..at].fill(fill);
            whole[at..at + part.len()].copy_from_slice(part);
            end = at + part.len();
        }
        whole[end..].fill(fill);
        let copied = to.upload_prefix(whole);
        put_back(&self.slot, buffer);
        copied
    }
}

/// The elements a [`Staging`] copied from the device, in the page-locked memory they
/// landed in.
pub struct PinnedSlice<T> {
    buffer: ManuallyDrop<PinnedBuffer<MaybeUninit<T>>>,
    len: usize,
    slot: Arc<Mutex<Slot<T>>>,
}

impl<T> Deref for PinnedSlice<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY: the copy wrote every element of the prefix.
        unsafe { self.buffer[..self.len].assume_init_ref() }
    }
}

impl<T> Drop for PinnedSlice<T> {
    fn drop(&mut self) {
        // SAFETY: the buffer is taken out once, here, and is not dropped again with
        // the slice.
        put_back(&self.slot, unsafe { ManuallyDrop::take(&mut self.buffer) });
    }
}

impl<T> std::fmt::Debug for PinnedSlice<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PinnedSlice<{} elements>", self.len)
    }
}

/// A page-locked array taken from a [`Staging`] and built up over a call: the device's
/// output is appended to it wave by wave, and it grows with what it holds. Released,
/// or dropped, its buffer returns to the staging, so that the next call finds its
/// pages locked; a released lease reads as empty.
pub struct Lease<T> {
    buffer: Option<ManuallyDrop<PinnedBuffer<MaybeUninit<T>>>>,
    /// The elements written so far, from the start.
    len: usize,
    slot: Arc<Mutex<Slot<T>>>,
}

impl<T> Lease<T> {
    /// An empty array with room for `capacity` elements.
    pub fn new(staging: &Staging<T>, context: &Arc<Context>, capacity: usize) -> hearth_gpu::Result<Self> {
        let buffer = take(&staging.slot, context, capacity)?;
        Ok(Self { buffer: Some(ManuallyDrop::new(buffer)), len: 0, slot: Arc::clone(&staging.slot) })
    }

    /// Returns the buffer to the staging and forgets every element.
    pub fn release(&mut self) {
        self.len = 0;
        if let Some(buffer) = self.buffer.take() {
            put_back(&self.slot, ManuallyDrop::into_inner(buffer));
        }
    }

    /// Forgets every element; the room stays.
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

/// A lease's buffer while a copy writes into it.
struct Room<T> {
    buffer: PinnedBuffer<MaybeUninit<T>>,
    written: usize,
}

impl<T: Copy> Lease<T> {
    /// Takes the buffer out with room for `capacity` elements in all, and returns it
    /// with the number of elements written in it: back from the staging when the
    /// lease was released, as it is when it has the room, and locked anew where it
    /// is too small, the elements written carried over.
    fn take_room(&mut self, context: &Arc<Context>, capacity: usize) -> hearth_gpu::Result<Room<T>> {
        let current = self.buffer.take().map(ManuallyDrop::into_inner);
        let written = self.len;
        let buffer = match current {
            Some(buffer) if buffer.len() >= capacity => buffer,
            Some(buffer) => {
                let mut grown = context.alloc_pinned_uninit::<T>(capacity.max(2 * buffer.len()))?;
                // SAFETY: the prefix was written, and is copied before the old buffer
                // goes.
                grown[..written].write_copy_of_slice(unsafe { buffer[..written].assume_init_ref() });
                grown
            }
            None => take(&self.slot, context, capacity)?,
        };
        Ok(Room { buffer, written })
    }

    /// Puts a buffer back with `written` elements in it.
    fn put_back(&mut self, room: Room<T>, written: usize) {
        self.buffer = Some(ManuallyDrop::new(room.buffer));
        self.len = written;
    }

    /// Room for `capacity` elements in all.
    pub fn reserve(&mut self, context: &Arc<Context>, capacity: usize) -> hearth_gpu::Result<()> {
        let room = self.take_room(context, capacity)?;
        self.put_back(room, self.len);
        Ok(())
    }

    /// Appends the first `len` elements of `from`, copied from the device into the
    /// page-locked memory directly.
    pub fn receive_append(
        &mut self,
        context: &Arc<Context>,
        from: &DeviceBuffer<T>,
        len: usize,
    ) -> hearth_gpu::Result<()> {
        let mut room = self.take_room(context, self.len + len)?;
        let copied = from.download_prefix_uninit(&mut room.buffer[room.written..room.written + len]);
        let written = room.written;
        self.put_back(room, written + if copied.is_ok() { len } else { 0 });
        copied
    }

    /// Appends a copy of `data`.
    pub fn extend_from_slice(&mut self, context: &Arc<Context>, data: &[T]) -> hearth_gpu::Result<()> {
        let mut room = self.take_room(context, self.len + data.len())?;
        room.buffer[room.written..room.written + data.len()].write_copy_of_slice(data);
        let written = room.written + data.len();
        self.put_back(room, written);
        Ok(())
    }
}

impl<T> Deref for Lease<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY: every element below `len` was written by a copy or a receive.
        self.buffer.as_ref().map_or(&[], |buffer| unsafe { buffer[..self.len].assume_init_ref() })
    }
}

impl<T> Drop for Lease<T> {
    fn drop(&mut self) {
        self.release();
    }
}

impl<T> std::fmt::Debug for Lease<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Lease<{} elements>", self.len)
    }
}

/// The slot, poisoned or not: it holds a buffer and a duration, nothing whose
/// invariants a panic between them could break.
fn slot<T>(slot: &Mutex<Slot<T>>) -> MutexGuard<'_, Slot<T>> {
    slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The slot's buffer with room for `len` elements: the one in it when it has the
/// room, else a new one twice the size, since a buffer that grew once usually grows
/// again and each growth locks new pages.
fn take<T>(
    slot: &Mutex<Slot<T>>,
    context: &Arc<Context>,
    len: usize,
) -> hearth_gpu::Result<PinnedBuffer<MaybeUninit<T>>> {
    let mut guard = self::slot(slot);
    if let Some(buffer) = guard.buffer.take_if(|buffer| buffer.len() >= len) {
        guard.locked = Duration::ZERO;
        return Ok(buffer);
    }
    let grown = len.max(2 * guard.buffer.as_ref().map_or(0, PinnedBuffer::len));
    // The old buffer goes before the new one is locked: the pages stay locked until
    // then, and two buffers' worth is more than the copy needs.
    guard.buffer = None;
    drop(guard);
    let started = Instant::now();
    let buffer = context.alloc_pinned_uninit(grown)?;
    self::slot(slot).locked = started.elapsed();
    Ok(buffer)
}

/// Puts a buffer back into the slot, which keeps it when it holds none; a second one
/// is let go.
fn put_back<T>(slot: &Mutex<Slot<T>>, buffer: PinnedBuffer<MaybeUninit<T>>) {
    let mut guard = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if guard.buffer.is_none() {
        guard.buffer = Some(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::{Lease, PinnedSlice, Staging};
    use std::sync::Arc;
    use std::time::Duration;

    fn context() -> Option<Arc<hearth_gpu::Context>> {
        match hearth_gpu::open_device(0) {
            Ok((context, _module)) => Some(context),
            Err(_) => {
                eprintln!("no CUDA device: the staging buffer was not exercised");
                None
            }
        }
    }

    /// Needs a device: where there is none, the test says so and returns.
    #[test]
    fn a_staging_buffer_grows_carries_copies_both_ways_and_takes_its_buffer_back() {
        let Some(context) = context() else { return };
        let device = context.alloc::<u32>(6).expect("device memory");
        let staging = Staging::new(&context).expect("one element");
        assert_eq!(staging.locked(), Duration::ZERO);
        device.upload(&[1, 2, 3, 4, 5, 6]).expect("an upload");
        assert!(staging.receive(&context, &device, 0).expect("no room").is_empty());
        let three: PinnedSlice<u32> = staging.receive(&context, &device, 3).expect("three elements");
        assert_eq!(&*three, &[1, 2, 3]);
        assert!(staging.locked() > Duration::ZERO, "a growth locks pages");
        // While `three` is out the slot holds nothing: a second copy locks a buffer
        // of its own, and leaves the first slice as it was.
        let again = staging.receive(&context, &device, 3).expect("three elements");
        assert_eq!(&*again, &[1, 2, 3]);
        assert!(staging.locked() > Duration::ZERO, "a copy beside a slice still out locks pages");
        drop(again);
        drop(three);
        let three = staging.receive(&context, &device, 3).expect("three elements");
        assert_eq!(staging.locked(), Duration::ZERO, "the buffer taken back needs no lock");
        drop(three);
        let six = staging.receive(&context, &device, 6).expect("six elements");
        assert_eq!(&*six, &[1, 2, 3, 4, 5, 6]);
        drop(six);
        let two = staging.receive(&context, &device, 2).expect("two elements");
        assert_eq!(&*two, &[1, 2]);
        drop(two);
        staging.upload_from(&context, &[7, 8, 10], &device).expect("an upload through the buffer");
        let mut read = [0u32; 3];
        device.download_prefix(&mut read).expect("a download");
        assert_eq!(read, [7, 8, 10]);
        let four = staging.receive(&context, &device, 4).expect("four elements");
        assert_eq!(&*four, &[7, 8, 10, 4]);
        assert_eq!(staging.locked(), Duration::ZERO, "four fit in six");
        drop(four);
        assert!(staging.receive(&context, &device, 7).is_err(), "beyond the device buffer");
    }

    /// Needs a device, as the test above.
    #[test]
    fn a_lease_appends_from_the_device_and_the_host_and_returns_to_its_staging() {
        let Some(context) = context() else { return };
        let device = context.alloc::<u32>(6).expect("device memory");
        device.upload(&[1, 2, 3, 4, 5, 6]).expect("an upload");
        let staging = Staging::new(&context).expect("one element");
        let mut outputs = Lease::new(&staging, &context, 4).expect("room for four");
        assert!(outputs.is_empty());
        outputs.receive_append(&context, &device, 3).expect("three from the device");
        assert_eq!(&*outputs, &[1, 2, 3]);
        outputs.extend_from_slice(&context, &[7, 8]).expect("two from the host");
        assert_eq!(&*outputs, &[1, 2, 3, 7, 8], "the room grew for them");
        assert!(outputs.receive_append(&context, &device, 7).is_err(), "beyond the device buffer");
        assert_eq!(outputs.len(), 5, "a failed copy appends nothing");
        outputs.receive_append(&context, &device, 6).expect("six from the device");
        assert_eq!(&*outputs, &[1, 2, 3, 7, 8, 1, 2, 3, 4, 5, 6]);
        outputs.release();
        assert!(outputs.is_empty(), "a released lease reads as empty");
        let back = staging.receive(&context, &device, 2).expect("two elements");
        assert_eq!(staging.locked(), Duration::ZERO, "the lease's buffer is back in the staging");
        drop(back);
        outputs.clear();
        outputs.receive_append(&context, &device, 2).expect("a released lease takes its buffer back");
        assert_eq!(&*outputs, &[1, 2]);
    }
}
