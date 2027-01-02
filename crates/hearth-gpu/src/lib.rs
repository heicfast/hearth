//! Checked CUDA driver bindings for Hearth (decision record
//! `docs/adr/0002-driver-api-bindings.md`).
//!
//! The driver library is loaded when [`Driver::new`] runs; no CUDA toolkit has to be
//! installed. Every call returns a [`Result`] whose error names the failing entry point
//! and the driver's error code. Types own the driver resources they wrap and release
//! them on drop, in the reverse order of acquisition.
//!
//! Every operation first makes the object's context current on the calling thread, as
//! the driver API requires. Objects are therefore `Send` and `Sync`, and a host program
//! may use one device from several threads; the driver orders the work.

#![forbid(unsafe_op_in_unsafe_fn)]

mod api;
mod error;

use std::ffi::{CStr, c_int};
use std::fmt;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use libloading::Library;

pub use error::{Error, Memory, MemoryInfo, Result};

/// Whether the embedded kernel counts its context operations (the device crate's
/// `count` feature): a host that reads the counts from a kernel that keeps none
/// reads zeros, and downloads them for nothing.
pub const COUNTED: bool = cfg!(hearth_counted);

/// PTX of the device crate, compiled by the build script for [`TARGET_SM`].
pub const DEVICE_PTX: &[u8] = include_bytes!(env!("HEARTH_DEVICE_PTX"));
/// PTX ISA version the embedded module declares, for example `7.0`. The driver must
/// support this version to link the module.
pub fn ptx_isa_version() -> Option<&'static str> {
    DEVICE_PTX.split(|byte| *byte == b'\n').find_map(|line| std::str::from_utf8(line.strip_prefix(b".version ")?).ok())
}

/// Architecture `DEVICE_PTX` was compiled for.
pub const TARGET_SM: &str = env!("HEARTH_DEVICE_SM");

/// Driver library soname on Linux x86-64.
const DRIVER_SONAME: &str = "libcuda.so.1";

/// `CU_LIMIT_STACK_SIZE`: the per-thread stack size, in bytes.
const LIMIT_STACK_SIZE: u32 = 0x00;

pub struct Driver {
    api: api::Api,
    _library: Library,
}

impl fmt::Debug for Driver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Driver").field("version", &self.version().map(|v| v.to_string())).finish()
    }
}

impl Driver {
    /// Loads the driver and initialises it.
    pub fn new() -> Result<Self> {
        Self::load(DRIVER_SONAME)
    }

    /// Loads the driver from `path`, which must name a `libcuda.so.1` build.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let library = unsafe { Library::new(path) }
            .map_err(|error| Error::LibraryUnavailable(format!("{}: {error}", path.display())))?;
        let api = api::Api::load(&library)?;
        let driver = Driver { api, _library: library };
        api.check("cuInit", api.init())?;
        Ok(driver)
    }

    /// Driver version in CUDA's `major * 1000 + minor * 10` encoding.
    pub fn version(&self) -> Result<u32> {
        let mut version: i32 = 0;
        self.api.check("cuDriverGetVersion", self.api.driver_get_version(&mut version))?;
        Ok(version as u32)
    }

    pub fn device_count(&self) -> Result<u32> {
        let mut count: i32 = 0;
        self.api.check("cuDeviceGetCount", self.api.device_get_count(&mut count))?;
        Ok(count as u32)
    }

    pub fn device(self: &Arc<Self>, ordinal: u32) -> Result<Device> {
        let mut raw: api::DeviceHandle = 0;
        self.api.check("cuDeviceGet", self.api.device_get(&mut raw, ordinal as i32))?;
        Ok(Device { driver: Arc::clone(self), ordinal, raw })
    }
}

pub struct Device {
    driver: Arc<Driver>,
    ordinal: u32,
    raw: api::DeviceHandle,
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("ordinal", &self.ordinal)
            .field("name", &self.name())
            .field("compute_capability", &self.compute_capability())
            .finish()
    }
}

impl Device {
    pub fn ordinal(&self) -> u32 {
        self.ordinal
    }

    pub fn driver(&self) -> &Arc<Driver> {
        &self.driver
    }

    pub fn name(&self) -> Result<String> {
        let mut buffer = [0u8; 128];
        self.driver.api.check(
            "cuDeviceGetName",
            self.driver.api.device_get_name(buffer.as_mut_ptr().cast(), buffer.len() as i32, self.raw),
        )?;
        let end = buffer.iter().position(|&b| b == 0).unwrap_or(buffer.len());
        String::from_utf8(buffer[..end].to_vec()).map_err(|_| Error::InvalidText)
    }

    /// The device's location on the PCI bus, as `0000:00:04.0`: the name that the
    /// driver's management tools, `nvidia-smi` among them, know a device by. The
    /// ordinal of a device is not that name: the two number the devices differently.
    pub fn pci_bus_id(&self) -> Result<String> {
        let mut buffer = [0u8; 32];
        self.driver.api.check(
            "cuDeviceGetPCIBusId",
            self.driver.api.device_get_pci_bus_id(buffer.as_mut_ptr().cast(), buffer.len() as i32, self.raw),
        )?;
        let end = buffer.iter().position(|&b| b == 0).unwrap_or(buffer.len());
        String::from_utf8(buffer[..end].to_vec()).map_err(|_| Error::InvalidText)
    }

    pub fn compute_capability(&self) -> Result<(u32, u32)> {
        Ok((
            self.attribute(api::DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            self.attribute(api::DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        ))
    }

    pub fn multiprocessors(&self) -> Result<u32> {
        self.attribute(api::DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    }

    pub fn max_threads_per_block(&self) -> Result<u32> {
        self.attribute(api::DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
    }

    fn attribute(&self, attribute: i32) -> Result<u32> {
        let mut value: i32 = 0;
        self.driver
            .api
            .check("cuDeviceGetAttribute", self.driver.api.device_get_attribute(&mut value, attribute, self.raw))?;
        Ok(value as u32)
    }

    /// Retains the device's primary context for this process.
    pub fn context(self: &Arc<Self>) -> Result<Context> {
        let mut raw: api::Handle = std::ptr::null_mut();
        self.driver.api.check("cuDevicePrimaryCtxRetain", self.driver.api.primary_ctx_retain(&mut raw, self.raw))?;
        Ok(Context { device: Arc::clone(self), raw })
    }
}

// The driver API is thread-safe: a handle may be used from any thread once its context
// is current there, which every method below arranges before making a call.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}
unsafe impl Send for Module {}
unsafe impl Sync for Module {}
unsafe impl Send for Function {}
unsafe impl Sync for Function {}
unsafe impl Send for Event {}
unsafe impl Sync for Event {}
unsafe impl<T: Send> Send for DeviceBuffer<T> {}
unsafe impl<T: Sync> Sync for DeviceBuffer<T> {}

pub struct Context {
    device: Arc<Device>,
    raw: api::Handle,
}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context").field("device", &self.device).finish()
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let api = &self.device.driver.api;
        let _ = api.ctx_set_current(self.raw);
        let _ = api.primary_ctx_release(self.device.raw);
    }
}

impl Context {
    fn api(&self) -> &api::Api {
        &self.device.driver.api
    }

    /// Makes this context current, runs `call`, and turns a failing code into an error
    /// that names `entry_point`.
    fn enter<T>(&self, entry_point: &'static str, call: impl FnOnce(&api::Api) -> (api::ResultCode, T)) -> Result<T> {
        let api = self.api();
        api.check("cuCtxSetCurrent", api.ctx_set_current(self.raw))?;
        let (code, value) = call(api);
        api.check(entry_point, code)?;
        Ok(value)
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    pub fn memory(&self) -> Result<MemoryInfo> {
        self.enter("cuMemGetInfo_v2", |api| {
            let (mut free, mut total) = (0usize, 0usize);
            (api.mem_get_info(&mut free, &mut total), MemoryInfo { free, total })
        })
    }

    /// Loads an image and links it for the context's device.
    ///
    /// ELF images pass to the driver unchanged. PTX is read as a NUL-terminated string,
    /// so a terminator is appended when the image lacks one; PTX with a NUL byte before
    /// its end is rejected rather than truncated.
    pub fn load_module(self: &Arc<Self>, image: &[u8]) -> Result<Module> {
        let image = driver_image(image)?;
        let raw = self.enter("cuModuleLoadDataEx", |api| {
            let mut raw: api::Handle = std::ptr::null_mut();
            (api.module_load_data(&mut raw, image.as_ptr().cast()), raw)
        })?;
        Ok(Module { context: Arc::clone(self), raw })
    }

    pub fn alloc<T>(self: &Arc<Self>, count: usize) -> Result<DeviceBuffer<T>> {
        let bytes = DeviceBuffer::<T>::byte_len(count)?;
        let address = self.enter("cuMemAlloc_v2", |api| {
            let mut address: api::DevicePtr = 0;
            (api.mem_alloc(&mut address, bytes), address)
        });
        let address = match address {
            Ok(address) => address,
            Err(Error::Driver { call, code, name }) => {
                // The size asked for and what the device had left: a refusal is a
                // measurement, and the error carries it.
                let memory = self.memory().map(crate::error::Memory::Found).unwrap_or(crate::error::Memory::Unknown);
                return Err(Error::Allocation { call, code, name, bytes, memory });
            }
            Err(found) => return Err(found),
        };
        Ok(DeviceBuffer { context: Arc::clone(self), address, count, _element: PhantomData })
    }

    /// Locks `count` elements of `T` in host memory through the driver, and returns
    /// where they lie. The driver's page-locked memory begins at a page boundary; a
    /// type the platform aligns beyond that cannot lie in it, and is refused, the
    /// memory freed.
    fn lock<T>(self: &Arc<Self>, count: usize) -> Result<*mut T> {
        let bytes = byte_len::<T>(count)?;
        let address = self.enter("cuMemAllocHost_v2", |api| {
            let mut address: *mut std::ffi::c_void = std::ptr::null_mut();
            (api.mem_alloc_host(&mut address, bytes), address)
        })?;
        let address = address.cast::<T>();
        let required = std::mem::align_of::<T>();
        if !(address as usize).is_multiple_of(required) {
            self.enter("cuMemFreeHost", |api| (api.mem_free_host(address.cast()), ()))?;
            return Err(Error::Alignment { required });
        }
        Ok(address)
    }

    /// Allocates `count` elements of page-locked host memory, each set to `initial`:
    /// the whole buffer is a valid slice of `T` from the start.
    pub fn alloc_pinned<T: Copy>(self: &Arc<Self>, count: usize, initial: T) -> Result<PinnedBuffer<T>> {
        let address = self.lock::<T>(count)?;
        // The memory is as the driver left it: every element is written before any
        // is read.
        for at in 0..count {
            // SAFETY: `at` is within the allocation, and the slots do not overlap.
            unsafe { address.add(at).write(initial) };
        }
        Ok(PinnedBuffer { context: Arc::clone(self), address, count, _element: PhantomData })
    }

    /// Allocates `count` elements of page-locked host memory uninitialised: the
    /// landing space of a copy from the device, which writes every element it then
    /// exposes. Nothing is written at the allocation, which for a large buffer is
    /// what [`Self::alloc_pinned`] spends on top of the lock.
    pub fn alloc_pinned_uninit<T>(self: &Arc<Self>, count: usize) -> Result<PinnedBuffer<MaybeUninit<T>>> {
        let address = self.lock::<T>(count)?;
        Ok(PinnedBuffer { context: Arc::clone(self), address: address.cast(), count, _element: PhantomData })
    }

    pub fn synchronize(&self) -> Result<()> {
        self.enter("cuCtxSynchronize", |api| (api.ctx_synchronize(), ()))
    }

    /// The stack each thread of a kernel may use for calls, in bytes. The driver's
    /// default is small: a kernel whose functions call one another sets it to what
    /// its call depth needs.
    pub fn stack_size(&self) -> Result<usize> {
        self.enter("cuCtxGetLimit", |api| {
            let mut bytes = 0usize;
            (api.ctx_get_limit(&mut bytes, LIMIT_STACK_SIZE), bytes)
        })
    }

    /// Sets the per-thread stack for calls, in bytes.
    pub fn set_stack_size(&self, bytes: usize) -> Result<()> {
        self.enter("cuCtxSetLimit", |api| (api.ctx_set_limit(LIMIT_STACK_SIZE, bytes), ()))
    }

    /// The most stack a thread may have on this device up to `up_to` bytes, which is
    /// asked for first: a device that gives it has given all the kernel asked. The
    /// driver tells a smaller maximum in no other way than by refusing a request, with
    /// `CUDA_ERROR_INVALID_VALUE` or, for a request it cannot back with memory, with
    /// `CUDA_ERROR_OUT_OF_MEMORY`; when `up_to` is refused, the largest size taken is
    /// found between the context's limit and it. A refusal is the measurement; any
    /// other failure is returned. The context's limit is left at the largest size
    /// taken. Nothing above `up_to` is ever asked for: the driver keeps the room a
    /// larger limit takes, and the allocations after it fail.
    pub fn largest_stack_size(&self, up_to: usize) -> Result<usize> {
        const INVALID_VALUE: i32 = 1;
        const OUT_OF_MEMORY: i32 = 2;
        let refused = |error: &Error| matches!(error, Error::Driver { code: INVALID_VALUE | OUT_OF_MEMORY, .. });
        let mut taken = self.stack_size()?.max(1024);
        if taken >= up_to {
            return Ok(taken);
        }
        match self.set_stack_size(up_to) {
            Ok(()) => return Ok(up_to),
            Err(error) if refused(&error) => {}
            Err(error) => return Err(error),
        }
        let mut refused_at = up_to;
        while refused_at - taken > 1 {
            let middle = (taken + refused_at) / 2;
            match self.set_stack_size(middle) {
                Ok(()) => taken = middle,
                Err(error) if refused(&error) => refused_at = middle,
                Err(error) => return Err(error),
            }
        }
        self.set_stack_size(taken)?;
        Ok(taken)
    }

    /// The limit of a thread's stack the context takes for work that keeps `keep`
    /// bytes of the device's memory for its own allocations: at most `up_to`. The
    /// driver keeps the room for the stack across every thread the device holds at
    /// once — half a megabyte a thread is twenty gigabytes on a T4 — and takes the room
    /// as the limit is set, so the allocations after a larger limit find none. The room
    /// is measured rather than supposed: a small limit is set, the free memory is read
    /// before and after it, and the limit is what leaves `keep` bytes, to a kilobyte
    /// below. A driver that takes no room at the setting leaves the limit `up_to`.
    pub fn stack_limit(self: &Arc<Self>, up_to: usize, keep: usize) -> Result<usize> {
        const PROBE: usize = 16 * 1024;
        const KILOBYTE: usize = 1024;
        let free = self.memory()?.free;
        self.set_stack_size(PROBE)?;
        let taken = free.saturating_sub(self.memory()?.free);
        let limit = if taken == 0 {
            up_to
        } else {
            let room = free.saturating_sub(keep) as u128;
            (room * PROBE as u128 / taken as u128) as usize
        };
        let limit = limit.min(up_to).max(KILOBYTE) & !(KILOBYTE - 1);
        self.set_stack_size(limit)?;
        self.stack_size()
    }

    /// Records an event, runs `work`, records a second event and returns the driver's
    /// elapsed time between them together with the result of `work`.
    pub fn time<T>(self: &Arc<Self>, work: impl FnOnce() -> Result<T>) -> Result<Timed<T>> {
        let start = self.event()?;
        let end = self.event()?;
        start.record()?;
        let value = work()?;
        end.record()?;
        end.synchronize()?;
        Ok(Timed { value, elapsed: end.elapsed_since(&start)? })
    }

    pub fn event(self: &Arc<Self>) -> Result<Event> {
        let raw = self.enter("cuEventCreate", |api| {
            let mut raw: api::Handle = std::ptr::null_mut();
            (api.event_create(&mut raw), raw)
        })?;
        Ok(Event { context: Arc::clone(self), raw })
    }
}

pub struct Timed<T> {
    pub value: T,
    pub elapsed: Duration,
}

pub struct Event {
    context: Arc<Context>,
    raw: api::Handle,
}

impl Drop for Event {
    fn drop(&mut self) {
        let _ = self.context.enter("cuEventDestroy_v2", |api| (api.event_destroy(self.raw), ()));
    }
}

impl Event {
    pub fn record(&self) -> Result<()> {
        self.context.enter("cuEventRecord", |api| (api.event_record(self.raw), ()))
    }

    pub fn synchronize(&self) -> Result<()> {
        self.context.enter("cuEventSynchronize", |api| (api.event_synchronize(self.raw), ()))
    }

    pub fn elapsed_since(&self, earlier: &Event) -> Result<Duration> {
        let ms = self.context.enter("cuEventElapsedTime", |api| {
            let mut ms: f32 = 0.0;
            (api.event_elapsed_time(&mut ms, earlier.raw, self.raw), ms)
        })?;
        Ok(Duration::from_secs_f32(ms * 1e-3))
    }
}

pub struct Module {
    context: Arc<Context>,
    raw: api::Handle,
}

impl Drop for Module {
    fn drop(&mut self) {
        let _ = self.context.enter("cuModuleUnload", |api| (api.module_unload(self.raw), ()));
    }
}

impl Module {
    pub fn context(&self) -> &Arc<Context> {
        &self.context
    }

    /// Resolves the kernel with `name`, or reports that the module lacks it.
    pub fn function(self: &Arc<Self>, name: &CStr) -> Result<Function> {
        let raw = self.context.enter("cuModuleGetFunction", |api| {
            let mut raw: api::Handle = std::ptr::null_mut();
            let found = api.module_get_function(&mut raw, self.raw, name.as_ptr()) == api::SUCCESS;
            (api::SUCCESS, if found { raw } else { std::ptr::null_mut() })
        })?;
        if raw.is_null() {
            return Err(Error::MissingKernel(name.to_string_lossy().into_owned()));
        }
        Ok(Function { module: Arc::clone(self), raw })
    }
}

pub struct Function {
    module: Arc<Module>,
    raw: api::Handle,
}

/// What a compiled kernel needs of a multiprocessor for one of its threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resources {
    /// Registers per thread.
    pub registers: u32,
    /// Local memory per thread: fixed-size arrays that did not fit in registers,
    /// and the stack of its calls.
    pub local_bytes: usize,
    /// Static shared memory per block.
    pub shared_bytes: usize,
    /// The largest block the kernel may be launched with.
    pub max_threads_per_block: u32,
}

impl Function {
    /// One integer attribute of the kernel, as the driver reports it.
    fn attribute(&self, attribute: c_int) -> Result<i32> {
        self.module.context.enter("cuFuncGetAttribute", |api| {
            let mut value: c_int = 0;
            (api.func_get_attribute(&mut value, attribute, self.raw), value)
        })
    }

    /// An attribute that counts something: negative values are an error.
    fn count(&self, attribute: c_int, what: &'static str) -> Result<usize> {
        let value = self.attribute(attribute)?;
        if value < 0 {
            return Err(Error::NegativeAttribute { call: "cuFuncGetAttribute", what, value });
        }
        Ok(value as usize)
    }

    /// The kernel's registers, local memory, shared memory and largest block.
    pub fn resources(&self) -> Result<Resources> {
        let registers = self.count(api::FUNC_ATTRIBUTE_NUM_REGS, "register count")? as u32;
        let local_bytes = self.count(api::FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, "local memory size")?;
        let shared_bytes = self.count(api::FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, "shared memory size")?;
        let max_threads_per_block = self.count(api::FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, "thread count")? as u32;
        Ok(Resources { registers, local_bytes, shared_bytes, max_threads_per_block })
    }

    /// How many blocks of `block` threads with `shared_bytes` more of shared memory
    /// the device can keep resident on one multiprocessor at once.
    pub fn max_blocks_per_multiprocessor(&self, block: u32, shared_bytes: usize) -> Result<u32> {
        let block = c_int::try_from(block).map_err(|_| Error::SizeOverflow { requested: u128::from(block) })?;
        let blocks = self.module.context.enter("cuOccupancyMaxActiveBlocksPerMultiprocessor", |api| {
            let mut blocks: c_int = 0;
            (api.occupancy_max_active_blocks_per_multiprocessor(&mut blocks, self.raw, block, shared_bytes), blocks)
        })?;
        u32::try_from(blocks).map_err(|_| Error::NegativeAttribute {
            call: "cuOccupancyMaxActiveBlocksPerMultiprocessor",
            what: "block count",
            value: blocks,
        })
    }

    /// Launches the kernel with a one-dimensional grid and block and one by-value
    /// parameter.
    ///
    /// # Safety
    ///
    /// `param` must have the layout the kernel expects as its single parameter, and the
    /// memory the kernel accesses must stay alive until the context is synchronised.
    pub unsafe fn launch<T: Copy>(&self, grid: u32, block: u32, shared_bytes: u32, param: &T) -> Result<()> {
        let mut params = [param as *const T as api::Handle];
        self.module.context.enter("cuLaunchKernel", |api| {
            (api.launch_kernel(self.raw, grid, block, shared_bytes, params.as_mut_ptr()), ())
        })
    }
}

pub struct DeviceBuffer<T> {
    context: Arc<Context>,
    address: api::DevicePtr,
    count: usize,
    _element: PhantomData<T>,
}

impl<T> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        let _ = self.context.enter("cuMemFree_v2", |api| (api.mem_free(self.address), ()));
    }
}

impl<T> DeviceBuffer<T> {
    fn byte_len(count: usize) -> Result<usize> {
        byte_len::<T>(count)
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn device_ptr(&self) -> usize {
        self.address
    }

    pub fn as_ptr(&self) -> *mut T {
        self.address as *mut T
    }

    /// Copies `data`, which must be exactly as long as the buffer.
    pub fn upload(&self, data: &[T]) -> Result<()> {
        if data.len() != self.count {
            return Err(Error::SizeMismatch { expected: self.count, actual: data.len() });
        }
        self.upload_prefix(data)
    }

    /// Copies `data` into the start of the buffer, which must be at least as long.
    pub fn upload_prefix(&self, data: &[T]) -> Result<()> {
        if data.len() > self.count {
            return Err(Error::SizeMismatch { expected: self.count, actual: data.len() });
        }
        self.enter_copy("cuMemcpyHtoD_v2", |api| {
            api.memcpy_htod(self.address, data.as_ptr().cast(), std::mem::size_of_val(data))
        })
    }

    /// Copies the whole buffer to `out`. The lengths must match.
    pub fn download(&self, out: &mut [T]) -> Result<()> {
        self.check_len(out.len())?;
        self.download_prefix(out)
    }

    /// Copies the first `out.len()` elements of the buffer to `out`.
    pub fn download_prefix(&self, out: &mut [T]) -> Result<()> {
        if out.len() > self.count {
            return Err(Error::SizeMismatch { expected: self.count, actual: out.len() });
        }
        self.enter_copy("cuMemcpyDtoH_v2", |api| {
            api.memcpy_dtoh(out.as_mut_ptr().cast(), self.address, std::mem::size_of_val(out))
        })
    }

    /// Copies the first `out.len()` elements of the buffer to `out`, which may be
    /// uninitialised: the copy writes every element of it.
    pub fn download_prefix_uninit(&self, out: &mut [MaybeUninit<T>]) -> Result<()> {
        if out.len() > self.count {
            return Err(Error::SizeMismatch { expected: self.count, actual: out.len() });
        }
        self.enter_copy("cuMemcpyDtoH_v2", |api| {
            api.memcpy_dtoh(out.as_mut_ptr().cast(), self.address, std::mem::size_of_val(out))
        })
    }

    /// Copies the elements from `offset` to `offset + out.len()` of the buffer to `out`.
    pub fn download_prefix_at(&self, out: &mut [T], offset: usize) -> Result<()> {
        if offset.saturating_add(out.len()) > self.count {
            return Err(Error::SizeMismatch { expected: self.count, actual: offset.saturating_add(out.len()) });
        }
        let address = self.address + std::mem::size_of::<T>() * offset;
        self.enter_copy("cuMemcpyDtoH_v2", |api| {
            api.memcpy_dtoh(out.as_mut_ptr().cast(), address, std::mem::size_of_val(out))
        })
    }

    pub fn fill_zero(&self) -> Result<()> {
        let bytes = Self::byte_len(self.count)?;
        self.context.enter("cuMemsetD8_v2", |api| (api.memset_d8(self.address, 0, bytes), ()))
    }

    fn check_len(&self, actual: usize) -> Result<()> {
        if actual != self.count {
            return Err(Error::SizeMismatch { expected: self.count, actual });
        }
        Ok(())
    }

    fn enter_copy(&self, entry_point: &'static str, call: impl FnOnce(&api::Api) -> api::ResultCode) -> Result<()> {
        self.context.enter(entry_point, |api| (call(api), ()))
    }
}

/// Bytes that `count` elements of `T` occupy: never zero, since the driver allocates
/// nothing for an empty request and an empty buffer could not be told from one whose
/// allocation failed.
fn byte_len<T>(count: usize) -> Result<usize> {
    let bytes = (count as u128) * (std::mem::size_of::<T>() as u128);
    let bytes = usize::try_from(bytes).map_err(|_| Error::SizeOverflow { requested: bytes })?;
    if bytes == 0 {
        return Err(Error::SizeOverflow { requested: 0 });
    }
    Ok(bytes)
}

/// Host memory the device copies to and from directly.
///
/// A copy that touches ordinary host memory is staged by the driver: it moves the data
/// through page-locked buffers of its own, a piece at a time, before or after the
/// transfer. A copy that touches page-locked memory is the transfer. The lock costs:
/// the pages leave the host's control until the buffer is dropped, so a buffer is made
/// for data that crosses the bus often, and kept, rather than for every host array.
///
/// [`Context::alloc_pinned`] sets every element to a value the caller names, so that
/// the whole buffer is a valid slice of `T` from the start;
/// [`Context::alloc_pinned_uninit`] leaves the elements to a copy from the device, and
/// gives the buffer as one of [`MaybeUninit`].
pub struct PinnedBuffer<T> {
    context: Arc<Context>,
    address: *mut T,
    count: usize,
    _element: PhantomData<T>,
}

// As for `DeviceBuffer`: the driver API admits a handle from any thread once the
// context is current there, which every method arranges.
unsafe impl<T: Send> Send for PinnedBuffer<T> {}
unsafe impl<T: Sync> Sync for PinnedBuffer<T> {}

impl<T> Drop for PinnedBuffer<T> {
    fn drop(&mut self) {
        let _ = self.context.enter("cuMemFreeHost", |api| (api.mem_free_host(self.address.cast()), ()));
    }
}

impl<T> PinnedBuffer<T> {
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn as_ptr(&self) -> *const T {
        self.address
    }
}

impl<T> std::ops::Deref for PinnedBuffer<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // The buffer's constructors make every element valid: written at the
        // allocation, or `MaybeUninit`. The memory is the buffer's until the driver
        // frees it, after the last use of this slice.
        unsafe { std::slice::from_raw_parts(self.address, self.count) }
    }
}

impl<T> std::ops::DerefMut for PinnedBuffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // As for `Deref`: the slice is exclusive because the borrow of the buffer is.
        unsafe { std::slice::from_raw_parts_mut(self.address, self.count) }
    }
}

impl<T> fmt::Debug for PinnedBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PinnedBuffer<{} elements of {} bytes>", self.count, std::mem::size_of::<T>())
    }
}

/// Opens `ordinal`, retains its primary context and loads the embedded device module.
pub fn open_device(ordinal: u32) -> Result<(Arc<Context>, Arc<Module>)> {
    open_device_with_image(ordinal, DEVICE_PTX)
}

/// Opens device `ordinal` as [`open_device`] does, loading `image` in place of
/// [`DEVICE_PTX`]: an ELF image, or PTX.
pub fn open_device_with_image(ordinal: u32, image: &[u8]) -> Result<(Arc<Context>, Arc<Module>)> {
    let driver = Arc::new(Driver::new()?);
    if ordinal >= driver.device_count()? {
        return Err(Error::NoDevice);
    }
    let device = Arc::new(driver.device(ordinal)?);
    let context = Arc::new(device.context()?);
    let module = Arc::new(context.load_module(image)?);
    Ok((context, module))
}

/// Assembles `ptx` for architecture `sm`, such as [`TARGET_SM`], with the CUDA
/// assembler at `ptxas`, and returns the ELF image. A thread of the result then holds
/// at most `max_registers` registers, when that is not zero: the rest of its values
/// live in local memory, and more of the kernel's threads share a multiprocessor.
pub fn assemble(ptx: &[u8], sm: &str, max_registers: u32, ptxas: &Path) -> Result<Vec<u8>> {
    let dir = std::env::temp_dir().join(format!("hearth-assemble-{}-{}", std::process::id(), max_registers));
    std::fs::create_dir_all(&dir)
        .map_err(|error| Error::Assembler { call: "create_dir_all", message: error.to_string() })?;
    let (source, image) = (dir.join("hearth_device.ptx"), dir.join("hearth_device.cubin"));
    std::fs::write(&source, ptx).map_err(|error| Error::Assembler { call: "write", message: error.to_string() })?;
    let mut command = Command::new(ptxas);
    command.args(["-arch", sm, "-o"]).arg(&image).arg(&source);
    if max_registers > 0 {
        command.arg(format!("-maxrregcount={max_registers}"));
    }
    let output = command.output().map_err(|error| Error::Assembler { call: "ptxas", message: error.to_string() })?;
    let assembled = std::fs::read(&image).map_err(|error| Error::Assembler {
        call: "read",
        message: format!("{error}; ptxas said: {}", String::from_utf8_lossy(&output.stderr)),
    });
    let _ = std::fs::remove_dir_all(&dir);
    assembled
}

const ELF_MAGIC: &[u8; 4] = b"\x7fELF";

/// Brings a module image into the form the driver reads.
fn driver_image(image: &[u8]) -> Result<std::borrow::Cow<'_, [u8]>> {
    if image.starts_with(ELF_MAGIC) {
        return Ok(std::borrow::Cow::Borrowed(image));
    }
    if image.last() == Some(&0) {
        return Ok(std::borrow::Cow::Borrowed(image));
    }
    if image.contains(&0) {
        return Err(Error::EmbeddedNul);
    }
    let mut terminated = Vec::with_capacity(image.len() + 1);
    terminated.extend_from_slice(image);
    terminated.push(0);
    Ok(std::borrow::Cow::Owned(terminated))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_module_embeds_all_lexer_kernels() {
        for kernel in [
            "hearth_lex_scan_chunks",
            "hearth_lex_scan_blocks",
            "hearth_lex_safe_points",
            "hearth_lex_count_tokens",
            "hearth_lex_scan_counts",
            "hearth_lex_emit_tokens",
        ] {
            assert!(DEVICE_PTX.windows(kernel.len()).any(|w| w == kernel.as_bytes()), "missing {kernel}");
        }
    }

    #[test]
    fn zero_length_buffers_are_rejected() {
        assert!(DeviceBuffer::<u8>::byte_len(0).is_err());
        assert_eq!(DeviceBuffer::<u8>::byte_len(7).unwrap(), 7);
        assert_eq!(DeviceBuffer::<u64>::byte_len(7).unwrap(), 56);
    }
    #[test]
    fn ptx_text_is_terminated_for_the_driver() {
        let image = driver_image(b"\t.visible .entry f() { ret; }\n").expect("plain PTX");
        assert!(image.ends_with(b"\n\0"));
        assert_eq!(&image[..image.len() - 1], b"\t.visible .entry f() { ret; }\n");

        let terminated = b"ret;\0";
        assert!(matches!(driver_image(terminated), Ok(std::borrow::Cow::Borrowed(b"ret;\0"))));
    }

    #[test]
    fn ptx_with_an_interior_nul_is_rejected_and_elf_passes_through() {
        assert!(matches!(driver_image(b"ret;\0garbage"), Err(Error::EmbeddedNul)));
        let elf = b"\x7fELF\0\0\0\0";
        assert!(matches!(driver_image(elf), Ok(std::borrow::Cow::Borrowed(image)) if image == elf));
    }

    /// Page-locked memory in both directions, as the lexer's tokens and the
    /// expansion's outputs cross. Needs a device: where there is none, the test says
    /// so and returns, and any other failure of the device is the test's.
    #[test]
    fn pinned_memory_carries_a_copy_each_way() {
        let (context, _module) = match open_device(0) {
            Ok(opened) => opened,
            Err(Error::NoDevice | Error::LibraryUnavailable(_)) => {
                eprintln!("no CUDA device: page-locked memory was not exercised");
                return;
            }
            Err(error) => panic!("the device did not open: {error}"),
        };
        let pattern: Vec<u32> = (0..100_000u32).map(|at| at.wrapping_mul(2_654_435_761)).collect();
        let mut host = context.alloc_pinned(pattern.len(), 0u32).expect("page-locked memory");
        assert!(host.iter().all(|&value| value == 0));
        let device = context.alloc::<u32>(pattern.len()).expect("device memory");
        host.copy_from_slice(&pattern);
        device.upload(&host).expect("a copy out of page-locked memory");
        host.fill(0);
        device.download(&mut host).expect("a copy into page-locked memory");
        assert_eq!(&*host, &pattern[..]);
        assert!(matches!(context.alloc_pinned::<u32>(0, 0), Err(Error::SizeOverflow { requested: 0 })));
    }
}
