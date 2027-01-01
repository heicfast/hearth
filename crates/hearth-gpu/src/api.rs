//! Raw CUDA driver API surface used by Hearth. Declarations follow the CUDA driver
//! ABI for x86-64 Linux: handles are opaque pointers, `CUresult` is a 32-bit unsigned
//! value, and `CUdeviceptr` is an address-sized integer.
//!
//! Each entry point is a safe method on [`Api`] that wraps exactly one driver call.
//! Pointer arguments must still be valid for the call they are used in; that is the
//! responsibility of the caller in `crate`.

use std::ffi::{c_char, c_int, c_uint, c_void};

use libloading::Library;

use crate::error::{Error, Result};

pub type ResultCode = c_uint;
pub const SUCCESS: ResultCode = 0;
pub type DeviceHandle = c_int;
pub type DevicePtr = usize;
pub type Handle = *mut c_void;

#[derive(Clone, Copy)]
pub struct Api {
    init: unsafe extern "C" fn(c_uint) -> ResultCode,
    driver_get_version: unsafe extern "C" fn(*mut c_int) -> ResultCode,
    device_get_count: unsafe extern "C" fn(*mut c_int) -> ResultCode,
    device_get: unsafe extern "C" fn(*mut DeviceHandle, c_int) -> ResultCode,
    device_get_name: unsafe extern "C" fn(*mut c_char, c_int, DeviceHandle) -> ResultCode,
    device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, DeviceHandle) -> ResultCode,
    device_get_pci_bus_id: unsafe extern "C" fn(*mut c_char, c_int, DeviceHandle) -> ResultCode,
    primary_ctx_retain: unsafe extern "C" fn(*mut Handle, DeviceHandle) -> ResultCode,
    primary_ctx_release: unsafe extern "C" fn(DeviceHandle) -> ResultCode,
    ctx_set_current: unsafe extern "C" fn(Handle) -> ResultCode,
    ctx_synchronize: unsafe extern "C" fn() -> ResultCode,
    ctx_set_limit: unsafe extern "C" fn(c_uint, usize) -> ResultCode,
    ctx_get_limit: unsafe extern "C" fn(*mut usize, c_uint) -> ResultCode,
    module_load_data:
        unsafe extern "C" fn(*mut Handle, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> ResultCode,
    module_unload: unsafe extern "C" fn(Handle) -> ResultCode,
    module_get_function: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> ResultCode,
    func_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, Handle) -> ResultCode,
    occupancy_max_active_blocks_per_multiprocessor:
        unsafe extern "C" fn(*mut c_int, Handle, c_int, usize) -> ResultCode,
    mem_alloc: unsafe extern "C" fn(*mut DevicePtr, usize) -> ResultCode,
    mem_free: unsafe extern "C" fn(DevicePtr) -> ResultCode,
    mem_alloc_host: unsafe extern "C" fn(*mut *mut c_void, usize) -> ResultCode,
    mem_free_host: unsafe extern "C" fn(*mut c_void) -> ResultCode,
    memcpy_htod: unsafe extern "C" fn(DevicePtr, *const c_void, usize) -> ResultCode,
    memcpy_dtoh: unsafe extern "C" fn(*mut c_void, DevicePtr, usize) -> ResultCode,
    memset_d8: unsafe extern "C" fn(DevicePtr, u8, usize) -> ResultCode,
    mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> ResultCode,
    launch_kernel: unsafe extern "C" fn(
        Handle,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        Handle,
        *mut Handle,
        *mut Handle,
    ) -> ResultCode,
    event_create: unsafe extern "C" fn(*mut Handle, c_uint) -> ResultCode,
    event_record: unsafe extern "C" fn(Handle, Handle) -> ResultCode,
    event_synchronize: unsafe extern "C" fn(Handle) -> ResultCode,
    event_elapsed_time: unsafe extern "C" fn(*mut f32, Handle, Handle) -> ResultCode,
    event_destroy: unsafe extern "C" fn(Handle) -> ResultCode,
    get_error_name: unsafe extern "C" fn(ResultCode, *mut *const c_char) -> ResultCode,
}

macro_rules! load {
    ($library:ident [$($field:ident = $symbol:literal),* $(,)?]) => {
        Ok(Api {
            $($field: {
                let symbol = unsafe { $library.get($symbol) }
                    .map_err(|_| Error::MissingSymbol(stringify!($field)))?;
                *symbol
            },)*
        })
    };
}

/// Method wrappers. Each one performs the single driver call it is named after.
macro_rules! wrap {
    ($($(#[$meta:meta])* $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $field:ident;)*) => {
        impl Api {
            $(
                $(#[$meta])*
                pub fn $name(&self, $($arg: $ty),*) -> $ret {
                    unsafe { (self.$field)($($arg),*) }
                }
            )*
        }
    };
}

/// `CUdevice_attribute` values.
pub const DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

pub const FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
pub const FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
pub const FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
pub const FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;

wrap! {
    driver_get_version(version: *mut c_int) -> ResultCode = driver_get_version;
    device_get_count(count: *mut c_int) -> ResultCode = device_get_count;
    device_get(device: *mut DeviceHandle, ordinal: c_int) -> ResultCode = device_get;
    device_get_name(name: *mut c_char, len: c_int, device: DeviceHandle) -> ResultCode = device_get_name;
    device_get_attribute(value: *mut c_int, attribute: c_int, device: DeviceHandle) -> ResultCode = device_get_attribute;
    device_get_pci_bus_id(bus_id: *mut c_char, len: c_int, device: DeviceHandle) -> ResultCode = device_get_pci_bus_id;
    primary_ctx_retain(context: *mut Handle, device: DeviceHandle) -> ResultCode = primary_ctx_retain;
    primary_ctx_release(device: DeviceHandle) -> ResultCode = primary_ctx_release;
    ctx_set_current(context: Handle) -> ResultCode = ctx_set_current;
    ctx_synchronize() -> ResultCode = ctx_synchronize;
    ctx_set_limit(limit: c_uint, bytes: usize) -> ResultCode = ctx_set_limit;
    ctx_get_limit(bytes: *mut usize, limit: c_uint) -> ResultCode = ctx_get_limit;
    module_unload(module: Handle) -> ResultCode = module_unload;
    module_get_function(function: *mut Handle, module: Handle, name: *const c_char) -> ResultCode = module_get_function;
    func_get_attribute(value: *mut c_int, attribute: c_int, function: Handle) -> ResultCode = func_get_attribute;
    occupancy_max_active_blocks_per_multiprocessor(blocks: *mut c_int, function: Handle, block: c_int, shared_bytes: usize) -> ResultCode = occupancy_max_active_blocks_per_multiprocessor;
    mem_alloc(address: *mut DevicePtr, bytes: usize) -> ResultCode = mem_alloc;
    mem_free(address: DevicePtr) -> ResultCode = mem_free;
    mem_alloc_host(address: *mut *mut c_void, bytes: usize) -> ResultCode = mem_alloc_host;
    mem_free_host(address: *mut c_void) -> ResultCode = mem_free_host;
    memcpy_htod(dst: DevicePtr, src: *const c_void, bytes: usize) -> ResultCode = memcpy_htod;
    memcpy_dtoh(dst: *mut c_void, src: DevicePtr, bytes: usize) -> ResultCode = memcpy_dtoh;
    memset_d8(dst: DevicePtr, value: u8, bytes: usize) -> ResultCode = memset_d8;
    mem_get_info(free: *mut usize, total: *mut usize) -> ResultCode = mem_get_info;
    event_synchronize(event: Handle) -> ResultCode = event_synchronize;
    event_elapsed_time(ms: *mut f32, start: Handle, end: Handle) -> ResultCode = event_elapsed_time;
    event_destroy(event: Handle) -> ResultCode = event_destroy;
}

impl Api {
    /// Loads a module from a PTX or cubin image, with the driver's default options
    /// for compiling the PTX.
    pub fn module_load_data(&self, module: *mut Handle, image: *const c_void) -> ResultCode {
        unsafe { (self.module_load_data)(module, image, 0, std::ptr::null_mut(), std::ptr::null_mut()) }
    }

    /// Creates a timing event on the null stream's timeline.
    pub fn event_create(&self, event: *mut Handle) -> ResultCode {
        unsafe { (self.event_create)(event, 0) }
    }

    /// Records `event` on the null stream.
    pub fn event_record(&self, event: Handle) -> ResultCode {
        unsafe { (self.event_record)(event, std::ptr::null_mut()) }
    }

    pub fn load(library: &Library) -> Result<Self> {
        load!(library [
            init = b"cuInit\0",
            driver_get_version = b"cuDriverGetVersion\0",
            device_get_count = b"cuDeviceGetCount\0",
            device_get = b"cuDeviceGet\0",
            device_get_name = b"cuDeviceGetName\0",
            device_get_attribute = b"cuDeviceGetAttribute\0",
            device_get_pci_bus_id = b"cuDeviceGetPCIBusId\0",
            primary_ctx_retain = b"cuDevicePrimaryCtxRetain\0",
            primary_ctx_release = b"cuDevicePrimaryCtxRelease_v2\0",
            ctx_set_current = b"cuCtxSetCurrent\0",
            ctx_synchronize = b"cuCtxSynchronize\0",
            ctx_set_limit = b"cuCtxSetLimit\0",
            ctx_get_limit = b"cuCtxGetLimit\0",
            module_load_data = b"cuModuleLoadDataEx\0",
            module_unload = b"cuModuleUnload\0",
            module_get_function = b"cuModuleGetFunction\0",
            func_get_attribute = b"cuFuncGetAttribute\0",
            occupancy_max_active_blocks_per_multiprocessor = b"cuOccupancyMaxActiveBlocksPerMultiprocessor\0",
            mem_alloc = b"cuMemAlloc_v2\0",
            mem_free = b"cuMemFree_v2\0",
            mem_alloc_host = b"cuMemAllocHost_v2\0",
            mem_free_host = b"cuMemFreeHost\0",
            memcpy_htod = b"cuMemcpyHtoD_v2\0",
            memcpy_dtoh = b"cuMemcpyDtoH_v2\0",
            memset_d8 = b"cuMemsetD8_v2\0",
            mem_get_info = b"cuMemGetInfo_v2\0",
            launch_kernel = b"cuLaunchKernel\0",
            event_create = b"cuEventCreate\0",
            event_record = b"cuEventRecord\0",
            event_synchronize = b"cuEventSynchronize\0",
            event_elapsed_time = b"cuEventElapsedTime\0",
            event_destroy = b"cuEventDestroy_v2\0",
            get_error_name = b"cuGetErrorName\0",
        ])
    }

    /// Initialises the driver. Must be called once before any other entry point.
    pub fn init(&self) -> ResultCode {
        unsafe { (self.init)(0) }
    }

    /// Launches `function` with a one-dimensional grid and block and a parameter
    /// array of pointers to each argument value.
    pub fn launch_kernel(
        &self,
        function: Handle,
        grid: u32,
        block: u32,
        shared_bytes: u32,
        params: *mut Handle,
    ) -> ResultCode {
        unsafe {
            (self.launch_kernel)(
                function,
                grid,
                1,
                1,
                block,
                1,
                1,
                shared_bytes,
                std::ptr::null_mut(),
                params,
                std::ptr::null_mut(),
            )
        }
    }

    /// Driver's symbolic name for `code`, or `"CUDA_ERROR"` when it has none.
    fn error_name(&self, code: ResultCode) -> String {
        let mut name: *const c_char = std::ptr::null();
        let known = unsafe { (self.get_error_name)(code, &mut name) } == SUCCESS && !name.is_null();
        if known {
            unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy().into_owned()
        } else {
            "CUDA_ERROR".to_owned()
        }
    }

    /// Converts `code` returned by the driver function named `call`.
    pub fn check(&self, call: &'static str, code: ResultCode) -> Result<()> {
        if code == SUCCESS {
            Ok(())
        } else {
            Err(Error::Driver { call, code: code as i32, name: self.error_name(code) })
        }
    }
}
