use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("cannot load the CUDA driver library: {0}")]
    LibraryUnavailable(String),
    #[error("the CUDA driver does not export `{0}`")]
    MissingSymbol(&'static str),
    #[error("{call} failed: {name} ({code})")]
    Driver { call: &'static str, code: i32, name: String },
    /// A device allocation the driver refused, with the size asked for and what the
    /// device had left when it did.
    #[error("{call} of {bytes} bytes failed: {name} ({code}); the device then had {memory}")]
    Allocation { call: &'static str, code: i32, name: String, bytes: usize, memory: Memory },
    #[error("the module does not define a kernel named `{0}`")]
    MissingKernel(String),
    #[error("no CUDA device is present")]
    NoDevice,
    #[error("the driver returned text that is not valid UTF-8")]
    InvalidText,
    #[error("PTX image contains a NUL byte before its end")]
    EmbeddedNul,
    #[error("{requested} bytes exceed the host address space")]
    SizeOverflow { requested: u128 },
    #[error("page-locked memory cannot hold a type aligned to {required} bytes")]
    Alignment { required: usize },
    #[error("expected {expected} elements, received {actual}")]
    SizeMismatch { expected: usize, actual: usize },
    #[error("{call} returned a negative {what}: {value}")]
    NegativeAttribute { call: &'static str, what: &'static str, value: i32 },
    #[error("{call} failed while assembling the device code: {message}")]
    Assembler { call: &'static str, message: String },
}

/// The memory a device had when asked after a refusal, or that it could not say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Memory {
    Found(MemoryInfo),
    Unknown,
}

impl fmt::Display for Memory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Memory::Found(found) => write!(f, "{found}"),
            Memory::Unknown => write!(f, "a memory the driver would not say"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryInfo {
    pub free: usize,
    pub total: usize,
}

impl fmt::Display for MemoryInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{} MiB free", self.free >> 20, self.total >> 20)
    }
}

#[cfg(test)]
mod tests {
    use super::Error;

    #[test]
    fn an_allocation_failure_says_the_size_and_the_memory_left() {
        let error = Error::Allocation {
            call: "cuMemAlloc_v2",
            code: 2,
            name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
            bytes: 16 << 30,
            memory: super::Memory::Found(super::MemoryInfo { free: 1 << 30, total: 16 << 30 }),
        };
        assert_eq!(
            error.to_string(),
            "cuMemAlloc_v2 of 17179869184 bytes failed: CUDA_ERROR_OUT_OF_MEMORY (2); the device then had 1024/16384 MiB free"
        );
        let error = Error::Allocation {
            call: "cuMemAlloc_v2",
            code: 2,
            name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
            bytes: 16 << 30,
            memory: super::Memory::Unknown,
        };
        assert!(error.to_string().ends_with("the device then had a memory the driver would not say"));
    }

    #[test]
    fn driver_error_renders_code_and_name() {
        let error = Error::Driver { call: "cuInit", code: 999, name: "CUDA_ERROR_UNKNOWN".into() };
        assert_eq!(error.to_string(), "cuInit failed: CUDA_ERROR_UNKNOWN (999)");
    }
}
