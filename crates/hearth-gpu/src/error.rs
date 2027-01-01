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
    fn driver_error_renders_code_and_name() {
        let error = Error::Driver { call: "cuInit", code: 999, name: "CUDA_ERROR_UNKNOWN".into() };
        assert_eq!(error.to_string(), "cuInit failed: CUDA_ERROR_UNKNOWN (999)");
    }
}
