//! Front-end stages of Hearth and the reference implementations they are verified
//! against. Only the lexer stage exists at this point.

pub mod lex;
pub mod model;
pub mod pp;
pub mod pp_gpu;
pub mod reference;

pub use lex::{
    BenchRun, Error, GpuLexer, KERNEL_NAMES, LexOutput, LexWarning, PROBE_NAMES, Slab, StageDiagnostics, Timing,
    first_mismatch,
};
pub use model::{StageMismatch, StageModel, compare_stages, model_slab, model_stages, reference_of_slab};
pub use pp_gpu::{DecodeMismatch, Decoded, GpuPreprocessor, compare_decode, device_shapes, model_decode, walk_shapes};
