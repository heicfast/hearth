//! Front-end stages of Hearth and the reference implementations they are verified
//! against: the lexer, the preprocessor and the declaration pass, with the binding
//! of a unit's names.

pub mod bind;
pub mod body_gpu;
pub mod codegen;
pub mod declare;
pub mod declare_gpu;
pub mod index;
pub mod init;
pub mod lex;
pub mod model;
pub mod pp;
pub mod pp_gpu;
pub mod pp_target;
pub mod pp_workers;
pub mod reference;
pub mod staging;

pub use lex::{
    BenchRun, Error, GpuLexer, KERNEL_NAMES, LexOutput, LexWarning, PROBE_NAMES, Slab, StageDiagnostics, Timing,
    first_mismatch,
};
pub use model::{StageMismatch, StageModel, compare_stages, model_slab, model_stages, reference_of_slab};
pub use pp_gpu::{
    BLOCK, DecodeMismatch, Decoded, DeviceExpansion, DeviceShapes, GpuPreprocessor, Heaviest, Shape, Unsettled, Wave,
    compare_decode, device_shapes, device_shapes_of, model_decode, walk_shapes,
};
pub use pp_workers::{
    ExpandError, Layout, MAX_ROUNDS, NO_TOKEN, RETRY_WORKERS, Run, TaskOutput, Verdict, WORKER_STACK, WORKERS,
    WorkerCapacity, WorkerData, accepted, cuts, judge, macro_at, pack_offsets, tasks, unsettled, worker_data,
};
pub use staging::{PinnedSlice, Staging};
