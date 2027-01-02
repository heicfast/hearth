//! The x86-64 emitter of Hearth (decision record `docs/adr/0010-x86-64-emitter.md`):
//! a function's IR to the bytes of the function in an ELF object.
//!
//! The emitter's contract is the IR's meaning as `hearth_frontend`'s interpreter of
//! the records defines it (`tests/lower_run.rs`): a virtual register holds a value
//! of its type — an integer as the type's width extended to 64 bits by its
//! signedness, a `float`'s or a `double`'s bits, or an address — and the test of the
//! emitter (`tests/emit_run.rs`) runs the same programs compiled to objects by Hearth
//! and by GCC at `-O0`.
//!
//! The scheme is the simplest correct one, `-O0`'s own: every virtual register has a
//! slot in the frame; an instruction loads its operands from their slots into scratch
//! registers, computes, and stores its result to its slot. Nothing is kept in a
//! register across an instruction. The frame's layout, the System V ABI's argument
//! passing and the variadic functions' register save area are here; the instruction
//! set is `hearth-x86`'s and the file is `hearth-elf`'s.

#![no_std]

extern crate alloc;

pub mod abi;

mod emit;

pub use abi::{Class, Layout, Passing};
pub use emit::{
    Codegen, EmitError, Emitted, Function, NO_DECLARATOR, Sections, Static, StaticRelocation, StaticTarget, Symbol,
    Unit,
};
