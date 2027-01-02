//! The x86-64 System V backend of Hearth: the registers of a function's IR are
//! allocated by a linear scan ([`regalloc`]), the function's objects and spills are
//! given their places in the frame ([`frame`]), and the IR is written as assembly the
//! assembler takes ([`text`]); the unit's objects of static storage duration are placed
//! as assembly too ([`data`]); and the records are encoded through `hearth-x86`
//! ([`bytes`]) and written into an ELF object through `hearth-elf` ([`object`]), which
//! is linked and run against GCC's binaries. The encoder of the instructions' bytes is
//! `hearth-x86` (decision record `docs/adr/0008-x86-64-encoder.md`); the writer of
//! bytes through it is the step after this text writer, which is the oracle's form.
//!
//! The IR is the lowering's ([`hearth_abi::lower`]): every object has its place, every
//! value a virtual register of its type. The allocation is a reference implementation
//! for the host; its records are plain enough for a kernel to produce them later.

pub mod bytes;
pub mod data;
pub mod frame;
pub mod inline;
pub mod inst;
pub mod object;
pub mod regalloc;
pub mod text;
