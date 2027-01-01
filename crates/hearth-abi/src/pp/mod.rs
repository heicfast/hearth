//! The preprocessor's shared parts: token types, the expansion engine and the
//! decoding of directives. See `docs/adr/0005-preprocessor-structure.md`.

pub mod directive;
pub mod expand;
pub mod expr;
