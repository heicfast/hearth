//! The compilation of a translation unit: the file is preprocessed as `gcc -E`
//! preprocesses it, its declarations are read and bound, every function body is read,
//! typed and lowered, its registers are allocated, its instructions chosen as records,
//! encoded through `hearth-x86` and written through `hearth-elf` into the object — or,
//! with the other emitter, every virtual register in a frame slot, `-O0`'s own scheme,
//! for the two to be compared. The bodies are read, typed and lowered on the host: the
//! device reads and types them in the benchmark, and the lowering does not read the
//! device's records yet.
//!
//! What a pass refuses is a diagnostic at a token of the unit: the file, the line, the
//! column, the source line and what was found wrong there.

use std::path::{Path, PathBuf};

use hearth_abi::pp::expand::PpToken;
use hearth_abi::pp::expand::SPELLING_ARENA;

use crate::diagnostic::{Diagnostic, Position};

/// How the unit's code is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Emission {
    /// Registers allocated, the instructions encoded through `hearth-x86`: the object.
    Allocated,
    /// Every virtual register in a frame slot, through `hearth-codegen`: the object,
    /// the `-O0` scheme the allocated code is measured against.
    Slotted,
    /// The allocated code as the AT&T assembly GNU `as` takes.
    #[value(alias = "asm")]
    Assembly,
}

/// A unit compiled: its object or its assembly, and the warnings its compilation
/// found on the way.
#[derive(Debug)]
pub struct Compiled {
    pub written: Written,
    pub warnings: Vec<Diagnostic>,
}

/// What the compilation wrote.
#[derive(Debug)]
pub enum Written {
    Object(Vec<u8>),
    Assembly(String),
}

/// Why a unit was not compiled.
#[derive(Debug)]
pub enum Failure {
    /// The preprocessor's walk of the unit failed.
    Walk(String),
    /// The structural index found what it could not read.
    Index(Vec<String>),
    /// The passes' diagnostics, in the order of their positions.
    Diagnostics(Vec<Diagnostic>),
    /// An emitter refused something of a function: what, with the function's name in it.
    Emission(String),
}

/// The unit as the passes read it, with what a diagnostic names.
struct Read<'a> {
    tokens: &'a [PpToken],
    files: Vec<&'a str>,
    sources: Vec<&'a [u8]>,
}

impl Read<'_> {
    /// The diagnostic at the token `at`: `message`, with the token's spelling named
    /// where the message says `{}`.
    fn at(&self, at: u32, message: impl AsRef<str>) -> Diagnostic {
        let Some(&token) = self.tokens.get(at as usize) else {
            return Diagnostic::new(
                Position { file: String::new(), line: 0, column: None },
                message.as_ref().to_string(),
                None,
            );
        };
        let file = usize::from(token.file);
        let found = match (self.files.get(file), self.sources.get(file)) {
            (Some(file), Some(source)) if token.file != SPELLING_ARENA => ((*file).to_string(), Some(*source)),
            // A token a macro spelled: named by the line it is presented at, in the
            // unit's file.
            _ => (self.files.first().copied().unwrap_or("<spelling>").to_string(), None),
        };
        let (file, source) = found;
        let spelling = source
            .map(|source| {
                String::from_utf8_lossy(&source[token.off as usize..(token.off + token.len) as usize]).into_owned()
            })
            .unwrap_or_default();
        let position = Position { file, line: token.line, column: source.map(|source| column(source, token.off)) };
        let line = source.map(|source| line_of(source, token.off));
        Diagnostic::new(position, message.as_ref().replace("{}", &spelling), line)
    }
}

/// The column of the byte `at` in `source`, from one.
fn column(source: &[u8], at: u32) -> u32 {
    let start = line_start(source, at);
    at - start as u32 + 1
}

/// The line of `source` holding the byte `at`.
fn line_of(source: &[u8], at: u32) -> String {
    let start = line_start(source, at);
    let end =
        source[at as usize..].iter().position(|byte| *byte == b'\n').map_or(source.len(), |found| at as usize + found);
    String::from_utf8_lossy(&source[start..end]).trim_end_matches('\r').to_string()
}

/// The offset of the line holding the byte `at`.
fn line_start(source: &[u8], at: u32) -> usize {
    source[..at as usize].iter().rposition(|byte| *byte == b'\n').map_or(0, |found| found + 1)
}

/// Compiles the translation unit `path` as `emission` writes it, preprocessed as
/// `gcc -E` preprocesses it under the standard `standard` names (`gnu17` as gcc
/// names its own default).
pub fn compile(
    path: &Path,
    emission: Emission,
    standard: &str,
    defines: &[String],
    includes: &[PathBuf],
    optimize: u8,
) -> Result<Compiled, Failure> {
    let (expansion, walk) = hearth_frontend::pp_target::preprocess_as_gcc_with(path, standard, defines, includes)
        .map_err(|error| Failure::Walk(error.to_string()))?;
    let read = Read { tokens: &expansion.output, files: walk.file_names(), sources: walk.file_sources() };
    let sources: Vec<&[u8]> = read.sources.clone();
    let index = hearth_frontend::index::model(read.tokens);
    if index.status != 0 {
        return Err(Failure::Index(
            hearth_frontend::index::Index::errors(index.status).into_iter().map(str::to_string).collect(),
        ));
    }
    let mut unit = hearth_frontend::declare::read(read.tokens, &index, &sources, walk.arena());
    // The gnu modes and C90 let a call declare the function it names, `int name()`,
    // as gcc's own default mode did until its fourteenth version; the others refuse.
    unit.implicit_functions = standard.starts_with("gnu") || standard == "c89" || standard == "c90";
    let bound = hearth_frontend::bind::bind(&mut unit);
    let mut diagnostics: Vec<Diagnostic> = Vec::new();
    for (at, error) in &unit.records.errors {
        diagnostics.push(read.at(*at, format!("a declaration could not be read: {}", error.kind)));
    }
    for error in &bound.errors {
        diagnostics.push(read.at(error.at, format!("a declaration could not be bound: {}", error.kind)));
    }
    if !diagnostics.is_empty() {
        return Err(Failure::Diagnostics(diagnostics));
    }
    let written = match emission {
        Emission::Slotted => {
            hearth_frontend::codegen::object(&mut unit, &bound, &index).map(Written::Object).map_err(|error| {
                use hearth_frontend::codegen::ObjectError;
                match error {
                    ObjectError::Body(name, found, _) => Failure::Diagnostics(vec![
                        read.at(found.at, format!("the body of `{name}` could not be read: {}", found.kind)),
                    ]),
                    ObjectError::Typed(_, found) => Failure::Diagnostics(vec![
                        read.at(found.at, format!("a body could not be typed: {}", found.kind)),
                    ]),
                    ObjectError::Initialized(_, name, found, _) => Failure::Diagnostics(vec![
                        read.at(found.at, format!("the initializer of `{name}` could not be written: {}", found.kind)),
                    ]),
                    found => Failure::Emission(found.to_string()),
                }
            })
        }
        Emission::Allocated => hearth_frontend::codegen::allocated_object_at(&mut unit, &bound, &index, optimize)
            .map(Written::Object)
            .map_err(|error| allocated(&read, error)),
        Emission::Assembly => hearth_frontend::codegen::allocated_assembly_at(&mut unit, &bound, &index, optimize)
            .map(Written::Assembly)
            .map_err(|error| allocated(&read, error)),
    }?;
    let warnings = unit
        .implicit
        .iter()
        .map(|(_, at)| {
            let mut diagnostic = read.at(*at, "implicit declaration of function '{}'");
            diagnostic.warning = true;
            diagnostic
        })
        .collect();
    Ok(Compiled { written, warnings })
}

/// The emitter's refusal as a failure: a diagnostic where it names a token, an error
/// naming the function else.
fn allocated(read: &Read<'_>, error: hearth_frontend::codegen::AllocatedError) -> Failure {
    use hearth_frontend::codegen::AllocatedError;
    match error {
        AllocatedError::Body(_, found) => {
            Failure::Diagnostics(vec![read.at(found.at, format!("a body could not be read: {}", found.kind))])
        }
        AllocatedError::Typed(_, found) => {
            Failure::Diagnostics(vec![read.at(found.at, format!("a body could not be typed: {}", found.kind))])
        }
        AllocatedError::Initialized(_, (_, found)) => Failure::Diagnostics(vec![
            read.at(found.at, format!("an initializer could not be written: {}", found.kind)),
        ]),
        found => Failure::Emission(found.to_string()),
    }
}
