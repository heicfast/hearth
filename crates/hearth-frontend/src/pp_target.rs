//! The target as gcc on this machine describes it, for walks that read the system
//! headers as gcc reads them: a prologue of gcc's predefined macros (`gcc -dM`) and
//! gcc's answers to the `__has_*` queries the headers make, since compilers support
//! different attributes. Requires gcc.

use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::pp::{self, DiskHeaders, Expansion, HostContext, WalkError};

/// What a walk needs to read the headers as gcc does.
#[derive(Debug, Clone)]
pub struct Target {
    /// The `#define` lines of `gcc -dM -E`, each ending in a newline.
    pub predefined: String,
    /// The names the `__has_*` builtins answer true for.
    pub supported: Vec<String>,
}

/// Runs gcc with `args`, on `input` when given, and returns its output.
pub fn gcc_output(args: &[&str], input: Option<&Path>) -> io::Result<String> {
    let mut command = Command::new("gcc");
    command.args(args);
    if let Some(input) = input {
        command.arg(input);
    }
    let output = command.output()?;
    if !output.status.success() {
        return Err(io::Error::other(format!("gcc failed: {}", String::from_utf8_lossy(&output.stderr))));
    }
    String::from_utf8(output.stdout).map_err(|_| io::Error::other("gcc output is not UTF-8"))
}

/// The `#define` lines gcc predefines for `standard`.
pub fn predefined(standard: &str) -> io::Result<String> {
    gcc_output(&["-dM", "-E", &format!("-std={standard}"), "-"], None)
}

/// Every `__has_<query>(<name>)` in `text`, as `query(name)`.
fn has_queries(text: &str, found: &mut BTreeSet<String>) {
    for word in text.split("__has_").skip(1) {
        let Some((query, rest)) = word.split_once('(') else { continue };
        if !query.bytes().all(|byte| byte.is_ascii_lowercase() || byte == b'_') {
            continue;
        }
        let name: String = rest.trim_start().chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
        if !name.is_empty() {
            found.insert(format!("{query}({name})"));
        }
    }
}

fn scan(path: &Path, found: &mut BTreeSet<String>) {
    if path.is_dir() {
        for entry in std::fs::read_dir(path).into_iter().flatten().flatten() {
            scan(&entry.path(), found);
        }
    } else if let Ok(text) = std::fs::read_to_string(path) {
        has_queries(&text, found);
    }
}

/// gcc's answers to every `__has_*` query in `main` and under `directories`.
pub fn supported(main: &Path, directories: &[PathBuf]) -> io::Result<Vec<String>> {
    let mut queries = BTreeSet::new();
    scan(main, &mut queries);
    for directory in directories {
        scan(directory, &mut queries);
    }
    let work = work_dir(main, "has");
    std::fs::create_dir_all(&work)?;
    let mut supported = Vec::new();
    for query in &queries {
        let probe = work.join("probe.c");
        std::fs::write(&probe, format!("#if __has_{query}\nYES\n#endif\n"))?;
        // A query gcc rejects names a builtin it does not have; then it does not
        // support the name either.
        if gcc_output(&["-E", "-P"], Some(&probe)).is_ok_and(|output| output.contains("YES")) {
            // The walk's table holds names: every `__has_*` builtin answers for a
            // name alike, which the probes above asked gcc about for this query.
            supported
                .push(query.split_once('(').map_or(query.clone(), |(_, name)| name.trim_end_matches(')').to_string()));
        }
    }
    let _ = std::fs::remove_dir_all(&work);
    Ok(supported)
}

/// A directory of this process for `main`, under the system's temporary directory.
fn work_dir(main: &Path, what: &str) -> PathBuf {
    // Unique to the call: two units of one stem preprocessed at once in a process
    // (the driver's tests, threads of a build) would otherwise share the directory
    // one of them removes when it is done.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let call = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let unit: String = main.file_stem().map_or("unit".into(), |stem| stem.to_string_lossy().into_owned());
    std::env::temp_dir().join(format!("hearth-{what}-{}-{call}-{unit}", std::process::id()))
}

/// The target gcc describes for `main`: its predefined macros and its answers to the
/// `__has_*` queries in the unit and in the directories it searches.
pub fn target(main: &Path, standard: &str, directories: &[PathBuf]) -> io::Result<Target> {
    Ok(Target { predefined: predefined(standard)?, supported: supported(main, directories)? })
}

/// The error of [`preprocess_as_gcc`].
#[derive(Debug)]
pub enum TargetError {
    Walk(WalkError),
    Gcc(io::Error),
}

impl std::fmt::Display for TargetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TargetError::Walk(error) => write!(f, "{error}"),
            TargetError::Gcc(error) => write!(f, "gcc: {error}"),
        }
    }
}

/// Walks `main` as gcc reads it: through a prologue file of gcc's predefined macros,
/// with gcc's include directories in its order and gcc's answers to `__has_*`.
pub fn preprocess_as_gcc(main: &Path, standard: &str) -> Result<(Expansion, HostContext), TargetError> {
    preprocess_as_gcc_with(main, standard, &[], &[])
}

/// [`preprocess_as_gcc`] with the command line's macros and directories: each of
/// `defines` as a `-D` names one (`NAME`, `NAME=value` or `NAME(args)=value`),
/// defined in the prologue after gcc's own; each of `includes` as an `-I` names a
/// directory searched for headers before the system's, in the order given.
pub fn preprocess_as_gcc_with(
    main: &Path,
    standard: &str,
    defines: &[String],
    includes: &[PathBuf],
) -> Result<(Expansion, HostContext), TargetError> {
    let main = main.canonicalize().map_err(TargetError::Gcc)?;
    let directories = pp::gcc_include_directories().map_err(TargetError::Gcc)?;
    let target = target(&main, standard, &directories).map_err(TargetError::Gcc)?;
    let work = work_dir(&main, "target");
    std::fs::create_dir_all(&work).map_err(TargetError::Gcc)?;
    // The command line's macros, as gcc's `-D` spells them: a bare name is 1.
    let mut prologue = target.predefined.clone();
    for define in defines {
        let (name, value) = define.split_once('=').map_or((define.as_str(), "1"), |(name, value)| (name, value));
        prologue.push_str(&format!("#define {name} {value}\n"));
    }
    std::fs::write(work.join("predefined.h"), &prologue).map_err(TargetError::Gcc)?;
    let wrapper = work.join("main.c");
    std::fs::write(&wrapper, format!("#include \"predefined.h\"\n#include \"{}\"\n", main.display()))
        .map_err(TargetError::Gcc)?;
    let mut search = vec![work.clone()];
    search.extend(includes.iter().cloned());
    search.extend(directories);
    let supported: Vec<&str> = target.supported.iter().map(String::as_str).collect();
    let headers = Box::new(DiskHeaders { directories: search });
    let walked = pp::preprocess_detailed(headers, &wrapper.to_string_lossy(), &supported);
    let _ = std::fs::remove_dir_all(&work);
    walked.map_err(TargetError::Walk)
}
