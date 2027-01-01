//! Compares Hearth's preprocessing of a file with `gcc -E`.
//!
//!     cargo run -p hearth-frontend --example pp_check -- [--std gnu99] FILE.c
//!
//! The file is preprocessed twice through gcc and once through Hearth, each after a
//! prologue of gcc's predefined macros (`gcc -dM`), so that the two read the same
//! definitions. gcc's answers to every `__has_*` query found in the file and in the
//! system headers are put into Hearth's table beforehand, since the two compilers
//! support different attributes. The token sequences (kind and spelling) are then
//! compared; the first differences and their count are printed, and the exit status
//! tells whether they are the same.
//!
//! This is a developer tool for finding what the preprocessor does not cover yet on
//! real files; the committed tests are `tests/preprocessor_vs_gcc.rs`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use hearth_abi::TokenKind;
use hearth_frontend::pp::{self, render};

fn tokens_of(text: &str) -> Vec<(TokenKind, String)> {
    let bytes = text.as_bytes();
    hearth_frontend::reference::lex(bytes)
        .into_iter()
        .map(|token| {
            let mut spelling = Vec::new();
            let mut index = token.off as usize;
            let end = token.off as usize + token.len as usize;
            while index < end {
                if bytes[index] == b'\\' && index + 1 < end && bytes[index + 1] == b'\n' {
                    index += 2;
                    continue;
                }
                spelling.push(bytes[index]);
                index += 1;
            }
            (token.kind, String::from_utf8_lossy(&spelling).into_owned())
        })
        .collect()
}

fn gcc_output(args: &[&str], input: Option<&Path>) -> Result<String, String> {
    let mut command = Command::new("gcc");
    command.args(args);
    if let Some(input) = input {
        command.arg(input);
    }
    let output = command.output().map_err(|error| format!("cannot run gcc: {error}"))?;
    if !output.status.success() {
        return Err(format!("gcc failed: {}", String::from_utf8_lossy(&output.stderr)));
    }
    String::from_utf8(output.stdout).map_err(|_| "gcc output is not UTF-8".to_string())
}

/// Every `(query, name)` pair in `__has_<query>(<name>)` found in `text`.
fn has_queries(text: &str, found: &mut BTreeSet<(String, String)>) {
    for word in text.split("__has_").skip(1) {
        let Some((query, rest)) = word.split_once('(') else { continue };
        if !query.bytes().all(|byte| byte.is_ascii_lowercase() || byte == b'_') {
            continue;
        }
        let name: String = rest.trim_start().chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
        if !name.is_empty() {
            found.insert((query.to_string(), name));
        }
    }
}

fn scan(path: &Path, found: &mut BTreeSet<(String, String)>) {
    if path.is_dir() {
        for entry in std::fs::read_dir(path).into_iter().flatten().flatten() {
            scan(&entry.path(), found);
        }
    } else if let Ok(text) = std::fs::read_to_string(path) {
        has_queries(&text, found);
    }
}

fn main() -> ExitCode {
    let mut arguments = std::env::args().skip(1);
    let mut standard = "gnu99".to_string();
    let mut file = None;
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--std" => standard = arguments.next().unwrap_or_default(),
            other => file = Some(PathBuf::from(other)),
        }
    }
    let Some(file) = file else {
        eprintln!("usage: pp_check [--std STANDARD] FILE.c");
        return ExitCode::from(2);
    };
    match run(&file, &standard) {
        Ok(0) => {
            println!("identical to gcc");
            ExitCode::SUCCESS
        }
        Ok(differences) => {
            println!("{differences} differing positions");
            ExitCode::from(1)
        }
        Err(message) => {
            eprintln!("{message}");
            ExitCode::from(2)
        }
    }
}

fn run(file: &Path, standard: &str) -> Result<usize, String> {
    let work = std::env::temp_dir().join(format!("hearth-pp-check-{}", std::process::id()));
    std::fs::create_dir_all(&work).map_err(|error| format!("cannot create {}: {error}", work.display()))?;
    let file = file.canonicalize().map_err(|error| format!("{}: {error}", file.display()))?;

    let predefined = gcc_output(&["-dM", "-E", &format!("-std={standard}"), "-"], None)?;
    std::fs::write(work.join("predefined.h"), predefined).map_err(|error| error.to_string())?;
    let main = work.join("main.c");
    std::fs::write(&main, format!("#include \"predefined.h\"\n#include \"{}\"\n", file.display()))
        .map_err(|error| error.to_string())?;

    // gcc's answers to the `__has_*` queries the sources make.
    let mut queries = BTreeSet::new();
    has_queries(&std::fs::read_to_string(&main).map_err(|error| error.to_string())?, &mut queries);
    scan(&file, &mut queries);
    for directory in ["/usr/include", "/usr/lib/gcc/x86_64-linux-gnu"] {
        scan(Path::new(directory), &mut queries);
    }
    let mut supported = Vec::new();
    for (query, name) in &queries {
        let probe = work.join("probe.c");
        std::fs::write(&probe, format!("#if __has_{query}({name})\nYES\n#endif\n"))
            .map_err(|error| error.to_string())?;
        // A query gcc rejects names a builtin it does not have; then it does not
        // support the name either.
        if gcc_output(&["-E", "-P"], Some(&probe)).is_ok_and(|output| output.contains("YES")) {
            supported.push(name.clone());
        }
    }

    let gcc = gcc_output(&["-E", "-P", &format!("-std={standard}")], Some(&main))?;
    let expected = tokens_of(&gcc);

    let started = std::time::Instant::now();
    // The directories gcc searches, in its order, so that the two resolve
    // `<...>` names and `#include_next` alike.
    let search = Command::new("gcc")
        .args(["-E", "-Wp,-v", &format!("-std={standard}"), "-"])
        .output()
        .map_err(|error| format!("cannot run gcc: {error}"))?;
    let listing = String::from_utf8_lossy(&search.stderr);
    let mut headers = pp::DiskHeaders::default();
    let mut in_list = false;
    for line in listing.lines() {
        if line.starts_with("#include <...> search starts here:") {
            in_list = true;
        } else if line.starts_with("End of search list.") {
            in_list = false;
        } else if in_list {
            headers.directories.push(PathBuf::from(line.trim()));
        }
    }
    if headers.directories.is_empty() {
        return Err(format!("gcc listed no include directories:\n{listing}"));
    }
    let supported: Vec<&str> = supported.iter().map(String::as_str).collect();
    let (expansion, context) = pp::preprocess_with(Box::new(headers), &main.to_string_lossy(), &supported)
        .map_err(|error| format!("hearth: {error:?}"))?;
    let elapsed = started.elapsed();
    let actual = tokens_of(&render(&expansion));
    println!(
        "gcc: {} tokens; hearth: {} tokens from {} files in {:.2}s (host, including lexing)",
        expected.len(),
        actual.len(),
        context.file_count(),
        elapsed.as_secs_f64()
    );

    let mut differences = 0;
    for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        if a != e {
            if differences < 5 {
                println!("difference at {index}: hearth {a:?}, gcc {e:?}");
                println!("  hearth: {:?}", context_spelling(&actual, index));
                println!("  gcc:    {:?}", context_spelling(&expected, index));
            }
            differences += 1;
        }
    }
    differences += actual.len().abs_diff(expected.len());
    let _ = std::fs::remove_dir_all(&work);
    Ok(differences)
}

fn context_spelling(tokens: &[(TokenKind, String)], index: usize) -> Vec<String> {
    let from = index.saturating_sub(6);
    tokens[from..(index + 6).min(tokens.len())].iter().map(|(_, spelling)| spelling.clone()).collect()
}
