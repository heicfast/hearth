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

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use hearth_abi::TokenKind;
use hearth_frontend::pp::{self, render};
use hearth_frontend::pp_target::{self as target, gcc_output};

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

    let target::Target { predefined, supported } =
        target::target(&file, standard, &pp::gcc_include_directories().map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())?;
    std::fs::write(work.join("predefined.h"), predefined).map_err(|error| error.to_string())?;
    let main = work.join("main.c");
    std::fs::write(&main, format!("#include \"predefined.h\"\n#include \"{}\"\n", file.display()))
        .map_err(|error| error.to_string())?;

    let gcc = gcc_output(&["-E", "-P", &format!("-std={standard}")], Some(&main)).map_err(|error| error.to_string())?;
    let expected = tokens_of(&gcc);

    let started = std::time::Instant::now();
    let directories = pp::gcc_include_directories().map_err(|error| error.to_string())?;
    let headers = pp::DiskHeaders { directories };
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
