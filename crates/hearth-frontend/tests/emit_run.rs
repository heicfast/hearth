//! The functions the emitter writes mean what GCC compiles: each program's unit's
//! object is written by `hearth_frontend::codegen` (the function lowered, emitted
//! into an ELF object by `hearth-codegen`, with the unit's static objects), linked
//! with a `main` GCC compiles and run; the same program is compiled by GCC at `-O0`
//! and run; the two results are one. The programs are the interpreter's
//! (`lower_run.rs`), so the IR's meaning, its emission and GCC agree on one set.

#[allow(dead_code)]
mod common;

use std::process::Command;

use common::programs::PROGRAMS;
use hearth_frontend::bind::bind;
use hearth_frontend::declare::read;
use hearth_frontend::pp::{self, MemoryHeaders};

/// The unit of `source`, read and bound.
fn unit(
    source: &'static str,
) -> (hearth_frontend::declare::Unit<'static>, hearth_frontend::bind::Bound, hearth_frontend::index::Index) {
    let mut files = std::collections::HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    let (expansion, walk) = pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .unwrap_or_else(|error| panic!("{source}: the preprocessor: {error:?}"));
    let sources: Vec<&'static [u8]> =
        walk.file_sources().iter().map(|s| &*Box::leak(s.to_vec().into_boxed_slice())).collect();
    let sources: &'static [&'static [u8]] = Box::leak(sources.into_boxed_slice());
    let tokens: &'static [_] = Box::leak(expansion.output.into_boxed_slice());
    let arena: &'static [u8] = Box::leak(walk.arena().to_vec().into_boxed_slice());
    let index = hearth_frontend::index::model(tokens);
    assert_eq!(index.status, 0, "{source}");
    let mut unit = read(tokens, &index, sources, arena);
    let bound = bind(&mut unit);
    assert!(bound.errors.is_empty(), "{source}: {:?}", bound.errors);
    (unit, bound, index)
}

fn directory(name: &str) -> std::path::PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let directory = std::env::temp_dir().join(format!("hearth-emit-run-{}-{}", std::process::id(), id));
    std::fs::create_dir_all(&directory).expect("the directory is created");
    directory.join(name)
}

fn run(command: &str, args: &[&str]) {
    let output = Command::new(command).args(args).output().unwrap_or_else(|error| panic!("{command}: {error}"));
    assert!(
        output.status.success(),
        "{command} {} failed:\n{}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The value `f(args)` as GCC compiles the program at `-O0` and it runs.
fn gcc_runs(source: &str, args: &[i64]) -> Result<String, String> {
    let dir = directory("gcc").with_extension("");
    std::fs::create_dir_all(&dir).map_err(|found| found.to_string())?;
    let arguments = args.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ");
    let program = format!(
        "#include <stdio.h>\n{source}\nint main(void) {{ printf(\"%lld\\n\", (long long)f({arguments})); return 0; }}\n"
    );
    let c = dir.join("unit.c");
    let binary = dir.join("unit");
    std::fs::write(&c, program).map_err(|found| found.to_string())?;
    let compiled = Command::new("gcc")
        .args(["-std=gnu99", "-O0", "-o"])
        .arg(&binary)
        .arg(&c)
        .output()
        .map_err(|found| found.to_string())?;
    if !compiled.status.success() {
        return Err(format!("gcc: {}", String::from_utf8_lossy(&compiled.stderr)));
    }
    let output = Command::new(&binary).output().map_err(|found| found.to_string())?;
    let _ = std::fs::remove_dir_all(&dir);
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// The value `f(args)` with the program's unit compiled by Hearth, linked with a
/// `main` GCC compiles, and the directory of the objects, for the test to remove
/// once the outputs agree.
fn hearth_runs(source: &'static str, args: &[i64]) -> (Result<String, String>, std::path::PathBuf) {
    let dir = directory("hearth");
    let dir = dir.parent().expect("a parent").to_path_buf();
    (emit_and_run(source, args, &dir), dir)
}

fn emit_and_run(source: &'static str, args: &[i64], dir: &std::path::Path) -> Result<String, String> {
    let (mut unit, bound, index) = unit(source);
    let bytes = hearth_frontend::codegen::object(&mut unit, &bound, &index).map_err(|error| error.to_string())?;
    std::fs::create_dir_all(dir).map_err(|found| found.to_string())?;
    let unit_object = dir.join("unit.o");
    std::fs::write(&unit_object, &bytes).map_err(|found| found.to_string())?;
    if let Ok(keep) = std::env::var("HEARTH_EMIT_KEEP") {
        std::fs::copy(&unit_object, &keep).ok();
        // The last body lowered is the program's function.
        for (at, ir) in unit.ir.iter().enumerate() {
            eprintln!("{at} {ir:?}");
        }
    }
    // The prototype is the program's own signature: everything before the body's brace.
    let signature = source.split('{').next().unwrap_or("").trim();
    let arguments = args.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ");
    let main = dir.join("main.c");
    let text = format!(
        "#include <stdio.h>\n{signature};\nint main(void) {{ printf(\"%lld\\n\", (long long)f({arguments})); return 0; }}\n"
    );
    std::fs::write(&main, text).map_err(|found| found.to_string())?;
    let main_object = dir.join("main.o");
    run("gcc", &["-c", main.to_str().unwrap(), "-o", main_object.to_str().unwrap()]);
    let program = dir.join("program");
    run(
        "gcc",
        &["-no-pie", unit_object.to_str().unwrap(), main_object.to_str().unwrap(), "-o", program.to_str().unwrap()],
    );
    let output = Command::new(&program).output().map_err(|found| found.to_string())?;
    if !output.status.success() {
        return Err(format!(
            "hearth's program exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

#[test]
fn the_emitted_functions_mean_what_gcc_compiles() {
    let mut disagreements = Vec::new();
    let needle = std::env::var("RUN").unwrap_or_default();
    let only: Vec<&(&str, &[i64])> = PROGRAMS.iter().filter(|(source, _)| source.contains(&needle)).collect();
    let keep = std::env::var_os("HEARTH_EMIT_KEEP").is_some();
    for (source, args) in &only {
        let gcc = gcc_runs(source, args);
        let (hearth, dir) = hearth_runs(Box::leak(source.to_string().into_boxed_str()), args);
        match (gcc, hearth) {
            (Ok(gcc), Ok(hearth)) if gcc == hearth => {
                // A program that agrees leaves nothing behind; one that does not keeps
                // its object and its `main` for looking at.
                if !keep {
                    let _ = std::fs::remove_dir_all(&dir);
                }
            }
            (gcc, hearth) => disagreements.push(format!("{source}\n  gcc: {gcc:?}\n  hearth: {hearth:?}")),
        }
    }
    assert!(
        disagreements.is_empty(),
        "{} of {} programs differ:\n{}",
        disagreements.len(),
        only.len(),
        disagreements.join("\n")
    );
}
