//! Build orchestration for Hearth: `cargo run -p xtask -- <command>`.

use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const ROOT: &str = env!("CARGO_MANIFEST_DIR");

fn repo_root() -> Result<PathBuf, String> {
    PathBuf::from(ROOT)
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| format!("xtask must live directly in the repository root, not in {ROOT}"))
}

/// Variables through which the outer cargo imposes its toolchain and flags on nested
/// cargo processes. Each outranks `rust-toolchain.toml` or `RUSTFLAGS`, so they are
/// removed and the working directory's own configuration decides.
const OUTER_CARGO_OVERRIDES: [&str; 7] = [
    "RUSTUP_TOOLCHAIN",
    "RUSTC",
    "RUSTDOC",
    "RUSTC_WRAPPER",
    "RUSTC_WORKSPACE_WRAPPER",
    "CLIPPY_ARGS",
    "CARGO_ENCODED_RUSTFLAGS",
];

/// Runs `program` with `args` in the repository root and fails loudly.
fn step(name: &str, program: &str, args: &[&str], env: &[(&str, &str)]) -> Result<(), String> {
    step_in("", name, program, args, env)
}

/// Like [`step`], run inside `directory` below the repository root. The working
/// directory decides which `rust-toolchain.toml` applies.
fn step_in(directory: &str, name: &str, program: &str, args: &[&str], env: &[(&str, &str)]) -> Result<(), String> {
    println!("==> {name}");
    let mut command = Command::new(program);
    command.args(args).current_dir(repo_root()?.join(directory)).envs(env.iter().copied());
    for key in OUTER_CARGO_OVERRIDES {
        command.env_remove(key);
    }
    let status = command.status().map_err(|error| format!("cannot start {program}: {error}"))?;
    if status.success() { Ok(()) } else { Err(format!("{name} failed with {status}")) }
}

/// Format check, lint, host tests (Rust and Python tools) and the device build with
/// PTX validation.
fn gates() -> Result<(), String> {
    let ptxas = env::var("HEARTH_PTXAS").ok();
    let mut build_env = Vec::new();
    if let Some(path) = &ptxas {
        build_env.push(("HEARTH_PTXAS", path.as_str()));
    }
    step("fmt", "cargo", &["fmt", "--all", "--check"], &[])?;
    step("clippy", "cargo", &["clippy", "--workspace", "--all-targets", "--", "-D", "warnings"], &[])?;
    step("test", "cargo", &["test", "--workspace"], &[])?;
    step(
        "python compile",
        "python3",
        &[
            "-I",
            "-m",
            "py_compile",
            "kaggle/hearth_run.py",
            "kaggle/hearth_baseline.py",
            "tools/kaggle/run.py",
            "tools/kaggle/baseline.py",
            "tools/gen/corpus.py",
            "tools/realworld/realworld.py",
        ],
        &[],
    )?;
    step("python tests", "python3", &["-I", "-m", "unittest", "discover", "-s", "tools/kaggle/tests"], &[])?;
    step("real-world tests", "python3", &["-I", "-m", "unittest", "discover", "-s", "tools/realworld/tests"], &[])?;
    if ptxas.is_none() {
        return Err(
            "HEARTH_PTXAS is not set: fetch CUDA with tools/cuda/fetch_cuda.py and point HEARTH_PTXAS at its bin/ptxas"
                .into(),
        );
    }
    step("device build + ptxas", "cargo", &["build", "--workspace", "--release"], &build_env)?;
    step_in(
        "crates/hearth-device",
        "device clippy",
        "cargo",
        &["clippy", "--target", "nvptx64-nvidia-cuda", "-Zbuild-std=core", "--", "-D", "warnings"],
        &[],
    )
}

fn main() -> ExitCode {
    let command = env::args().nth(1).unwrap_or_default();
    let result = match command.as_str() {
        "gates" => gates(),
        other => Err(format!("unknown command {other:?}; expected `gates`")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("xtask: {message}");
            ExitCode::FAILURE
        }
    }
}
