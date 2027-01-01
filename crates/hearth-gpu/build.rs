//! Compiles `hearth-device` to PTX with the toolchain pinned in that crate and embeds
//! the result. The device crate is built into its own target directory so that this
//! build script never contends with the outer cargo invocation.
//!
//! Environment:
//! - `HEARTH_SM`: target architecture, `sm_` followed by digits (default `sm_75`).
//! - `HEARTH_PTXAS`: optional path to `ptxas`; when set, the PTX must assemble.

use std::env;
use std::path::PathBuf;
use std::process::Command;

const DEFAULT_SM: &str = "sm_75";

fn fail(message: impl AsRef<str>) -> ! {
    panic!("hearth-gpu build: {}", message.as_ref())
}

/// A directory variable that cargo always sets for build scripts.
fn env_var(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).unwrap_or_else(|| fail(format!("cargo did not set {name}")))
}

fn target_arch() -> String {
    let sm = env::var("HEARTH_SM").unwrap_or_else(|_| DEFAULT_SM.to_owned());
    if !sm.strip_prefix("sm_").is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())) {
        fail(format!("HEARTH_SM must look like sm_75, got {sm:?}"));
    }
    sm
}

fn main() {
    println!("cargo:rerun-if-env-changed=HEARTH_SM");
    println!("cargo:rerun-if-env-changed=HEARTH_PTXAS");
    println!("cargo:rerun-if-env-changed=HEARTH_NO_COUNT");
    let crate_dir = env_var("CARGO_MANIFEST_DIR");
    let crates = crate_dir.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(&crate_dir);
    let device_dir = crates.join("hearth-device");
    // The device crate compiles the ABI crate into the kernel, so a change in either
    // is a change of the kernel. Cargo reruns this script for the files of its own
    // package alone: watched only once, an edit to the ABI crate left the kernel
    // as it was while every gate passed.
    for directory in ["hearth-device", "hearth-abi"] {
        println!("cargo:rerun-if-changed={}", crates.join(directory).display());
    }

    let out_dir = env_var("OUT_DIR");
    let device_target = out_dir.join("device-target");
    let sm = target_arch();
    let output = Command::new("cargo")
        .args([
            "rustc",
            "--target",
            "nvptx64-nvidia-cuda",
            "-Zbuild-std=core",
            "--release",
            "--features",
            "device",
            "--target-dir",
        ])
        .arg(&device_target)
        // A build that leaves the workers' operation counting out, to measure it.
        .args(
            std::env::var_os("HEARTH_NO_COUNT")
                .is_some()
                .then_some("--no-default-features")
                .into_iter()
                .collect::<Vec<_>>(),
        )
        .env("RUSTFLAGS", format!("-C target-cpu={sm}"))
        // The outer cargo exports an encoded flag list, empty or not, that outranks
        // RUSTFLAGS, and its own toolchain selection (stable, or clippy's driver). The
        // flags set here and the device crate's rust-toolchain.toml must decide alone.
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTUP_TOOLCHAIN")
        .env_remove("RUSTC")
        .env_remove("RUSTDOC")
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .env_remove("CLIPPY_ARGS")
        .current_dir(&device_dir)
        .output()
        .unwrap_or_else(|error| fail(format!("cannot start cargo for the device crate: {error}")));
    if !output.status.success() {
        fail(format!(
            "device crate build failed ({}):\n{}{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        ));
    }

    // Whether the kernel counts its context operations: the host downloads the
    // counts only from a kernel that keeps them.
    let counted = std::env::var_os("HEARTH_NO_COUNT").is_none();
    println!("cargo:rustc-check-cfg=cfg(hearth_counted)");
    if counted {
        println!("cargo:rustc-cfg=hearth_counted");
    }
    let ptx = device_target.join("nvptx64-nvidia-cuda/release/hearth_device.ptx");
    if !ptx.is_file() {
        fail(format!("expected PTX at {}", ptx.display()));
    }
    // ptxas assembles PTX for whichever -arch it is given, so a lost target-cpu flag
    // would go unnoticed; the header is the evidence of what was generated.
    let text =
        std::fs::read_to_string(&ptx).unwrap_or_else(|error| fail(format!("cannot read {}: {error}", ptx.display())));
    let expected = format!(".target {sm}");
    if !text.lines().any(|line| line.trim() == expected) {
        let found = text.lines().find_map(|line| line.trim().starts_with(".target ").then(|| line.trim()));
        fail(format!("device PTX declares {}, expected `{expected}`", found.unwrap_or("no .target")));
    }
    if let Some(ptxas) = env::var_os("HEARTH_PTXAS") {
        let status = Command::new(&ptxas)
            .args(["-arch", &sm, "-o"])
            .arg(out_dir.join("hearth_device.cubin"))
            .arg(&ptx)
            .status()
            .unwrap_or_else(|error| fail(format!("cannot start ptxas: {error}")));
        if !status.success() {
            fail(format!("ptxas rejected the device PTX for {sm}"));
        }
    }
    println!("cargo:rustc-env=HEARTH_DEVICE_PTX={}", ptx.display());
    println!("cargo:rustc-env=HEARTH_DEVICE_SM={sm}");
}
