//! Command-line interface of Hearth.

mod compile;
mod diagnostic;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use compile::{Emission, Written};
use hearth_frontend::{GpuLexer, reference};

#[derive(Parser)]
#[command(name = "hearthc", version, about = "C compiler with a GPU-resident pipeline")]
struct Cli {
    /// CUDA device ordinal to run on.
    #[arg(long, default_value_t = 0)]
    device: u32,
    #[command(subcommand)]
    command: Command,
}

/// What `-c` writes: an object by default, assembly by `--emit asm`.
#[derive(clap::Args)]
struct Compile {
    /// The translation unit.
    file: PathBuf,
    /// The output file; the input's with `.o`, or `.s` for assembly.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// How the code is written: with registers allocated (the default), every virtual
    /// register in a frame slot, or as assembly for GNU `as`.
    #[arg(long, value_enum, default_value_t = Emission::Allocated)]
    emit: Emission,
    /// The C standard the unit is read as, as `-std=` names it to gcc.
    #[arg(long, default_value = "gnu17")]
    standard: String,
    /// A macro defined before the unit is read, as gcc's `-D`: `NAME`, `NAME=value`
    /// or `NAME(args)=value`.
    #[arg(short = 'D', long = "define")]
    define: Vec<String>,
    /// A directory searched for headers before the system's, as gcc's `-I`.
    #[arg(short = 'I', long = "include")]
    include: Vec<PathBuf>,
    /// The optimizer tier: 0 none (the default); 1 takes the place of calls to small
    /// functions of the unit with their records.
    #[arg(short = 'O', long = "optimize", default_value_t = 0)]
    optimize: u8,
}

#[derive(Subcommand)]
enum Command {
    /// Tokenize a C source file on the GPU and print the tokens.
    Lex {
        file: PathBuf,
        /// Print tokens as JSON objects instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Check the GPU lexer against the reference lexer on a file.
    Verify { file: PathBuf },
    /// Describe the GPU and the embedded kernel module.
    Info,
    /// Compile a translation unit to an object file, or to assembly.
    #[command(visible_alias = "-c")]
    Compile(Compile),
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    if let Command::Compile(command) = &cli.command {
        return compile_command(command);
    }
    let (context, module) = hearth_gpu::open_device(cli.device)?;
    let mut lexer = GpuLexer::new(&context, &module)?;
    match cli.command {
        Command::Compile(_) => unreachable!("compiled above"),
        Command::Info => print_info(&context, module.as_ref()),
        Command::Lex { file, json } => {
            let source = std::fs::read(&file)?;
            let output = lexer.lex(&source)?;
            if json {
                print_tokens_json(&output.tokens, &source);
            } else {
                print_tokens(&output.tokens, &source);
            }
            eprintln!(
                "{} tokens from {} bytes in {:?} (kernels {:?})",
                output.tokens.len(),
                source.len(),
                output.timing.total,
                output.timing.kernels,
            );
        }
        Command::Verify { file } => {
            let source = std::fs::read(&file)?;
            let output = lexer.lex(&source)?;
            let expected = reference::lex(&source);
            match hearth_frontend::first_mismatch(&expected, &output.tokens) {
                None => {
                    println!("{}: {} tokens match the reference lexer", file.display(), expected.len());
                }
                Some((index, expected, actual)) => {
                    eprintln!("{}: mismatch at token {index}: expected {expected:?}, got {actual:?}", file.display());
                    return Err("GPU lexer disagrees with the reference lexer".into());
                }
            }
        }
    }
    Ok(())
}

/// Compiles the unit and writes what `--emit` chose; a refused unit is its diagnostics.
fn compile_command(command: &Compile) -> Result<(), Box<dyn std::error::Error>> {
    let compiled = match compile::compile(
        &command.file,
        command.emit,
        &command.standard,
        &command.define,
        &command.include,
        command.optimize,
    ) {
        Ok(compiled) => compiled,
        Err(compile::Failure::Walk(found)) => return Err(found.into()),
        Err(compile::Failure::Index(found)) => {
            return Err(format!("the index of {}: {}", command.file.display(), found.join("; ")).into());
        }
        Err(compile::Failure::Emission(found)) => return Err(found.into()),
        Err(compile::Failure::Diagnostics(found)) => {
            for diagnostic in &found {
                eprintln!("{diagnostic}");
            }
            return Err(format!(
                "{}: {} diagnostic{}",
                command.file.display(),
                found.len(),
                if found.len() == 1 { "" } else { "s" }
            )
            .into());
        }
    };
    let output = command.output.clone().unwrap_or_else(|| match command.emit {
        Emission::Assembly => command.file.with_extension("s"),
        Emission::Allocated | Emission::Slotted => command.file.with_extension("o"),
    });
    for warning in &compiled.warnings {
        eprintln!("{warning}");
    }
    match &compiled.written {
        Written::Object(bytes) => std::fs::write(&output, bytes)?,
        Written::Assembly(text) => std::fs::write(&output, text)?,
    }
    Ok(())
}

fn print_info(context: &std::sync::Arc<hearth_gpu::Context>, module: &hearth_gpu::Module) {
    let device = context.device();
    println!("device {}: {}", device.ordinal(), device.name().unwrap_or_default());
    println!("compute capability: {:?}", device.compute_capability().unwrap_or_default());
    println!("multiprocessors: {}", device.multiprocessors().unwrap_or_default());
    println!("device memory: {}", context.memory().map(|m| m.to_string()).unwrap_or_default());
    println!("driver version: {}", device.driver().version().unwrap_or_default());
    println!("kernel module: PTX for {}, {} bytes", hearth_gpu::TARGET_SM, hearth_gpu::DEVICE_PTX.len());
    let _ = module;
}

fn print_tokens(tokens: &[hearth_abi::Token], source: &[u8]) {
    for token in tokens {
        let text = String::from_utf8_lossy(&source[token.off as usize..(token.off + token.len) as usize]);
        println!("{}:{} {:<14} {}", token.line, token.off, token.kind.name(), text);
    }
}

fn print_tokens_json(tokens: &[hearth_abi::Token], source: &[u8]) {
    println!("[");
    for (index, token) in tokens.iter().enumerate() {
        let text = String::from_utf8_lossy(&source[token.off as usize..(token.off + token.len) as usize]);
        let comma = if index + 1 == tokens.len() { "" } else { "," };
        println!(
            "  {{\"off\":{},\"len\":{},\"line\":{},\"kind\":\"{}\",\"flags\":{},\"text\":{}}}{comma}",
            token.off,
            token.len,
            token.line,
            token.kind.name(),
            token.flags,
            json_string(&text),
        );
    }
    println!("]");
}

/// JSON string literal with the minimal escaping needed for token text.
fn json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if control.is_control() => out.push_str(&format!("\\u{:04x}", control as u32)),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("hearthc: {error}");
            ExitCode::FAILURE
        }
    }
}
