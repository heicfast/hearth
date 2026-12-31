//! Prints the reference tokens of a file: `cargo run -p hearth-frontend --example reference -- FILE`.

fn main() {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: reference FILE");
        std::process::exit(2);
    };
    let src = match std::fs::read(&path) {
        Ok(src) => src,
        Err(error) => {
            eprintln!("reference: cannot read {path}: {error}");
            std::process::exit(1);
        }
    };
    for token in hearth_frontend::reference::lex(&src) {
        println!(
            "{:5}..{:<5} line {:<3} {:<14} flags {} {}",
            token.off,
            token.off + token.len,
            token.line,
            token.kind.name(),
            token.flags,
            String::from_utf8_lossy(&src[token.off as usize..(token.off + token.len) as usize]).replace('\n', "\\n")
        );
    }
}
