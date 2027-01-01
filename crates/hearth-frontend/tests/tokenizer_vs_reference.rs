//! The tokenizer the kernels run must produce the reference lexer's token stream on
//! the host already; the GPU then only has to prove that it drives the same code with
//! the same bytes.

use hearth_abi::{Token, tokenizer::walk_region};
use hearth_frontend::reference;

fn shared(src: &[u8]) -> Vec<Token> {
    let mut out = Vec::new();
    let len = src.len() as u32;
    // SAFETY: the region is the whole slice.
    unsafe { walk_region(src, len, 0, len, 1, true, &mut |token: Token| out.push(token)) };
    out
}

fn assert_agree(name: &str, src: &[u8]) {
    let expected = reference::lex(src);
    let actual = shared(src);
    let first = expected
        .iter()
        .zip(actual.iter())
        .position(|(e, a)| e != a)
        .or_else(|| (expected.len() != actual.len()).then_some(expected.len().min(actual.len())));
    if let Some(index) = first {
        let text = |token: Option<&Token>| {
            token.map(|t| String::from_utf8_lossy(&src[t.off as usize..(t.off + t.len) as usize]).into_owned())
        };
        panic!(
            "{name}: first difference at token {index} of {} vs {}: expected {:?} ({}), got {:?} ({})",
            expected.len(),
            actual.len(),
            expected.get(index),
            text(expected.get(index)).unwrap_or_default(),
            actual.get(index),
            text(actual.get(index)).unwrap_or_default()
        );
    }
}

#[test]
fn corpus_files_match_the_reference_lexer() {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data");
    let mut checked = 0;
    for entry in std::fs::read_dir(data).expect("tests/data exists") {
        let path = entry.expect("directory entry").path();
        if path.extension().is_some_and(|e| e == "c") {
            let src = std::fs::read(&path).expect("readable corpus file");
            assert_agree(&path.display().to_string(), &src);
            checked += 1;
        }
    }
    assert!(checked > 0, "no corpus files found");
}

#[test]
fn generated_inputs_match_the_reference_lexer() {
    let mut cases: Vec<(String, Vec<u8>)> = Vec::new();
    let needles: Vec<String> = [
        "a--b",
        "a++b",
        "x<<=2",
        "y>>=1",
        "<::",
        "%:%:",
        "..",
        "...",
        ".5f",
        "1e+5",
        "0x1p-3",
        "'\\n'",
        "\"a\\\"b\"",
        "// x",
        "/* y */",
        "@",
        "`",
        "\u{0}",
        "a\\\nb",
    ]
    .iter()
    .map(|needle| (*needle).to_owned())
    // Splices and escapes inside comments and literals, where the specialized
    // skipping loops must follow the state machine exactly.
    .chain([
        "/* a *\\\n/ b */ c".to_owned(),
        "/* *\\\r\n/ */ x".to_owned(),
        "\"e\\\\\n\" z".to_owned(),
        "\"x\\\ny\" w".to_owned(),
        "'\\\n' q".to_owned(),
        "/* \" * / \" */ r".to_owned(),
        "\"\\\" s".to_owned(),
        "/* \\ */ t".to_owned(),
    ])
    .collect::<Vec<_>>();
    for needle in needles.iter().map(String::as_str) {
        for pad in [0usize, 1, 14, 15, 16, 17, 31] {
            let mut src = vec![b' '; pad];
            src.extend_from_slice(needle.as_bytes());
            src.extend_from_slice(b" tail");
            cases.push((format!("{needle:?} padded by {pad}"), src));
        }
    }
    let long = "x".repeat(3000);
    cases.push(("3000-byte identifier".to_owned(), long.into_bytes()));
    cases.push(("comment ending at end of input".to_owned(), b"/* never closed".to_vec()));
    cases.push(("string ending at end of input".to_owned(), b"\"never closed".to_vec()));
    cases.push(("char ending at newline".to_owned(), b"char c = 'a\nb';".to_vec()));
    for (name, src) in cases {
        assert_agree(&name, &src);
    }
}

#[test]
fn every_punctuator_round_trips_through_its_own_name() {
    let punctuators: Vec<hearth_abi::TokenKind> =
        (50u16..=97).filter_map(hearth_abi::TokenKind::from_raw).filter(|kind| kind.is_punctuator()).collect();
    assert_eq!(punctuators.len(), 48);
    let mut src = Vec::new();
    for kind in &punctuators {
        src.extend_from_slice(kind.name().as_bytes());
        src.push(b' ');
    }
    let tokens = shared(&src);
    assert_eq!(tokens.len(), punctuators.len());
    for (token, kind) in tokens.iter().zip(&punctuators) {
        assert_eq!(token.kind, *kind, "text {}", kind.name());
    }
}

#[test]
fn regions_walked_with_their_modelled_entry_state_reproduce_the_reference_tokens() {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data");
    let mut checked = 0;
    for entry in std::fs::read_dir(data).expect("tests/data exists") {
        let path = entry.expect("directory entry").path();
        if path.extension().is_some_and(|e| e == "c") {
            let src = std::fs::read(&path).expect("readable corpus file");
            let model = hearth_frontend::model_stages(&src).expect("model");
            let len = src.len() as u32;
            // The regions in source order, each walked as the emitting kernel walks
            // it: from after the previous safe point to the next one, entered with
            // the line and line-start state the model finds there.
            let mut actual = Vec::new();
            let mut start = 0u32;
            for &safe in &model.chunk_safe {
                if safe == hearth_abi::LEX_NO_SAFE_POINT {
                    continue;
                }
                let end = (safe + 1).min(len);
                let line = 1 + src[..start as usize].iter().filter(|&&byte| byte == b'\n').count() as u32;
                let starts_line = if start == 0 {
                    true
                } else {
                    let chunk = ((start - 1) / hearth_abi::LEX_CHUNK) as usize;
                    hearth_abi::lex_state::LineStart::at_safe_point(
                        model.block_first[chunk / hearth_abi::LEX_BLOCK as usize],
                        model.chunk_first[chunk],
                    )
                };
                unsafe {
                    walk_region(&src[..], len, start, end, line, starts_line, &mut |token: Token| actual.push(token))
                };
                start = end;
            }
            assert_agree(&path.display().to_string(), &src);
            assert_eq!(actual, hearth_frontend::reference::lex(&src), "{}", path.display());
            checked += 1;
        }
    }
    assert!(checked > 0, "no corpus files found");
}

#[test]
fn slab_regions_reproduce_the_reference_tokens_of_every_file() {
    use hearth_abi::LEX_NO_SAFE_POINT;
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data");
    let mut sources: Vec<Vec<u8>> = Vec::new();
    for entry in std::fs::read_dir(data).expect("tests/data exists") {
        let path = entry.expect("directory entry").path();
        if path.extension().is_some_and(|e| e == "c") {
            sources.push(std::fs::read(&path).expect("readable corpus file"));
        }
    }
    // A file that does not close its comment, one whose length is a multiple of the
    // chunk size and ends in a line comment, and an empty one.
    sources.push(b"int before; /* never closed".to_vec());
    sources.push(b"int sixteen;// x".to_vec());
    sources.push(Vec::new());
    sources.push(b"int after;\n".to_vec());
    let borrowed: Vec<&[u8]> = sources.iter().as_slice().iter().map(Vec::as_slice).collect();
    let slab = hearth_frontend::Slab::new(&borrowed).expect("slab");
    let corpus = sources.len() - 4;
    let (unclosed, sixteen, empty, after) = (corpus, corpus + 1, corpus + 2, corpus + 3);
    // The file of sixteen bytes gets a whole chunk of padding; the empty file one
    // chunk as well.
    assert_eq!(slab.starts[sixteen] - slab.starts[unclosed], 32);
    assert_eq!(slab.starts[empty] - slab.starts[sixteen], 32);
    assert_eq!(slab.starts[after] - slab.starts[empty], 16);
    let model = hearth_frontend::model_slab(&slab);
    assert_eq!(model.file_exit.len(), sources.len());
    // Two corpus files end inside a comment on purpose, and the added one does too.
    let unclosed_files: Vec<usize> = sources
        .iter()
        .enumerate()
        .filter(|(_, source)| {
            let exit = source.iter().fold(hearth_abi::lex_state::NORMAL, |s, &b| hearth_abi::lex_state::step(s, b));
            hearth_abi::lex_state::BLOCK_COMMENT_FAMILY.contains(&exit)
        })
        .map(|(f, _)| f)
        .collect();
    assert_eq!(unclosed_files.len(), 3);
    assert!(unclosed_files.contains(&unclosed));
    let not_closed: Vec<usize> = model
        .file_exit
        .iter()
        .enumerate()
        .filter(|(_, state)| **state != hearth_abi::lex_state::NORMAL)
        .map(|(f, _)| f)
        .collect();
    assert_eq!(not_closed, unclosed_files);

    let len = slab.bytes.len() as u32;
    let mut actual = Vec::new();
    for (c, (&safe, &start)) in model.chunk_safe.iter().zip(&model.chunk_region_start).enumerate() {
        if safe == LEX_NO_SAFE_POINT {
            assert_eq!(start, LEX_NO_SAFE_POINT, "chunk {c} owns nothing");
            continue;
        }
        assert_ne!(start, LEX_NO_SAFE_POINT, "chunk {c}");
        assert!(slab.starts.contains(&start) || start > slab.starts[slab.file_of(start)], "chunk {c}");
        let end = (safe + 1).min(len);
        assert!(start <= end, "region {start}..{end} of chunk {c}");
        let file = slab.file_of(start);
        let file_start = slab.starts[file];
        let line =
            1 + slab.bytes[file_start as usize..start as usize].iter().filter(|&&byte| byte == b'\n').count() as u32;
        let starts_line = if start == file_start {
            true
        } else {
            let chunk = ((start - 1) / hearth_abi::LEX_CHUNK) as usize;
            hearth_abi::lex_state::LineStart::at_safe_point(
                model.block_first[chunk / hearth_abi::LEX_BLOCK as usize],
                model.chunk_first[chunk],
            )
        };
        unsafe {
            walk_region(&slab.bytes[..], len, start, end, line, starts_line, &mut |token: Token| actual.push(token))
        };
    }
    // The unclosed comment of its file is not a token; the file after it is lexed
    // from its first byte.
    let expected = hearth_frontend::reference_of_slab(&slab);
    match hearth_frontend::first_mismatch(&expected, &actual) {
        None => {}
        Some((index, want, got)) => panic!(
            "token {index}: expected {:?}, got {:?}; slab bytes at the expected offset: {:?}",
            want,
            got,
            want.map(|token| String::from_utf8_lossy(
                &slab.bytes[token.off as usize..(token.off + token.len) as usize]
            )
            .into_owned())
        ),
    }
    let tail_tokens: Vec<_> = actual.iter().filter(|token| token.off >= slab.starts[after]).collect();
    assert_eq!(tail_tokens.len(), 3, "the file after the unclosed comment is lexed from its start");
    assert!(actual.iter().all(|token| token.off < slab.starts[unclosed]
        || token.off >= slab.starts[sixteen]
        || token.off < slab.starts[unclosed] + 11));
}
