//! Reference lexer: a sequential, allocation-on-the-host implementation of the token
//! specification. It is the oracle for differential testing of the GPU lexer and is
//! deliberately simple.

use hearth_abi::{FLAG_STARTS_LINE, Token, TokenKind};

fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

fn is_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

fn is_ident_continue(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Byte at `i`, or `0` past the end.
fn at(src: &[u8], i: usize) -> u8 {
    src.get(i).copied().unwrap_or(0)
}

/// Length of the line splice at `i`: a backslash, optional carriage returns and a
/// newline. `None` when `i` does not start a splice.
fn splice_at(src: &[u8], i: usize) -> Option<usize> {
    if at(src, i) != b'\\' {
        return None;
    }
    let mut j = i + 1;
    while at(src, j) == b'\r' {
        j += 1;
    }
    (at(src, j) == b'\n').then_some(j + 1 - i)
}

/// Byte and index of the next logical position at or after `i`, skipping splices.
fn next_logical(src: &[u8], mut i: usize) -> (u8, usize) {
    while let Some(length) = splice_at(src, i) {
        i += length;
    }
    (at(src, i), i)
}

/// Consumes an identifier or preprocessing number starting at `i`. Numbers accept a
/// sign directly after an exponent mark. Returns the end index and the newlines
/// skipped inside splices.
fn lex_word(src: &[u8], mut i: usize, number: bool) -> (usize, u32) {
    let mut previous = at(src, i);
    let mut newlines = 0;
    i += 1;
    loop {
        if let Some(length) = splice_at(src, i) {
            newlines += 1;
            i += length;
            continue;
        }
        let byte = at(src, i);
        if byte == 0 {
            break;
        }
        let sign_after_exponent = matches!(byte, b'+' | b'-') && matches!(previous, b'e' | b'E' | b'p' | b'P');
        if !(is_ident_continue(byte) || (number && (byte == b'.' || sign_after_exponent))) {
            break;
        }
        previous = byte;
        i += 1;
    }
    (i, newlines)
}

/// End index of a comment or literal and the newlines it contains.
fn lex_quoted(src: &[u8], quote: u8, mut i: usize) -> (usize, u32) {
    let mut newlines = 0;
    while i < src.len() {
        let byte = src[i];
        if byte == b'\n' {
            break;
        }
        if byte == quote {
            return (i + 1, newlines);
        }
        if byte == b'\\' {
            if let Some(length) = splice_at(src, i) {
                newlines += 1;
                i += length;
            } else {
                i += 2;
            }
            continue;
        }
        i += 1;
    }
    (i, newlines)
}

fn lex_line_comment(src: &[u8], mut i: usize) -> (usize, u32) {
    let mut newlines = 0;
    while i < src.len() {
        if let Some(length) = splice_at(src, i) {
            newlines += 1;
            i += length;
        } else if src[i] == b'\n' {
            break;
        } else {
            i += 1;
        }
    }
    (i, newlines)
}

fn lex_block_comment(src: &[u8], mut i: usize) -> (usize, u32) {
    let mut newlines = 0;
    while i < src.len() {
        if let Some(length) = splice_at(src, i) {
            newlines += 1;
            i += length;
            continue;
        }
        let byte = src[i];
        newlines += u32::from(byte == b'\n');
        if byte == b'*' {
            let (next, j) = next_logical(src, i + 1);
            if next == b'/' {
                return (j + 1, newlines);
            }
        }
        i += 1;
    }
    (i, newlines)
}

fn lex_punctuator(src: &[u8], i: usize) -> (TokenKind, usize) {
    use TokenKind::*;
    let (n1, j1) = next_logical(src, i + 1);
    let (n2, j2) = next_logical(src, j1 + 1);
    let (n3, _) = next_logical(src, j2 + 1);
    let single = |kind: TokenKind| (kind, i + 1);
    let pair = |kind: TokenKind| (kind, j1 + 1);
    let triple = |kind: TokenKind| (kind, j2 + 1);
    match src[i] {
        b'/' if n1 == b'=' => pair(SlashAssign),
        b'/' => single(Slash),
        b'-' if n1 == b'>' => pair(Arrow),
        b'-' if n1 == b'-' => pair(Decrement),
        b'-' if n1 == b'=' => pair(MinusAssign),
        b'-' => single(Minus),
        b'+' if n1 == b'+' => pair(Increment),
        b'+' if n1 == b'=' => pair(PlusAssign),
        b'+' => single(Plus),
        b'&' if n1 == b'&' => pair(LogAnd),
        b'&' if n1 == b'=' => pair(AmpersandAssign),
        b'&' => single(Ampersand),
        b'|' if n1 == b'|' => pair(LogOr),
        b'|' if n1 == b'=' => pair(PipeAssign),
        b'|' => single(Pipe),
        b'=' if n1 == b'=' => pair(Equal),
        b'=' => single(Assign),
        b'!' if n1 == b'=' => pair(NotEqual),
        b'!' => single(Bang),
        b'*' if n1 == b'=' => pair(StarAssign),
        b'*' => single(Star),
        b'%' if n1 == b'>' => pair(RBrace),
        b'%' if n1 == b'=' => pair(PercentAssign),
        b'%' if n1 == b':' && n2 == b'%' && n3 == b':' => (HashHash, next_logical(src, j2 + 1).1 + 1),
        b'%' if n1 == b':' => pair(Hash),
        b'%' => single(Percent),
        b'^' if n1 == b'=' => pair(CaretAssign),
        b'^' => single(Caret),
        b'<' if n1 == b'<' && n2 == b'=' => triple(ShiftLeftAssign),
        b'<' if n1 == b'<' => pair(ShiftLeft),
        b'<' if n1 == b'=' => pair(LessEqual),
        b'<' if n1 == b':' => pair(LBracket),
        b'<' if n1 == b'%' => pair(LBrace),
        b'<' => single(Less),
        b'>' if n1 == b'>' && n2 == b'=' => triple(ShiftRightAssign),
        b'>' if n1 == b'>' => pair(ShiftRight),
        b'>' if n1 == b'=' => pair(GreaterEqual),
        b'>' => single(Greater),
        b'.' if n1 == b'.' && n2 == b'.' => triple(Ellipsis),
        b'.' => single(Period),
        b'#' if n1 == b'#' => pair(HashHash),
        b'#' => single(Hash),
        b'[' => single(LBracket),
        b']' => single(RBracket),
        b'(' => single(LParen),
        b')' => single(RParen),
        b'{' => single(LBrace),
        b'}' => single(RBrace),
        b'~' => single(Tilde),
        b'?' => single(Question),
        b':' if n1 == b'>' => pair(RBracket),
        b':' => single(Colon),
        b';' => single(Semicolon),
        b',' => single(Comma),
        _ => (Unknown, i + 1),
    }
}

/// Lexes one token or skips one comment at `i`. Returns `None` for comments together
/// with the end index and the newlines skipped.
fn lex_at(src: &[u8], i: usize) -> (Option<TokenKind>, usize, u32) {
    let byte = src[i];
    if byte == b'/' {
        let (next, j) = next_logical(src, i + 1);
        if next == b'/' {
            let (end, newlines) = lex_line_comment(src, j + 1);
            return (None, end, newlines);
        }
        if next == b'*' {
            let (end, newlines) = lex_block_comment(src, j + 1);
            return (None, end, newlines);
        }
    }
    match byte {
        b'"' | b'\'' => {
            let (end, newlines) = lex_quoted(src, byte, i + 1);
            let kind = if byte == b'"' { TokenKind::StringLiteral } else { TokenKind::CharLiteral };
            (Some(kind), end, newlines)
        }
        b'.' if at(src, i + 1).is_ascii_digit() => {
            let (end, newlines) = lex_word(src, i, true);
            (Some(TokenKind::Number), end, newlines)
        }
        b if is_ident_start(b) => {
            let (end, newlines) = lex_word(src, i, false);
            let mut text = Vec::with_capacity(end - i);
            let mut k = i;
            while k < end {
                match splice_at(src, k) {
                    Some(length) => k += length,
                    None => {
                        text.push(src[k]);
                        k += 1;
                    }
                }
            }
            (Some(TokenKind::keyword(&text)), end, newlines)
        }
        b if b.is_ascii_digit() => {
            let (end, newlines) = lex_word(src, i, true);
            (Some(TokenKind::Number), end, newlines)
        }
        _b => {
            let (kind, end) = lex_punctuator(src, i);
            (Some(kind), end, 0)
        }
    }
}

/// Tokenizes `src` following the specification in `docs/ARCHITECTURE.md`.
pub fn lex(src: &[u8]) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut i = 0;
    let mut line = 1;
    let mut first = true;
    while i < src.len() {
        let byte = src[i];
        if is_space(byte) {
            if byte == b'\n' {
                line += 1;
                first = true;
            }
            i += 1;
            continue;
        }
        if let Some(length) = splice_at(src, i) {
            line += 1;
            i += length;
            continue;
        }
        let (kind, end, newlines) = lex_at(src, i);
        // A comment is not a token: one at the start of a line leaves the next token
        // the first of the line; one that spans lines makes the next token the first
        // of its own. The newlines a splice removes inside a token do not.
        let is_token = kind.is_some();
        if let Some(kind) = kind {
            tokens.push(Token {
                off: i as u32,
                len: (end - i) as u32,
                line,
                kind,
                flags: if first { FLAG_STARTS_LINE } else { 0 },
            });
        }
        line += newlines;
        if newlines > 0 && !is_token {
            first = true;
        } else if is_token {
            first = false;
        }
        i = end;
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::lex;
    use hearth_abi::{FLAG_STARTS_LINE, Token, TokenKind as K};

    fn kinds(src: &[u8]) -> Vec<K> {
        lex(src).into_iter().map(|t| t.kind).collect()
    }

    fn token(off: u32, len: u32, line: u32, kind: K, flags: u16) -> Token {
        Token { off, len, line, kind, flags }
    }

    #[test]
    fn empty_input_has_no_tokens() {
        assert!(lex(b"").is_empty());
        assert!(lex(b" \t\n\r").is_empty());
    }

    #[test]
    fn keywords_are_classified() {
        assert_eq!(
            kinds(b"int x; return sizeof(x);"),
            vec![
                K::Int,
                K::Identifier,
                K::Semicolon,
                K::Return,
                K::Sizeof,
                K::LParen,
                K::Identifier,
                K::RParen,
                K::Semicolon
            ]
        );
    }

    #[test]
    fn longest_punctuators_win() {
        assert_eq!(
            kinds(b"<<=>>=...->++--&&||==!="),
            vec![
                K::ShiftLeftAssign,
                K::ShiftRightAssign,
                K::Ellipsis,
                K::Arrow,
                K::Increment,
                K::Decrement,
                K::LogAnd,
                K::LogOr,
                K::Equal,
                K::NotEqual,
            ]
        );
    }

    #[test]
    fn digraphs_map_to_their_punctuators() {
        assert_eq!(
            kinds(b"<: :> <% %> %: %:%:"),
            vec![K::LBracket, K::RBracket, K::LBrace, K::RBrace, K::Hash, K::HashHash,]
        );
    }

    #[test]
    fn comments_are_dropped() {
        assert_eq!(kinds(b"a /* x */ b // y\n c"), vec![K::Identifier, K::Identifier, K::Identifier]);
    }

    #[test]
    fn a_comment_at_the_start_of_a_line_keeps_the_next_token_first() {
        let tokens = lex(b"/* c */ { x\n/* a\nb */ y // z\nw");
        let first: Vec<bool> = tokens.iter().map(|token| token.flags & FLAG_STARTS_LINE != 0).collect();
        assert_eq!(first, [true, false, true, true]);
    }

    #[test]
    fn literals_keep_escapes_and_splices() {
        let tokens = lex(b"\"a\\\"b\" 'c' \"d\\\ne\"");
        assert_eq!(tokens.len(), 3);
        assert_eq!(tokens[1].kind, K::CharLiteral);
        assert_eq!(tokens[2].len, 6);
        assert_eq!(tokens[2].line, 1);
    }

    #[test]
    fn line_splices_join_tokens() {
        let tokens = lex(b"ab\\\ncdef 1e\\\n+5 <\\\n<= x");
        assert_eq!(tokens[0].len, 8);
        assert_eq!(tokens[0].kind, K::Identifier);
        assert_eq!(tokens[1].kind, K::Number);
        assert_eq!(tokens[1].len, 6);
        assert_eq!(tokens[2].kind, K::ShiftLeftAssign);
        assert_eq!(tokens[2].len, 5);
    }

    #[test]
    fn splices_with_crlf_are_recognised() {
        assert_eq!(lex(b"a\\\r\nb")[0].len, 5);
        assert_eq!(lex(b"// c\\\r\nstill comment\nx")[0].kind, K::Identifier);
    }

    #[test]
    fn unterminated_literal_ends_at_newline() {
        let tokens = lex(b"\"abc\ndef");
        assert_eq!(tokens[0].len, 4);
        assert_eq!(tokens[1].kind, K::Identifier);
        assert_eq!(tokens[1].line, 2);
        assert_eq!(tokens[1].flags, FLAG_STARTS_LINE);
    }

    #[test]
    fn first_token_on_line_is_flagged() {
        let tokens = lex(b"a;\n  b # c\n# d");
        assert_eq!(tokens[2].kind, K::Identifier);
        assert_eq!(tokens[2].flags, FLAG_STARTS_LINE);
        assert_eq!(tokens[3].flags, 0);
        assert_eq!(tokens[5].kind, K::Hash);
        assert_eq!(tokens[5].flags, FLAG_STARTS_LINE);
    }

    #[test]
    fn spliced_newline_does_not_start_a_line() {
        let tokens = lex(b"x \\\n # y");
        assert_eq!(tokens[1].kind, K::Hash);
        assert_eq!(tokens[1].flags, 0);
    }

    #[test]
    fn preprocessing_numbers_accept_exponent_signs() {
        assert_eq!(
            kinds(b"1e+5 0x1p-3 .5f 1x+y"),
            vec![K::Number, K::Number, K::Number, K::Number, K::Plus, K::Identifier]
        );
    }

    #[test]
    fn unknown_bytes_become_unknown_tokens() {
        assert_eq!(kinds(b"a @ ` b"), vec![K::Identifier, K::Unknown, K::Unknown, K::Identifier]);
    }

    #[test]
    fn token_offsets_and_lengths_are_physical() {
        assert_eq!(lex(b"  return"), vec![token(2, 6, 1, K::Return, FLAG_STARTS_LINE)]);
    }
}
