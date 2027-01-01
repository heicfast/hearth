//! The structural index's model on units built to exercise its rules; the device's
//! kernels are compared with the model by `hearth-bench index` on a GPU.

use std::collections::HashMap;

use hearth_abi::TokenKind;
use hearth_abi::index::{INDEX_BAD_DECLARATION, INDEX_UNMATCHED_CLOSE, INDEX_UNMATCHED_OPEN, NO_TOKEN};
use hearth_abi::pp::expand::PpToken;
use hearth_frontend::index::{self, Index};
use hearth_frontend::pp::{self, MemoryHeaders};

fn tokens_of(source: &str) -> Vec<PpToken> {
    let mut files = HashMap::new();
    files.insert("unit.c".to_string(), source.as_bytes().to_vec());
    pp::preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "unit.c")
        .expect("the unit preprocesses")
        .0
        .output
}

/// The declarations as the source text they cover, with whether each defines a
/// function.
fn shape(source: &str) -> Vec<(String, bool)> {
    let tokens = tokens_of(source);
    let slab = source.as_bytes();
    let found = index::model(&tokens);
    assert_eq!(found.status, 0, "{source}: {:?}", Index::errors(found.status));
    found
        .declarations
        .iter()
        .map(|declaration| {
            let text: Vec<&str> = tokens[declaration.start as usize..declaration.end as usize]
                .iter()
                .map(|token| {
                    std::str::from_utf8(&slab[token.off as usize..token.off as usize + token.len as usize])
                        .expect("the token's spelling")
                })
                .collect();
            let defines =
                declaration.body != NO_TOKEN && tokens[declaration.body as usize].kind == TokenKind::LBrace as u16;
            (text.join(" "), defines)
        })
        .collect()
}

#[test]
fn a_declaration_ends_at_its_semicolon() {
    assert_eq!(shape("int x;"), vec![("int x ;".to_string(), false)]);
    assert_eq!(shape("int x, y;"), vec![("int x , y ;".to_string(), false)]);
    assert_eq!(shape("_Static_assert(1, \"one\");"), vec![("_Static_assert ( 1 , \"one\" ) ;".to_string(), false)]);
}

#[test]
fn a_function_definition_ends_at_its_closing_brace() {
    assert_eq!(shape("int f(void) { return 0; }"), vec![("int f ( void ) { return 0 ; }".to_string(), true)]);
    assert_eq!(
        shape("int f(void) { } int g(void) { }"),
        vec![("int f ( void ) { }".to_string(), true), ("int g ( void ) { }".to_string(), true),]
    );
    // A pointer-returning declarator: the body's brace follows a `)` that closes
    // another parameter list.
    assert_eq!(
        shape("int (*f(void))(int) { return 0; }"),
        vec![("int ( * f ( void ) ) ( int ) { return 0 ; }".to_string(), true)]
    );
    // A struct defined by the declaration the function returns.
    assert_eq!(
        shape("struct A { int x; } f(void) { }"),
        vec![("struct A { int x ; } f ( void ) { }".to_string(), true)]
    );
    // The stray `;` after a body is part of the declaration.
    assert_eq!(shape("int f(void) { };"), vec![("int f ( void ) { } ;".to_string(), true)]);
}

#[test]
fn a_brace_that_closes_a_type_is_not_the_end() {
    assert_eq!(shape("struct A { int x; };"), vec![("struct A { int x ; } ;".to_string(), false)]);
    assert_eq!(shape("struct A { int x; } a, b;"), vec![("struct A { int x ; } a , b ;".to_string(), false)]);
    assert_eq!(shape("typedef struct { int x; } T;"), vec![("typedef struct { int x ; } T ;".to_string(), false)]);
    assert_eq!(
        shape("struct A { int x; } __attribute__((packed));"),
        vec![("struct A { int x ; } __attribute__ ( ( packed ) ) ;".to_string(), false)]
    );
    assert_eq!(shape("struct A { int x; } *p;"), vec![("struct A { int x ; } * p ;".to_string(), false)]);
    assert_eq!(shape("struct A { int x; } a = { 1 };"), vec![("struct A { int x ; } a = { 1 } ;".to_string(), false)]);
    assert_eq!(shape("int a[] = (int[]) { 1, 2 };"), vec![("int a [ ] = ( int [ ] ) { 1 , 2 } ;".to_string(), false)]);
}

#[test]
fn attributes_between_a_body_and_the_next_declaration() {
    let found =
        shape("__attribute__((noinline)) static int f(void) { } __attribute__((noinline)) static int g(void) { }");
    assert_eq!(found.len(), 2, "{found:?}");
    assert!(found.iter().all(|(_, defines)| *defines));
    assert_eq!(
        shape("int f(void) { } __attribute__((weak));"),
        vec![("int f ( void ) { } __attribute__ ( ( weak ) ) ;".to_string(), true)]
    );
}

#[test]
fn a_typedef_name_after_a_body_begins_a_declaration() {
    assert_eq!(
        shape("int f(void) { } T x;"),
        vec![("int f ( void ) { }".to_string(), true), ("T x ;".to_string(), false)]
    );
}

#[test]
fn an_empty_declaration_declares_nothing() {
    assert!(shape(";").is_empty());
    let texts: Vec<String> = shape("int x; ; int y;").into_iter().map(|(text, _)| text).collect();
    assert_eq!(texts, ["int x ;", "int y ;"]);
    // Empty declarations alone account for the whole unit.
    assert_eq!(index::model(&tokens_of("; ;")).status, 0);
    assert_eq!(index::model(&tokens_of("int x; ;")).status, 0);
}

#[test]
fn braces_without_partners_are_reported() {
    let found = index::model(&tokens_of("int f(void) { return 0;"));
    assert_eq!(found.status, INDEX_UNMATCHED_OPEN | INDEX_BAD_DECLARATION);
    let found = index::model(&tokens_of("int x; }"));
    assert_eq!(found.status, INDEX_UNMATCHED_CLOSE | INDEX_BAD_DECLARATION);
    // A `}` without a `{` leaves the stack empty: what follows starts at nesting zero.
    let tokens = tokens_of("int x; } { int y; }");
    let found = index::model(&tokens);
    assert_eq!((tokens[4].kind, found.depth[4]), (TokenKind::LBrace as u16, 0));
    assert_eq!((tokens[5].kind, found.depth[5]), (TokenKind::Int as u16, 1));
    assert_eq!((found.partner[4], found.partner[8]), (8, 4));
}

#[test]
fn every_brace_has_its_partner() {
    let tokens = tokens_of("int f(void) { if (1) { while (0) { } } else { } return 0; } struct A { int x; };");
    let found = index::model(&tokens);
    let braces: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter(|(_, token)| token.kind == TokenKind::LBrace as u16 || token.kind == TokenKind::RBrace as u16)
        .map(|(at, _)| at)
        .collect();
    assert_eq!(braces.len(), 10);
    for &at in &braces {
        let partner = found.partner[at] as usize;
        assert!(braces.contains(&partner), "brace {at} has partner {partner}");
        assert_ne!(partner, at);
        assert_eq!(found.partner[partner] as usize, at);
        assert_ne!(tokens[at].kind, tokens[partner].kind);
    }
    assert_eq!(found.depth[braces[0]], 0);
    assert_eq!(found.depth[braces[1]], 1);
}

/// The kernels' arithmetic over the tokens in blocks, as `hearth_device::index`
/// computes it on the device, run on the host with loops: the nesting as a clamped
/// walk scanned within blocks and over them, and each `}`'s partner found through a
/// table of the last token of every block at each nesting.
fn device_arithmetic(tokens: &[PpToken]) -> (Vec<u32>, Vec<u32>) {
    use hearth_abi::index::{MAX_NESTING, NO_TOKEN, brace_delta};
    const BLOCK: u32 = 256;
    let count = tokens.len() as u32;
    let blocks = count.div_ceil(BLOCK).max(1) as usize;
    let kind = |at: u32| TokenKind::from_raw(tokens[at as usize].kind).unwrap_or(TokenKind::Identifier);
    // The transition of a stretch: the plain change and where the walk from zero ends.
    let combine = |(t1, f1): (i32, i32), (t2, f2): (i32, i32)| (t1 + t2, (f1 + t2).max(f2));
    let mut transitions = Vec::with_capacity(blocks);
    let mut depth = vec![0u32; count as usize];
    let mut floors = vec![0i32; count as usize];
    for b in 0..blocks {
        let (first, last) = ((b as u32 * BLOCK) as usize, ((b as u32 + 1) * BLOCK).min(count) as usize);
        let (mut total, mut floor) = (0i32, 0i32);
        for at in first..last {
            let delta = brace_delta(kind(at as u32));
            depth[at] = total as u32;
            floors[at] = floor;
            (total, floor) = combine((total, floor), (delta, delta.max(0)));
        }
        transitions.push((total, floor));
    }
    let mut before = (0i32, 0i32);
    for (b, &transition) in transitions.iter().enumerate() {
        let (first, last) = ((b as u32 * BLOCK) as usize, ((b as u32 + 1) * BLOCK).min(count) as usize);
        for at in first..last {
            depth[at] = (before.0 + depth[at] as i32).max(floors[at]) as u32;
        }
        before = combine(before, transition);
    }
    let mut table = vec![NO_TOKEN; blocks * MAX_NESTING as usize];
    for at in 0..count as usize {
        if (depth[at] as usize) < MAX_NESTING as usize {
            table[(at / BLOCK as usize) * MAX_NESTING as usize + depth[at] as usize] = at as u32;
        }
    }
    let mut partner = vec![NO_TOKEN; count as usize];
    for at in 0..count as usize {
        if kind(at as u32) != TokenKind::RBrace || depth[at] == 0 {
            continue;
        }
        let level = depth[at] - 1;
        let block = at / BLOCK as usize;
        let mut opener = NO_TOKEN;
        for back in (block * BLOCK as usize..at).rev() {
            if depth[back] == level {
                opener = back as u32;
                break;
            }
        }
        let mut b = block;
        while opener == NO_TOKEN && b > 0 {
            b -= 1;
            if table[b * MAX_NESTING as usize + level as usize] != NO_TOKEN {
                opener = table[b * MAX_NESTING as usize + level as usize];
            }
        }
        partner[at] = opener;
        if opener != NO_TOKEN {
            partner[opener as usize] = at as u32;
        }
    }
    (depth, partner)
}

#[test]
fn the_kernels_arithmetic_is_the_models() {
    let mut source = String::new();
    for nested in 0..300 {
        source.push_str(&format!("int f{nested}(void) {{ if (1) {{ while (0) {{ }} }} else {{ }} struct S{nested} {{ int x; }}; return 0; }}\n"));
    }
    let tokens = tokens_of(&source);
    let found = index::model(&tokens);
    assert_eq!(found.status, 0);
    let (depth, partner) = device_arithmetic(&tokens);
    assert_eq!(depth, found.depth);
    assert_eq!(partner, found.partner);
    // A `}` without a `{` and a `{` without a `}`: the nesting the model gives and the
    // partners it finds are the arithmetic's.
    let tokens = tokens_of("int a; } int b; { int c; } } int d;");
    let found = index::model(&tokens);
    let (depth, partner) = device_arithmetic(&tokens);
    assert_eq!(depth, found.depth);
    for at in 0..tokens.len() {
        if tokens[at].kind == TokenKind::LBrace as u16 && found.partner[at] != NO_TOKEN {
            assert_eq!(partner[at], found.partner[at], "brace {at}");
        }
    }
}
