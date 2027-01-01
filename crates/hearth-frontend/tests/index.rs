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
