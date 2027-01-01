//! Host side of the preprocessor: the [`HostContext`], which owns the files of a
//! translation unit as one token stream, the macro table and the storage of an
//! expansion; and the sequential walk over a unit's directives that is the reference
//! for the GPU stage (ADR 0005).
//!
//! The expansion, the decoding of directives and the evaluation of controlling
//! expressions are the shared code in `hearth_abi::pp`. The host supplies what the
//! device cannot: the contents of header files, through [`Headers`].

use std::collections::HashMap;

use hearth_abi::pp::directive::{DirectiveKind, decode_define};
use hearth_abi::pp::expand::{
    Builtin, Context, Expander, MAX_FILES, MAX_INCLUDE_DEPTH, Macro, NO_HIDE, PpError, PpToken, SPELLING_ARENA,
    TokenList, name_hash,
};
use hearth_abi::pp::expr::{self, MAX_LITERAL, Part};
use hearth_abi::pp::hide;
use hearth_abi::{FLAG_STARTS_LINE, Token, TokenKind, lex_state};

/// The name a builtin is called by.
const BUILTINS: [(&str, Builtin); 12] = [
    ("__LINE__", Builtin::Line),
    ("__FILE__", Builtin::File),
    ("__BASE_FILE__", Builtin::BaseFile),
    ("__INCLUDE_LEVEL__", Builtin::IncludeLevel),
    ("__COUNTER__", Builtin::Counter),
    ("__DATE__", Builtin::Date),
    ("__TIME__", Builtin::Time),
    ("__TIMESTAMP__", Builtin::Timestamp),
    ("__has_include", Builtin::HasInclude { next: false }),
    ("__has_include_next", Builtin::HasInclude { next: true }),
    ("__has_attribute", Builtin::Has),
    ("__has_builtin", Builtin::Has),
];

/// The host's part of include processing: which file a header name denotes, and its
/// bytes.
pub trait Headers {
    /// The file that `name` denotes when included from the file called `from`
    /// (`None` for the main file). `angled` selects the search of `<...` names;
    /// quoted names may also be found next to the including file. `after` names the
    /// search directory to skip, for `#include_next`; when it is `None` the search
    /// starts at the first directory. Returns the file's name and bytes.
    fn resolve(&mut self, name: &str, angled: bool, from: Option<&str>, after: Option<&str>) -> Option<Header>;
}

/// A `#warning` directive that was reached in an active region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Warning {
    pub line: u32,
    pub file: String,
    /// The text after the directive's word.
    pub text: String,
}

/// A resolved header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    /// The name the file is known by from now on.
    pub name: String,
    /// The search directory the file was found in, which `#include_next` inside it
    /// skips. `None` when the name was itself a path, as for the primary file: the
    /// search of a `#include_next` inside such a file then starts at the first
    /// directory, which is how GCC treats the primary file.
    pub directory: Option<String>,
    pub bytes: Vec<u8>,
}

/// Headers held in memory, for tests: a quoted name is looked up next to the
/// including file and then in the search directories; an angled name in the search
/// directories only. Names use `/` as separator.
#[derive(Debug, Default)]
pub struct MemoryHeaders {
    /// Path to contents.
    pub files: HashMap<String, Vec<u8>>,
    pub directories: Vec<String>,
}

impl Headers for MemoryHeaders {
    fn resolve(&mut self, name: &str, angled: bool, from: Option<&str>, after: Option<&str>) -> Option<Header> {
        let lookup = |path: String, directory: Option<String>| {
            self.files.get(&path).map(|bytes| Header { name: path, directory, bytes: bytes.clone() })
        };
        // A name that is itself a path needs no directory.
        if after.is_none()
            && let Some(found) = lookup(name.to_string(), None)
        {
            return Some(found);
        }
        let mut directories: Vec<String> = Vec::new();
        if !angled {
            directories.extend(from.and_then(|from| from.rsplit_once('/')).map(|(directory, _)| directory.to_string()));
        }
        directories.extend(self.directories.iter().cloned());
        // With `after`, the search starts in the directory after the one named.
        let start = after
            .and_then(|skip| directories.iter().position(|directory| directory == skip))
            .map_or(0, |position| position + 1);
        directories.into_iter().skip(start).find_map(|directory| {
            let path = if directory.is_empty() { name.to_string() } else { format!("{directory}/{name}") };
            lookup(path, Some(directory))
        })
    }
}

/// Headers on disk: a quoted name is looked up next to the including file and then
/// in the search directories; an angled name in the search directories only.
#[derive(Debug, Default, Clone)]
pub struct DiskHeaders {
    pub directories: Vec<std::path::PathBuf>,
}

impl Headers for DiskHeaders {
    fn resolve(&mut self, name: &str, angled: bool, from: Option<&str>, after: Option<&str>) -> Option<Header> {
        let read = |path: &std::path::Path, directory: Option<String>| {
            std::fs::read(path).ok().map(|bytes| Header { name: path.to_string_lossy().into_owned(), directory, bytes })
        };
        // A name that is itself a path needs no directory.
        if after.is_none()
            && let Some(found) = read(std::path::Path::new(name), None)
        {
            return Some(found);
        }
        let mut directories = Vec::new();
        if !angled {
            directories.extend(
                from.and_then(|from| std::path::Path::new(from).parent()).map(|directory| directory.to_path_buf()),
            );
        }
        directories.extend(self.directories.iter().cloned());
        // With `after`, the search starts in the directory after the one named.
        let start = after
            .and_then(|skip| directories.iter().position(|directory| directory.to_string_lossy() == skip))
            .map_or(0, |position| position + 1);
        directories.into_iter().skip(start).find_map(|directory| {
            let path = directory.join(name);
            read(&path, Some(directory.to_string_lossy().into_owned()))
        })
    }
}

/// The directives of a file between its segments of ordinary tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Directive {
    pub kind: DirectiveKind,
    /// The tokens after the directive's word: the defined name and body, the
    /// condition, the header name.
    pub operands: TokenList,
    /// For a `#define`: the decoded definition, or the error the malformed line
    /// carries, raised only when the walk reaches the directive in an active region,
    /// as GCC does. `None` for every other kind.
    pub define: Option<std::result::Result<hearth_abi::pp::directive::Define, PpError>>,
}

/// A file lexed and decoded, with indices into its own token list.
#[derive(Debug)]
pub struct Prepared {
    pub slab: Vec<u8>,
    /// The file's tokens, then the parameter names of every definition.
    pub tokens: Vec<Token>,
    /// Segments of ordinary tokens and the directives between them, in order: the
    /// segment before directive 0, directive 0, the segment between directives 0
    /// and 1, and so on. The first segment starts the file.
    pub segments: Vec<TokenList>,
    pub directives: Vec<Directive>,
}

/// The result of preprocessing a translation unit.
#[derive(Debug)]
pub struct Expansion {
    /// The resulting tokens in order.
    pub output: Vec<PpToken>,
    /// The spelling arena the output's generated tokens refer to.
    pub arena: Vec<u8>,
    /// The files the output's other tokens refer to, by their `file` index.
    pub slabs: Vec<Vec<u8>>,
}

/// Lexes `source` and decodes its directives.
pub fn prepare(source: &[u8]) -> Result<Prepared, PpError> {
    let slab = source.to_vec();
    // The file's tokens, then the parameter names of its definitions.
    let mut tokens = crate::reference::lex(source);
    let file_tokens = tokens.len() as u32;
    let mut segments = Vec::new();
    let mut directives = Vec::new();
    let mut segment_start = 0u32;
    let mut index = 0u32;
    while index < tokens.len() as u32 {
        let token = tokens[index as usize];
        if token.kind != TokenKind::Hash || token.flags & FLAG_STARTS_LINE == 0 {
            index += 1;
            continue;
        }
        let end = line_end(&tokens, index + 1, file_tokens);
        segments.push(TokenList::Input { start: segment_start, end: index });
        let kind = directive_kind(&slab, &tokens, index, end);
        let mut directive = Directive { kind, operands: TokenList::Input { start: index + 2, end }, define: None };
        if kind == DirectiveKind::Define {
            // The parameter names are appended after the file's tokens, where the
            // decoder's reader never looks: it reads the directive's line only.
            let base = tokens.len() as u32;
            let mut parameters = Vec::new();
            let define = decode_define(
                |at| tokens[at as usize],
                |a, b| adjacent(&slab, tokens[a as usize], tokens[b as usize]),
                |token| {
                    parameters.push(token);
                    base + parameters.len() as u32 - 1
                },
                |at| token_hash(&slab, tokens[at as usize]),
                index,
                end,
            );
            tokens.extend(parameters);
            directive.define = Some(define);
        }
        directives.push(directive);
        index = end;
        segment_start = end;
    }
    segments.push(TokenList::Input { start: segment_start, end: file_tokens });
    Ok(Prepared { slab, tokens, segments, directives })
}

/// The index of the first token after the directive that starts at `after_hash`: the
/// next token that starts a line, or the end of the file.
fn line_end(tokens: &[Token], after_hash: u32, limit: u32) -> u32 {
    tokens
        .iter()
        .enumerate()
        .skip(after_hash as usize)
        .take((limit - after_hash) as usize)
        .find(|(_, token)| token.flags & FLAG_STARTS_LINE != 0)
        .map_or(limit, |(index, _)| index as u32)
}

fn directive_kind(slab: &[u8], tokens: &[Token], hash: u32, end: u32) -> DirectiveKind {
    let word = (hash + 1 < end).then(|| {
        let token = tokens[(hash + 1) as usize];
        (token_hash(slab, token), token.kind == TokenKind::Number)
    });
    hearth_abi::pp::directive::directive_kind(word.map(|(hash, _)| hash), word.is_some_and(|(_, number)| number))
}

/// The bytes of a source token's spelling without spliced line endings.
pub fn spelling_bytes(slab: &[u8], off: u32, len: u32) -> Vec<u8> {
    spelling(slab, &[], PpToken { off, len, line: 0, kind: 0, file: 0, hide: NO_HIDE, space: false })
}

/// The [`name_hash`] of a lexer token's spelling.
pub fn token_hash_public(slab: &[u8], token: Token) -> u64 {
    token_hash(slab, token)
}

fn token_hash(slab: &[u8], token: Token) -> u64 {
    name_hash(&spelling(
        slab,
        &[],
        PpToken {
            off: token.off,
            len: token.len,
            line: token.line,
            kind: token.kind as u16,
            file: 0,
            hide: NO_HIDE,
            space: false,
        },
    ))
}

/// The bytes of a token's spelling, without spliced line endings. Tokens of the
/// spelling arena read from `arena`, the others from `slab`.
fn spelling(slab: &[u8], arena: &[u8], token: PpToken) -> Vec<u8> {
    let mut out = Vec::with_capacity(token.len as usize);
    spelling_into(slab, arena, token, &mut out);
    out
}

/// As [`spelling`], into `out` after clearing it: a reader of many spellings keeps
/// one buffer.
pub fn spelling_into(slab: &[u8], arena: &[u8], token: PpToken, out: &mut Vec<u8>) {
    let (bytes, off, len) = if token.file == SPELLING_ARENA {
        (arena, token.off as usize, token.len as usize)
    } else {
        (slab, token.off as usize, token.len as usize)
    };
    let end = off + len;
    out.clear();
    let mut index = off;
    while index < end {
        if bytes[index] == b'\\' && index + 1 < end && bytes[index + 1] == b'\n' {
            index += 2;
            continue;
        }
        if bytes[index] == b'\\' && index + 2 < end && bytes[index + 1] == b'\r' && bytes[index + 2] == b'\n' {
            index += 3;
            continue;
        }
        out.push(bytes[index]);
        index += 1;
    }
}

/// Whether nothing but a line splice lies between the end of `a` and the start of
/// `b`.
fn adjacent(slab: &[u8], a: Token, b: Token) -> bool {
    let gap = &slab[a.off as usize + a.len as usize..b.off as usize];
    gap.is_empty() || gap == b"\\\n" || gap == b"\\\r\n"
}

/// One conditional group the walk is inside.
#[derive(Debug, Clone, Copy)]
struct Group {
    /// Whether a branch of the group has been taken; an `#elif` or `#else` after
    /// that is inactive.
    taken: bool,
    /// Whether the branch is active, given the activity around the group.
    active: bool,
    /// Whether `#else` has been read.
    else_seen: bool,
    line: u32,
}

/// A segment of ordinary tokens the walk found active, with the state the expansion
/// needs: the file it lies in (for `__FILE__`) and the line mapping in force.
#[derive(Debug, Clone)]
pub struct SegmentRecord {
    /// The tokens, by index into the unit's token stream.
    pub tokens: TokenList,
    pub file: usize,
    pub line_map: Option<LineMap>,
    /// The macro table position of the segment: the index of the segment, which is
    /// the number of segments before it.
    pub position: u32,
    /// The include depth of the file, zero for the main file.
    pub depth: u32,
}

/// A change to the macro table, at a position of the preprocessing order: the number
/// of segments emitted before it. The definition in force at a position is the one
/// of the latest event for the name at or before it.
#[derive(Debug, Clone, Copy)]
pub struct Event {
    pub name: u64,
    pub position: u32,
    pub kind: EventKind,
}

#[derive(Debug, Clone, Copy)]
pub enum EventKind {
    Undef,
    /// The macro; a builtin's macro carries its name and, for one that takes an
    /// operand, the function-like form.
    Define(Macro),
    Builtin(Macro),
}

/// A file of the unit as the context holds it.
#[derive(Clone)]
struct File {
    name: String,
    /// How many parameter name tokens of the file's `#define` lines follow its own
    /// tokens in the unit's token list.
    params_count: u32,
    /// The search directory the file was found in, if any.
    directory: Option<String>,
    slab: Vec<u8>,
    /// Segments and directives as [`prepare`] found them, shifted into the unit's
    /// token stream.
    segments: Vec<TokenList>,
    directives: Vec<Directive>,
    /// The file carries `#pragma once`.
    once: bool,
    /// The file has been entered before.
    entered: bool,
}

/// The line numbering a `#line` directive sets: from physical line `from` on, lines
/// count from `to`, and the file is called `name` when that is set.
/// A `#line` mapping in force: lines `from` and up in the file are reported as
/// `to` and up, in the file `name` when it is given.
#[derive(Debug, Clone)]
pub struct LineMap {
    pub from: u32,
    pub to: u32,
    pub name: Option<String>,
}

/// The context of the host preprocessor: the unit's files, the macro table and the
/// storage of the expansion in progress.
pub struct HostContext {
    headers: Box<dyn Headers>,
    files: Vec<File>,
    /// Where each file's tokens begin in `tokens`.
    file_starts: Vec<u32>,
    /// The tokens of every file in order, then the parameter names of the
    /// definitions.
    tokens: Vec<Token>,
    /// The file whose tokens are being read, and its line numbering.
    current: usize,
    line_map: Option<LineMap>,
    base_file: String,
    include_depth: u32,
    generated: Vec<PpToken>,
    arena: Vec<u8>,
    /// Hide-set nodes: the node before each one and the name it adds.
    hides: HideSets,
    /// The macro table: every change in preprocessing order, and per name the
    /// indices of its changes.
    events: Vec<Event>,
    by_name: HashMap<u64, Vec<u32>>,
    /// The position being expanded: the number of segments emitted so far.
    position: u32,
    /// The active segments in preprocessing order.
    segments: Vec<SegmentRecord>,
    /// The attributes, builtins and features the compiler answers `__has_*` with.
    supported: Vec<u64>,
    /// The length of the spelling arena before the walk expanded anything: the
    /// names of the builtins, which a worker's context shares.
    shared_len: u32,
    /// The answers given to `__has_include` so far, for the expansion workers.
    has_includes: Vec<hearth_abi::pp::worker::HasIncludeAnswer>,
    /// The header a `MissingHeader` error names: the file that included it, the name
    /// as written, and the line. The error itself carries the line only.
    missing: Option<(String, String, u32)>,
    /// The bounds of the arguments of the substitutions in progress, innermost last.
    bounds: Vec<u32>,
    /// The result of the expansion.
    output: Vec<PpToken>,
    /// The results of argument expansions.
    arguments: Vec<PpToken>,
    /// The `#warning` directives reached, in preprocessing order.
    warnings: Vec<Warning>,
    counter: u32,
}

impl HostContext {
    /// A context for a unit whose main file is read through `headers` under `main`.
    pub fn new(headers: Box<dyn Headers>, main: &str) -> Self {
        Self {
            headers,
            files: Vec::new(),
            file_starts: Vec::new(),
            tokens: Vec::new(),
            current: 0,
            line_map: None,
            base_file: main.to_string(),
            include_depth: 0,
            generated: Vec::new(),
            arena: Vec::new(),
            hides: HideSets::default(),
            events: Vec::new(),
            by_name: HashMap::new(),
            position: 0,
            segments: Vec::new(),
            supported: Vec::new(),
            shared_len: 0,
            has_includes: Vec::new(),
            missing: None,
            bounds: Vec::new(),
            output: Vec::new(),
            arguments: Vec::new(),
            warnings: Vec::new(),
            counter: 0,
        }
    }

    /// Adds a file to the unit and returns its index.
    fn add_file(&mut self, header: Header) -> Result<usize, PpError> {
        if self.files.len() == MAX_FILES {
            return Err(PpError::TooManyFiles);
        }
        let prepared = prepare(&header.bytes)?;
        let start = self.tokens.len() as u32;
        let shift = |list: TokenList| match list {
            TokenList::Input { start: from, end } => TokenList::Input { start: from + start, end: end + start },
            TokenList::Generated { start, end } => TokenList::Generated { start, end },
        };
        let file_tokens = prepared.segments.last().map_or(0, |segment| segment.start() + segment.len());
        let file = File {
            name: header.name,
            params_count: prepared.tokens.len() as u32 - file_tokens,
            directory: header.directory,
            slab: prepared.slab,
            segments: prepared.segments.iter().map(|list| shift(*list)).collect(),
            directives: prepared
                .directives
                .iter()
                .map(|directive| Directive {
                    operands: shift(directive.operands),
                    define: directive.define.map(|define| {
                        define.map(|define| hearth_abi::pp::directive::Define {
                            name: define.name + start,
                            function_like: define.function_like,
                            parameters: shift(define.parameters),
                            variadic: define.variadic,
                            body: shift(define.body),
                        })
                    }),
                    kind: directive.kind,
                })
                .collect(),
            once: false,
            entered: false,
        };
        self.file_starts.push(start);
        self.tokens.extend(prepared.tokens);
        self.files.push(file);
        Ok(self.files.len() - 1)
    }

    fn current_name(&self) -> &str {
        match &self.line_map {
            Some(LineMap { name: Some(name), .. }) => name,
            _ => &self.files[self.current].name,
        }
    }

    /// A token of the stream, with the file it belongs to and the line numbering in
    /// force for that file.
    fn pp_token(&self, index: u32, token: Token) -> PpToken {
        let file = self.file_starts.partition_point(|&start| start <= index).saturating_sub(1);
        let space = token.flags & FLAG_STARTS_LINE != 0
            || (token.off > 0 && lex_state::is_space(self.files[file].slab[token.off as usize - 1]));
        let line = match &self.line_map {
            Some(map) if token.line >= map.from => token.line - map.from + map.to,
            _ => token.line,
        };
        PpToken {
            off: token.off,
            len: token.len,
            line,
            kind: token.kind as u16,
            file: file as u16,
            hide: NO_HIDE,
            space,
        }
    }

    /// The names `__has_attribute`, `__has_builtin`, `__has_c_attribute`,
    /// `__has_feature` and `__has_extension` answer true for. The compiler's driver
    /// sets them to what it implements; none until it does.
    pub fn set_supported(&mut self, names: &[&str]) {
        self.supported = names.iter().map(|name| name_hash(name.as_bytes())).collect();
    }

    /// The number of files the unit reached.
    /// The `#warning` directives the preprocessing reached.
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }

    /// The active segments in preprocessing order. Segment `i` is expanded with every
    /// macro table event of position `i` or less in force.
    pub fn segments(&self) -> &[SegmentRecord] {
        &self.segments
    }

    /// The changes to the macro table in preprocessing order.
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// The names of the unit's files in the order the walk reached them, which is the
    /// order the device lays them out.
    pub fn file_names(&self) -> Vec<&str> {
        self.files.iter().map(|file| file.name.as_str()).collect()
    }

    /// The files' contents in the order the walk reached them.
    pub fn file_sources(&self) -> Vec<&[u8]> {
        self.files.iter().map(|file| file.slab.as_slice()).collect()
    }

    /// The name hashes the `__has_*` builtins answer true for.
    pub fn supported(&self) -> &[u64] {
        &self.supported
    }

    /// The header a `MissingHeader` error named: the including file, the header's
    /// name as written, and the line of the `#include`.
    pub fn missing_header(&self) -> Option<(&str, &str, u32)> {
        self.missing.as_ref().map(|(file, name, line)| (file.as_str(), name.as_str(), *line))
    }

    /// The answers given to `__has_include` and `__has_include_next` during the walk,
    /// sorted by file and operand.
    pub fn has_includes(&self) -> Vec<hearth_abi::pp::worker::HasIncludeAnswer> {
        let mut answers = self.has_includes.clone();
        answers.sort_unstable_by_key(|answer| (answer.includer, answer.operand));
        answers.dedup_by_key(|answer| (answer.includer, answer.operand));
        answers
    }

    /// The spelling arena: the builtins' names first, then the walk's own spellings.
    pub fn arena(&self) -> &[u8] {
        &self.arena
    }

    /// The length of the arena's shared part: the builtins' names.
    pub fn shared_len(&self) -> u32 {
        self.shared_len
    }

    /// The unit's tokens in the walk's order: each file's tokens, then the parameter
    /// names of its `#define` lines.
    pub fn tokens(&self) -> &[Token] {
        &self.tokens
    }

    /// The index in `tokens` of each file's first token.
    /// The index in `tokens` of every file's first token.
    pub fn file_starts(&self) -> &[u32] {
        &self.file_starts
    }

    pub fn file_starts_of(&self, index: u32) -> usize {
        self.file_starts.partition_point(|&start| start <= index).saturating_sub(1)
    }

    /// Per file: how many parameter name tokens follow the file's own tokens.
    pub fn file_param_counts(&self) -> Vec<u32> {
        self.files.iter().map(|file| file.params_count).collect()
    }

    /// The name of the main file as `__BASE_FILE__` reports it.
    pub fn base_file_name(&self) -> &str {
        &self.base_file
    }

    /// A worker's context over this unit: the files, the tokens, the macro table and
    /// the builtins' spellings, with empty expansion storage. `headers` serves
    /// `__has_include`, which the worker may meet.
    pub fn fork(&self, headers: Box<dyn Headers>) -> Self {
        Self {
            headers,
            files: self.files.clone(),
            file_starts: self.file_starts.clone(),
            tokens: self.tokens.clone(),
            current: 0,
            line_map: None,
            base_file: self.base_file.clone(),
            include_depth: 0,
            generated: Vec::new(),
            arena: self.arena[..self.shared_len as usize].to_vec(),
            hides: HideSets::default(),
            events: self.events.clone(),
            by_name: self.by_name.clone(),
            has_includes: self.has_includes.clone(),
            missing: None,
            bounds: Vec::new(),
            position: 0,
            segments: Vec::new(),
            supported: self.supported.clone(),
            shared_len: self.shared_len,
            output: Vec::new(),
            arguments: Vec::new(),
            warnings: Vec::new(),
            counter: 0,
        }
    }

    /// Expands the tokens `start..limit` of `segment` as one worker does, with the
    /// segment's position in the macro table, its file and line mapping. Source
    /// tokens from `limit` on are not read unless an invocation that began before
    /// it takes them. Returns the result and how far the segment was read: one past
    /// the last token consumed, which may lie past `limit`.
    pub fn expand_segment_range(
        &mut self,
        segment: &SegmentRecord,
        start: u32,
        limit: u32,
    ) -> Result<(Vec<PpToken>, u32), PpError> {
        self.current = segment.file;
        self.line_map = segment.line_map.clone();
        self.include_depth = segment.depth + 1;
        self.position = segment.position;
        self.output.clear();
        let consumed =
            Expander::new(&mut *self).expand_range(start, limit, segment.tokens.start() + segment.tokens.len())?;
        Ok((std::mem::take(&mut self.output), consumed))
    }

    /// Expands every segment of the unit in ranges of at most `range_len` tokens, one
    /// worker after another as the GPU does: a worker whose invocation reads past its
    /// range's end hands the next worker the position it reached, and that worker
    /// starts there. The result equals the walk's own expansion.
    pub fn expand_in_ranges(
        &self,
        headers: Box<dyn Headers>,
        range_len: u32,
    ) -> Result<(Vec<PpToken>, Vec<u8>), PpError> {
        let mut worker = self.fork(headers);
        let mut output = Vec::new();
        for segment in &self.segments {
            let end = segment.tokens.start() + segment.tokens.len();
            let mut start = segment.tokens.start();
            while start < end {
                let limit = (start / range_len + 1) * range_len;
                let (tokens, consumed) = worker.expand_segment_range(segment, start, limit.min(end))?;
                output.extend(tokens);
                assert!(consumed > start, "a worker reads at least one token");
                start = consumed;
            }
        }
        Ok((output, worker.arena))
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    /// Registers a macro decoded from a `#define` line.
    fn define(&mut self, define: hearth_abi::pp::directive::Define) -> Result<(), PpError> {
        let name = self.input(define.name);
        let macro_ = Macro {
            name,
            invoked_at: 0,
            function_like: define.function_like,
            parameters: define.parameters,
            variadic: define.variadic,
            body: define.body,
            builtin: None,
        };
        let hash = self.name_of(name);
        self.record(hash, EventKind::Define(macro_));
        Ok(())
    }

    fn define_builtin(&mut self, name: &str, builtin: Builtin) -> Result<(), PpError> {
        let hash = name_hash(name.as_bytes());
        let off = self.arena.len() as u32;
        self.arena.extend_from_slice(name.as_bytes());
        let name = PpToken {
            off,
            len: name.len() as u32,
            line: 0,
            kind: TokenKind::Identifier as u16,
            file: SPELLING_ARENA,
            hide: NO_HIDE,
            space: false,
        };
        let takes_operand = builtin.takes_operand();
        self.record(
            hash,
            EventKind::Builtin(Macro {
                name,
                invoked_at: 0,
                function_like: takes_operand,
                parameters: TokenList::EMPTY,
                variadic: None,
                body: TokenList::EMPTY,
                builtin: Some(builtin),
            }),
        );
        Ok(())
    }

    fn undefine(&mut self, name: PpToken) {
        let hash = self.name_of(name);
        self.record(hash, EventKind::Undef);
    }

    /// Appends a change to the macro table at the current position.
    fn record(&mut self, name: u64, kind: EventKind) {
        let index = self.events.len() as u32;
        self.events.push(Event { name, position: self.position, kind });
        self.by_name.entry(name).or_default().push(index);
    }

    fn literal(&mut self, bytes: &[u8], kind: TokenKind, at: PpToken) -> Result<PpToken, PpError> {
        let off = self.arena.len() as u32;
        self.arena.extend_from_slice(bytes);
        Ok(PpToken {
            off,
            len: bytes.len() as u32,
            line: at.line,
            kind: kind as u16,
            file: SPELLING_ARENA,
            hide: NO_HIDE,
            space: at.space,
        })
    }

    /// Token `index` of a list.
    fn token_at(&mut self, list: TokenList, index: u32) -> PpToken {
        match list {
            TokenList::Input { start, .. } => self.input(start + index),
            TokenList::Generated { start, .. } => self.generated(start + index),
        }
    }

    /// The text of a list's tokens, with a space where a token had whitespace
    /// before it. For header names, pragmas and the arguments of `#line`.
    /// The hash of an operand's spelling for the workers' table of `__has_include`
    /// answers, computed as they compute it.
    fn has_include_operand(&mut self, list: TokenList) -> u64 {
        let mut hasher = hearth_abi::pp::expand::NameHasher::new();
        for index in 0..list.len() {
            let token = self.token_at(list, index);
            if index > 0 && token.space {
                hasher.push(b' ');
            }
            for byte in self.spelling_of(token) {
                hasher.push(byte);
            }
        }
        hasher.finish()
    }

    fn text_of(&mut self, list: TokenList) -> String {
        let mut text = String::new();
        for index in 0..list.len() {
            let token = self.token_at(list, index);
            if index > 0 && token.space {
                text.push(' ');
            }
            text.push_str(&String::from_utf8_lossy(&self.spelling_of(token)));
        }
        text
    }

    /// The header name an `#include` line names and whether it was angled. A name
    /// that is not written as `<...` or `"..."` is expanded first.
    fn header_name(&mut self, operands: TokenList) -> Result<Option<(String, bool)>, PpError> {
        if operands.is_empty() {
            return Err(PpError::MalformedDirective { line: self.line_of(operands.start()) });
        }
        let first = self.input(operands.start());
        let text = if first.is(TokenKind::Less) || first.kind == TokenKind::StringLiteral as u16 {
            self.text_of(operands)
        } else {
            // A computed include: the line is expanded, and the result is read.
            let output_start = self.output.len();
            Expander::new(&mut *self).expand(operands)?;
            let expanded = self.output.split_off(output_start);
            let mut text = String::new();
            for token in &expanded {
                text.push_str(&String::from_utf8_lossy(&self.spelling_of(*token)));
            }
            text
        };
        let text = text.trim();
        if text.starts_with('<') {
            return match text.strip_suffix('>') {
                Some(name) => Ok(Some((name[1..].to_string(), true))),
                None => Err(PpError::MalformedDirective { line: first.line }),
            };
        }
        if text.starts_with('"') && text.ends_with('"') && text.len() >= 2 {
            return Ok(Some((text[1..text.len() - 1].to_string(), false)));
        }
        Err(PpError::MalformedDirective { line: first.line })
    }

    fn line_of(&self, index: u32) -> u32 {
        self.tokens.get(index as usize).map_or(0, |token| token.line)
    }

    /// The file an include names, resolved through the headers; `None` when the
    /// file is not to be entered again because of `#pragma once`.
    fn resolve_include(&mut self, directive: &Directive, next: bool) -> Result<Option<usize>, PpError> {
        let Some((name, angled)) = self.header_name(directive.operands)? else { return Ok(None) };
        let from = Some(self.files[self.current].name.clone());
        // `#include_next` skips the directory the current file was found in. A file
        // that no search found, the primary file among them, has none, and the search
        // then starts at the first directory.
        let after = if next { self.files[self.current].directory.clone() } else { None };
        let line = self.line_of(directive.operands.start());
        let Some(header) = self.headers.resolve(&name, angled, from.as_deref(), after.as_deref()) else {
            self.missing = Some((self.files[self.current].name.clone(), name, line));
            return Err(PpError::MissingHeader { line });
        };
        if let Some(found) = self.files.iter().position(|file| file.name == header.name) {
            if self.files[found].once && self.files[found].entered {
                return Ok(None);
            }
            if self.files.len() == MAX_FILES {
                return Err(PpError::TooManyFiles);
            }
            // The file is known; its bytes do not change.
            return Ok(Some(found));
        }
        Ok(Some(self.add_file(header)?))
    }

    /// Walks a file: a segment, then the directive after it, and so on. Conditional
    /// groups decide which segments and definitions are active; `#include` enters
    /// another file before the walk continues.
    fn walk(&mut self, file: usize) -> Result<(), PpError> {
        if self.include_depth == MAX_INCLUDE_DEPTH {
            return Err(PpError::IncludeTooDeep { line: 0 });
        }
        self.include_depth += 1;
        self.files[file].entered = true;
        let (segments, directives) = (self.files[file].segments.clone(), self.files[file].directives.clone());
        let saved = (self.current, self.line_map.take());
        self.current = file;
        self.line_map = None;
        let mut groups: Vec<Group> = Vec::new();
        for (index, segment) in segments.iter().enumerate() {
            let around = groups.last().is_none_or(|group| group.active);
            if around && !segment.is_empty() {
                self.segments.push(SegmentRecord {
                    tokens: *segment,
                    file,
                    line_map: self.line_map.clone(),
                    position: self.segments.len() as u32,
                    depth: self.include_depth - 1,
                });
                // The segment is the position being expanded: the macro table as it
                // stands after every change before the segment applies to it.
                self.position = self.segments.len() as u32 - 1;
                Expander::new(&mut *self).expand(*segment)?;
            }
            let Some(directive) = directives.get(index) else { continue };
            // A directive sees every segment emitted so far, and its changes to the
            // table take their position from the same count.
            self.position = self.segments.len() as u32;
            let line = self.line_of(directive.operands.start().saturating_sub(2));
            match directive.kind {
                DirectiveKind::Define if around => {
                    // A `#define` line always carries its decoding, well formed or not.
                    match directive.define {
                        Some(Ok(define)) => self.define(define)?,
                        Some(Err(error)) => return Err(error),
                        None => return Err(PpError::MalformedDirective { line }),
                    }
                }
                DirectiveKind::Undef if around => {
                    let name = self.input(directive.operands.start());
                    self.undefine(name);
                }
                DirectiveKind::If | DirectiveKind::Ifdef | DirectiveKind::Ifndef => {
                    let active = around && self.directive_condition(directive.kind, directive.operands)?;
                    groups.push(Group { taken: active, active, else_seen: false, line });
                }
                DirectiveKind::Elif | DirectiveKind::Elifdef | DirectiveKind::Elifndef => {
                    let parent = groups.get(groups.len().wrapping_sub(2)).is_none_or(|group| group.active);
                    let taken = groups.last().is_some_and(|group| group.taken);
                    let active = parent && !taken && self.directive_condition(directive.kind, directive.operands)?;
                    let group = groups.last_mut().ok_or(PpError::ConditionalStructure { line })?;
                    group.taken |= active;
                    group.active = active;
                }
                DirectiveKind::Else => {
                    let parent = groups.get(groups.len().wrapping_sub(2)).is_none_or(|group| group.active);
                    let group = groups.last_mut().ok_or(PpError::ConditionalStructure { line })?;
                    if group.else_seen {
                        return Err(PpError::ConditionalStructure { line });
                    }
                    group.active = parent && !group.taken;
                    group.taken = true;
                    group.else_seen = true;
                }
                DirectiveKind::Endif => {
                    if groups.pop().is_none() {
                        return Err(PpError::ConditionalStructure { line });
                    }
                }
                DirectiveKind::Include if around => {
                    if let Some(target) = self.resolve_include(directive, false)? {
                        self.walk(target)?;
                        self.current = file;
                    }
                }
                DirectiveKind::IncludeNext if around => {
                    if let Some(target) = self.resolve_include(directive, true)? {
                        self.walk(target)?;
                        self.current = file;
                    }
                }
                DirectiveKind::Line if around => self.apply_line(directive.operands)?,
                DirectiveKind::Pragma if around => self.files[file].once |= self.pragma_is_once(directive.operands),
                DirectiveKind::Error if around => return Err(PpError::ErrorDirective { line }),
                DirectiveKind::Warning if around => {
                    let text = self.text_of(directive.operands);
                    let file = self.files[file].name.clone();
                    self.warnings.push(Warning { line, file, text });
                }
                // In an active region these have no effect on the token stream; in an
                // inactive one nothing has.
                DirectiveKind::Marker | DirectiveKind::Null => {}
                DirectiveKind::Warning => {}
                DirectiveKind::Error | DirectiveKind::Pragma => {}
                DirectiveKind::Define
                | DirectiveKind::Undef
                | DirectiveKind::Include
                | DirectiveKind::IncludeNext
                | DirectiveKind::Line => {}
                DirectiveKind::Unknown if around => return Err(PpError::UnknownDirective { line }),
                DirectiveKind::Unknown => {}
            }
        }
        if let Some(group) = groups.last() {
            return Err(PpError::ConditionalStructure { line: group.line });
        }
        self.current = saved.0;
        self.line_map = saved.1;
        self.include_depth -= 1;
        Ok(())
    }

    fn pragma_is_once(&mut self, operands: TokenList) -> bool {
        self.text_of(operands).trim() == "once"
    }

    /// Applies `#line N` or `#line N "file"` to the lines that follow.
    fn apply_line(&mut self, operands: TokenList) -> Result<(), PpError> {
        let line = self.line_of(operands.start());
        if operands.is_empty() {
            return Err(PpError::MalformedDirective { line });
        }
        let first = self.input(operands.start());
        if first.is_name() {
            // A computed `#line`: expanded first.
            let output_start = self.output.len();
            Expander::new(&mut *self).expand(operands)?;
            let expanded = self.output.split_off(output_start);
            let start = self.generated_len();
            for token in &expanded {
                self.push(*token)?;
            }
            return self.apply_line(TokenList::Generated { start, end: self.generated_len() });
        }
        let number = self.input(operands.start());
        if number.kind != TokenKind::Number as u16 {
            return Err(PpError::MalformedDirective { line });
        }
        let to = self.text_of(TokenList::Input { start: operands.start(), end: operands.start() + 1 });
        let Ok(to) = to.trim().parse::<u32>() else {
            return Err(PpError::MalformedDirective { line });
        };
        let rest = TokenList::Input { start: operands.start() + 1, end: operands.start() + operands.len() };
        let name = if rest.is_empty() {
            None
        } else {
            let text = self.text_of(rest);
            let trimmed = text.trim();
            if !(trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2) {
                return Err(PpError::MalformedDirective { line });
            }
            Some(trimmed[1..trimmed.len() - 1].to_string())
        };
        // The next line is numbered `to`.
        self.line_map = Some(LineMap { from: line + 1, to, name });
        Ok(())
    }

    fn spelling_of(&self, token: PpToken) -> Vec<u8> {
        spelling(self.slab_of(token), self.arena.as_slice(), token)
    }

    fn slab_of(&self, token: PpToken) -> &[u8] {
        if token.file == SPELLING_ARENA { &[] } else { self.files[token.file as usize].slab.as_slice() }
    }

    /// The truth of an `#if` or `#elif` expression, or of an `#ifdef` or `#ifndef`
    /// test.
    fn directive_condition(&mut self, kind: DirectiveKind, operands: TokenList) -> Result<bool, PpError> {
        match kind {
            DirectiveKind::If | DirectiveKind::Elif => self.condition(operands),
            DirectiveKind::Ifdef | DirectiveKind::Ifndef | DirectiveKind::Elifdef | DirectiveKind::Elifndef => {
                let name = self.input(operands.start());
                let defined = match name.is_name().then(|| self.name_of(name)) {
                    Some(hash) => self.lookup(hash).is_some(),
                    None => false,
                };
                Ok(match kind {
                    DirectiveKind::Ifndef | DirectiveKind::Elifndef => !defined,
                    _ => defined,
                })
            }
            // The walk asks only about directives that open or continue a group.
            _ => Err(PpError::ConditionalStructure { line: self.line_of(operands.start()) }),
        }
    }

    /// Evaluates a controlling expression: the operands of `defined` are replaced
    /// while the expression is as written, the rest is expanded with the table as
    /// it stands, and the result is evaluated.
    fn condition(&mut self, operands: TokenList) -> Result<bool, PpError> {
        let start = self.generated_len();
        expr::replace_defined(self, operands.start(), operands.len(), |context, part| match part {
            Part::Token(token) => context.push(token),
            Part::Digit(digit, at) => {
                let token = context.number(u64::from(digit), at)?;
                context.push(token)
            }
        })?;
        let expression = TokenList::Generated { start, end: self.generated_len() };
        let output_start = self.output.len();
        Expander::new(&mut *self).expand(expression)?;
        let expanded = self.output.split_off(output_start);
        let copy = |token: PpToken, buffer: &mut [u8; MAX_LITERAL]| {
            let bytes = self.spelling_of(token);
            let len = bytes.len().min(buffer.len());
            buffer[..len].copy_from_slice(&bytes[..len]);
            len
        };
        expr::evaluate(|index| expanded[index as usize], expanded.len() as u32, copy)
    }
}

/// Preprocesses a translation unit whose main file is read through `headers` under
/// `main`, answering every `__has_*` query with false. Returns the expansion and the
/// context, for inspection.
/// The directories `gcc -E` searches for `<...>` headers, in its order, which makes
/// `<stdarg.h>` and `#include_next` resolve as they do for gcc. Requires gcc.
pub fn gcc_include_directories() -> std::io::Result<Vec<std::path::PathBuf>> {
    let output = std::process::Command::new("gcc").args(["-E", "-Wp,-v", "-"]).output()?;
    let listing = String::from_utf8_lossy(&output.stderr);
    let mut directories = Vec::new();
    let mut in_list = false;
    for line in listing.lines() {
        if line.starts_with("#include <...> search starts here:") {
            in_list = true;
        } else if line.starts_with("End of search list.") {
            in_list = false;
        } else if in_list {
            directories.push(std::path::PathBuf::from(line.trim()));
        }
    }
    if directories.is_empty() {
        return Err(std::io::Error::other(format!("gcc listed no include directories:\n{listing}")));
    }
    Ok(directories)
}

pub fn preprocess(headers: Box<dyn Headers>, main: &str) -> Result<(Expansion, HostContext), PpError> {
    preprocess_with(headers, main, &[])
}

/// As [`preprocess`], with the names `supported` answering `__has_*` queries.
/// Why a walk stopped, with what the walk knows about it: the error, and for a
/// missing header the file that included it and the name as written.
#[derive(Debug)]
pub struct WalkError {
    pub error: PpError,
    pub missing_header: Option<(String, String, u32)>,
}

impl std::fmt::Display for WalkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.missing_header {
            Some((file, name, line)) => write!(f, "{}:{}: no header {} found ({:?})", file, line, name, self.error),
            None => write!(f, "{:?}", self.error),
        }
    }
}

/// As [`preprocess_with`], keeping what the walk knows about a missing header.
pub fn preprocess_detailed(
    headers: Box<dyn Headers>,
    main: &str,
    supported: &[&str],
) -> Result<(Expansion, HostContext), WalkError> {
    let mut context = HostContext::new(headers, main);
    context.set_supported(supported);
    for (name, builtin) in BUILTINS {
        context.define_builtin(name, builtin).map_err(|error| WalkError { error, missing_header: None })?;
    }
    context.shared_len = context.arena.len() as u32;
    let header = match context.headers.resolve(main, false, None, None) {
        Some(header) => header,
        None => {
            let error = PpError::MissingHeader { line: 0 };
            return Err(WalkError { error, missing_header: Some((main.to_string(), main.to_string(), 0)) });
        }
    };
    let file = context.add_file(header).map_err(|error| WalkError { error, missing_header: None })?;
    context.walk(file).map_err(|error| WalkError { error, missing_header: context.missing.take() })?;
    Ok(finish(context))
}

pub fn preprocess_with(
    headers: Box<dyn Headers>,
    main: &str,
    supported: &[&str],
) -> Result<(Expansion, HostContext), PpError> {
    let mut context = HostContext::new(headers, main);
    context.set_supported(supported);
    for (name, builtin) in BUILTINS {
        context.define_builtin(name, builtin)?;
    }
    context.shared_len = context.arena.len() as u32;
    let header = match context.headers.resolve(main, false, None, None) {
        Some(header) => header,
        None => return Err(PpError::MissingHeader { line: 0 }),
    };
    let file = context.add_file(header)?;
    context.walk(file)?;
    Ok(finish(context))
}

/// The walk's output; the context keeps its arena, which a worker forked from it
/// shares at its start.
fn finish(mut context: HostContext) -> (Expansion, HostContext) {
    let expansion = Expansion {
        output: std::mem::take(&mut context.output),
        arena: context.arena.clone(),
        slabs: context.files.iter().map(|file| file.slab.clone()).collect(),
    };
    (expansion, context)
}

/// Preprocesses one source with no headers reachable: the entry point of the
/// tests.
pub fn expand(prepared: &Prepared) -> Result<Expansion, PpError> {
    let mut headers = MemoryHeaders::default();
    headers.files.insert("file.c".to_string(), prepared.slab.clone());
    let (expansion, _) = preprocess(Box::new(headers), "file.c")?;
    Ok(expansion)
}

/// The expansion's spellings separated by single spaces, whatever whitespace they
/// had. Stringizing results keep their inner spaces; comparisons with `gcc` are made
/// on this form.
pub fn render(expansion: &Expansion) -> String {
    expansion
        .output
        .iter()
        .map(|token| {
            String::from_utf8_lossy(&spelling(
                expansion.slabs.get(token.file as usize).map_or(&[], |slab| slab.as_slice()),
                &expansion.arena,
                *token,
            ))
            .into_owned()
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// The host's hide sets: the storage grows as sets are added, and nothing is
/// dropped from it, as the host keeps every set a token refers to.
#[derive(Debug, Default)]
struct HideSets {
    storage: Vec<u64>,
    used: usize,
}

impl HideSets {
    /// Makes room for a set of `entries` names, with the count before them.
    fn reserve(&mut self, entries: usize) {
        let needed = self.used + 1 + entries;
        if self.storage.len() < needed {
            self.storage.resize(needed + 256, 0);
        }
    }

    fn add(&mut self, parent: u32, name: u64) -> Result<u32, PpError> {
        self.reserve(hide::len(&self.storage, parent) + 1);
        let (set, used) = hide::add(&mut self.storage, self.used, parent, name).map_err(hide_full)?;
        self.used = used;
        Ok(set)
    }

    fn has(&self, set: u32, name: u64) -> bool {
        hide::has(&self.storage, set, name)
    }

    fn intersect(&mut self, a: u32, b: u32) -> Result<u32, PpError> {
        let (in_a, in_b) = (hide::len(&self.storage, a), hide::len(&self.storage, b));
        self.reserve(in_a.min(in_b));
        let (set, used) = hide::intersect(&mut self.storage, self.used, a, b).map_err(hide_full)?;
        self.used = used;
        Ok(set)
    }

    fn union(&mut self, a: u32, b: u32) -> Result<u32, PpError> {
        self.reserve(hide::len(&self.storage, a) + hide::len(&self.storage, b));
        let (set, used) = hide::union(&mut self.storage, self.used, a, b).map_err(hide_full)?;
        self.used = used;
        Ok(set)
    }
}

/// The host's hide storage is grown before every operation; that it ran short
/// is not a state the host reaches.
fn hide_full(_: hide::Full) -> PpError {
    PpError::OutOfTokens
}

impl Context for HostContext {
    fn input(&mut self, index: u32) -> PpToken {
        match self.tokens.get(index as usize) {
            Some(token) => self.pp_token(index, *token),
            None => expr::END,
        }
    }

    fn push(&mut self, token: PpToken) -> Result<(), PpError> {
        self.generated.push(token);
        Ok(())
    }

    fn generated(&self, index: u32) -> PpToken {
        self.generated[index as usize]
    }

    fn replace(&mut self, index: u32, token: PpToken) {
        self.generated[index as usize] = token;
    }

    fn generated_len(&self) -> u32 {
        self.generated.len() as u32
    }

    fn emit(&mut self, token: PpToken, argument: bool) -> Result<(), PpError> {
        if argument {
            self.arguments.push(token);
        } else {
            self.output.push(token);
        }
        Ok(())
    }

    fn arguments_len(&self) -> u32 {
        self.arguments.len() as u32
    }

    fn argument(&self, index: u32) -> PpToken {
        self.arguments[index as usize]
    }

    fn store_bounds(&mut self, bounds: &[u32]) -> Result<u32, PpError> {
        let start = self.bounds.len() as u32;
        self.bounds.extend_from_slice(bounds);
        Ok(start)
    }

    fn bound(&self, start: u32, index: u32) -> u32 {
        self.bounds[start as usize + index as usize]
    }

    fn drop_bounds(&mut self, start: u32) {
        self.bounds.truncate(start as usize);
    }

    fn truncate_arguments(&mut self, len: u32) {
        self.arguments.truncate(len as usize);
    }

    fn truncate_work(&mut self, len: u32) {
        self.generated.truncate(len as usize);
    }

    fn name_of(&mut self, token: PpToken) -> u64 {
        name_hash(&self.spelling_of(token))
    }

    fn same_spelling(&mut self, a: PpToken, b: PpToken) -> bool {
        self.spelling_of(a) == self.spelling_of(b)
    }

    fn parameter_hash(&mut self, parameters: TokenList, index: u32) -> u64 {
        let token = match parameters {
            TokenList::Input { start, .. } => self.input(start + index),
            TokenList::Generated { start, .. } => self.generated(start + index),
        };
        self.name_of(token)
    }

    fn paste(&mut self, left: PpToken, right: PpToken) -> Result<PpToken, PpError> {
        let mut bytes = self.spelling_of(left);
        bytes.extend_from_slice(&self.spelling_of(right));
        let mut lexed = Vec::new();
        let count = unsafe {
            hearth_abi::tokenizer::walk_region(
                bytes.as_slice(),
                bytes.len() as u32,
                0,
                bytes.len() as u32,
                left.line,
                false,
                &mut |t| lexed.push(t),
            )
        };
        if count != 1 || lexed[0].len as usize != bytes.len() {
            return Err(PpError::InvalidPaste { line: left.line });
        }
        let kind = TokenKind::from_raw(lexed[0].kind as u16).ok_or(PpError::InvalidPaste { line: left.line })?;
        self.literal(&bytes, kind, left)
    }

    fn stringize(&mut self, tokens: TokenList, at: PpToken) -> Result<PpToken, PpError> {
        let mut bytes = vec![b'"'];
        let mut first = true;
        for index in 0..tokens.len() {
            let token = match tokens {
                TokenList::Generated { start, .. } => self.generated(start + index),
                TokenList::Input { start, .. } => self.input(start + index),
            };
            if !first && token.space {
                bytes.push(b' ');
            }
            let spelling = self.spelling_of(token);
            let literal_kind =
                token.kind == TokenKind::StringLiteral as u16 || token.kind == TokenKind::CharLiteral as u16;
            for &byte in &spelling {
                if literal_kind && (byte == b'\\' || byte == b'"') {
                    bytes.push(b'\\');
                }
                bytes.push(byte);
            }
            first = false;
        }
        bytes.push(b'"');
        self.literal(&bytes, TokenKind::StringLiteral, at)
    }

    fn lookup(&mut self, name: u64) -> Option<Macro> {
        let changes = self.by_name.get(&name)?;
        let index = changes.partition_point(|&index| self.events[index as usize].position <= self.position);
        match self.events[changes[index.checked_sub(1)?] as usize].kind {
            EventKind::Define(mut macro_) => {
                macro_.invoked_at = 0;
                Some(macro_)
            }
            EventKind::Builtin(mut macro_) => {
                macro_.invoked_at = 0;
                Some(macro_)
            }
            EventKind::Undef => None,
        }
    }

    fn hide_add(&mut self, parent: u32, name: u64) -> Result<u32, PpError> {
        self.hides.add(parent, name)
    }

    fn hide_has(&self, hide: u32, name: u64) -> bool {
        self.hides.has(hide, name)
    }

    fn hide_intersect(&mut self, a: u32, b: u32) -> Result<u32, PpError> {
        self.hides.intersect(a, b)
    }

    fn hide_union(&mut self, a: u32, b: u32) -> Result<u32, PpError> {
        self.hides.union(a, b)
    }

    fn builtin(&mut self, builtin: Builtin, operand: Option<TokenList>, at: PpToken) -> Result<PpToken, PpError> {
        let text = match builtin {
            Builtin::Line => at.line.to_string(),
            Builtin::File => format!("\"{}\"", self.current_name()),
            Builtin::BaseFile => format!("\"{}\"", self.base_file),
            Builtin::IncludeLevel => (self.include_depth.saturating_sub(1)).to_string(),
            Builtin::Counter => {
                let value = self.counter;
                self.counter += 1;
                value.to_string()
            }
            Builtin::Date => "\"Jan  1 2027\"".to_string(),
            Builtin::Time => "\"00:00:00\"".to_string(),
            Builtin::Timestamp => "\"Fri Jan  1 00:00:00 2027\"".to_string(),
            Builtin::HasInclude { next } => {
                // The operand is a header name, taken as written. The answer is recorded
                // for the workers, keyed by the file and the operand as written.
                let operand = operand.ok_or(PpError::InvalidBody { line: at.line })?;
                let includer = name_hash(self.files[self.current].name.as_bytes());
                let spelled = self.has_include_operand(operand);
                if let Some(answer) =
                    self.has_includes.iter().find(|answer| answer.includer == includer && answer.operand == spelled)
                {
                    return self.number(u64::from(answer.found), at);
                }
                let found = match self.header_name(operand)? {
                    Some((name, angled)) => {
                        let from = Some(self.files[self.current].name.clone());
                        let after = if next { self.files[self.current].directory.clone() } else { None };
                        self.headers.resolve(&name, angled, from.as_deref(), after.as_deref()).is_some()
                    }
                    None => false,
                };
                self.has_includes.push(hearth_abi::pp::worker::HasIncludeAnswer {
                    includer,
                    operand: spelled,
                    found: u8::from(found),
                });
                u8::from(found).to_string()
            }
            Builtin::Has => {
                // The operand is a name in parentheses.
                let operand = operand.ok_or(PpError::InvalidBody { line: at.line })?;
                let name = self.token_at(operand, 0);
                let found = name.is_name() && {
                    let hash = self.name_of(name);
                    self.supported.contains(&hash)
                };
                u8::from(found).to_string()
            }
        };
        let kind = if text.starts_with('"') { TokenKind::StringLiteral } else { TokenKind::Number };
        self.literal(text.as_bytes(), kind, at)
    }

    fn number(&mut self, value: u64, at: PpToken) -> Result<PpToken, PpError> {
        let text = value.to_string();
        self.literal(text.as_bytes(), TokenKind::Number, at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand_source(source: &str) -> String {
        let prepared = prepare(source.as_bytes()).expect("directives decode");
        let expansion = expand(&prepared).expect("expansion succeeds");
        render(&expansion)
    }

    #[test]
    fn standard_example_3() {
        let source = concat!(
            "#define x 3\n#define f(a) f(x * (a))\n#undef x\n#define x 2\n#define g f\n#define z z[0]\n",
            "#define h g(~\n#define m(a) a(w)\n#define w 0,1\n#define t(a) a\n#define p() int\n#define q(x) x\n",
            "#define r(x,y) x ## y\n#define str(x) # x\n",
            "f(y+1) + f(f(z)) % t(t(g)(0) + t)(1);\ng(x+(3,4)-w) | h 5) & m\n",
            "p() i[q()] = { q(1), r(2,3), r(4,), r(,5), r(,) }\nchar x[] = str(<newline>);\n",
        );
        assert_eq!(
            expand_source(source),
            concat!(
                "f ( 2 * ( y + 1 ) ) + f ( 2 * ( f ( 2 * ( z [ 0 ] ) ) ) ) % f ( 2 * ( 0 ) ) + t ( 1 ) ; ",
                "f ( 2 * ( 2 + ( 3 , 4 ) - 0 , 1 ) ) | f ( 2 * ( ~ 5 ) ) & m ",
                "int i [ ] = { 1 , 23 , 4 , 5 , } char 2 [ ] = \"<newline>\" ;"
            )
        );
    }

    #[test]
    fn hide_sets_follow_the_closing_parenthesis() {
        assert_eq!(expand_source("#define f(a) a*g\n#define g(a) f(a)\nf(2)(9)\n"), "2 * 9 * g");
        // An object-like macro does not expand itself again.
        assert_eq!(expand_source("#define x 1 + x\nx\n"), "1 + x");
        // A body is expanded where it is used: `y` is `x`, and `x` is 2 by then.
        assert_eq!(expand_source("#define x 1\n#define y x\n#define x 2\ny\n"), "2");
    }

    #[test]
    fn pasting_and_stringizing() {
        assert_eq!(expand_source("#define cat(x,y) x ## y\ncat(a,b) cat(a,1) cat(1,2)\n"), "ab a1 12");
        assert_eq!(expand_source("#define h(x) x ## y\nh()\n"), "y");
        assert_eq!(
            expand_source("#define str(x) # x\nstr(foo bar) str(\"hi\") str(  a   b  )\n"),
            "\"foo bar\" \"\\\"hi\\\"\" \"a b\""
        );
        assert_eq!(
            expand_source("#define xstr(s) str(s)\n#define str(s) # s\n#define foo 4\nstr(foo) xstr(foo)\n"),
            "\"foo\" \"4\""
        );
        // The operands of ## are not expanded.
        assert_eq!(expand_source("#define a 1\n#define glue(x,y) x ## y\nglue(a,a)\n"), "aa");
    }

    #[test]
    fn variadic_macros() {
        assert_eq!(
            expand_source("#define eprintf(...) fprintf(stderr, __VA_ARGS__)\neprintf(\"%s\", \"x\")\n"),
            "fprintf ( stderr , \"%s\" , \"x\" )"
        );
        assert_eq!(expand_source("#define show(...) __VA_ARGS__\nshow(a, b)\n"), "a , b");
        assert_eq!(expand_source("#define show(args...) f(args)\nshow(a, b)\nshow()\n"), "f ( a , b ) f ( )");
        // GNU: the comma goes when the variable arguments are empty.
        assert_eq!(
            expand_source("#define log(fmt, ...) printf(fmt, ##__VA_ARGS__)\nlog(\"x\") log(\"x\", 1)\n"),
            "printf ( \"x\" ) printf ( \"x\" , 1 )"
        );
        assert_eq!(
            expand_source("#define f(fmt, ...) printf(fmt __VA_OPT__(,) __VA_ARGS__)\nf(\"x\") f(\"x\", 1)\n"),
            "printf ( \"x\" ) printf ( \"x\" , 1 )"
        );
    }

    #[test]
    fn builtins() {
        // The physical line: the mapping of `#line` is the walk's (ADR 0005).
        assert_eq!(expand_source("int a = 1;\nint line = __LINE__;\n"), "int a = 1 ; int line = 2 ;");
        assert_eq!(
            expand_source("int a = __COUNTER__, b = __COUNTER__, c = __COUNTER__;\n"),
            "int a = 0 , b = 1 , c = 2 ;"
        );
        assert_eq!(expand_source("const char *f = __FILE__;\n"), "const char * f = \"file.c\" ;");
    }

    #[test]
    fn conditional_structure_errors() {
        assert_eq!(expand(&prepare(b"#else\n").unwrap()).err(), Some(PpError::ConditionalStructure { line: 1 }));
        assert_eq!(expand(&prepare(b"#endif\n").unwrap()).err(), Some(PpError::ConditionalStructure { line: 1 }));
        assert_eq!(expand(&prepare(b"#elif 1\n").unwrap()).err(), Some(PpError::ConditionalStructure { line: 1 }));
        assert_eq!(
            expand(&prepare(b"#if 1\n#else\n#else\n#endif\n").unwrap()).err(),
            Some(PpError::ConditionalStructure { line: 3 })
        );
        // The line of the `#if` that was left open.
        assert_eq!(
            expand(&prepare(b"#if 1\nint a;\n").unwrap()).err(),
            Some(PpError::ConditionalStructure { line: 1 })
        );
        assert_eq!(expand(&prepare(b"#error no\n").unwrap()).err(), Some(PpError::ErrorDirective { line: 1 }));
    }

    #[test]
    fn a_warning_directive_is_reported_and_skipped() {
        let source = b"#warning still here\n#if 0\n#warning never seen\n#endif\nint x;\n";
        let files = HashMap::from([("file.c".to_string(), source.to_vec())]);
        let (expansion, context) =
            preprocess(Box::new(MemoryHeaders { files, directories: Vec::new() }), "file.c").unwrap();
        assert_eq!(render(&expansion).trim(), "int x ;");
        assert_eq!(
            context.warnings(),
            [Warning { line: 1, file: "file.c".to_string(), text: "still here".to_string() }]
        );
        // A skipped region is not evaluated and its directives have no effect.
        assert_eq!(
            expand_source("#if 0\n#error no\n#define X 1\n#if undefined (\n#endif\n#endif\n#ifdef X\nint x;\n#endif\n"),
            ""
        );
        assert_eq!(expand(&prepare(b"#if 1 / 0\n").unwrap()).err(), Some(PpError::DivisionByZero { line: 1 }));
        assert_eq!(expand(&prepare(b"#if 1.5\n").unwrap()).err(), Some(PpError::FloatingConstant { line: 1 }));
        assert_eq!(expand(&prepare(b"#if (1\n").unwrap()).err(), Some(PpError::InvalidExpression { line: 1 }));
        assert_eq!(expand(&prepare(b"#if defined(\n").unwrap()).err(), Some(PpError::InvalidBody { line: 1 }));
        let deep = format!("#if {}1{}\n", "(".repeat(65), ")".repeat(65));
        assert_eq!(expand(&prepare(deep.as_bytes()).unwrap()).err(), Some(PpError::ExpressionTooDeep { line: 1 }));
    }

    #[test]
    fn errors_are_reported() {
        let prepared = prepare(b"#define f(a,b) a\nf(1)\n").unwrap();
        assert_eq!(expand(&prepared).err(), Some(PpError::ArgumentCount { line: 1, expected: 2, got: 1 }));
        let prepared = prepare(b"#define cat(x,y) x ## y\ncat(+,-)\n").unwrap();
        assert_eq!(expand(&prepared).err(), Some(PpError::InvalidPaste { line: 2 }));
        // `##` joins the tokens around it in the replacement list, not the result
        // of expanding them: here `)` and `z`.
        let prepared = prepare(b"#define h(x) x ## y\n#define g(x) h(x) ## z\ng(a)\n").unwrap();
        assert_eq!(expand(&prepared).err(), Some(PpError::InvalidPaste { line: 3 }));
        let malformed = |source: &[u8]| expand(&prepare(source).unwrap()).err();
        assert_eq!(malformed(b"#define hash # ##\n"), Some(PpError::MalformedDirective { line: 1 }));
        assert_eq!(malformed(b"#define f(a) __VA_OPT__(a)\n"), Some(PpError::MalformedDirective { line: 1 }));
        // A malformed definition in a skipped region is never reached, as in GCC.
        assert_eq!(expand(&prepare(b"#if 0\n#define bad(\n#endif\nint x;\n").unwrap()).unwrap().output.len(), 3);
        let prepared = prepare(b"#define f(a) a\nf(1\n").unwrap();
        assert_eq!(expand(&prepared).err(), Some(PpError::UnterminatedArguments { line: 2 }));
        assert_eq!(malformed(b"#define\n"), Some(PpError::MalformedDirective { line: 1 }));
        assert_eq!(malformed(b"#define f(a b) a\n"), Some(PpError::MalformedDirective { line: 1 }));
    }
}
