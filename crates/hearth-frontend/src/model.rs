//! Host model of the lexer pipeline's intermediate arrays.
//!
//! The GPU produces, per chunk of [`LEX_CHUNK`] bytes, the newline count, the safe
//! point and the token count; per block of [`LEX_BLOCK`] chunks it produces the token
//! total. This module computes the same arrays sequentially from the shared state
//! machine and the reference lexer, so that a GPU run can be checked stage by stage
//! instead of only at its final token stream.

use crate::lex::Slab;
use hearth_abi::{LEX_BLOCK, LEX_CHUNK, LEX_NO_SAFE_POINT, LexParams, lex_state};

/// Arrays the kernels write for one input, in kernel order.
#[derive(Debug, PartialEq, Eq)]
pub struct StageModel {
    /// `hearth_lex_scan_chunks`: transition function of each chunk, four bits per state.
    pub chunk_func: Vec<u64>,
    /// `hearth_lex_scan_chunks`: composition of the chunk functions before each chunk
    /// in its block.
    pub chunk_func_prefix: Vec<u64>,
    /// `hearth_lex_scan_chunks`: newline bytes per chunk.
    pub chunk_newlines: Vec<u32>,
    /// `hearth_lex_scan_chunks`: transition function of each block's chunks.
    pub block_func: Vec<u64>,
    /// `hearth_lex_scan_blocks`: transition function of all chunks before each block.
    pub block_func_prefix: Vec<u64>,
    /// `hearth_lex_safe_points`: last whitespace byte in the normal state per chunk.
    pub chunk_safe: Vec<u32>,
    /// `hearth_lex_safe_points`: over each chunk and every earlier chunk of its block,
    /// the last safe byte plus one.
    pub chunk_safe_prefix: Vec<u32>,
    /// `hearth_lex_safe_points`: each block's largest `chunk_safe_prefix`.
    pub block_safe_max: Vec<u32>,
    /// `hearth_lex_safe_blocks`: exclusive prefix of `block_safe_max`.
    pub block_safe_prefix: Vec<u32>,
    /// `hearth_lex_safe_points`: for each chunk, the line-start effect of the chunks
    /// before it in its block, and of the bytes up to its safe point (two bits each).
    pub chunk_first: Vec<u32>,
    /// `hearth_lex_safe_blocks`: the line-start effect of every block before each
    /// block.
    pub block_first: Vec<u32>,
    /// `hearth_lex_count_tokens`: where each chunk's region starts, found as the
    /// kernels find it: the latest safe point before the chunk, but never before its
    /// file.
    pub chunk_region_start: Vec<u32>,
    /// `hearth_lex_count_tokens`: tokens owned by each chunk's region.
    pub chunk_tokens: Vec<u32>,
    /// `hearth_lex_count_tokens`: token total per block.
    pub block_tokens: Vec<u32>,
    /// `hearth_lex_scan_counts`: exclusive token prefix per block.
    pub block_token_prefix: Vec<u32>,
    /// `hearth_lex_scan_counts`: the lexical state after each file's last byte.
    pub file_exit: Vec<u32>,
}

/// State in which the chunk starting at each byte offset would be entered, computed by
/// one pass from [`lex_state::NORMAL`] that starts again at every file of `starts`.
fn entry_states(src: &[u8], starts: &[u32]) -> Vec<u32> {
    let mut states = Vec::with_capacity(src.len() / LEX_CHUNK as usize + 1);
    let mut state = lex_state::NORMAL;
    states.push(state);
    let mut next_file = starts.iter().skip(1).peekable();
    for (offset, byte) in src.iter().enumerate() {
        if next_file.peek() == Some(&&(offset as u32)) {
            state = lex_state::NORMAL;
            next_file.next();
        }
        if offset > 0 && (offset as u32).is_multiple_of(LEX_CHUNK) {
            states.push(state);
        }
        state = lex_state::step(state, *byte);
    }
    states
}

/// Composition of `functions`, first operand applied first.
fn compose(functions: &[u64]) -> u64 {
    functions.iter().fold(lex_state::IDENTITY, |f, g| lex_state::then(f, *g))
}

/// Exclusive prefix of `functions` under composition.
fn compose_prefixes(functions: &[u64]) -> Vec<u64> {
    let mut prefixes = Vec::with_capacity(functions.len());
    let mut running = lex_state::IDENTITY;
    for function in functions {
        prefixes.push(running);
        running = lex_state::then(running, *function);
    }
    prefixes
}

/// Computes the arrays for one file, laid out as the lexer lays out a single file.
pub fn model_stages(src: &[u8]) -> Result<StageModel, crate::lex::Error> {
    Ok(model_slab(&Slab::new(&[src])?))
}

/// Computes the arrays for the files laid out in `slab`.
pub fn model_slab(slab: &Slab) -> StageModel {
    let (src, starts) = (&slab.bytes[..], &slab.starts[..]);
    let len = src.len() as u32;
    let chunks = len.div_ceil(LEX_CHUNK).max(1) as usize;
    let entries = entry_states(src, starts);
    let tokens = reference_of_slab(slab);

    let mut chunk_func = vec![lex_state::IDENTITY; chunks];
    let mut chunk_func_prefix = vec![lex_state::IDENTITY; chunks];
    let mut chunk_newlines = vec![0; chunks];
    let mut chunk_safe = vec![LEX_NO_SAFE_POINT; chunks];
    let mut chunk_first = vec![0u32; chunks];
    let mut chunk_tokens = vec![0; chunks];
    let blocks = LexParams::block_count(chunks as u32) as usize;
    // The effect of every chunk's bytes on the line start, as the kernels scan it,
    // and the effect up to each safe point.
    let mut effects = vec![lex_state::LineStart::Keep; chunks];
    let mut at_safe = vec![lex_state::LineStart::Keep; chunks];
    let starts_file = |c: u32| starts.contains(&(c * LEX_CHUNK));
    for c in 0..chunks as u32 {
        let start = c * LEX_CHUNK;
        let end = (start + LEX_CHUNK).min(len);
        let mut state = entries[c as usize];
        let mut effect = if starts_file(c) { lex_state::LineStart::Yes } else { lex_state::LineStart::Keep };
        for i in start..end {
            let byte = src[i as usize];
            effect = effect.then(lex_state::line_start_effect(state, byte));
            if state == lex_state::NORMAL && lex_state::is_space(byte) {
                chunk_safe[c as usize] = i;
                at_safe[c as usize] = effect;
            }
            chunk_newlines[c as usize] += u32::from(byte == b'\n');
            chunk_func[c as usize] = lex_state::then(chunk_func[c as usize], lex_state::BYTE_FUNCTION[byte as usize]);
            state = lex_state::step(state, byte);
        }
        if starts_file(c) {
            chunk_func[c as usize] = lex_state::then(lex_state::FILE_START, chunk_func[c as usize]);
        }
        effects[c as usize] = effect;
    }
    for (block, prefixes) in chunk_func.chunks(LEX_BLOCK as usize).zip(chunk_func_prefix.chunks_mut(LEX_BLOCK as usize))
    {
        let mut running = lex_state::IDENTITY;
        for (function, prefix) in block.iter().zip(prefixes.iter_mut()) {
            *prefix = running;
            running = lex_state::then(running, *function);
        }
    }
    if let Some(last) = chunk_safe.last_mut() {
        *last = len;
    }
    // The final chunk's safe point is the end of the source, where the effect of
    // all its bytes is known.
    if let (Some(last), Some(effect)) = (at_safe.last_mut(), effects.last()) {
        *last = *effect;
    }
    let mut block_first = Vec::with_capacity(effects.chunks(LEX_BLOCK as usize).count());
    for block in 0..blocks as u32 {
        let first_chunk = (block * LEX_BLOCK) as usize;
        let mut running = lex_state::LineStart::Keep;
        for c in first_chunk..(first_chunk + LEX_BLOCK as usize).min(chunks) {
            chunk_first[c] = running.code() | (at_safe[c].code() << 2);
            running = running.then(effects[c]);
        }
        block_first.push(running.code());
    }
    let mut running = lex_state::LineStart::Keep;
    for first in &mut block_first {
        let total = lex_state::LineStart::from_code(*first);
        *first = running.code();
        running = running.then(total);
    }

    // The region starts as the kernels find them: the latest safe point among the
    // earlier chunks, but never before the chunk's own file.
    let chunk_region_start: Vec<u32> = (0..chunks as u32)
        .map(|c| {
            if chunk_safe[c as usize] == LEX_NO_SAFE_POINT {
                return LEX_NO_SAFE_POINT;
            }
            let latest = (0..c)
                .filter(|&k| chunk_safe[k as usize] != LEX_NO_SAFE_POINT)
                .map(|k| chunk_safe[k as usize] + 1)
                .max()
                .unwrap_or(0);
            latest.max(starts[slab.file_of(c * LEX_CHUNK)])
        })
        .collect();
    // Regions are disjoint and in source order, as are the tokens: one pass with a
    // moving cursor assigns every token to the region that owns it.
    let mut cursor = 0;
    for c in 0..chunks {
        let region_start = chunk_region_start[c];
        if region_start == LEX_NO_SAFE_POINT {
            continue;
        }
        let safe = chunk_safe[c];
        if safe == LEX_NO_SAFE_POINT {
            continue;
        }
        let region_end = (safe + 1).min(len);
        let first = cursor;
        while let Some(token) = tokens.get(cursor) {
            if token.off >= region_end {
                break;
            }
            cursor += 1;
        }
        chunk_tokens[c] =
            tokens[first..cursor].iter().filter(|token| token.off >= region_start && token.off < region_end).count()
                as u32;
    }

    let chunk_safe_prefix: Vec<u32> = chunk_safe
        .chunks(LEX_BLOCK as usize)
        .flat_map(|block| {
            block.iter().scan(0, |running, safe| {
                *running = (*running).max(safe.wrapping_add(1));
                Some(*running)
            })
        })
        .collect();
    let block_safe_max: Vec<u32> =
        chunk_safe_prefix.chunks(LEX_BLOCK as usize).map(|block| block[block.len() - 1]).collect();
    let mut block_safe_prefix = Vec::with_capacity(block_safe_max.len());
    let mut running = 0u32;
    for total in &block_safe_max {
        block_safe_prefix.push(running);
        running = running.max(*total);
    }

    let block_func: Vec<u64> = chunk_func.chunks(LEX_BLOCK as usize).map(compose).collect();
    let block_func_prefix = compose_prefixes(&block_func);
    let mut block_tokens = Vec::with_capacity(block_func.len());
    for block in chunk_tokens.chunks(LEX_BLOCK as usize) {
        block_tokens.push(block.iter().sum());
    }
    let mut block_token_prefix = Vec::with_capacity(block_tokens.len());
    let mut running = 0u32;
    for total in &block_tokens {
        block_token_prefix.push(running);
        running += total;
    }
    let file_exit: Vec<u32> = starts
        .iter()
        .enumerate()
        .map(|(f, &start)| {
            let end = starts.get(f + 1).map_or(src.len(), |&next| next as usize);
            src[start as usize..end].iter().fold(lex_state::NORMAL, |state, &byte| lex_state::step(state, byte))
        })
        .collect();
    StageModel {
        file_exit,
        chunk_func,
        chunk_func_prefix,
        chunk_newlines,
        block_func,
        block_func_prefix,
        chunk_safe,
        chunk_safe_prefix,
        block_safe_max,
        block_safe_prefix,
        chunk_first,
        block_first,
        chunk_region_start,
        chunk_tokens,
        block_tokens,
        block_token_prefix,
    }
}

/// The reference tokens of every file of the slab, each with its offset moved into
/// the slab.
pub fn reference_of_slab(slab: &Slab) -> Vec<hearth_abi::Token> {
    let mut tokens = Vec::new();
    for (f, &start) in slab.starts.iter().enumerate() {
        let end = slab.starts.get(f + 1).map_or(slab.bytes.len(), |&next| next as usize);
        let content = &slab.bytes[start as usize..end];
        let content = &content[..content.iter().rposition(|&byte| byte != b'\n').map_or(0, |last| last + 1)];
        tokens.extend(crate::reference::lex(content).into_iter().map(|mut token| {
            token.off += start;
            token
        }));
    }
    tokens
}

/// One differing array entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageMismatch {
    pub array: &'static str,
    pub index: usize,
    pub expected: u64,
    pub actual: u64,
    /// The entries are transition functions, shown in hexadecimal.
    pub function: bool,
}

impl std::fmt::Display for StageMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [expected, actual] = [self.expected, self.actual];
        if self.function {
            write!(f, "{}[{}]: expected {expected:#018x}, got {actual:#018x}", self.array, self.index)
        } else {
            write!(f, "{}[{}]: expected {expected}, got {actual}", self.array, self.index)
        }
    }
}

/// At most this many differing entries are reported per array.
const PER_ARRAY_LIMIT: usize = 8;

/// Differences between a run's arrays and the model, in kernel order. An empty result
/// means every kernel produced the modelled values.
pub fn compare_stages(run: &crate::lex::StageDiagnostics, model: &StageModel) -> Vec<StageMismatch> {
    let counts = |values: &[u32]| values.iter().copied().map(u64::from).collect::<Vec<_>>();
    let arrays: [(&'static str, bool, Vec<u64>, Vec<u64>); 16] = [
        ("chunk_func", true, model.chunk_func.clone(), run.chunk_func.clone()),
        ("chunk_func_prefix", true, model.chunk_func_prefix.clone(), run.chunk_func_prefix.clone()),
        ("chunk_newlines", false, counts(&model.chunk_newlines), counts(&run.chunk_newlines)),
        ("block_func", true, model.block_func.clone(), run.block_func.clone()),
        ("block_func_prefix", true, model.block_func_prefix.clone(), run.block_func_prefix.clone()),
        ("chunk_safe", false, counts(&model.chunk_safe), counts(&run.chunk_safe)),
        ("chunk_safe_prefix", false, counts(&model.chunk_safe_prefix), counts(&run.chunk_safe_prefix)),
        ("block_safe_max", false, counts(&model.block_safe_max), counts(&run.block_safe_max)),
        ("block_safe_prefix", false, counts(&model.block_safe_prefix), counts(&run.block_safe_prefix)),
        ("chunk_first", false, counts(&model.chunk_first), counts(&run.chunk_first)),
        ("block_first", false, counts(&model.block_first), counts(&run.block_first)),
        ("file_exit", false, counts(&model.file_exit), counts(&run.file_exit)),
        ("chunk_region_start", false, counts(&model.chunk_region_start), counts(&run.chunk_region_start)),
        ("chunk_tokens", false, counts(&model.chunk_tokens), counts(&run.chunk_tokens)),
        ("block_tokens", false, counts(&model.block_tokens), counts(&run.block_tokens)),
        ("block_token_prefix", false, counts(&model.block_token_prefix), counts(&run.block_token_prefix)),
    ];
    let mut mismatches: Vec<StageMismatch> = Vec::new();
    for (array, function, expected, actual) in arrays {
        for (index, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
            if e != a && mismatches.iter().filter(|m| m.array == array).count() < PER_ARRAY_LIMIT {
                mismatches.push(StageMismatch { array, index, expected: *e, actual: *a, function });
            }
        }
        if expected.len() != actual.len() {
            mismatches.push(StageMismatch {
                array,
                index: expected.len().min(actual.len()),
                expected: expected.len() as u64,
                actual: actual.len() as u64,
                function,
            });
        }
    }
    mismatches
}

#[cfg(test)]
mod tests {
    use super::{compare_stages, model_stages};
    use crate::lex::StageDiagnostics;
    use hearth_abi::{LEX_NO_SAFE_POINT, lex_state};

    #[test]
    fn a_safe_point_knows_whether_the_next_token_starts_a_line() {
        // The state at a safe point is what a region starting there is entered with.
        // Chunk 0 ends after a token on its line; chunk 1 after a comment that starts
        // its line; chunk 2 after a comment that spans lines, with no newline since.
        let src = b"x /* c */ y     \n/* d */        /* e\nf */  zzzzz  r";
        let model = model_stages(src).expect("model");
        assert_eq!(model.chunk_safe, [15, 31, 42, 64]);
        let states: Vec<bool> =
            (0..3).map(|c| lex_state::LineStart::at_safe_point(model.block_first[0], model.chunk_first[c])).collect();
        assert_eq!(states, [false, true, true]);
    }

    #[test]
    fn whitespace_inside_comments_and_strings_is_not_a_safe_point() {
        // 0..16: the comment and the string mask every space except those at 7, 9 and
        // 15; 16..17: `e` follows a space, so the final chunk reports the length.
        let src = b"/* a */ b \"c d\" e";
        let model = model_stages(src).expect("model");
        // The file is padded with newlines to the chunk boundary, as the lexer lays it out.
        assert_eq!(model.chunk_safe, vec![15, 32]);
        assert_eq!(model.chunk_newlines, vec![0, 15]);
    }

    #[test]
    fn a_chunk_without_plain_whitespace_owns_nothing() {
        // The only spaces of the first chunk are inside its comment; the final chunk
        // therefore owns the whole input: `ab`, `defghijk`, `x`.
        let src = b"ab/* c */defghijk x";
        let model = model_stages(src).expect("model");
        assert_eq!(model.chunk_safe, vec![LEX_NO_SAFE_POINT, 32]);
        assert_eq!(model.chunk_tokens, vec![0, 3]);
    }

    #[test]
    fn block_functions_are_the_composition_of_their_chunks() {
        let src = b"/* a */ b \"c d\" e";
        let model = model_stages(src).expect("model");
        let composed = hearth_abi::lex_state::then(model.chunk_func[0], model.chunk_func[1]);
        assert_eq!(model.block_func, vec![composed]);
        assert_eq!(model.block_func_prefix, vec![hearth_abi::lex_state::IDENTITY]);
        let mut stepped = hearth_abi::lex_state::NORMAL;
        for byte in src {
            stepped = hearth_abi::lex_state::step(stepped, *byte);
        }
        assert_eq!(hearth_abi::lex_state::apply(composed, hearth_abi::lex_state::NORMAL), stepped);
    }

    #[test]
    fn regions_account_for_every_reference_token_exactly_once() {
        let src = b"int main(void) {\n\treturn x /* c */ + \"s\";\n}\n";
        let model = model_stages(src).expect("model");
        assert_eq!(model.chunk_tokens.iter().sum::<u32>() as usize, crate::reference::lex(src).len());
        assert_eq!(model.block_tokens, vec![model.chunk_tokens.iter().sum()]);
        assert_eq!(model.block_token_prefix, vec![0]);
    }

    #[test]
    fn newlines_are_counted_per_chunk() {
        let src = b"aaa\naaaaaaaa\naaa\n"; // 16 bytes, then 4
        let model = model_stages(src).expect("model");
        assert_eq!(model.chunk_newlines, vec![2, 16]);
    }

    #[test]
    fn safe_position_prefixes_cross_blocks_by_their_largest_value() {
        // Whitespace only at 10 and 5000; the last chunk reports the length.
        let mut src = vec![b'x'; 6000];
        src[10] = b' ';
        src[5000] = b' ';
        let model = model_stages(&src).expect("model");
        // Sixteen bytes of padding follow the file: one chunk more.
        let chunks = 6016u32.div_ceil(hearth_abi::LEX_CHUNK);
        let mut expected_chunk = vec![0u32; chunks as usize];
        // The prefix restarts in every block; chunk 312 holds the byte at 5000.
        expected_chunk[..256].fill(11);
        expected_chunk[312..].fill(5001);
        *expected_chunk.last_mut().unwrap() = 6017;
        assert_eq!(model.chunk_safe_prefix, expected_chunk);
        assert_eq!(model.block_safe_max, vec![11, 6017]);
        assert_eq!(model.block_safe_prefix, vec![0, 11]);
    }

    #[test]
    fn empty_input_has_one_chunk_that_owns_nothing() {
        let model = model_stages(b"").expect("model");
        assert_eq!(model.chunk_safe, vec![16]);
        assert_eq!(model.chunk_tokens, vec![0]);
        assert_eq!(model.block_tokens, vec![0]);
    }

    fn run_of(model: &super::StageModel) -> StageDiagnostics {
        StageDiagnostics {
            chunk_func: model.chunk_func.clone(),
            chunk_func_prefix: model.chunk_func_prefix.clone(),
            block_func: model.block_func.clone(),
            block_func_prefix: model.block_func_prefix.clone(),
            chunk_newlines: model.chunk_newlines.clone(),
            chunk_safe: model.chunk_safe.clone(),
            chunk_safe_prefix: model.chunk_safe_prefix.clone(),
            chunk_tokens: model.chunk_tokens.clone(),
            block_safe_max: model.block_safe_max.clone(),
            block_safe_prefix: model.block_safe_prefix.clone(),
            chunk_first: model.chunk_first.clone(),
            block_first: model.block_first.clone(),
            chunk_region_start: model.chunk_region_start.clone(),
            block_tokens: model.block_tokens.clone(),
            block_token_prefix: model.block_token_prefix.clone(),
            file_exit: model.file_exit.clone(),
            counters: [0; 2],
        }
    }

    #[test]
    fn comparison_names_the_array_and_index() {
        let src = b"int x; int y;";
        let model = model_stages(src).expect("model");
        assert!(compare_stages(&run_of(&model), &model).is_empty());
        let mut run = run_of(&model);
        run.chunk_tokens[0] += 1;
        run.chunk_func[0] ^= 1;
        let found = compare_stages(&run, &model);
        assert_eq!(found.len(), 2);
        assert_eq!((found[0].array, found[0].index), ("chunk_func", 0));
        assert_eq!((found[1].array, found[1].index), ("chunk_tokens", 0));
        assert!(found[0].to_string().contains("0x"));
    }
}
