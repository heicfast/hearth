//! Host model of the lexer pipeline's intermediate arrays.
//!
//! The GPU produces, per chunk of [`LEX_CHUNK`] bytes, the newline count, the safe
//! point and the token count; per block of [`LEX_BLOCK`] chunks it produces the token
//! total. This module computes the same arrays sequentially from the shared state
//! machine and the reference lexer, so that a GPU run can be checked stage by stage
//! instead of only at its final token stream.

use hearth_abi::{LEX_BLOCK, LEX_CHUNK, LEX_NO_SAFE_POINT, lex_state};

/// Arrays the kernels write for one input, in kernel order.
#[derive(Debug, PartialEq, Eq)]
pub struct StageModel {
    /// `hearth_lex_scan_chunks`: newline bytes per chunk.
    pub chunk_newlines: Vec<u32>,
    /// `hearth_lex_safe_points`: last whitespace byte in the normal state per chunk.
    pub chunk_safe: Vec<u32>,
    /// `hearth_lex_count_tokens`: tokens owned by each chunk's region.
    pub chunk_tokens: Vec<u32>,
    /// `hearth_lex_count_tokens`: token total per block.
    pub block_tokens: Vec<u32>,
    /// `hearth_lex_scan_counts`: exclusive token prefix per block.
    pub block_token_prefix: Vec<u32>,
}

/// State in which the chunk starting at each byte offset would be entered, computed by
/// one pass from [`lex_state::NORMAL`].
fn entry_states(src: &[u8]) -> Vec<u32> {
    let mut states = Vec::with_capacity(src.len() / LEX_CHUNK as usize + 1);
    let mut state = lex_state::NORMAL;
    states.push(state);
    for (offset, byte) in src.iter().enumerate() {
        state = lex_state::step(state, *byte);
        if offset as u32 % LEX_CHUNK == LEX_CHUNK - 1 {
            states.push(state);
        }
    }
    states
}

/// Computes the arrays for `src`.
pub fn model_stages(src: &[u8]) -> StageModel {
    let len = src.len() as u32;
    let chunks = len.div_ceil(LEX_CHUNK).max(1) as usize;
    let entries = entry_states(src);
    let tokens = crate::reference::lex(src);

    let mut chunk_newlines = vec![0; chunks];
    let mut chunk_safe = vec![LEX_NO_SAFE_POINT; chunks];
    let mut chunk_tokens = vec![0; chunks];
    for c in 0..chunks as u32 {
        let start = c * LEX_CHUNK;
        let end = (start + LEX_CHUNK).min(len);
        let mut state = entries[c as usize];
        for i in start..end {
            let byte = src[i as usize];
            if state == lex_state::NORMAL && lex_state::is_space(byte) {
                chunk_safe[c as usize] = i;
            }
            chunk_newlines[c as usize] += u32::from(byte == b'\n');
            state = lex_state::step(state, byte);
        }
    }
    if let Some(last) = chunk_safe.last_mut() {
        *last = len;
    }

    let mut region_start = 0u32;
    for c in 0..chunks {
        let safe = chunk_safe[c];
        if safe == LEX_NO_SAFE_POINT {
            continue;
        }
        let region_end = (safe + 1).min(len);
        chunk_tokens[c] =
            tokens.iter().filter(|token| token.off >= region_start && token.off < region_end).count() as u32;
        region_start = safe + 1;
    }

    let blocks = chunks.div_ceil(LEX_BLOCK as usize);
    let mut block_tokens = Vec::with_capacity(blocks);
    for block in chunk_tokens.chunks(LEX_BLOCK as usize) {
        block_tokens.push(block.iter().sum());
    }
    let mut block_token_prefix = Vec::with_capacity(blocks);
    let mut running = 0u32;
    for total in &block_tokens {
        block_token_prefix.push(running);
        running += total;
    }
    StageModel { chunk_newlines, chunk_safe, chunk_tokens, block_tokens, block_token_prefix }
}

/// One differing array entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageMismatch {
    pub array: &'static str,
    pub index: usize,
    pub expected: u32,
    pub actual: u32,
}

impl std::fmt::Display for StageMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}[{}]: expected {}, got {}", self.array, self.index, self.expected, self.actual)
    }
}

/// Differences between a run's arrays and the model, at most eight per array, in kernel
/// order. An empty result means every kernel produced the modelled values.
pub fn compare_stages(run: &crate::lex::StageDiagnostics, model: &StageModel) -> Vec<StageMismatch> {
    let mut mismatches: Vec<StageMismatch> = Vec::new();
    for (array, expected, actual) in [
        ("chunk_newlines", &model.chunk_newlines, &run.chunk_newlines),
        ("chunk_safe", &model.chunk_safe, &run.chunk_safe),
        ("chunk_tokens", &model.chunk_tokens, &run.chunk_tokens),
        ("block_tokens", &model.block_tokens, &run.block_tokens),
        ("block_token_prefix", &model.block_token_prefix, &run.block_token_prefix),
    ] {
        for (index, (e, a)) in expected.iter().zip(actual).enumerate() {
            if e != a && mismatches.iter().filter(|m| m.array == array).count() < 8 {
                mismatches.push(StageMismatch { array, index, expected: *e, actual: *a });
            }
        }
        if expected.len() != actual.len() {
            mismatches.push(StageMismatch {
                array,
                index: expected.len().min(actual.len()),
                expected: expected.len() as u32,
                actual: actual.len() as u32,
            });
        }
    }
    mismatches
}

#[cfg(test)]
mod tests {
    use super::{compare_stages, model_stages};
    use crate::lex::StageDiagnostics;
    use hearth_abi::LEX_NO_SAFE_POINT;

    #[test]
    fn whitespace_inside_comments_and_strings_is_not_a_safe_point() {
        // 0..16: the comment and the string mask every space except those at 7, 9 and
        // 15; 16..17: `e` follows a space, so the final chunk reports the length.
        let src = b"/* a */ b \"c d\" e";
        let model = model_stages(src);
        assert_eq!(model.chunk_safe, vec![15, 17]);
        assert_eq!(model.chunk_newlines, vec![0, 0]);
    }

    #[test]
    fn a_chunk_without_plain_whitespace_owns_nothing() {
        // The only spaces of the first chunk are inside its comment; the final chunk
        // therefore owns the whole input: `ab`, `defghijk`, `x`.
        let src = b"ab/* c */defghijk x";
        let model = model_stages(src);
        assert_eq!(model.chunk_safe, vec![LEX_NO_SAFE_POINT, 19]);
        assert_eq!(model.chunk_tokens, vec![0, 3]);
    }

    #[test]
    fn regions_account_for_every_reference_token_exactly_once() {
        let src = b"int main(void) {\n\treturn x /* c */ + \"s\";\n}\n";
        let model = model_stages(src);
        assert_eq!(model.chunk_tokens.iter().sum::<u32>() as usize, crate::reference::lex(src).len());
        assert_eq!(model.block_tokens, vec![model.chunk_tokens.iter().sum()]);
        assert_eq!(model.block_token_prefix, vec![0]);
    }

    #[test]
    fn newlines_are_counted_per_chunk() {
        let src = b"aaa\naaaaaaaa\naaa\n"; // 16 bytes, then 4
        let model = model_stages(src);
        assert_eq!(model.chunk_newlines, vec![2, 1]);
    }

    #[test]
    fn empty_input_has_one_chunk_that_owns_nothing() {
        let model = model_stages(b"");
        assert_eq!(model.chunk_safe, vec![0]);
        assert_eq!(model.chunk_tokens, vec![0]);
        assert_eq!(model.block_tokens, vec![0]);
    }

    fn run_of(model: &super::StageModel) -> StageDiagnostics {
        StageDiagnostics {
            chunk_newlines: model.chunk_newlines.clone(),
            chunk_safe: model.chunk_safe.clone(),
            chunk_tokens: model.chunk_tokens.clone(),
            block_tokens: model.block_tokens.clone(),
            block_token_prefix: model.block_token_prefix.clone(),
            counters: [0; 2],
        }
    }

    #[test]
    fn comparison_names_the_array_and_index() {
        let src = b"int x; int y;";
        let model = model_stages(src);
        assert!(compare_stages(&run_of(&model), &model).is_empty());
        let mut run = run_of(&model);
        run.chunk_tokens[0] += 1;
        let found = compare_stages(&run, &model);
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].array, found[0].index), ("chunk_tokens", 0));
    }
}
