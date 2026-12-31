//! Per-chunk reduction on top of the shared state machine.

pub use hearth_abi::lex_state::{apply, step, then, BLOCK_COMMENT, CHAR, IDENTITY, NORMAL, STRING};

/// Reduces bytes `[chunk * LEX_CHUNK, min(chunk * LEX_CHUNK + LEX_CHUNK, len))` to its
/// transition function and newline count.
///
/// # Safety
///
/// `src` must address `len` readable bytes and not be written during the kernel.
pub unsafe fn chunk_reduce(src: *const u8, len: u32, chunk: u32) -> (u64, u32) {
    unsafe {
        let start = chunk * hearth_abi::LEX_CHUNK;
        let end = (start + hearth_abi::LEX_CHUNK).min(len);
        let mut function = IDENTITY;
        let mut newlines = 0;
        let mut i = start;
        while i < end {
            let byte = crate::simt::load_nc_u8(src.add(i as usize));
            function = then(function, hearth_abi::lex_state::BYTE_FUNCTION[byte as usize]);
            newlines += u32::from(byte == b'\n');
            i += 1;
        }
        (function, newlines)
    }
}
