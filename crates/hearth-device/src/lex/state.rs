//! Per-chunk reduction on top of the shared state machine.

pub use hearth_abi::lex_state::{IDENTITY, NORMAL, apply, step, then};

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
        let words = crate::simt::load_nc_u32x4(src.add(start as usize));
        let mut function = IDENTITY;
        let mut newlines = 0;
        // Bytes past the end of the input belong to the buffer's slack and are skipped.
        for k in 0..(end - start) {
            let byte = crate::simt::word_byte(&words, k);
            function = then(function, hearth_abi::lex_state::BYTE_FUNCTION[byte as usize]);
            newlines += u32::from(byte == b'\n');
        }
        (function, newlines)
    }
}
