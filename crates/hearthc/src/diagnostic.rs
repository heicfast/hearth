//! A diagnostic: where in the unit's sources something was found wrong, and what.
//!
//! The position is a file, a line and a column as the compiler's user reads them; the
//! source line is printed under the position with a caret at the column, as `gcc`
//! prints its own.

use std::fmt;

/// Where a token of the unit stands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Position {
    pub file: String,
    pub line: u32,
    /// From one; none for a token a macro spelled, which stands in no file's line.
    pub column: Option<u32>,
}

impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.file, self.line)?;
        if let Some(column) = self.column {
            write!(f, ":{column}")?;
        }
        Ok(())
    }
}

/// What was found wrong at a position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub position: Position,
    pub message: String,
    /// The line of the source the position is at, when a file holds it.
    pub source: Option<String>,
    /// Whether the unit is still compiled: a warning is printed and the compilation
    /// goes on, an error ends it.
    pub warning: bool,
}

impl Diagnostic {
    /// The error at `position`.
    pub fn new(position: Position, message: String, source: Option<String>) -> Self {
        Diagnostic { position, message, source, warning: false }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}: {}", self.position, if self.warning { "warning" } else { "error" }, self.message)?;
        if let (Some(source), Some(column)) = (&self.source, self.position.column) {
            let width = source.chars().count();
            write!(f, "\n{source}")?;
            if width < 120 {
                let before = source
                    .chars()
                    .take(column.saturating_sub(1) as usize)
                    .map(|c| if c.is_whitespace() { c } else { ' ' })
                    .collect::<String>();
                write!(f, "\n{before}^")?;
            }
        }
        Ok(())
    }
}
