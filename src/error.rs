//! Crate-wide error type.

use std::path::PathBuf;

/// Everything that can go wrong in the library.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A configuration value is missing, out of range or inconsistent.
    #[error("invalid configuration: {0}")]
    Config(String),
    /// A performance (force input) breaks the rules of the input format.
    #[error("invalid input: {0}")]
    Input(String),
    /// A MIDI file could not be parsed or converted.
    #[error("MIDI error: {0}")]
    Midi(String),
    /// A sound could not be read, written or processed.
    #[error("audio error: {0}")]
    Audio(String),
    /// A dataset on disk is missing or malformed.
    #[error("dataset error: {0}")]
    Dataset(String),
    /// A simulation stage failed (for example a solver went unstable).
    #[error("simulation error: {0}")]
    Simulation(String),
    /// An I/O error with the file it concerns.
    #[error("{path}: {source}")]
    File {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// An I/O error without a known path.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// A TOML document could not be parsed.
    #[error("TOML parse error: {0}")]
    Toml(#[from] toml::de::Error),
}

impl Error {
    /// Attach a path to an I/O error.
    pub fn file(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Error::File {
            path: path.into(),
            source,
        }
    }
}

/// Crate-wide result type.
pub type Result<T> = std::result::Result<T, Error>;
