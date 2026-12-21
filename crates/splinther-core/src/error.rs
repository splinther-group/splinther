//! Shared error types for the SPLINTHER workspace.

use std::path::PathBuf;

/// Convenience result alias used across `splinther-core` and downstream crates.
pub type Result<T> = std::result::Result<T, CoreError>;

/// Errors produced by core contracts, configuration, and I/O layers.
#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    /// A temperature value was zero, negative, or non-finite.
    #[error("temperature must be finite and strictly positive, got {0} K")]
    InvalidTemperature(f64),

    /// A field buffer did not match the expected shape or component count.
    #[error("field shape mismatch: expected {expected} values, got {actual}")]
    FieldShapeMismatch {
        /// Expected number of values.
        expected: usize,
        /// Actual number of values.
        actual: usize,
    },

    /// A field was requested that does not exist in the registry.
    #[error("field not found in registry: {0:?}")]
    FieldNotFound(String),

    /// Filesystem I/O failure.
    #[error("I/O error at {path}: {source}")]
    Io {
        /// Path involved in the failed operation.
        path: PathBuf,
        /// Underlying operating-system error.
        #[source]
        source: std::io::Error,
    },

    /// JSON or TOML (de)serialization failure.
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// HDF5 failure reported by `hdf5-metno`.
    #[error("HDF5 error: {0}")]
    Hdf5(String),

    /// A solver or correlation received a non-physical parameter.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    /// Requested output format or feature is not implemented yet.
    #[error("unsupported: {0}")]
    Unsupported(String),
}

impl From<hdf5_metno::Error> for CoreError {
    fn from(value: hdf5_metno::Error) -> Self {
        Self::Hdf5(value.to_string())
    }
}
