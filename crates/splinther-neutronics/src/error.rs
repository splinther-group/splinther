//! Neutronics error types.

use std::path::PathBuf;

use splinther_core::CoreError;
use splinther_data::DataError;
use splinther_geom::GeomError;

/// Result alias for `splinther-neutronics`.
pub type Result<T> = std::result::Result<T, NeutronicsError>;

/// Errors produced by transport, eigenvalue, tally, depletion, or setup code.
#[derive(Debug, thiserror::Error)]
pub enum NeutronicsError {
    /// Core contract or I/O error.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// Nuclear data error.
    #[error(transparent)]
    Data(#[from] DataError),

    /// Geometry error.
    #[error(transparent)]
    Geom(#[from] GeomError),

    /// Invalid configuration or setup problem.
    #[error("configuration error: {0}")]
    Config(String),

    /// Transport failure.
    #[error("transport error: {0}")]
    Transport(String),

    /// Depletion solver failure.
    #[error("depletion error: {0}")]
    Depletion(String),

    /// Iterative solver failed to converge.
    #[error("convergence failure: {0}")]
    Convergence(String),

    /// Filesystem read/write failure.
    #[error("I/O error at {path}: {source}")]
    Io {
        /// Path involved.
        path: PathBuf,
        /// Underlying error.
        #[source]
        source: std::io::Error,
    },
}
