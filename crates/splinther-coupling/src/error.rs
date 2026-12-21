//! Coupling error types.

use splinther_core::CoreError;
use splinther_geom::GeomError;

/// Result alias for `splinther-coupling`.
pub type Result<T> = std::result::Result<T, CouplingError>;

/// Errors produced by field transfer or steady-state coupling.
#[derive(Debug, thiserror::Error)]
pub enum CouplingError {
    /// Core contract/I/O error.
    #[error(transparent)]
    Core(#[from] CoreError),
    /// Geometry error.
    #[error(transparent)]
    Geom(#[from] GeomError),
    /// Invalid coupling input or dimensions.
    #[error("invalid coupling input: {0}")]
    InvalidInput(String),
    /// Fixed-point coupling failed to converge.
    #[error("coupling convergence failure: {0}")]
    Convergence(String),
}

impl From<hdf5_metno::Error> for CouplingError {
    fn from(value: hdf5_metno::Error) -> Self {
        Self::Core(CoreError::Hdf5(value.to_string()))
    }
}
