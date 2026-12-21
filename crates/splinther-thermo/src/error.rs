//! Thermal-hydraulics error types.

use splinther_core::CoreError;
use splinther_data::DataError;
use splinther_geom::GeomError;

/// Result alias for `splinther-thermo`.
pub type Result<T> = std::result::Result<T, ThermoError>;

/// Errors produced by thermal-hydraulics solvers.
#[derive(Debug, thiserror::Error)]
pub enum ThermoError {
    /// Core contract/I/O error.
    #[error(transparent)]
    Core(#[from] CoreError),
    /// Nuclear data / property error.
    #[error(transparent)]
    Data(#[from] DataError),
    /// Geometry error.
    #[error(transparent)]
    Geom(#[from] GeomError),
    /// Invalid solver input or configuration.
    #[error("invalid thermal input: {0}")]
    InvalidInput(String),
    /// Matrix-free linear solve failed.
    #[error("singular linear system: {0}")]
    SingularSystem(String),
    /// Nonlinear or channel iteration failed to converge.
    #[error("convergence failure: {0}")]
    Convergence(String),
}
