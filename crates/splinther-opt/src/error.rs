//! Optimization and adjoint error types.

/// Result alias for `splinther-opt`.
pub type Result<T> = std::result::Result<T, OptError>;

/// Errors produced by optimization, adjoint, ROM, or verification utilities.
#[derive(Debug, thiserror::Error)]
pub enum OptError {
    /// Invalid optimization input or dimension.
    #[error("invalid optimization input: {0}")]
    InvalidInput(String),
    /// Coupled adjoint/forward solver failure.
    #[error("coupled adjoint solver failure: {0}")]
    Solver(String),
    /// Underlying core error.
    #[error(transparent)]
    Core(#[from] splinther_core::CoreError),
    /// Underlying coupling error.
    #[error(transparent)]
    Coupling(#[from] splinther_coupling::CouplingError),
    /// Underlying geometry error.
    #[error(transparent)]
    Geom(#[from] splinther_geom::GeomError),
}
