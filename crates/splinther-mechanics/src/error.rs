//! Structural mechanics error types.

/// Result alias for `splinther-mechanics`.
pub type Result<T> = std::result::Result<T, MechanicsError>;

/// Errors produced by mechanics solvers.
#[derive(Debug, thiserror::Error)]
pub enum MechanicsError {
    /// Invalid material or mesh input.
    #[error("invalid mechanics input: {0}")]
    InvalidInput(String),
    /// Linear or nonlinear solver failure.
    #[error("mechanics solver failure: {0}")]
    Solver(String),
    /// Underlying geometry error (including inverted elements).
    #[error(transparent)]
    Geom(#[from] splinther_geom::GeomError),
    /// Underlying core error.
    #[error(transparent)]
    Core(#[from] splinther_core::CoreError),
}
