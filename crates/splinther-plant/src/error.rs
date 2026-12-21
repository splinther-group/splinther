//! Balance-of-plant error types.

/// Result alias for `splinther-plant`.
pub type Result<T> = std::result::Result<T, PlantError>;

/// Errors produced by Balance of Plant models.
#[derive(Debug, thiserror::Error)]
pub enum PlantError {
    /// Invalid thermodynamic input.
    #[error("invalid plant input: {0}")]
    InvalidInput(String),
    /// Underlying data error.
    #[error(transparent)]
    Data(#[from] splinther_data::DataError),
    /// Core error.
    #[error(transparent)]
    Core(#[from] splinther_core::CoreError),
    /// Solver convergence failure.
    #[error("plant solver failure: {0}")]
    Solver(String),
}
