//! Fuel performance error types.

/// Result alias for `splinther-fuel`.
pub type Result<T> = std::result::Result<T, FuelError>;

/// Errors produced by TRISO fuel models.
#[derive(Debug, thiserror::Error)]
pub enum FuelError {
    /// Invalid geometry or material parameter.
    #[error("invalid fuel parameter: {0}")]
    InvalidInput(String),
    /// Mechanical solver failure.
    #[error("fuel mechanical solver failure: {0}")]
    Solver(String),
    /// Underlying core/data failure.
    #[error(transparent)]
    Core(#[from] splinther_core::CoreError),
    /// Underlying nuclear-data failure.
    #[error(transparent)]
    Data(#[from] splinther_data::DataError),
}
