//! Shielding error types.

/// Result alias for `splinther-shielding`.
pub type Result<T> = std::result::Result<T, ShieldingError>;

/// Errors produced by shielding and variance-reduction solvers.
#[derive(Debug, thiserror::Error)]
pub enum ShieldingError {
    /// Invalid shielding configuration or dimensions.
    #[error("invalid shielding input: {0}")]
    InvalidInput(String),
    /// Underlying data error.
    #[error(transparent)]
    Data(#[from] splinther_data::DataError),
    /// Core error.
    #[error(transparent)]
    Core(#[from] splinther_core::CoreError),
    /// Geometry error.
    #[error(transparent)]
    Geom(#[from] splinther_geom::GeomError),
}
