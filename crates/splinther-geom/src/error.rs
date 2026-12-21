//! Geometry error types.

/// Result alias for `splinther-geom`.
pub type Result<T> = std::result::Result<T, GeomError>;

/// Errors produced by geometry parsing, construction, or queries.
#[derive(Debug, thiserror::Error)]
pub enum GeomError {
    /// Boolean expression parser failure.
    #[error("invalid CSG expression at position {position}: {message}")]
    ExpressionParse {
        /// Character offset in the input expression.
        position: usize,
        /// Human-readable explanation.
        message: String,
    },

    /// A referenced surface ID does not exist.
    #[error("unknown surface id {0}")]
    UnknownSurface(u32),

    /// A geometry primitive was given non-physical parameters.
    #[error("invalid geometry parameter: {0}")]
    InvalidParameter(String),

    /// A mesh or reader feature is not implemented yet.
    #[error("unsupported geometry feature: {0}")]
    Unsupported(String),

    /// File-system I/O failure during geometry export/import.
    #[error("geometry I/O error: {0}")]
    Io(String),

    /// A mesh element became inverted under deformation (`det J <= 0`).
    #[error("inverted element {0} after mesh deformation")]
    InvertedElement(usize),
}
