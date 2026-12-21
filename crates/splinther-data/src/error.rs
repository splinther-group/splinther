//! Nuclear data error types.

use std::path::PathBuf;

/// Result alias for `splinther-data`.
pub type Result<T> = std::result::Result<T, DataError>;

/// Errors produced while loading nuclear data or evaluating properties.
#[derive(Debug, thiserror::Error)]
pub enum DataError {
    /// A requested nuclide is not present in the loaded library.
    #[error("nuclide `{0}` not found in loaded nuclear data")]
    NuclideNotFound(String),

    /// A requested reaction MT number is absent for a nuclide.
    #[error("reaction MT={mt} not available for nuclide `{nuclide}`")]
    ReactionNotFound {
        /// Nuclide name.
        nuclide: String,
        /// ENDF MT reaction number.
        mt: i32,
    },

    /// HDF5 or schema failure.
    #[error("nuclear data HDF5 error: {0}")]
    Hdf5(String),

    /// Filesystem I/O failure.
    #[error("I/O error at {path}: {source}")]
    Io {
        /// Path involved.
        path: PathBuf,
        /// Underlying error.
        #[source]
        source: std::io::Error,
    },

    /// Invalid material definition or physical input.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// A secondary angle-energy distribution law is not implemented.
    #[error("unsupported secondary angle-energy law {0}; refusing to drop neutrons")]
    UnsupportedLaw(i32),
}

impl From<hdf5_metno::Error> for DataError {
    fn from(value: hdf5_metno::Error) -> Self {
        Self::Hdf5(value.to_string())
    }
}
