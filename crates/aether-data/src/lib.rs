#![deny(missing_docs)]
#![allow(
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
#![doc = r"
# AETHER Nuclear Data

`aether-data` reads OpenMC-format HDF5 nuclear data (schema v2.0 subset),
provides a log-energy-bucket lookup for fast microscopic cross sections,
builds macroscopic material cross sections, and implements the HTGR helium
equation of state.

- [`nuclide`]: nuclide HDF5 loader and energy-grid lookup.
- [`sab`]: thermal scattering law $S(\alpha,\beta)$ table loader.
- [`material`]: atom-density and macroscopic cross-section builder.
- [`eos`]: helium coolant properties across HTGR operating ranges.
"]

pub mod eos;
mod error;
pub mod material;
pub mod nuclide;
pub mod sab;

pub use eos::{HeliumEos, HeliumProperties};
pub use error::{DataError, Result};
pub use material::{FractionKind, Material, MaterialSpec, NuclideFraction, NuclideLibrary};
pub use nuclide::{EnergyGrid, NuclideData, ReactionData};
pub use sab::SabTable;
