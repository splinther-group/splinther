#![deny(missing_docs)]
#![allow(
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::unreadable_literal
)]
//! # SPLINTHER Fuel Performance
//!
//! Standalone multiscale TRISO fuel crate depending only on `splinther-core`,
//! `splinther-geom`, and `splinther-data`:
//! - [`triso_mech`]: 1D spherical five-layer thermo-elasticity and Lamé shells.
//! - [`gas_pressure`]: Redlich-Kwong internal fission-gas pressure.
//! - [`weibull`]: Weibull stress-volume SiC failure probability.
//! - [`fp_diffusion`]: 1D spherical Crank-Nicolson Fickian diffusion.
//! - [`traits`]: extensible `FuelElementModel` contract.

pub mod advanced;
pub mod error;
pub mod fp_diffusion;
pub mod gas_pressure;
pub mod model;
pub mod traits;
pub mod triso_mech;
pub mod weibull;

pub use advanced::{MetallicFuelModel, MetallicFuelPin, MsrFuelChemistry, metallic_pin_field_keys};
pub use error::{FuelError, Result};
pub use fp_diffusion::{
    DiffusionResult, SphericalDiffusion, arrhenius_diffusivity, booth_release_fraction,
};
pub use gas_pressure::RedlichKwong;
pub use model::{FuelModule, TrisoFuelModel};
pub use traits::{FuelCellOutputs, FuelElementModel};
pub use triso_mech::{
    LameStresses, TrisoStressResult, lame_sphere_stresses, solve_triso_layered_stress,
};
pub use weibull::WeibullParameters;
