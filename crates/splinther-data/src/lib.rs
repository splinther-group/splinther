#![deny(missing_docs)]
#![allow(
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
#![doc = r"
# SPLINTHER Nuclear Data

`splinther-data` reads OpenMC-format HDF5 nuclear data (schema v2.0 subset),
provides a log-energy-bucket lookup for fast microscopic cross sections,
builds macroscopic material cross sections, and implements the HTGR helium
equation of state.

- [`nuclide`]: nuclide HDF5 loader and energy-grid lookup.
- [`sab`]: thermal scattering law $S(\alpha,\beta)$ table loader.
- [`material`]: atom-density and macroscopic cross-section builder.
- [`eos`]: helium coolant properties across HTGR operating ranges.
"]

pub mod advanced;
pub mod chain;
pub mod decay_heat;
pub mod eos;
mod error;
pub mod irradiation;
pub mod material;
pub mod nuclide;
pub mod photoatomic;
pub mod properties;
pub mod sab;
pub mod secondary;
pub mod steam;
pub mod triso_properties;

pub use advanced::{
    LiquidSodiumEos, MetallicFuelProperties, MoltenSaltEos, MoltenSaltKind, MoltenSaltProperties,
    SodiumProperties,
};
pub use chain::{ChainNuclide, ChainReaction, DecayBranch, DepletionChain, FissionYield};
pub use decay_heat::{Ans51DecayHeat, DecayHeatGroup};
pub use eos::{HeliumEos, HeliumProperties};
pub use error::{DataError, Result};
pub use irradiation::GraphiteIrradiation;
pub use material::{FractionKind, Material, MaterialSpec, NuclideFraction, NuclideLibrary};
pub use nuclide::{EnergyGrid, NuBarData, NuclideData, ReactionData};
pub use photoatomic::{
    PhotoatomicCrossSections, icrp74_photon_flux_to_dose_factor,
    klein_nishina_differential_barns_sr, klein_nishina_total_barns, sample_compton_cosine,
};
pub use properties::{
    GraphiteProperties, chiew_glandt_effective_conductivity, compact_effective_conductivity,
    graphite_conductivity, graphite_specific_heat,
};
pub use sab::SabTable;
pub use secondary::{
    SecondaryLaw, evaporation_mean_energy, maxwellian_mean_energy, watt_mean_energy,
};
pub use steam::{SteamEos, SteamState};
pub use triso_properties::{TrisoLayerProperties, TrisoProperties};
