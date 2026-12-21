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
//! # SPLINTHER Radiation Shielding
//!
//! Standalone photon transport/variance-reduction utilities depending on
//! `splinther-core`, `splinther-geom`, and `splinther-data`:
//! - [`photon`]: 1D slab analog vs CADIS importance-biased transport with FOM.
//! - [`weight_windows`]: deterministic-adjoint CADIS/FW-CADIS source biasing
//!   and space-energy weight windows with floor clamping and split caps.
//! - [`activation`]: ICRP-74 dose maps, RPV DPA, and structural activation.

pub mod activation;
pub mod error;
pub mod photon;
pub mod weight_windows;

pub use activation::{
    ActivationInventory, DoseMap, RpvDamageModel, activation_inventory,
    shutdown_decay_gamma_fraction,
};
pub use error::{Result, ShieldingError};
pub use photon::{SlabShield, TransmissionEstimate};
pub use weight_windows::{VarianceReductionMode, WeightWindowConfig, WeightWindows};
