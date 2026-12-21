#![deny(missing_docs)]
#![allow(
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop
)]
//! # SPLINTHER Coupling
//!
//! In-memory multiphysics integration layer:
//! - [`transfer`]: conservative mesh-to-mesh overlap field transfer.
//! - [`steady`]: Picard, Anderson Acceleration, and Robbins-Monro steady-state
//!   orchestrators operating exclusively through `FieldRegistry`.

pub mod error;
pub mod steady;
pub mod transfer;

pub use error::{CouplingError, Result};
pub use steady::{
    SteadyOptions, SteadyResult, SteadyTelemetry, run_fixed_point, run_module_coupled,
};
pub use transfer::ConservativeTransfer;
