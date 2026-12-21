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
//! # SPLINTHER Balance of Plant
//!
//! Standalone 1D plant network, recuperated helium Brayton and steam Rankine
//! cycle components, and PID load-following controllers depending only on
//! `splinther-core` and `splinther-data`.

pub mod components;
pub mod controls;
pub mod error;
pub mod network;

pub use components::{
    BraytonResult, RankineCycle, RankineResult, RecuperatedBrayton, core_to_grid_load_follow,
};
pub use controls::PidController;
pub use error::{PlantError, Result};
pub use network::{ControlVolume, FlowJunction, PlantNetwork};
