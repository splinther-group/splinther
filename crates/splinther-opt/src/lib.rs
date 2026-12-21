#![deny(missing_docs)]
#![allow(
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::unreadable_literal,
    clippy::must_use_candidate,
    clippy::missing_panics_doc,
    clippy::items_after_statements,
    clippy::type_complexity,
    clippy::cast_possible_wrap
)]
//! # SPLINTHER Optimization Engine
//!
//! Standalone generative design layer depending only on `splinther-core`,
//! `splinther-geom`, and `splinther-coupling`:
//! - [`param`]: SIMP density parameterization with a Helmholtz PDE filter and
//!   smooth Heaviside projection plus exact chain-rule VJPs.
//! - [`coupled_adjoint`]: coupled neutronics/thermal/mechanics block-adjoint
//!   solver with finite-difference verification.
//! - [`optimizers`]: pure-Rust constrained moving-asymptote optimizer.
//! - [`constraints`]: $p$-norm/KS aggregation, criticality/thermal/stress limits,
//!   and additive-manufacturing overhang filtering.
//! - [`verify`]: verification gate and watertight CAD export hooks.
//! - [`rom`]: POD reduced-order surrogate model.
//! - `bench`: reduced HTGR fuel-block generative-design benchmark.

pub mod bench;
pub mod constraints;
pub mod coupled_adjoint;
pub mod error;
pub mod optimizers;
pub mod param;
pub mod rom;
pub mod verify;

pub use bench::{BlockDesign, HtgrBlockBenchmark};
pub use constraints::{CandidateMetrics, DesignLimits, ks_max, overhang_projection, p_norm};
pub use coupled_adjoint::{CoupledBlockModel, linear_solve};
pub use error::{OptError, Result};
pub use optimizers::{MmaOptimizer, MmaOptions, MmaResult};
pub use param::{HeavisideProjection, HelmholtzFilter, SimpParameterization};
pub use rom::PodRom;
/// Re-export of `splinther-coupling` for in-memory field/coupling orchestration
/// of optimizer states without intermediate disk I/O.
pub use splinther_coupling;
pub use verify::{VerificationGate, VerificationReport};
