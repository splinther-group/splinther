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
    clippy::unreadable_literal
)]
//! # SPLINTHER Structural Mechanics
//!
//! Standalone 3D structural mechanics crate depending only on `splinther-core`,
//! `splinther-geom`, and `splinther-data`:
//! - [`fem_elastic`]: 3D `Hex8` thermo-elastic FEM with PCG and structural
//!   adjoint solve.
//! - Graphite irradiation laws and mesh deformation live in
//!   `splinther_data::GraphiteIrradiation` and `splinther_geom::deform`.

pub mod advanced;
pub mod error;
pub mod fem_elastic;

pub use advanced::{CoreFloweringModel, HexDuctBowing, radial_bow_vector};
pub use error::{MechanicsError, Result};
pub use fem_elastic::{ElasticBoundary, ElasticMaterial, ElasticSolution, ElasticSystem};
