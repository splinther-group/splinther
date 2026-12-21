#![deny(missing_docs)]
#![allow(
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names
)]
#![doc = r"
# SPLINTHER Geometry Kernel

`splinther-geom` is the spatial backbone serving exact Monte Carlo ray-tracing,
finite-volume/finite-element meshing, and differentiable topology optimization.

- [`traits`]: unified [`SpatialWorld`] query interface.
- [`csg`]: analytical constructive solid geometry and boolean expression parser.
- [`sdf`]: differentiable implicit signed distance fields and sphere tracer.
- [`mesh`]: SoA unstructured `Hex8`/`Tet4` mesh storage and generators.
- [`lattice`]: axial hex-lattice indexing for prismatic HTGR blocks.

## Geometric tolerance
A documented geometric bump epsilon of `1e-9 cm` is used when advancing across
surfaces to avoid particles sticking on grazing boundaries.
"]

pub mod csg;
pub mod deform;
mod error;
pub mod lattice;
pub mod mesh;
pub mod pebble;
pub mod sdf;
pub mod stl;
pub mod topology;
pub mod traits;
pub mod triso;

pub use deform::{apply_displacements, minimum_jacobian_determinant, verify_positive_jacobians};
pub use error::{GeomError, Result};
pub use pebble::{Pebble, PebbleBed, pack_pebbles};
pub use stl::{SurfaceMesh, extract_voxel_isosurface, write_binary_stl, write_obj};
pub use topology::{Face, MeshTopology};
pub use traits::{BoundaryCondition, Ray, RayHit, RegionId, SpatialWorld};

/// Geometric bump epsilon in centimetres used for grazing-ray robustness.
pub const BUMP_EPSILON_CM: f64 = 1e-9;
