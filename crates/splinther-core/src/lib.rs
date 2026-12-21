#![deny(missing_docs)]
#![allow(
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
#![doc = r"
# SPLINTHER Core

`splinther-core` contains **zero physics logic**. It provides the shared contracts,
units, memory layouts, and I/O primitives that keep every SPLINTHER physics crate
strictly isolated:

- [`units`]: lightweight SI and nuclear newtypes.
- [`backend`]: adaptive compute backend abstraction with a `rayon` CPU default.
- [`field`]: typed, contiguous in-memory field registry (the data bus).
- [`module`]: the [`PhysicsModule`] lifecycle trait.
- [`io`]: JSON Schema export, HDF5 output/input, and XDMF sidecars.
- [`error`]: shared [`CoreError`] type.
"]

pub mod backend;
pub mod config;
pub mod error;
pub mod field;
pub mod hardware;
pub mod io;
pub mod module;
pub mod units;

pub use backend::{ComputeBackend, CpuBackend};
pub use error::{CoreError, Result};
pub use field::{FieldData, FieldKey, FieldRegistry};
pub use hardware::{BackendKind, BackendSelection, CsrMatrix, HaloExchanger};
pub use module::{Checkpointable, PhysicsModule, StepMetrics};
