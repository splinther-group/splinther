#![deny(missing_docs)]
// The PyO3/NumPy zero-copy buffer bridge is an audited FFI boundary.
#![allow(
    unsafe_code,
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::needless_pass_by_value,
    clippy::needless_lifetimes
)]
#![doc = r"
# AETHER Python Bindings

PyO3 bindings exposing `aether_neutronics.Simulation` and
`aether_neutronics.SimulationResult` with GIL-released solves and zero-copy
NumPy array views over Rust field buffers.
"]

#[cfg(feature = "python")]
mod bindings;

#[cfg(feature = "python")]
pub use bindings::{PySimulation, PySimulationResult};
