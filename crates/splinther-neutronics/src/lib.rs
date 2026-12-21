#![deny(missing_docs)]
#![allow(
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::redundant_else,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]
#![doc = r"
# SPLINTHER Neutronics

Standalone continuous-energy Monte Carlo neutronics engine for Phase 1:

- [`particle`]: SoA particle bank and fission source neutrons.
- [`rng`]: deterministic per-particle RNG streams.
- [`physics`]: cross-section models (data-backed and analytic one-group).
- [`transport`]: surface and delta-tracking kernels with implicit capture.
- [`eigenvalue`]: power iteration, combined estimators, Shannon entropy.
- [`tally`]: mesh tallies and `FieldRegistry` export.
- [`depletion`]: CRAM-16 Bateman solver and CE/CM depletion.
- [`setup`]: TOML simulation assembly and nested TRISO integration.
"]

pub mod advanced;
pub mod depletion;
pub mod deterministic;
pub mod eigenvalue;
pub mod error;
pub mod event_mc;
pub mod kinetics;
pub mod mgxs;
pub mod particle;
pub mod physics;
pub mod rng;
pub mod setup;
pub mod tally;
pub mod transport;

pub use advanced::{
    FlowingPrecursorModel, PebbleEquilibriumResult, PebbleRecirculationModel, PrecursorDriftResult,
    axial_coolant_temperature_k,
};
pub use depletion::{DepletionSystem, cram16, integrate_step};
pub use deterministic::{
    DeterministicAdjointResult, DeterministicEigenResult, DeterministicFlux, DeterministicSolver,
    DiffusionBoundary, FaceBoundary, SensitivityMaps,
};
pub use eigenvalue::{
    BatchTelemetry, EigenvalueConfig, EigenvalueResult, solve_eigenvalue, solve_eigenvalue_observed,
};
pub use error::{NeutronicsError, Result};
pub use event_mc::{EventCounts, EventPhase, run_event_batch, run_ranked_batch};
pub use mgxs::{
    FluxWeighting, GroupXs, MgxsLibrary, MgxsSummary, generate_library_from_materials,
    generate_material_mgxs,
};
pub use particle::{BankedNeutron, ParticleBank};
pub use physics::{
    AnalyticPhysics, DataPhysics, MacroscopicXs, PhysicsModel, default_watt_fission_energy,
};
pub use rng::ParticleRng;
pub use setup::{CompositeWorld, Simulation, SimulationOverrides, SimulationRun};
pub use tally::{MeshTally, TallyBuffers, TallyEngine};
pub use transport::{TransportSettings, track_particle};
