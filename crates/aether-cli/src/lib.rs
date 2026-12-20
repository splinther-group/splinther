#![deny(missing_docs)]
#![allow(
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
#![doc = r"
# AETHER CLI Library

Strongly typed TOML configuration schema, schema export, and the Phase 0
end-to-end integration runner used by `aether-cli --check-phase0`.
"]

pub mod config;
pub mod phase1;
pub mod pipeline;

pub use config::{
    BoundaryConfig, DepletionConfig, DepletionIntegrator, EntropyMeshConfig, EstimatorConfig,
    FractionKindConfig, GeometryConfig, MaterialConfig, NeutronicsConfig, NuclideEntry,
    OutputConfig, ReactorDefinition, RegionConfig, SimulationConfig, SimulationMode, SurfaceConfig,
    TallyConfig, TrackingMode, TrisoLayerConfig, TrisoParticleConfig,
};
pub use phase1::{DepletionReport, Phase1Report, deplete_command, run_eigenvalue_command};
pub use pipeline::{Phase0Report, check_phase0};
