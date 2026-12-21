#![deny(missing_docs)]
#![allow(
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
#![doc = r"
# SPLINTHER CLI Library

Strongly typed TOML configuration schema, schema export, and the Phase 0
end-to-end integration runner used by `splinther-cli --check-phase0`.
"]

pub mod config;
pub mod phase1;
pub mod phase2;
pub mod phase3;
pub mod phase4;
pub mod phase5;
pub mod pipeline;

pub use config::{
    BoundaryConfig, CouplingAlgorithm, CouplingConfig, DepletionConfig, DepletionIntegrator,
    DiffusionBoundaryKind, EntropyMeshConfig, EstimatorConfig, FractionKindConfig, GeometryConfig,
    MaterialConfig, NeutronicsConfig, NeutronicsSolver, NuclideEntry, OutputConfig,
    ReactorDefinition, RegionConfig, SimulationConfig, SimulationMode, SurfaceConfig, TallyConfig,
    ThermoConfig, ThermoMode, TrackingMode, TrisoLayerConfig, TrisoParticleConfig,
};
pub use phase1::{DepletionReport, Phase1Report, deplete_command, run_eigenvalue_command};
pub use phase2::{
    AdjointReport, CoupledSteadyReport, MgxsReport, adjoint_command, coupled_steady_command,
    mgxs_command,
};
pub use phase3::{
    FuelReport, MechanicsReport, TransientReport, fuel_command, mechanics_command,
    transient_command,
};
pub use phase4::{PlantReport, ShieldingReport, plant_command, shielding_command};
pub use phase5::{
    MsrReport, OptimizeReport, PbmrReport, SfrReport, VerifyReport, export_cad_command,
    msr_command, optimize_command, pbmr_command, sfr_command, verify_design_command,
};
pub use pipeline::{Phase0Report, check_phase0};
