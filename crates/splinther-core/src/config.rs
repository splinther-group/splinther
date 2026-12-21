//! Strongly typed, schema-driven reactor configuration.
//!
//! These structures are the single source of truth for SPLINTHER TOML input
//! files. They drive deserialization, JSON Schema export for IDE/GUI form
//! generation, and Phase 0/Phase 1 simulation runners.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Root reactor definition parsed from a TOML input file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReactorDefinition {
    /// Global simulation settings.
    pub simulation: SimulationConfig,
    /// Named material definitions.
    pub materials: BTreeMap<String, MaterialConfig>,
    /// Geometry definition.
    pub geometry: GeometryConfig,
    /// Output configuration.
    pub output: OutputConfig,
    /// Phase 1 neutronics transport and eigenvalue settings.
    #[serde(default)]
    pub neutronics: NeutronicsConfig,
    /// Phase 1 tally definitions (`[[tallies]]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tallies: Vec<TallyConfig>,
    /// Phase 1 depletion configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depletion: Option<DepletionConfig>,
    /// Phase 2 thermal-hydraulics configuration.
    #[serde(default)]
    pub thermo: ThermoConfig,
    /// Phase 2 multiphysics coupling configuration.
    #[serde(default)]
    pub coupling: CouplingConfig,
}

/// Simulation mode selected by the input file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SimulationMode {
    /// Phase 0 geometry and data verification run.
    #[default]
    GeometryCheck,
    /// Monte Carlo criticality eigenvalue solve.
    Eigenvalue,
    /// Depletion / burnup solve.
    Depletion,
    /// Phase 2 coupled steady-state calculation.
    CoupledSteady,
}

/// Global simulation configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SimulationConfig {
    /// Human-readable simulation name.
    pub name: String,
    /// Simulation mode.
    #[serde(default)]
    pub mode: SimulationMode,
    /// Directory containing OpenMC-format HDF5 nuclear data files.
    pub nuclear_data_dir: String,
    /// Deterministic random seed.
    #[serde(default = "default_seed")]
    pub seed: u64,
}

const fn default_seed() -> u64 {
    42
}

/// Nuclide fraction kind in TOML (`ao` or `wo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum FractionKindConfig {
    /// Atom fraction.
    Ao,
    /// Weight fraction.
    Wo,
}

/// One nuclide entry in a material definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NuclideEntry {
    /// Nuclide name (e.g. `"U235"`).
    pub name: String,
    /// Fraction value.
    pub fraction: f64,
    /// Fraction kind (`ao` = atomic, `wo` = weight).
    pub kind: FractionKindConfig,
}

/// Material configuration in TOML.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MaterialConfig {
    /// Mass density in g/cm3 for solids.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub density_g_cm3: Option<f64>,
    /// Material temperature in kelvin.
    pub temperature_k: f64,
    /// Optional fluid pressure in MPa (for coolant EOS).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure_mpa: Option<f64>,
    /// Optional equation-of-state identifier (e.g. `"helium"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eos: Option<String>,
    /// Nuclide composition.
    pub nuclides: Vec<NuclideEntry>,
    /// Thermal scattering law tables bound to this material.
    #[serde(default)]
    pub sab: Vec<String>,
}

/// Boundary condition in TOML.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryConfig {
    /// Transmissive boundary.
    #[default]
    Transmissive,
    /// Vacuum boundary.
    Vacuum,
    /// Reflective boundary.
    Reflective,
    /// Periodic boundary.
    Periodic,
}

/// Geometry surface definition (tagged by `type`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SurfaceConfig {
    /// Z-axis cylinder.
    ZCylinder {
        /// Surface id.
        id: u32,
        /// Radius in centimetres.
        radius_cm: f64,
    },
    /// X-axis cylinder.
    XCylinder {
        /// Surface id.
        id: u32,
        /// Centre y coordinate in centimetres.
        #[serde(default)]
        center_y_cm: f64,
        /// Centre z coordinate in centimetres.
        #[serde(default)]
        center_z_cm: f64,
        /// Radius in centimetres.
        radius_cm: f64,
    },
    /// Y-axis cylinder.
    YCylinder {
        /// Surface id.
        id: u32,
        /// Centre x coordinate in centimetres.
        #[serde(default)]
        center_x_cm: f64,
        /// Centre z coordinate in centimetres.
        #[serde(default)]
        center_z_cm: f64,
        /// Radius in centimetres.
        radius_cm: f64,
    },
    /// Sphere.
    Sphere {
        /// Surface id.
        id: u32,
        /// Centre x coordinate in centimetres.
        #[serde(default)]
        center_x_cm: f64,
        /// Centre y coordinate in centimetres.
        #[serde(default)]
        center_y_cm: f64,
        /// Centre z coordinate in centimetres.
        #[serde(default)]
        center_z_cm: f64,
        /// Radius in centimetres.
        radius_cm: f64,
    },
    /// Plane with point and normal.
    Plane {
        /// Surface id.
        id: u32,
        /// Point on plane.
        point_cm: [f64; 3],
        /// Plane normal (normalized on load).
        normal: [f64; 3],
        /// Boundary condition.
        #[serde(default)]
        boundary: BoundaryConfig,
    },
    /// Regular hexagonal prism infinite in z, flats perpendicular to x.
    HexPrismZ {
        /// Surface id.
        id: u32,
        /// Flat-to-flat distance in centimetres.
        flat_to_flat_cm: f64,
        /// Centre x coordinate in centimetres.
        #[serde(default)]
        center_x_cm: f64,
        /// Centre y coordinate in centimetres.
        #[serde(default)]
        center_y_cm: f64,
        /// Boundary condition.
        #[serde(default)]
        boundary: BoundaryConfig,
    },
}

impl SurfaceConfig {
    /// Surface identifier.
    #[must_use]
    pub const fn id(&self) -> u32 {
        match self {
            Self::ZCylinder { id, .. }
            | Self::XCylinder { id, .. }
            | Self::YCylinder { id, .. }
            | Self::Sphere { id, .. }
            | Self::Plane { id, .. }
            | Self::HexPrismZ { id, .. } => *id,
        }
    }
}

/// CSG region definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RegionConfig {
    /// Region identifier.
    pub id: u32,
    /// Human-readable region name.
    pub name: String,
    /// Material name from `[materials]`.
    pub material: String,
    /// Boolean expression over surface ids, e.g. `"-1 & -2"`.
    pub expression: String,
}

/// One TRISO layer definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrisoLayerConfig {
    /// Layer name.
    pub name: String,
    /// Layer outer radius in centimetres.
    pub radius_cm: f64,
    /// Material name.
    pub material: String,
}

/// Explicit TRISO particle population embedded in a compact/pebble.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrisoParticleConfig {
    /// Target packing fraction (0, 0.74].
    pub packing_fraction: f64,
    /// Outer particle radius in centimetres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outer_radius_cm: Option<f64>,
    /// Five-layer (or general) concentric layer stack.
    pub layers: Vec<TrisoLayerConfig>,
    /// Homogenized matrix material between particles.
    pub matrix_material: String,
}

/// Geometry configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GeometryConfig {
    /// Geometry representation (`"csg"`, `"sdf"`, `"mesh"`).
    pub representation: String,
    /// Lattice pitch in centimetres.
    pub pitch_cm: f64,
    /// Active core / prism height in centimetres.
    pub height_cm: f64,
    /// Surface definitions.
    pub surfaces: Vec<SurfaceConfig>,
    /// Region definitions.
    pub regions: Vec<RegionConfig>,
    /// Optional map of named explicit TRISO particle populations.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub triso: BTreeMap<String, TrisoParticleConfig>,
}

/// Tracking algorithm for Monte Carlo transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TrackingMode {
    /// Exact surface-tracking using `SpatialWorld::distance_to_boundary`.
    #[default]
    Surface,
    /// Woodcock delta-tracking.
    Delta,
}

/// Coarse Cartesian mesh used for Shannon entropy convergence monitoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EntropyMeshConfig {
    /// Lower corner in centimetres.
    pub lower: [f64; 3],
    /// Upper corner in centimetres.
    pub upper: [f64; 3],
    /// Bin counts per axis.
    pub dims: [usize; 3],
}

/// Neutronics solver configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NeutronicsConfig {
    /// Source particles per batch.
    #[serde(default = "default_particles")]
    pub particles_per_batch: usize,
    /// Inactive batches for fission source convergence.
    #[serde(default = "default_inactive")]
    pub inactive_batches: u32,
    /// Active batches for tallies and statistics.
    #[serde(default = "default_active")]
    pub active_batches: u32,
    /// Tracking mode.
    #[serde(default)]
    pub tracking: TrackingMode,
    /// Thermal power in watts used to normalize heating tallies.
    #[serde(default = "default_thermal_power")]
    pub thermal_power_watts: f64,
    /// Optional entropy mesh; otherwise a default 5x5x10 box is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy_mesh: Option<EntropyMeshConfig>,
    /// Deterministic transport solver selection.
    #[serde(default)]
    pub solver: NeutronicsSolver,
    /// Number of energy groups for deterministic MG / MGXS generation.
    #[serde(default = "default_groups")]
    pub groups: usize,
    /// Whether to compute deterministic adjoint flux and GPT sensitivities.
    #[serde(default)]
    pub compute_adjoint: bool,
    /// Optional pre-generated MGXS HDF5 library path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mgxs_library: Option<String>,
}

/// Diffusion boundary condition family for deterministic neutronics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DiffusionBoundaryKind {
    /// Zero-flux/vacuum boundary on all outer faces.
    #[default]
    Vacuum,
    /// Reflective boundary on all outer faces.
    Reflective,
    /// Vacuum x-faces with reflective y/z faces (1D slab).
    SlabX,
}

/// Neutronics solver selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NeutronicsSolver {
    /// Continuous-energy Monte Carlo (Phase 1).
    #[default]
    MonteCarlo,
    /// Deterministic multi-group diffusion.
    MgDiffusion,
    /// Deterministic multi-group simplified P3.
    MgSp3,
}

const fn default_groups() -> usize {
    8
}

const fn default_particles() -> usize {
    10_000
}
const fn default_inactive() -> u32 {
    30
}
const fn default_active() -> u32 {
    100
}
const fn default_thermal_power() -> f64 {
    2500.0
}

impl Default for NeutronicsConfig {
    fn default() -> Self {
        Self {
            particles_per_batch: default_particles(),
            inactive_batches: default_inactive(),
            active_batches: default_active(),
            tracking: TrackingMode::Surface,
            thermal_power_watts: default_thermal_power(),
            entropy_mesh: None,
            solver: NeutronicsSolver::MonteCarlo,
            groups: default_groups(),
            compute_adjoint: false,
            mgxs_library: None,
        }
    }
}

/// Thermal-hydraulics mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ThermoMode {
    /// 3D solid conduction conjugate to 1D helium channels.
    #[default]
    ConjugateBlock,
    /// Homogenized dual-temperature porous core.
    PorousCore,
}

/// Phase 2 thermal-hydraulics configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ThermoConfig {
    /// Thermal-hydraulics mode.
    #[serde(default)]
    pub mode: ThermoMode,
    /// Coolant equation-of-state name (currently `helium`).
    #[serde(default = "default_coolant_eos")]
    pub coolant_eos: String,
    /// Coolant inlet temperature in kelvin.
    #[serde(default = "default_inlet_temp_k")]
    pub inlet_temp_k: f64,
    /// Coolant inlet pressure in MPa.
    #[serde(default = "default_inlet_pressure_mpa")]
    pub inlet_pressure_mpa: f64,
    /// Total coolant mass flow in kg/s.
    #[serde(default = "default_mass_flow")]
    pub total_mass_flow_kg_s: f64,
    /// Whether to include surface-to-surface radiation exchange.
    #[serde(default = "default_true")]
    pub enable_radiation: bool,
    /// Whether to solve the discrete thermal adjoint.
    #[serde(default)]
    pub compute_thermal_adjoint: bool,
}

fn default_coolant_eos() -> String {
    "helium".to_string()
}
const fn default_inlet_temp_k() -> f64 {
    532.15
}
const fn default_inlet_pressure_mpa() -> f64 {
    6.39
}
const fn default_mass_flow() -> f64 {
    157.1
}

impl Default for ThermoConfig {
    fn default() -> Self {
        Self {
            mode: ThermoMode::ConjugateBlock,
            coolant_eos: default_coolant_eos(),
            inlet_temp_k: default_inlet_temp_k(),
            inlet_pressure_mpa: default_inlet_pressure_mpa(),
            total_mass_flow_kg_s: default_mass_flow(),
            enable_radiation: true,
            compute_thermal_adjoint: false,
        }
    }
}

/// Steady-state coupling iteration algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CouplingAlgorithm {
    /// Fixed-point Picard iteration with under-relaxation.
    #[default]
    Picard,
    /// Anderson-accelerated Picard iteration.
    Anderson,
    /// Robbins-Monro stochastic damping for Monte Carlo coupling.
    RobbinsMonro,
}

/// Phase 2 coupling configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CouplingConfig {
    /// Iteration algorithm.
    #[serde(default)]
    pub algorithm: CouplingAlgorithm,
    /// Anderson acceleration history depth.
    #[serde(default = "default_anderson_depth")]
    pub anderson_depth: usize,
    /// Base under-relaxation factor.
    #[serde(default = "default_relaxation")]
    pub relaxation: f64,
    /// Maximum coupling iterations.
    #[serde(default = "default_max_iterations")]
    pub max_iterations: usize,
    /// Relative power-density residual tolerance.
    #[serde(default = "default_power_tol")]
    pub power_tol: f64,
    /// Absolute temperature residual tolerance in kelvin.
    #[serde(default = "default_temp_tol_k")]
    pub temp_tol_k: f64,
    /// Field transfer mode name.
    #[serde(default = "default_field_transfer")]
    pub field_transfer: String,
}

const fn default_anderson_depth() -> usize {
    5
}
const fn default_relaxation() -> f64 {
    0.7
}
const fn default_max_iterations() -> usize {
    50
}
const fn default_power_tol() -> f64 {
    1.0e-5
}
const fn default_temp_tol_k() -> f64 {
    0.05
}
fn default_field_transfer() -> String {
    "conservative_overlap".to_string()
}

impl Default for CouplingConfig {
    fn default() -> Self {
        Self {
            algorithm: CouplingAlgorithm::Picard,
            anderson_depth: default_anderson_depth(),
            relaxation: default_relaxation(),
            max_iterations: default_max_iterations(),
            power_tol: default_power_tol(),
            temp_tol_k: default_temp_tol_k(),
            field_transfer: default_field_transfer(),
        }
    }
}

/// Tally estimator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EstimatorConfig {
    /// Track-length estimator.
    #[default]
    TrackLength,
    /// Collision estimator.
    Collision,
}

/// User-defined tally in TOML (`[[tallies]]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TallyConfig {
    /// Tally name.
    pub name: String,
    /// Estimator (`track_length` or `collision`).
    #[serde(default)]
    pub estimator: EstimatorConfig,
    /// Scores (`flux`, `fission`, `heating`, `nu-fission`, `absorption`).
    pub scores: Vec<String>,
    /// Mesh domain name (defaults to `core_mesh`).
    #[serde(default = "default_mesh_domain")]
    pub mesh_domain: String,
    /// Energy bin boundaries in eV.
    #[serde(default)]
    pub energy_bins_ev: Vec<f64>,
}

fn default_mesh_domain() -> String {
    "core_mesh".to_string()
}

/// Depletion integrator selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum DepletionIntegrator {
    /// First-order predictor only.
    Predictor,
    /// Constant-extrapolation / constant-midpoint predictor-corrector.
    #[default]
    Cecm,
}

/// Depletion configuration block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DepletionConfig {
    /// Whether depletion is enabled.
    #[serde(default)]
    pub enabled: bool,
    /// Path to OpenMC-format chain XML.
    #[serde(default)]
    pub chain_file: String,
    /// Integrator selection.
    #[serde(default)]
    pub integrator: DepletionIntegrator,
    /// Burnup step lengths in days.
    #[serde(default)]
    pub timesteps_days: Vec<f64>,
}

/// Output configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OutputConfig {
    /// HDF5 output path.
    pub hdf5_path: String,
    /// Whether to write an XDMF sidecar next to the HDF5 file.
    #[serde(default = "default_true")]
    pub write_xdmf: bool,
}

const fn default_true() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn parses_canonical_phase0_example_toml() {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/htgr_pin_cell.toml");
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{e}"));
        let config: ReactorDefinition =
            toml::from_str(&text).unwrap_or_else(|e| panic!("parse: {e}"));
        assert_eq!(config.simulation.name, "htgr_prismatic_unit_cell");
        assert_eq!(config.simulation.mode, SimulationMode::GeometryCheck);
        assert_eq!(config.materials.len(), 3);
        assert_eq!(config.geometry.surfaces.len(), 2);
        assert_eq!(config.geometry.regions.len(), 2);
        assert_eq!(config.geometry.surfaces[0].id(), 1);
        assert!(config.output.write_xdmf);
        assert_eq!(config.neutronics, NeutronicsConfig::default());
        assert_eq!(config.tallies.len(), 0);
    }
}
