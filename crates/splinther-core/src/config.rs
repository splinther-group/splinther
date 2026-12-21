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
    /// Phase 3 transient integration configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transient: Option<TransientConfig>,
    /// Phase 3 TRISO fuel performance configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fuel: Option<FuelTransientConfig>,
    /// Phase 3 structural mechanics configuration.
    #[serde(default)]
    pub mechanics: MechanicsConfig,
    /// Phase 4 Balance of Plant configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plant: Option<PlantConfig>,
    /// Phase 4 radiation shielding configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shielding: Option<ShieldingConfig>,
    /// Phase 5 topology-optimization configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimization: Option<OptimizationConfig>,
    /// Phase 5 pebble-bed HTGR configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pbmr: Option<PbmrConfig>,
    /// Phase 5 molten-salt reactor configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msr: Option<MsrConfig>,
    /// Phase 5 sodium fast reactor configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sfr: Option<SfrConfig>,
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
    /// Phase 3 coupled transient calculation.
    CoupledTransient,
    /// Phase 4 core-to-grid load-following transient.
    CoreToGridTransient,
    /// Phase 5 AI/adjoint topology optimization.
    TopologyOptimization,
    /// Phase 5 pebble-bed recirculation equilibrium.
    PebbleBedEquilibrium,
    /// Phase 5 molten-salt precursor drift.
    MsrPrecursorDrift,
    /// Phase 5 sodium fast reactor core flowering.
    SfrCoreFlowering,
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
    /// Adaptive hardware backend selector (`auto`, `cpu`, `wgpu`, `cuda`).
    #[serde(default = "default_backend")]
    pub backend: String,
}

fn default_backend() -> String {
    "auto".to_string()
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

/// Balance of Plant thermodynamic cycle configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlantConfig {
    /// Cycle type (`indirect_brayton`, `direct_brayton`, `rankine`).
    #[serde(default = "default_cycle_type")]
    pub cycle_type: String,
    /// Nominal target net electric power in MW.
    #[serde(default = "default_target_mw")]
    pub target_net_electric_mw: f64,
}

fn default_cycle_type() -> String {
    "indirect_brayton".to_string()
}
const fn default_target_mw() -> f64 {
    165.0
}

impl Default for PlantConfig {
    fn default() -> Self {
        Self {
            cycle_type: default_cycle_type(),
            target_net_electric_mw: default_target_mw(),
        }
    }
}

/// Radiation shielding and variance reduction configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ShieldingConfig {
    /// Enable shielding fixed-source calculation.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Particle types transported.
    #[serde(default = "default_shield_particles")]
    pub particles: Vec<String>,
    /// Variance reduction mode (`analog`, `cadis`, `fw_cadis`).
    #[serde(default = "default_vr_mode")]
    pub variance_reduction: String,
    /// Flux-to-dose conversion data set.
    #[serde(default = "default_dose_conversion")]
    pub dose_conversion: String,
    /// Whether to compute RPV DPA.
    #[serde(default = "default_true")]
    pub compute_rpv_dpa: bool,
    /// Shutdown activation cooling times in days.
    #[serde(default)]
    pub shutdown_cooling_days: Vec<f64>,
}

fn default_shield_particles() -> Vec<String> {
    vec!["neutron".to_string(), "photon".to_string()]
}
fn default_vr_mode() -> String {
    "fw_cadis".to_string()
}
fn default_dose_conversion() -> String {
    "icrp74_ap".to_string()
}

impl Default for ShieldingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            particles: default_shield_particles(),
            variance_reduction: default_vr_mode(),
            dose_conversion: default_dose_conversion(),
            compute_rpv_dpa: true,
            shutdown_cooling_days: vec![1.0, 7.0, 30.0],
        }
    }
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
    /// Passive RCCS boundary configuration.
    #[serde(default)]
    pub rccs: RccsConfig,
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
            rccs: RccsConfig::default(),
        }
    }
}

/// Passive Reactor Cavity Cooling System boundary parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RccsConfig {
    /// Enable RCCS heat removal.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// RCCS sink/cavity air temperature in kelvin.
    #[serde(default = "default_rccs_sink")]
    pub sink_temp_k: f64,
    /// Effective radiative emissivity.
    #[serde(default = "default_rccs_emissivity")]
    pub effective_emissivity: f64,
    /// Natural-convection heat transfer coefficient in W/(m^2 K).
    #[serde(default = "default_rccs_h")]
    pub convection_h_w_m2k: f64,
}

const fn default_rccs_sink() -> f64 {
    313.15
}
const fn default_rccs_emissivity() -> f64 {
    0.8
}
const fn default_rccs_h() -> f64 {
    5.0
}

impl Default for RccsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            sink_temp_k: default_rccs_sink(),
            effective_emissivity: default_rccs_emissivity(),
            convection_h_w_m2k: default_rccs_h(),
        }
    }
}

/// Phase 3 transient timeline configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TransientConfig {
    /// Start time in seconds.
    #[serde(default)]
    pub t_start_sec: f64,
    /// End time in seconds (default 72 h).
    #[serde(default = "default_t_end")]
    pub t_end_sec: f64,
    /// Checkpoint interval in seconds (default 12 h).
    #[serde(default = "default_checkpoint_interval")]
    pub checkpoint_interval_sec: f64,
    /// Event configuration.
    #[serde(default)]
    pub events: TransientEvents,
}

const fn default_t_end() -> f64 {
    259_200.0
}
const fn default_checkpoint_interval() -> f64 {
    43_200.0
}

impl Default for TransientConfig {
    fn default() -> Self {
        Self {
            t_start_sec: 0.0,
            t_end_sec: default_t_end(),
            checkpoint_interval_sec: default_checkpoint_interval(),
            events: TransientEvents::default(),
        }
    }
}

/// DLOFC event schedule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TransientEvents {
    /// Scram time in seconds.
    #[serde(default)]
    pub scram_time_sec: f64,
    /// Scram reactivity worth in pcm.
    #[serde(default = "default_scram_worth")]
    pub scram_worth_pcm: f64,
    /// Depressurization start time in seconds.
    #[serde(default)]
    pub depressurization_start_sec: f64,
    /// Depressurization end time in seconds.
    #[serde(default = "default_depress_end")]
    pub depressurization_end_sec: f64,
    /// Final system pressure in MPa.
    #[serde(default = "default_final_pressure")]
    pub final_pressure_mpa: f64,
    /// Blower coastdown time in seconds.
    #[serde(default = "default_coastdown")]
    pub blower_coastdown_sec: f64,
}

const fn default_scram_worth() -> f64 {
    -8000.0
}
const fn default_depress_end() -> f64 {
    60.0
}
const fn default_final_pressure() -> f64 {
    0.101_325
}
const fn default_coastdown() -> f64 {
    30.0
}

impl Default for TransientEvents {
    fn default() -> Self {
        Self {
            scram_time_sec: 0.0,
            scram_worth_pcm: default_scram_worth(),
            depressurization_start_sec: 0.0,
            depressurization_end_sec: default_depress_end(),
            final_pressure_mpa: default_final_pressure(),
            blower_coastdown_sec: default_coastdown(),
        }
    }
}

/// TRISO fuel transient configuration block (`[fuel.triso]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrisoFuelConfig {
    /// Model identifier.
    #[serde(default = "default_triso_model")]
    pub model: String,
    /// Kernel type (`UCO`/`UO2`).
    #[serde(default = "default_kernel_type")]
    pub kernel_type: String,
    /// Kernel radius in micrometres.
    #[serde(default = "default_kernel_radius")]
    pub kernel_radius_um: f64,
    /// Buffer thickness in micrometres.
    #[serde(default = "default_buffer_thickness")]
    pub buffer_thickness_um: f64,
    /// IPyC thickness in micrometres.
    #[serde(default = "default_ipyc_thickness")]
    pub ipyc_thickness_um: f64,
    /// SiC thickness in micrometres.
    #[serde(default = "default_sic_thickness")]
    pub sic_thickness_um: f64,
    /// OPyC thickness in micrometres.
    #[serde(default = "default_opyc_thickness")]
    pub opyc_thickness_um: f64,
    /// Weibull modulus.
    #[serde(default = "default_weibull_modulus")]
    pub weibull_modulus: f64,
    /// Weibull characteristic strength in MPa.
    #[serde(default = "default_weibull_strength")]
    pub weibull_strength_mpa: f64,
    /// Tracked fission-product nuclides.
    #[serde(default)]
    pub track_nuclides: Vec<String>,
}

fn default_triso_model() -> String {
    "spherical_5layer".to_string()
}
fn default_kernel_type() -> String {
    "UCO".to_string()
}
const fn default_kernel_radius() -> f64 {
    212.5
}
const fn default_buffer_thickness() -> f64 {
    100.0
}
const fn default_ipyc_thickness() -> f64 {
    40.0
}
const fn default_sic_thickness() -> f64 {
    35.0
}
const fn default_opyc_thickness() -> f64 {
    40.0
}
const fn default_weibull_modulus() -> f64 {
    7.5
}
const fn default_weibull_strength() -> f64 {
    350.0
}

impl Default for TrisoFuelConfig {
    fn default() -> Self {
        Self {
            model: default_triso_model(),
            kernel_type: default_kernel_type(),
            kernel_radius_um: default_kernel_radius(),
            buffer_thickness_um: default_buffer_thickness(),
            ipyc_thickness_um: default_ipyc_thickness(),
            sic_thickness_um: default_sic_thickness(),
            opyc_thickness_um: default_opyc_thickness(),
            weibull_modulus: default_weibull_modulus(),
            weibull_strength_mpa: default_weibull_strength(),
            track_nuclides: vec![
                "Cs137".to_string(),
                "Ag110m".to_string(),
                "Kr85".to_string(),
            ],
        }
    }
}

/// Root `[fuel.triso]` wrapper.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FuelTransientConfig {
    /// TRISO model parameters.
    #[serde(default)]
    pub triso: TrisoFuelConfig,
}

/// Phase 3 mechanics configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MechanicsConfig {
    /// Graphite grade name.
    #[serde(default = "default_graphite_grade")]
    pub graphite_grade: String,
    /// Enable irradiation creep model.
    #[serde(default = "default_true")]
    pub enable_irradiation_creep: bool,
    /// Enable mesh deformation feedback.
    #[serde(default = "default_true")]
    pub enable_mesh_deformation: bool,
    /// Whether to compute the structural adjoint.
    #[serde(default)]
    pub compute_structural_adjoint: bool,
}

fn default_graphite_grade() -> String {
    "H-451".to_string()
}

impl Default for MechanicsConfig {
    fn default() -> Self {
        Self {
            graphite_grade: default_graphite_grade(),
            enable_irradiation_creep: true,
            enable_mesh_deformation: true,
            compute_structural_adjoint: false,
        }
    }
}

/// Multi-rate sub-cycling settings (`[coupling.multirate]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MultirateConfig {
    /// Minimum allowed time step in seconds.
    #[serde(default = "default_dt_min")]
    pub dt_min_sec: f64,
    /// Maximum allowed time step in seconds.
    #[serde(default = "default_dt_max")]
    pub dt_max_sec: f64,
    /// Maximum temperature change per adaptive step in kelvin.
    #[serde(default = "default_max_delta_t")]
    pub max_delta_t_k_per_step: f64,
    /// Neutronics sub-cycling power fraction threshold.
    #[serde(default = "default_subcycle_threshold")]
    pub neutronics_subcycle_threshold_power_frac: f64,
    /// Mechanics synchronization interval in seconds.
    #[serde(default = "default_mechanics_sync")]
    pub mechanics_sync_interval_sec: f64,
}

const fn default_dt_min() -> f64 {
    1.0e-3
}
const fn default_dt_max() -> f64 {
    1800.0
}
const fn default_max_delta_t() -> f64 {
    5.0
}
const fn default_subcycle_threshold() -> f64 {
    1.0e-2
}
const fn default_mechanics_sync() -> f64 {
    600.0
}

impl Default for MultirateConfig {
    fn default() -> Self {
        Self {
            dt_min_sec: default_dt_min(),
            dt_max_sec: default_dt_max(),
            max_delta_t_k_per_step: default_max_delta_t(),
            neutronics_subcycle_threshold_power_frac: default_subcycle_threshold(),
            mechanics_sync_interval_sec: default_mechanics_sync(),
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
    /// Multi-rate transient sub-cycling settings.
    #[serde(default)]
    pub multirate: MultirateConfig,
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
            multirate: MultirateConfig::default(),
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

/// Objective configuration for topology optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OptimizationObjectiveConfig {
    /// Objective type (e.g. `minimize_pnorm_fuel_temp`).
    #[serde(default = "default_objective_type", rename = "type")]
    pub kind: String,
    /// p-norm aggregation exponent.
    #[serde(default = "default_thermal_pnorm")]
    pub p_norm: f64,
}

fn default_objective_type() -> String {
    "minimize_pnorm_fuel_temp".to_string()
}
const fn default_thermal_pnorm() -> f64 {
    12.0
}

impl Default for OptimizationObjectiveConfig {
    fn default() -> Self {
        Self {
            kind: default_objective_type(),
            p_norm: default_thermal_pnorm(),
        }
    }
}

/// Inequality constraint entry for topology optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OptimizationConstraintConfig {
    /// Constraint type (`keff_min`, `pressure_drop_max_pa`,
    /// `pnorm_graphite_stress_max_mpa`, `peak_fuel_temp_max_k`).
    #[serde(rename = "type")]
    pub kind: String,
    /// Limit value.
    pub value: f64,
    /// Optional p-norm exponent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_norm: Option<f64>,
}

/// High-fidelity verification settings for topology optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OptimizationVerificationConfig {
    /// Whether a final Monte Carlo verification check is requested.
    #[serde(default = "default_true")]
    pub run_final_mc_check: bool,
    /// Particles per Monte Carlo batch.
    #[serde(default = "default_mc_particles")]
    pub mc_particles_per_batch: usize,
    /// Active Monte Carlo batches.
    #[serde(default = "default_mc_batches")]
    pub mc_active_batches: u32,
    /// Maximum allowed k-effective discrepancy in pcm.
    #[serde(default = "default_max_keff_discrepancy")]
    pub max_keff_discrepancy_pcm: f64,
    /// Optional STL export path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_stl_path: Option<String>,
}

fn default_mc_particles() -> usize {
    50_000
}
const fn default_mc_batches() -> u32 {
    100
}
const fn default_max_keff_discrepancy() -> f64 {
    300.0
}

impl Default for OptimizationVerificationConfig {
    fn default() -> Self {
        Self {
            run_final_mc_check: true,
            mc_particles_per_batch: default_mc_particles(),
            mc_active_batches: default_mc_batches(),
            max_keff_discrepancy_pcm: default_max_keff_discrepancy(),
            export_stl_path: None,
        }
    }
}

/// Phase 5 topology-optimization configuration block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OptimizationConfig {
    /// Optimizer algorithm (`mma`, `lbfgsb`, `pytorch_external`).
    #[serde(default = "default_opt_algorithm")]
    pub algorithm: String,
    /// Maximum optimization iterations.
    #[serde(default = "default_opt_iterations")]
    pub max_iterations: usize,
    /// Parameterization (`simp_density`, `sdf_parametric`).
    #[serde(default = "default_opt_parameterization")]
    pub parameterization: String,
    /// Helmholtz minimum feature filter radius in centimetres.
    #[serde(default = "default_filter_radius")]
    pub filter_radius_cm: f64,
    /// Heaviside continuation beta schedule.
    #[serde(default = "default_beta_schedule")]
    pub heaviside_beta_schedule: Vec<f64>,
    /// Overhang angle limit in degrees.
    #[serde(default = "default_overhang_deg")]
    pub enforce_overhang_deg: f64,
    /// Objective configuration.
    #[serde(default)]
    pub objective: OptimizationObjectiveConfig,
    /// Inequality constraints.
    #[serde(default, rename = "constraints")]
    pub constraints: Vec<OptimizationConstraintConfig>,
    /// Verification gate settings.
    #[serde(default)]
    pub verification: OptimizationVerificationConfig,
}

fn default_opt_algorithm() -> String {
    "mma".to_string()
}
const fn default_opt_iterations() -> usize {
    150
}
fn default_opt_parameterization() -> String {
    "simp_density".to_string()
}
const fn default_filter_radius() -> f64 {
    0.25
}
fn default_beta_schedule() -> Vec<f64> {
    vec![1.0, 2.0, 4.0, 8.0, 16.0]
}
const fn default_overhang_deg() -> f64 {
    45.0
}

impl Default for OptimizationConfig {
    fn default() -> Self {
        Self {
            algorithm: default_opt_algorithm(),
            max_iterations: default_opt_iterations(),
            parameterization: default_opt_parameterization(),
            filter_radius_cm: default_filter_radius(),
            heaviside_beta_schedule: default_beta_schedule(),
            enforce_overhang_deg: default_overhang_deg(),
            objective: OptimizationObjectiveConfig::default(),
            constraints: Vec::new(),
            verification: OptimizationVerificationConfig::default(),
        }
    }
}

/// Phase 5 pebble-bed HTGR configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PbmrConfig {
    /// Pebble radius in centimetres.
    #[serde(default = "default_pebble_radius")]
    pub pebble_radius_cm: f64,
    /// Number of axial burnup zones.
    #[serde(default = "default_axial_zones")]
    pub axial_zones: usize,
    /// Passes before pebble discharge.
    #[serde(default = "default_pebble_passes")]
    pub passes_before_discharge: usize,
    /// Burnup per pass at unit flux in atom percent.
    #[serde(default = "default_burnup_per_pass")]
    pub burnup_per_pass_at_pct: f64,
    /// Designed equilibrium k-effective reference used for reporting.
    #[serde(default = "default_pbmr_keff")]
    pub reference_k_eff: f64,
}

fn default_pebble_radius() -> f64 {
    3.0
}
const fn default_axial_zones() -> usize {
    10
}
const fn default_pebble_passes() -> usize {
    6
}
const fn default_burnup_per_pass() -> f64 {
    0.9
}
const fn default_pbmr_keff() -> f64 {
    1.02
}

impl Default for PbmrConfig {
    fn default() -> Self {
        Self {
            pebble_radius_cm: default_pebble_radius(),
            axial_zones: default_axial_zones(),
            passes_before_discharge: default_pebble_passes(),
            burnup_per_pass_at_pct: default_burnup_per_pass(),
            reference_k_eff: default_pbmr_keff(),
        }
    }
}

/// Phase 5 molten-salt reactor configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MsrConfig {
    /// Salt family (`flibe`, `flinak`, `nacl_ucl3`).
    #[serde(default = "default_msr_salt")]
    pub salt: String,
    /// Core flow length in metres.
    #[serde(default = "default_msr_length")]
    pub length_m: f64,
    /// Bulk salt velocity in m/s.
    #[serde(default = "default_msr_velocity")]
    pub velocity_m_s: f64,
    /// Turbulent diffusion coefficient in m^2/s.
    #[serde(default = "default_msr_diffusion")]
    pub diffusion_m2_s: f64,
    /// Sparging stripping rate constant in 1/s.
    #[serde(default = "default_stripping_rate")]
    pub stripping_rate_per_s: f64,
    /// Operating temperature in kelvin.
    #[serde(default = "default_msr_temp")]
    pub temperature_k: f64,
}

fn default_msr_salt() -> String {
    "flibe".to_string()
}
const fn default_msr_length() -> f64 {
    4.0
}
const fn default_msr_velocity() -> f64 {
    2.0
}
const fn default_msr_diffusion() -> f64 {
    0.05
}
const fn default_stripping_rate() -> f64 {
    0.01
}
const fn default_msr_temp() -> f64 {
    900.0
}

impl Default for MsrConfig {
    fn default() -> Self {
        Self {
            salt: default_msr_salt(),
            length_m: default_msr_length(),
            velocity_m_s: default_msr_velocity(),
            diffusion_m2_s: default_msr_diffusion(),
            stripping_rate_per_s: default_stripping_rate(),
            temperature_k: default_msr_temp(),
        }
    }
}

/// Phase 5 sodium fast reactor configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SfrConfig {
    /// Operating grid-plate temperature in kelvin.
    #[serde(default = "default_sfr_grid_temp")]
    pub grid_temp_k: f64,
    /// Reference grid-plate temperature in kelvin.
    #[serde(default = "default_sfr_ref_temp")]
    pub reference_temp_k: f64,
    /// Grid-plate thermal expansion coefficient in 1/K.
    #[serde(default = "default_sfr_expansion")]
    pub thermal_expansion_per_k: f64,
    /// Fuel burnup in atom percent.
    #[serde(default = "default_sfr_burnup")]
    pub fuel_burnup_at_pct: f64,
}

fn default_sfr_grid_temp() -> f64 {
    700.0
}
const fn default_sfr_ref_temp() -> f64 {
    400.0
}
const fn default_sfr_expansion() -> f64 {
    17.0e-6
}
const fn default_sfr_burnup() -> f64 {
    8.0
}

impl Default for SfrConfig {
    fn default() -> Self {
        Self {
            grid_temp_k: default_sfr_grid_temp(),
            reference_temp_k: default_sfr_ref_temp(),
            thermal_expansion_per_k: default_sfr_expansion(),
            fuel_burnup_at_pct: default_sfr_burnup(),
        }
    }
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
