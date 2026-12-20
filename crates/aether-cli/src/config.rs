//! Strongly typed TOML configuration schema.
//!
//! These structs are the single source of truth for input files: they
//! deserialize `examples/htgr_pin_cell.toml`, serialize back to TOML, and
//! generate `schema/aether.schema.json` via `schemars` for IDE validation and
//! future GUI form generation.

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
}

/// Simulation mode selected by the input file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SimulationMode {
    /// Phase 0 geometry and data verification run.
    #[default]
    GeometryCheck,
    /// Phase 1 eigenvalue calculation.
    Eigenvalue,
    /// Phase 1 depletion calculation.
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
    fn parses_canonical_example_toml() {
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
    }
}
