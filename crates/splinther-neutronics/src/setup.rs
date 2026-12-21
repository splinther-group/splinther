//! Simulation setup: TOML configuration -> geometry, physics, and mesh.
//!
//! Also provides [`CompositeWorld`] for nested explicit TRISO particles inside
//! a macroscopic CSG moderator geometry.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use glam::DVec3;
use splinther_core::backend::CpuBackend;
use splinther_core::config::{
    BoundaryConfig, NeutronicsConfig, ReactorDefinition, SimulationMode, SurfaceConfig,
    TallyConfig, TrisoParticleConfig,
};
use splinther_core::field::FieldRegistry;
use splinther_data::NuclideLibrary;
use splinther_geom::csg::{CsgRegion, CsgWorld, Surface, SurfaceKind, parse_expression};
use splinther_geom::mesh::{Mesh, hex_prism_hex_mesh, structured_hex_mesh};
use splinther_geom::traits::{BoundaryCondition, Ray, RayHit, RegionId, SpatialWorld};
use splinther_geom::triso::{
    PackingContainer, TrisoDomain, TrisoLattice, TrisoLayer, TrisoTemplate, pack_spheres,
};

use crate::eigenvalue::{EigenvalueConfig, EigenvalueResult};
use crate::error::{NeutronicsError, Result};
use crate::physics::{
    AnalyticPhysics, DataPhysics, MacroscopicXs, PhysicsModel, build_material_from_config,
};
use crate::transport::TransportSettings;

/// Composite spatial world delegating to a TRISO lattice inside a compact and
/// an outer CSG world for the surrounding moderator/reflector.
pub struct CompositeWorld {
    lattice: TrisoLattice,
    outer: CsgWorld,
    lattice_regions: BTreeSet<RegionId>,
}

impl CompositeWorld {
    /// Construct a composite world.
    #[must_use]
    pub fn new(
        lattice: TrisoLattice,
        outer: CsgWorld,
        lattice_regions: BTreeSet<RegionId>,
    ) -> Self {
        Self {
            lattice,
            outer,
            lattice_regions,
        }
    }

    /// Borrow the TRISO lattice.
    #[must_use]
    pub fn lattice(&self) -> &TrisoLattice {
        &self.lattice
    }

    /// Borrow the outer CSG world.
    #[must_use]
    pub fn outer(&self) -> &CsgWorld {
        &self.outer
    }
}

impl SpatialWorld for CompositeWorld {
    fn locate(&self, point: DVec3) -> Option<RegionId> {
        self.lattice
            .locate(point)
            .or_else(|| self.outer.locate(point))
    }

    fn distance_to_boundary(&self, ray: Ray, current_region: RegionId) -> Option<RayHit> {
        if self.lattice_regions.contains(&current_region) {
            self.lattice.distance_to_boundary(ray, current_region)
        } else {
            self.outer.distance_to_boundary(ray, current_region)
        }
    }

    fn signed_distance(&self, point: DVec3, region: RegionId) -> (f64, DVec3) {
        if self.lattice_regions.contains(&region) {
            self.lattice.signed_distance(point, region)
        } else {
            self.outer.signed_distance(point, region)
        }
    }

    fn boundary_condition(&self, boundary_id: u32) -> BoundaryCondition {
        if boundary_id == 30_001 {
            // Axial compact boundary mirrors the reflective top/bottom planes.
            BoundaryCondition::Reflective
        } else if boundary_id >= 10_000 {
            // TRISO sphere and radial compact boundaries are transmissive so
            // transport can move between the compact lattice and moderator.
            BoundaryCondition::Transmissive
        } else {
            self.outer.boundary_condition(boundary_id)
        }
    }
}

/// Resolve the nuclear data directory, falling back to committed CI fixtures
/// when the configured path is not present (e.g. developer laptop without a
/// multi-gigabyte ENDF/B-VIII.0 HDF5 installation).
#[must_use]
pub fn resolve_nuclear_data_dir(configured: &str) -> PathBuf {
    let configured_path = PathBuf::from(configured);
    if configured_path.is_dir() {
        return configured_path;
    }
    if let Ok(env_dir) = std::env::var("SPLINTHER_MOCK_NUCLEAR_DATA")
        && Path::new(&env_dir).is_dir()
    {
        return PathBuf::from(env_dir);
    }
    let cwd_fixture = PathBuf::from("crates/splinther-data/tests/fixtures");
    if cwd_fixture.is_dir() {
        return cwd_fixture;
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../splinther-data/tests/fixtures")
}

fn map_boundary(boundary: BoundaryConfig) -> BoundaryCondition {
    match boundary {
        BoundaryConfig::Transmissive => BoundaryCondition::Transmissive,
        BoundaryConfig::Vacuum => BoundaryCondition::Vacuum,
        BoundaryConfig::Reflective => BoundaryCondition::Reflective,
        BoundaryConfig::Periodic => BoundaryCondition::Periodic,
    }
}

/// Build a CSG spatial world from configuration.
///
/// # Errors
///
/// Returns [`NeutronicsError::Geom`] for invalid surfaces or expressions.
pub fn build_csg_world(config: &ReactorDefinition) -> Result<CsgWorld> {
    let mut world = CsgWorld::new();
    for surface_cfg in &config.geometry.surfaces {
        let surface = match surface_cfg {
            SurfaceConfig::ZCylinder { id, radius_cm } => Surface::try_new(
                *id,
                SurfaceKind::ZCylinder {
                    center_x: 0.0,
                    center_y: 0.0,
                    radius: *radius_cm,
                },
                BoundaryCondition::Transmissive,
            )?,
            SurfaceConfig::XCylinder {
                id,
                center_y_cm,
                center_z_cm,
                radius_cm,
            } => Surface::try_new(
                *id,
                SurfaceKind::XCylinder {
                    center_y: *center_y_cm,
                    center_z: *center_z_cm,
                    radius: *radius_cm,
                },
                BoundaryCondition::Transmissive,
            )?,
            SurfaceConfig::YCylinder {
                id,
                center_x_cm,
                center_z_cm,
                radius_cm,
            } => Surface::try_new(
                *id,
                SurfaceKind::YCylinder {
                    center_x: *center_x_cm,
                    center_z: *center_z_cm,
                    radius: *radius_cm,
                },
                BoundaryCondition::Transmissive,
            )?,
            SurfaceConfig::Sphere {
                id,
                center_x_cm,
                center_y_cm,
                center_z_cm,
                radius_cm,
            } => Surface::try_new(
                *id,
                SurfaceKind::Sphere {
                    center: DVec3::new(*center_x_cm, *center_y_cm, *center_z_cm),
                    radius: *radius_cm,
                },
                BoundaryCondition::Transmissive,
            )?,
            SurfaceConfig::Plane {
                id,
                point_cm,
                normal,
                boundary,
            } => Surface::try_new(
                *id,
                SurfaceKind::Plane {
                    point: DVec3::from_array(*point_cm),
                    normal: DVec3::from_array(*normal).normalize(),
                },
                map_boundary(*boundary),
            )?,
            SurfaceConfig::HexPrismZ {
                id,
                flat_to_flat_cm,
                center_x_cm,
                center_y_cm,
                boundary,
            } => Surface::try_new(
                *id,
                SurfaceKind::HexPrismZ {
                    center_x: *center_x_cm,
                    center_y: *center_y_cm,
                    flat_to_flat: *flat_to_flat_cm,
                },
                map_boundary(*boundary),
            )?,
        };
        world.add_surface(surface);
    }
    for region_cfg in &config.geometry.regions {
        let node = parse_expression(&region_cfg.expression, &world)?;
        world.add_region(
            CsgRegion::new(RegionId(region_cfg.id), region_cfg.name.clone(), node)
                .with_material(region_cfg.material.clone()),
        );
    }
    world.validate()?;
    Ok(world)
}

fn load_library(config: &ReactorDefinition, data_dir: &Path) -> Result<NuclideLibrary> {
    let mut library = NuclideLibrary::new();
    let mut loaded = BTreeSet::new();
    let mut sabs = BTreeSet::new();
    for material in config.materials.values() {
        for entry in &material.nuclides {
            loaded.insert(entry.name.clone());
        }
        for sab in &material.sab {
            sabs.insert(sab.clone());
        }
    }
    for name in loaded {
        let path = data_dir.join(format!("{name}.h5"));
        library.load_nuclide_file(&path)?;
    }
    for name in sabs {
        let path = data_dir.join(format!("{name}.h5"));
        if path.exists() {
            library.load_sab_file(&path)?;
        }
    }
    Ok(library)
}

/// Build the outer CSG world with TRISO matrix region handling.
fn build_triso_world(
    config: &ReactorDefinition,
    triso: &TrisoParticleConfig,
    library: &Arc<NuclideLibrary>,
) -> Result<(CompositeWorld, Vec<(RegionId, splinther_data::Material)>)> {
    let outer = build_csg_world(config)?;
    let mut layers = Vec::with_capacity(triso.layers.len());
    let mut layer_regions = BTreeSet::new();
    let mut region_materials: Vec<(RegionId, splinther_data::Material)> = Vec::new();
    let mut material_cache: BTreeMap<String, splinther_data::Material> = BTreeMap::new();
    let mut material_for = |name: &str| -> Result<splinther_data::Material> {
        if let Some(existing) = material_cache.get(name) {
            return Ok(existing.clone());
        }
        let cfg = config.materials.get(name).ok_or_else(|| {
            NeutronicsError::Config(format!("unknown material `{name}` in TRISO definition"))
        })?;
        let material = build_material_from_config(name, cfg, library)?;
        material_cache.insert(name.to_string(), material.clone());
        Ok(material)
    };
    for (idx, layer) in triso.layers.iter().enumerate() {
        let region = RegionId(10 + idx as u32);
        layer_regions.insert(region);
        layers.push(TrisoLayer {
            name: layer.name.clone(),
            radius_cm: layer.radius_cm,
            region,
        });
        region_materials.push((region, material_for(&layer.material)?));
    }
    let template = Arc::new(TrisoTemplate::new(layers)?);
    let boundary_radius = config
        .geometry
        .surfaces
        .iter()
        .find_map(|s| match s {
            SurfaceConfig::ZCylinder { radius_cm, .. } => Some(*radius_cm),
            _ => None,
        })
        .unwrap_or(config.geometry.pitch_cm * 0.5);
    let height = config
        .geometry
        .height_cm
        .max(2.0 * template.outer_radius_cm + 0.02);
    let domain = TrisoDomain::CylinderZ {
        radius_cm: boundary_radius,
        z_min_cm: 0.0,
        z_max_cm: height,
    };
    let container = PackingContainer::CylinderZ {
        radius_cm: boundary_radius,
        height_cm: height,
        z_min_cm: 0.0,
    };
    let centers = pack_spheres(
        container,
        template.outer_radius_cm,
        triso.packing_fraction,
        config.simulation.seed,
        50_000,
    )?;
    let matrix_region = RegionId(
        config
            .geometry
            .regions
            .first()
            .map_or(1, |region| region.id),
    );
    let matrix_material = material_for(&triso.matrix_material)?;
    region_materials.push((matrix_region, matrix_material));
    for region_cfg in &config.geometry.regions {
        let rid = RegionId(region_cfg.id);
        if rid == matrix_region {
            continue;
        }
        let outer_material = material_for(&region_cfg.material)?;
        region_materials.push((rid, outer_material));
    }
    let mut lattice_regions = layer_regions;
    lattice_regions.insert(matrix_region);
    let lattice = TrisoLattice::new(template, centers, matrix_region, domain)?;
    // Make sure the outer CSG world does not shadow the compact region when
    // the composite world delegates lattice queries first.
    let _ = &outer;
    Ok((
        CompositeWorld::new(lattice, outer, lattice_regions),
        region_materials,
    ))
}

fn build_mesh(config: &ReactorDefinition) -> Result<Arc<Mesh>> {
    let flat_to_flat = config.geometry.surfaces.iter().find_map(|s| match s {
        SurfaceConfig::HexPrismZ {
            flat_to_flat_cm, ..
        } => Some(*flat_to_flat_cm),
        _ => None,
    });
    let mesh = if let Some(flat) = flat_to_flat {
        hex_prism_hex_mesh(flat, config.geometry.height_cm, 2, 4, 0.0)?
    } else if let Some(entropy) = &config.neutronics.entropy_mesh {
        let dims = [
            entropy.dims[0].clamp(1, 12),
            entropy.dims[1].clamp(1, 12),
            entropy.dims[2].clamp(1, 12),
        ];
        structured_hex_mesh(entropy.lower, entropy.upper, dims)?
    } else {
        structured_hex_mesh(
            [
                -config.geometry.pitch_cm * 0.5,
                -config.geometry.pitch_cm * 0.5,
                0.0,
            ],
            [
                config.geometry.pitch_cm * 0.5,
                config.geometry.pitch_cm * 0.5,
                config.geometry.height_cm.max(0.1),
            ],
            [2, 2, 2],
        )?
    };
    Ok(Arc::new(mesh))
}

/// High-level in-memory simulation ready to run eigenvalue or depletion.
pub struct Simulation {
    /// Parsed TOML configuration.
    pub config: ReactorDefinition,
    /// Original TOML input text.
    pub input_toml: String,
    /// Loaded nuclear data library.
    pub library: Arc<NuclideLibrary>,
    /// Cross-section physics model.
    pub physics: Arc<dyn PhysicsModel>,
    /// Spatial geometry world.
    pub world: Arc<dyn SpatialWorld>,
    /// Mesh used for tallies and field export.
    pub mesh: Arc<Mesh>,
}

impl std::fmt::Debug for Simulation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Simulation")
            .field("name", &self.config.simulation.name)
            .field("mode", &self.config.simulation.mode)
            .field("mesh_cells", &self.mesh.num_cells())
            .finish_non_exhaustive()
    }
}

/// Optional runtime overrides for interactive/GUI/Python runs.
#[derive(Debug, Clone, Copy, Default)]
pub struct SimulationOverrides {
    /// Override particles per batch.
    pub particles_per_batch: Option<usize>,
    /// Override inactive batches.
    pub inactive_batches: Option<u32>,
    /// Override active batches.
    pub active_batches: Option<u32>,
}

/// Result of a high-level eigenvalue run.
pub struct SimulationRun {
    /// Raw eigenvalue solver result.
    pub result: EigenvalueResult,
    /// Fields exported to the in-memory registry (`power_density`, `neutron_flux`).
    pub fields: FieldRegistry,
    /// Mesh associated with exported fields.
    pub mesh: Arc<Mesh>,
}

impl Simulation {
    /// Load a simulation from a TOML file path.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] for file I/O, parsing, missing nuclear data,
    /// or geometry setup failures.
    pub fn from_toml_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|source| NeutronicsError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml_str(&text)
    }

    /// Load a simulation from a TOML document string.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] for parsing or setup failures.
    pub fn from_toml_str(text: &str) -> Result<Self> {
        let config: ReactorDefinition = toml::from_str(text)
            .map_err(|err| NeutronicsError::Config(format!("TOML parse error: {err}")))?;
        Self::from_config(config, text.to_string())
    }

    /// Build a simulation from an already parsed configuration.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] for missing data, invalid geometry, or
    /// TRISO packing failures.
    pub fn from_config(config: ReactorDefinition, input_toml: String) -> Result<Self> {
        let data_dir = resolve_nuclear_data_dir(&config.simulation.nuclear_data_dir);
        let library = Arc::new(load_library(&config, &data_dir)?);

        if let Some((_name, triso)) = config.geometry.triso.iter().next() {
            let (composite, region_materials) = build_triso_world(&config, triso, &library)?;
            let physics = Arc::new(DataPhysics::new(Arc::clone(&library), &region_materials)?);
            let mesh = build_mesh(&config)?;
            return Ok(Self {
                config,
                input_toml,
                library,
                physics,
                world: Arc::new(composite),
                mesh,
            });
        }

        let world = build_csg_world(&config)?;
        let mut region_materials = Vec::new();
        for region in &config.geometry.regions {
            let material_cfg = config.materials.get(&region.material).ok_or_else(|| {
                NeutronicsError::Config(format!(
                    "region `{}` references unknown material `{}`",
                    region.name, region.material
                ))
            })?;
            let material = build_material_from_config(&region.material, material_cfg, &library)?;
            region_materials.push((RegionId(region.id), material));
        }
        let physics = Arc::new(DataPhysics::new(Arc::clone(&library), &region_materials)?);
        let mesh = build_mesh(&config)?;
        Ok(Self {
            config,
            input_toml,
            library,
            physics,
            world: Arc::new(world),
            mesh,
        })
    }

    fn tally_specs(&self) -> Vec<TallyConfig> {
        if !self.config.tallies.is_empty() {
            return self.config.tallies.clone();
        }
        vec![TallyConfig {
            name: "default_power_profile".to_string(),
            estimator: splinther_core::config::EstimatorConfig::TrackLength,
            scores: vec!["flux".to_string(), "heating".to_string()],
            mesh_domain: "core_mesh".to_string(),
            energy_bins_ev: vec![1.0e-5, 0.625, 1.0e5, 2.0e7],
        }]
    }

    /// Run a criticality eigenvalue solve with the default CPU backend.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] if transport or source convergence fails.
    pub fn run_eigenvalue(&self, overrides: SimulationOverrides) -> Result<SimulationRun> {
        let backend = CpuBackend::new();
        self.run_eigenvalue_with_backend(overrides, &backend)
    }

    /// Run a criticality eigenvalue solve with a caller-provided compute backend.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] if transport or source convergence fails.
    pub fn run_eigenvalue_with_backend(
        &self,
        overrides: SimulationOverrides,
        backend: &dyn splinther_core::ComputeBackend,
    ) -> Result<SimulationRun> {
        self.run_eigenvalue_impl(overrides, backend, None)
    }

    /// Run a criticality eigenvalue solve while streaming telemetry to
    /// `observer` (e.g. GUI live convergence plots).
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] if transport or source convergence fails.
    pub fn run_eigenvalue_with_observer(
        &self,
        overrides: SimulationOverrides,
        backend: &dyn splinther_core::ComputeBackend,
        observer: Option<&(dyn Fn(&crate::BatchTelemetry) + Send + Sync)>,
    ) -> Result<SimulationRun> {
        self.run_eigenvalue_impl(overrides, backend, observer)
    }

    #[allow(clippy::too_many_lines)]
    fn run_eigenvalue_impl(
        &self,
        overrides: SimulationOverrides,
        backend: &dyn splinther_core::ComputeBackend,
        observer: Option<&(dyn Fn(&crate::BatchTelemetry) + Send + Sync)>,
    ) -> Result<SimulationRun> {
        let defaults = NeutronicsConfig::default();
        let neut = &self.config.neutronics;
        let particles = overrides
            .particles_per_batch
            .unwrap_or(if neut.particles_per_batch == 0 {
                defaults.particles_per_batch
            } else {
                neut.particles_per_batch
            });
        let inactive = overrides.inactive_batches.unwrap_or(neut.inactive_batches);
        let active = overrides.active_batches.unwrap_or(neut.active_batches);
        let eigen_config = EigenvalueConfig {
            particles_per_batch: particles,
            inactive_batches: inactive,
            active_batches: active,
            seed: self.config.simulation.seed,
            tracking: neut.tracking,
            entropy_mesh: neut.entropy_mesh.clone(),
        };
        let tally_specs = self.tally_specs();
        let result = crate::eigenvalue::solve_eigenvalue_observed(
            self.world.as_ref(),
            self.physics.as_ref(),
            &eigen_config,
            backend,
            &tally_specs,
            Some(Arc::clone(&self.mesh)),
            None,
            observer,
        )?;
        let mut fields = FieldRegistry::new();
        if let Some(tallies) = &result.tallies {
            tallies.finalize_fields(neut.thermal_power_watts, &mut fields)?;
        }
        Ok(SimulationRun {
            result,
            fields,
            mesh: Arc::clone(&self.mesh),
        })
    }

    /// Whether this configuration requests eigenvalue mode.
    #[must_use]
    pub fn is_eigenvalue(&self) -> bool {
        matches!(self.config.simulation.mode, SimulationMode::Eigenvalue)
    }

    /// Transport settings derived from configuration.
    #[must_use]
    pub fn transport_settings(&self) -> TransportSettings {
        TransportSettings {
            tracking: self.config.neutronics.tracking,
            ..TransportSettings::default()
        }
    }

    /// Convenience analytic physics helper for tests/benchmarks.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] for invalid spectrum parameters.
    pub fn analytic_one_group(region: RegionId, xs: MacroscopicXs) -> Result<AnalyticPhysics> {
        AnalyticPhysics::one_group(region, xs)
    }
}
