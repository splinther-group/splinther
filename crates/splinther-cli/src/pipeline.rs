//! Phase 0 end-to-end verification pipeline.
//!
//! `check_phase0` executes every item in the Phase 0 Exit Gate:
//! 1. parses the TOML definition and exports the JSON Schema;
//! 2. loads OpenMC-format HDF5 nuclides + graphite SAB and computes
//!    macroscopic total cross sections at 900 K;
//! 3. builds CSG and SDF representations of the HTGR pin cell and runs
//!    one million deterministic ray-casting / point-location checks;
//! 4. meshes the geometry, populates an analytical field in `FieldRegistry`,
//!    and writes HDF5 + XDMF output;
//! 5. reads the HDF5 output back and verifies bit-exact field round-trip.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use glam::DVec3;
use splinther_core::io::{Metadata, export_json_schema, read_hdf5, write_hdf5, write_xdmf_sidecar};
use splinther_core::{ComputeBackend, CpuBackend, FieldData, FieldKey, FieldRegistry};
use splinther_data::{
    FractionKind, HeliumEos, Material, MaterialSpec, NuclideFraction, NuclideLibrary,
};
use splinther_geom::csg::{CsgRegion, CsgWorld, Surface, SurfaceKind, parse_expression};
use splinther_geom::mesh::hex_prism_hex_mesh;
use splinther_geom::sdf::{SdfNode, SdfWorld};
use splinther_geom::traits::{BoundaryCondition, Ray, RegionId, SpatialWorld};

use crate::config::{BoundaryConfig, FractionKindConfig, ReactorDefinition, SurfaceConfig};

/// Summary report returned by [`check_phase0`].
#[derive(Debug, Clone)]
pub struct Phase0Report {
    /// Simulation name from the input file.
    pub simulation_name: String,
    /// Number of nuclides loaded.
    pub nuclides_loaded: usize,
    /// Macroscopic total cross sections at 900 K, `(material, Sigma_t [1/cm])`.
    pub macroscopic_total_xs: Vec<(String, f64)>,
    /// Helium coolant density at its configured `(P, T)` if present.
    pub helium_density_kg_m3: Option<f64>,
    /// Number of ray-casting / point-location checks performed.
    pub ray_checks: u64,
    /// Number of unintended lost particles (must be zero).
    pub lost_particles: u64,
    /// Number of mesh cells generated.
    pub mesh_cells: usize,
    /// Path to written HDF5 output.
    pub hdf5_path: PathBuf,
    /// Path to generated JSON schema.
    pub schema_path: PathBuf,
}

/// Run the full Phase 0 exit gate for `input_path`.
///
/// # Errors
///
/// Returns an error if any gate step fails.
pub fn check_phase0(input_path: &Path, schema_path: &Path) -> Result<Phase0Report> {
    let toml_text = std::fs::read_to_string(input_path)
        .with_context(|| format!("reading TOML input {}", input_path.display()))?;
    let config: ReactorDefinition =
        toml::from_str(&toml_text).context("parsing reactor TOML definition")?;
    if config.geometry.surfaces.is_empty() || config.geometry.regions.is_empty() {
        bail!("geometry must define at least one surface and region");
    }

    // 1. Schema export.
    export_json_schema::<ReactorDefinition>(schema_path)
        .with_context(|| format!("exporting JSON schema to {}", schema_path.display()))?;
    let schema_text = std::fs::read_to_string(schema_path)
        .with_context(|| format!("reading exported schema {}", schema_path.display()))?;
    let schema_json: serde_json::Value =
        serde_json::from_str(&schema_text).context("validating exported JSON schema")?;
    if schema_json.get("properties").is_none() {
        bail!("exported JSON schema is missing top-level `properties`");
    }

    // 2. Nuclear data and macroscopic cross sections.
    let data_dir = resolve_nuclear_data_dir(&config.simulation.nuclear_data_dir);
    let mut library = NuclideLibrary::new();
    let mut loaded_names = Vec::new();
    for material in config.materials.values() {
        for entry in &material.nuclides {
            if library.get(&entry.name).is_none() {
                let path = data_dir.join(format!("{}.h5", entry.name));
                library.load_nuclide_file(&path).with_context(|| {
                    format!("loading nuclide `{}` from {}", entry.name, path.display())
                })?;
                loaded_names.push(entry.name.clone());
            }
        }
        for sab in &material.sab {
            if library.get_sab(sab).is_none() {
                let path = data_dir.join(format!("{sab}.h5"));
                library
                    .load_sab_file(&path)
                    .with_context(|| format!("loading SAB `{sab}` from {}", path.display()))?;
            }
        }
    }
    if loaded_names.len() < 3 {
        bail!(
            "exit gate requires at least 3 nuclides, loaded {}",
            loaded_names.len()
        );
    }
    for required in ["U235", "U238", "C12"] {
        if library.get(required).is_none() {
            bail!("required exit-gate nuclide `{required}` was not loaded");
        }
    }
    let mut macroscopic_total_xs = Vec::new();
    let mut helium_density_kg_m3 = None;
    for (name, material_cfg) in &config.materials {
        let spec = MaterialSpec {
            name: name.clone(),
            density_g_cm3: material_cfg.density_g_cm3,
            temperature_k: material_cfg.temperature_k,
            nuclides: material_cfg
                .nuclides
                .iter()
                .map(|n| NuclideFraction {
                    name: n.name.clone(),
                    fraction: n.fraction,
                    kind: match n.kind {
                        FractionKindConfig::Ao => FractionKind::Atom,
                        FractionKindConfig::Wo => FractionKind::Weight,
                    },
                })
                .collect(),
            sab: material_cfg.sab.clone(),
        };
        if material_cfg.density_g_cm3.is_some() {
            let material = Material::from_spec(spec, &library)
                .with_context(|| format!("building material `{name}`"))?;
            let sigma_t = material
                .macroscopic_xs(&library, 1, 0.0253, 900.0)
                .with_context(|| format!("macroscopic total xs for `{name}`"))?;
            if !(sigma_t.is_finite() && sigma_t > 0.0) {
                bail!("non-physical macroscopic total xs for `{name}`: {sigma_t}");
            }
            macroscopic_total_xs.push((name.clone(), sigma_t));
        } else if material_cfg.eos.as_deref() == Some("helium") {
            let pressure = material_cfg
                .pressure_mpa
                .ok_or_else(|| anyhow!("helium material `{name}` requires pressure_mpa"))?;
            let density = HeliumEos::density(pressure, material_cfg.temperature_k)
                .with_context(|| format!("helium EOS for `{name}`"))?;
            helium_density_kg_m3 = Some(density);
        }
    }
    if macroscopic_total_xs.is_empty() {
        bail!("no solid material with density defined for macroscopic xs check");
    }

    // 3. Geometry: CSG from TOML + equivalent SDF primitives.
    let world = build_csg_world(&config)?;
    world.validate().context("validating CSG world")?;
    let sdf_world = build_sdf_world(&config)?;
    let ray_checks = 1_000_000_u64;
    let seed = config.simulation.seed;
    let backend = CpuBackend::new();
    let (lost, mismatches, first_error) = run_ray_checks(&world, &backend, ray_checks, seed);
    if lost > 0 || mismatches > 0 {
        return Err(anyhow!(
            "ray/point-location checks failed: {lost} lost, {mismatches} mismatches{}",
            first_error.map_or_else(String::new, |e| format!("; first: {e}"))
        ));
    }
    // Verify the SDF world locates and ray-traces the same fuel compact.
    let sdf_origin = DVec3::new(0.1, 0.05, config.geometry.height_cm * 0.5);
    if sdf_world.locate(sdf_origin).is_none() {
        bail!("SDF world failed to locate fuel compact interior point");
    }
    let sdf_hit = sdf_world
        .distance_to_boundary(Ray::new(sdf_origin, DVec3::X), RegionId(100))
        .ok_or_else(|| anyhow!("SDF sphere trace lost particle in fuel compact"))?;
    if !(sdf_hit.distance > 0.0 && sdf_hit.distance.is_finite()) {
        bail!(
            "SDF sphere trace returned invalid distance {}",
            sdf_hit.distance
        );
    }

    // 4. Mesh + analytical field + HDF5/XDMF.
    let flat_to_flat = config
        .geometry
        .surfaces
        .iter()
        .find_map(|s| match s {
            SurfaceConfig::HexPrismZ {
                flat_to_flat_cm, ..
            } => Some(*flat_to_flat_cm),
            _ => None,
        })
        .unwrap_or(config.geometry.pitch_cm);
    let mesh = hex_prism_hex_mesh(flat_to_flat, config.geometry.height_cm, 3, 8, 0.0)
        .context("generating hex-prism mesh")?;
    let mesh_snapshot = mesh.to_snapshot();

    let mut registry = FieldRegistry::new();
    let power_values: Vec<f64> = mesh
        .cell_centroids
        .iter()
        .map(|c| {
            let fx = (std::f64::consts::PI * c[0] / config.geometry.pitch_cm).sin();
            let fy = (std::f64::consts::PI * c[1] / config.geometry.pitch_cm).cos();
            let norm_z = (c[2] / config.geometry.height_cm).clamp(0.0, 1.0);
            1.0e6 * (0.5 + 0.5 * fx * fy) * (0.8 + 0.2 * norm_z)
        })
        .collect();
    let power_key = FieldKey::new("power_density", "core_mesh");
    registry.insert(power_key.clone(), FieldData::scalar("W/m^3", power_values));
    let temp_key = FieldKey::new("temperature", "core_mesh");
    let temps: Vec<f64> = mesh
        .cell_centroids
        .iter()
        .map(|c| 900.0 + 150.0 * (c[2] / config.geometry.height_cm))
        .collect();
    registry.insert(temp_key.clone(), FieldData::scalar("K", temps));

    let hdf5_path = PathBuf::from(&config.output.hdf5_path);
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
        .to_string();
    let metadata = Metadata {
        splinther_version: env!("CARGO_PKG_VERSION").to_string(),
        git_sha: option_env!("SPLINTHER_GIT_SHA")
            .unwrap_or("unknown")
            .to_string(),
        timestamp,
        input_toml_string: toml_text.clone(),
    };
    write_hdf5(&hdf5_path, &metadata, &mesh_snapshot, &registry)
        .with_context(|| format!("writing HDF5 {}", hdf5_path.display()))?;
    if config.output.write_xdmf {
        let xdmf_path = hdf5_path.with_extension("xdmf");
        let h5_filename = hdf5_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| anyhow!("invalid HDF5 output file name"))?;
        write_xdmf_sidecar(&xdmf_path, h5_filename, &mesh_snapshot, &registry)
            .with_context(|| format!("writing XDMF {}", xdmf_path.display()))?;
    }

    // 5. Read back HDF5 and verify bit-exact field equality.
    let readback = read_hdf5(&hdf5_path)
        .with_context(|| format!("reading back HDF5 {}", hdf5_path.display()))?;
    if readback.mesh.num_cells() != mesh_snapshot.num_cells() {
        bail!("HDF5 readback mesh cell count mismatch");
    }
    for key in [&power_key, &temp_key] {
        let original = registry.get(key).ok_or_else(|| anyhow!("missing field"))?;
        let back = readback
            .fields
            .get(key)
            .ok_or_else(|| anyhow!("field `{}` missing after HDF5 readback", key.name))?;
        if original.values.len() != back.values.len()
            || original
                .values
                .iter()
                .zip(&back.values)
                .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            bail!("field `{}` did not round-trip bit-exactly", key.name);
        }
    }

    Ok(Phase0Report {
        simulation_name: config.simulation.name.clone(),
        nuclides_loaded: loaded_names.len(),
        macroscopic_total_xs,
        helium_density_kg_m3,
        ray_checks,
        lost_particles: lost,
        mesh_cells: mesh.num_cells(),
        hdf5_path,
        schema_path: schema_path.to_path_buf(),
    })
}

fn resolve_nuclear_data_dir(configured: &str) -> PathBuf {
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

fn build_csg_world(config: &ReactorDefinition) -> Result<CsgWorld> {
    let mut world = CsgWorld::new();
    for surface_cfg in &config.geometry.surfaces {
        let (surface, boundary) = match surface_cfg {
            SurfaceConfig::ZCylinder { id, radius_cm } => (
                Surface::try_new(
                    *id,
                    SurfaceKind::ZCylinder {
                        center_x: 0.0,
                        center_y: 0.0,
                        radius: *radius_cm,
                    },
                    BoundaryCondition::Transmissive,
                )?,
                BoundaryCondition::Transmissive,
            ),
            SurfaceConfig::XCylinder {
                id,
                center_y_cm,
                center_z_cm,
                radius_cm,
            } => (
                Surface::try_new(
                    *id,
                    SurfaceKind::XCylinder {
                        center_y: *center_y_cm,
                        center_z: *center_z_cm,
                        radius: *radius_cm,
                    },
                    BoundaryCondition::Transmissive,
                )?,
                BoundaryCondition::Transmissive,
            ),
            SurfaceConfig::YCylinder {
                id,
                center_x_cm,
                center_z_cm,
                radius_cm,
            } => (
                Surface::try_new(
                    *id,
                    SurfaceKind::YCylinder {
                        center_x: *center_x_cm,
                        center_z: *center_z_cm,
                        radius: *radius_cm,
                    },
                    BoundaryCondition::Transmissive,
                )?,
                BoundaryCondition::Transmissive,
            ),
            SurfaceConfig::Sphere {
                id,
                center_x_cm,
                center_y_cm,
                center_z_cm,
                radius_cm,
            } => (
                Surface::try_new(
                    *id,
                    SurfaceKind::Sphere {
                        center: DVec3::new(*center_x_cm, *center_y_cm, *center_z_cm),
                        radius: *radius_cm,
                    },
                    BoundaryCondition::Transmissive,
                )?,
                BoundaryCondition::Transmissive,
            ),
            SurfaceConfig::Plane {
                id,
                point_cm,
                normal,
                boundary,
            } => {
                let normal_vec = DVec3::from_array(*normal);
                let boundary = map_boundary(*boundary);
                (
                    Surface::try_new(
                        *id,
                        SurfaceKind::Plane {
                            point: DVec3::from_array(*point_cm),
                            normal: normal_vec.normalize(),
                        },
                        boundary,
                    )?,
                    boundary,
                )
            }
            SurfaceConfig::HexPrismZ {
                id,
                flat_to_flat_cm,
                center_x_cm,
                center_y_cm,
                boundary,
            } => {
                let boundary = map_boundary(*boundary);
                (
                    Surface::try_new(
                        *id,
                        SurfaceKind::HexPrismZ {
                            center_x: *center_x_cm,
                            center_y: *center_y_cm,
                            flat_to_flat: *flat_to_flat_cm,
                        },
                        boundary,
                    )?,
                    boundary,
                )
            }
        };
        let _ = boundary;
        world.add_surface(surface);
    }
    for region_cfg in &config.geometry.regions {
        let node = parse_expression(&region_cfg.expression, &world)
            .with_context(|| format!("parsing expression for region `{}`", region_cfg.name))?;
        world.add_region(
            CsgRegion::new(RegionId(region_cfg.id), region_cfg.name.clone(), node)
                .with_material(region_cfg.material.clone()),
        );
    }
    Ok(world)
}

fn build_sdf_world(config: &ReactorDefinition) -> Result<SdfWorld> {
    let mut radius = None;
    let mut flat_to_flat = None;
    for surface in &config.geometry.surfaces {
        match surface {
            SurfaceConfig::ZCylinder { radius_cm, .. } => radius = Some(*radius_cm),
            SurfaceConfig::HexPrismZ {
                flat_to_flat_cm, ..
            } => {
                flat_to_flat = Some(*flat_to_flat_cm);
            }
            _ => {}
        }
    }
    let radius = radius.ok_or_else(|| anyhow!("SDF construction requires a z_cylinder surface"))?;
    let flat_to_flat =
        flat_to_flat.ok_or_else(|| anyhow!("SDF construction requires a hex_prism_z surface"))?;
    let half_height = config.geometry.height_cm * 0.5;
    let fuel_compact = SdfNode::Intersection {
        a: Box::new(SdfNode::ZCylinder {
            center: DVec3::new(0.0, 0.0, half_height),
            radius,
            half_height,
        }),
        b: Box::new(SdfNode::HexPrismZ {
            center_x: 0.0,
            center_y: 0.0,
            flat_to_flat,
        }),
    };
    fuel_compact
        .validate()
        .context("validating SDF fuel compact primitives")?;
    Ok(SdfWorld::new(fuel_compact, RegionId(100)))
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit_from(state: &mut u64) -> f64 {
    *state = splitmix64(*state);
    ((*state >> 11) as f64) / ((1_u64 << 53) as f64)
}

fn run_ray_checks(
    world: &CsgWorld,
    backend: &dyn ComputeBackend,
    count: u64,
    seed: u64,
) -> (u64, u64, Option<String>) {
    let lost = AtomicU64::new(0);
    let mismatches = AtomicU64::new(0);
    let first_error: Mutex<Option<String>> = Mutex::new(None);

    let mut hex_flat = 0.0_f64;
    let mut surf_radius = 0.0_f64;
    for surface in world.surfaces().values() {
        match &surface.kind {
            SurfaceKind::HexPrismZ { flat_to_flat, .. } => hex_flat = *flat_to_flat,
            SurfaceKind::ZCylinder { radius, .. } => surf_radius = *radius,
            _ => {}
        }
    }
    let apothem = hex_flat * 0.5;
    let s3 = 3.0_f64.sqrt() / 2.0;

    backend.parallel_for(count as usize, &|i| {
        let mut state = seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let (x, y) = loop {
            let candidate_x = (unit_from(&mut state) * 2.0 - 1.0) * apothem;
            let candidate_y = (unit_from(&mut state) * 2.0 - 1.0) * apothem;
            if candidate_x.abs() <= apothem
                && (0.5 * candidate_x + s3 * candidate_y).abs() <= apothem
                && (0.5 * candidate_x - s3 * candidate_y).abs() <= apothem
            {
                break (candidate_x, candidate_y);
            }
        };
        let z = (unit_from(&mut state) * 2.0 - 1.0) * 40.0;
        let theta = unit_from(&mut state) * std::f64::consts::TAU;
        let cos_phi = unit_from(&mut state) * 2.0 - 1.0;
        let sin_phi = (1.0 - cos_phi * cos_phi).max(0.0).sqrt();
        let direction = DVec3::new(sin_phi * theta.cos(), sin_phi * theta.sin(), cos_phi);
        let origin = DVec3::new(x, y, z);
        let ray = Ray::from_unit(origin, direction);

        let Some(region) = world.locate(origin) else {
            lost.fetch_add(1, Ordering::Relaxed);
            record_error(&first_error, format!("lost origin at {origin:?}"));
            return;
        };
        let expected_region = if (x * x + y * y).sqrt() < surf_radius {
            RegionId(1)
        } else {
            RegionId(2)
        };
        if region != expected_region {
            mismatches.fetch_add(1, Ordering::Relaxed);
            record_error(&first_error, format!("region mismatch at {origin:?}"));
            return;
        }
        let Some(hit) = world.distance_to_boundary(ray, region) else {
            lost.fetch_add(1, Ordering::Relaxed);
            record_error(
                &first_error,
                format!("lost ray at {origin:?} dir {direction:?}"),
            );
            return;
        };
        let beyond = ray.at(hit.distance + 1e-7);
        if let Some(after) = world.locate(beyond)
            && after == region
        {
            mismatches.fetch_add(1, Ordering::Relaxed);
            record_error(
                &first_error,
                format!("crossing did not change region at {origin:?} dir {direction:?}"),
            );
        }
    });

    let first = first_error.into_inner().ok().flatten();
    (
        lost.load(Ordering::Relaxed),
        mismatches.load(Ordering::Relaxed),
        first,
    )
}

fn record_error(slot: &Mutex<Option<String>>, message: String) {
    if let Ok(mut guard) = slot.lock()
        && guard.is_none()
    {
        *guard = Some(message);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase0_pipeline_passes_on_example() {
        let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let input = workspace.join("examples/htgr_pin_cell.toml");
        let out_dir =
            std::env::temp_dir().join(format!("splinther_cli_test_{}", std::process::id()));
        std::fs::create_dir_all(&out_dir).unwrap_or_else(|e| panic!("{e}"));
        let schema = out_dir.join("splinther.schema.json");
        let hdf5 = out_dir.join("htgr_pin_cell.h5");
        // Point output to the test temp directory without altering the example.
        let toml_text = std::fs::read_to_string(&input).unwrap_or_else(|e| panic!("{e}"));
        let patched = toml_text.replace("out/htgr_pin_cell.h5", &hdf5.to_string_lossy());
        let patched_input = out_dir.join("htgr_pin_cell_test.toml");
        std::fs::write(&patched_input, patched).unwrap_or_else(|e| panic!("{e}"));

        let report = check_phase0(&patched_input, &schema).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(report.lost_particles, 0);
        assert_eq!(report.ray_checks, 1_000_000);
        assert!(report.nuclides_loaded >= 3);
        assert_eq!(report.mesh_cells, 3 * 3 * 3 * 8);
        assert!(hdf5.exists());
        assert!(schema.exists());
    }
}
