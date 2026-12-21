//! Analytical and integration benchmarks for Phase 1 neutronics.

use std::sync::Arc;

use glam::DVec3;
use splinther_core::backend::CpuBackend;
use splinther_core::config::{EntropyMeshConfig, TallyConfig, TrackingMode};
use splinther_core::field::FieldKey;
use splinther_geom::csg::{CsgRegion, CsgWorld, Surface, SurfaceKind, parse_expression};
use splinther_geom::mesh::structured_hex_mesh;
use splinther_geom::sdf::{SdfNode, SdfWorld};
use splinther_geom::traits::{BoundaryCondition, RegionId};
use splinther_neutronics::eigenvalue::{EigenvalueConfig, solve_eigenvalue};
use splinther_neutronics::physics::{AnalyticPhysics, MacroscopicXs};
use splinther_neutronics::{Simulation, SimulationOverrides};

fn infinite_xs() -> MacroscopicXs {
    MacroscopicXs {
        total: 1.0,
        elastic: 0.6,
        capture: 0.1,
        fission: 0.3,
        nu_bar: 2.5,
    }
}

fn infinite_world() -> SdfWorld {
    SdfWorld::new(
        SdfNode::Sphere {
            center: DVec3::ZERO,
            radius: 1.0e5,
        },
        RegionId(1),
    )
}

fn eigen_config(particles: usize, inactive: u32, active: u32, seed: u64) -> EigenvalueConfig {
    EigenvalueConfig {
        particles_per_batch: particles,
        inactive_batches: inactive,
        active_batches: active,
        seed,
        tracking: TrackingMode::Surface,
        entropy_mesh: Some(EntropyMeshConfig {
            lower: [-1.0, -1.0, -1.0],
            upper: [1.0, 1.0, 1.0],
            dims: [4, 4, 4],
        }),
    }
}

#[test]
fn infinite_medium_matches_analytic_k_inf() {
    let world = infinite_world();
    let physics =
        AnalyticPhysics::one_group(RegionId(1), infinite_xs()).unwrap_or_else(|e| panic!("{e}"));
    let config = eigen_config(2000, 5, 20, 1234);
    let backend = CpuBackend::new();
    let result = solve_eigenvalue(&world, &physics, &config, &backend, &[], None, None)
        .unwrap_or_else(|e| panic!("{e}"));
    let expected = 2.5 * 0.3 / (0.1 + 0.3);
    let tolerance = 3.0 * result.k_eff_std + 1e-4;
    assert!(
        (result.k_eff - expected).abs() <= tolerance,
        "k_eff={} +/- {}, expected {expected}",
        result.k_eff,
        result.k_eff_std
    );
    assert!(result.k_collision > 0.0 && result.k_track_length > 0.0);
    assert_ne!(result.shannon_entropy.len(), 0);
    assert_eq!(result.telemetry.len(), 25);
}

#[test]
fn one_d_group_slab_bare_critical_thickness() {
    // One-group slab: Sigma_t=1, Sigma_s=0.5, Sigma_a=0.5, nu*Sigma_f=0.6,
    // D=1/(3*Sigma_t). With asymptotic diffusion + extrapolated boundary,
    // a_c = pi*sqrt(D/(nu Sigf - Sigma_a)) - 2*0.7104/Sigma_tr.
    let xs = MacroscopicXs {
        total: 1.0,
        elastic: 0.5,
        capture: 0.2,
        fission: 0.3,
        nu_bar: 2.0,
    };
    let diffusion_length = std::f64::consts::PI * (1.0_f64 / 3.0 / (2.0 * 0.3 - 0.5)).sqrt();
    let thickness = diffusion_length - 2.0 * 0.7104;
    let half = thickness * 0.5;
    let mut world = CsgWorld::new();
    world.add_surface(Surface::new(
        1,
        SurfaceKind::Plane {
            point: DVec3::new(-half, 0.0, 0.0),
            normal: DVec3::X,
        },
        BoundaryCondition::Vacuum,
    ));
    world.add_surface(Surface::new(
        2,
        SurfaceKind::Plane {
            point: DVec3::new(half, 0.0, 0.0),
            normal: DVec3::X,
        },
        BoundaryCondition::Vacuum,
    ));
    let region = parse_expression("+1 & -2", &world).unwrap_or_else(|e| panic!("{e}"));
    world.add_region(CsgRegion::new(RegionId(1), "slab", region));
    let physics = AnalyticPhysics::one_group(RegionId(1), xs).unwrap_or_else(|e| panic!("{e}"));
    let mut config = eigen_config(4000, 10, 50, 777);
    config.entropy_mesh = Some(EntropyMeshConfig {
        lower: [-half, -2.0, -2.0],
        upper: [half, 2.0, 2.0],
        dims: [5, 1, 1],
    });
    let backend = CpuBackend::new();
    let result = solve_eigenvalue(&world, &physics, &config, &backend, &[], None, None)
        .unwrap_or_else(|e| panic!("{e}"));
    let tolerance = 3.0 * result.k_eff_std + 0.03;
    assert!(
        (result.k_eff - 1.0).abs() <= tolerance,
        "slab k_eff={} +/- {}, expected critical at a={thickness}",
        result.k_eff,
        result.k_eff_std
    );
}

#[test]
fn bit_exact_determinism_between_thread_counts() {
    let world = infinite_world();
    let physics =
        AnalyticPhysics::one_group(RegionId(1), infinite_xs()).unwrap_or_else(|e| panic!("{e}"));
    let config = eigen_config(400, 2, 5, 2025);
    let mesh = Arc::new(
        structured_hex_mesh([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [2, 2, 2])
            .unwrap_or_else(|e| panic!("{e}")),
    );
    let tally = TallyConfig {
        name: "power".to_string(),
        estimator: splinther_core::config::EstimatorConfig::TrackLength,
        scores: vec!["flux".to_string(), "heating".to_string()],
        mesh_domain: "core_mesh".to_string(),
        energy_bins_ev: vec![1.0e-5, 0.625, 2.0e7],
    };
    let backend1 = CpuBackend::with_threads(1);
    let backend4 = CpuBackend::with_threads(4);
    let result1 = solve_eigenvalue(
        &world,
        &physics,
        &config,
        &backend1,
        std::slice::from_ref(&tally),
        Some(Arc::clone(&mesh)),
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let result4 = solve_eigenvalue(
        &world,
        &physics,
        &config,
        &backend4,
        std::slice::from_ref(&tally),
        Some(mesh),
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(result1.k_eff.to_bits(), result4.k_eff.to_bits());
    assert_eq!(result1.k_collision.to_bits(), result4.k_collision.to_bits());
    assert_eq!(
        result1.k_track_length.to_bits(),
        result4.k_track_length.to_bits()
    );
    let t1 = result1
        .tallies
        .as_ref()
        .unwrap_or_else(|| panic!("no tallies"));
    let t4 = result4
        .tallies
        .as_ref()
        .unwrap_or_else(|| panic!("no tallies"));
    for (a, b) in t1.tallies[0].values.iter().zip(&t4.tallies[0].values) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

fn triso_toml() -> String {
    r#"
[simulation]
name = "triso_unit_test"
mode = "eigenvalue"
nuclear_data_dir = "/opt/nuclear_data/endfb-viii.0-hdf5"
seed = 12345

[neutronics]
particles_per_batch = 400
inactive_batches = 2
active_batches = 4
tracking = "surface"
thermal_power_watts = 2500.0
entropy_mesh = { lower = [-0.25, -0.25, 0.0], upper = [0.25, 0.25, 0.25], dims = [3, 3, 3] }

[materials.uo2_fuel]
density_g_cm3 = 10.4
temperature_k = 1100.0
nuclides = [
  { name = "U235", fraction = 0.05, kind = "ao" },
  { name = "U238", fraction = 0.85, kind = "ao" },
  { name = "O16", fraction = 0.10, kind = "ao" },
]
[materials.porous_carbon]
density_g_cm3 = 1.0
temperature_k = 900.0
nuclides = [{ name = "C12", fraction = 1.0, kind = "ao" }]
[materials.pyrolytic_carbon]
density_g_cm3 = 1.8
temperature_k = 900.0
nuclides = [{ name = "C12", fraction = 1.0, kind = "ao" }]
[materials.silicon_carbide]
density_g_cm3 = 3.2
temperature_k = 900.0
nuclides = [{ name = "C12", fraction = 1.0, kind = "ao" }]
[materials.graphite_matrix]
density_g_cm3 = 1.74
temperature_k = 900.0
nuclides = [{ name = "C12", fraction = 1.0, kind = "ao" }]
sab = ["c_Graphite"]

[geometry]
representation = "csg"
pitch_cm = 1.0
height_cm = 0.25
[[geometry.surfaces]]
id = 1
type = "z_cylinder"
radius_cm = 0.25
[[geometry.surfaces]]
id = 2
type = "hex_prism_z"
flat_to_flat_cm = 1.0
boundary = "reflective"
[[geometry.regions]]
id = 1
name = "fuel_compact"
material = "uo2_fuel"
expression = "-1 & -2"
[[geometry.regions]]
id = 2
name = "moderator_block"
material = "graphite_matrix"
expression = "+1 & -2"

[geometry.triso.uo2_particle]
packing_fraction = 0.25
outer_radius_cm = 0.04275
layers = [
  { name = "kernel", radius_cm = 0.02125, material = "uo2_fuel" },
  { name = "buffer", radius_cm = 0.03125, material = "porous_carbon" },
  { name = "ipyc", radius_cm = 0.03525, material = "pyrolytic_carbon" },
  { name = "sic", radius_cm = 0.03875, material = "silicon_carbide" },
  { name = "opyc", radius_cm = 0.04275, material = "pyrolytic_carbon" },
]
matrix_material = "uo2_fuel"

[[tallies]]
name = "axial_power_profile"
estimator = "track_length"
scores = ["heating", "flux"]
mesh_domain = "core_mesh"
energy_bins_ev = [1e-5, 0.625, 1e5, 2e7]

[output]
hdf5_path = "out/triso_test.h5"
write_xdmf = true
"#
    .to_string()
}

#[test]
fn triso_simulation_setup_and_run_exports_fields() {
    let simulation = Simulation::from_toml_str(&triso_toml()).unwrap_or_else(|e| panic!("{e}"));
    let run = simulation
        .run_eigenvalue(SimulationOverrides::default())
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(run.result.k_eff.is_finite() && run.result.k_eff > 0.0);
    assert!(run.result.k_eff_std.is_finite());
    let power_key = FieldKey::new("power_density", "core_mesh");
    let power = run
        .fields
        .get(&power_key)
        .unwrap_or_else(|| panic!("power"));
    assert_eq!(power.values.len(), run.mesh.num_cells());
    let total_power: f64 = power
        .values
        .iter()
        .zip(&run.mesh.cell_volumes)
        .map(|(v, vol)| v * vol * 1.0e-6)
        .sum();
    assert!(
        (total_power - 2500.0).abs() / 2500.0 < 1e-8,
        "{total_power}"
    );
    assert!(
        run.fields
            .get(&FieldKey::new("neutron_flux", "core_mesh"))
            .is_some()
    );
}

#[test]
fn config_structs_parse_phase1_example_if_present() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/htgr_triso_block.toml");
    if path.exists() {
        let simulation = Simulation::from_toml_file(&path).unwrap_or_else(|e| panic!("{e}"));
        assert_ne!(simulation.config.tallies.len(), 0);
        assert_ne!(simulation.config.geometry.triso.len(), 0);
    }
}
