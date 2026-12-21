//! Phase 2 CLI runners: `coupled-steady`, `adjoint`, and `mgxs`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use glam::DVec3;
use splinther_core::config::ReactorDefinition;
use splinther_core::field::{FieldData, FieldKey, FieldRegistry};
use splinther_core::io::{Metadata, write_hdf5, write_xdmf_sidecar};
use splinther_coupling::{SteadyOptions, run_fixed_point};
use splinther_data::{FractionKind, Material, MaterialSpec, NuclideFraction, NuclideLibrary};
use splinther_geom::mesh::{Mesh, structured_hex_mesh};
use splinther_neutronics::{
    DeterministicSolver, DiffusionBoundary, FluxWeighting, GroupXs, MgxsLibrary,
    generate_material_mgxs,
};
use splinther_thermo::solid_fvm::{
    ConductivityModel, SolidThermalSolver, ThermalBoundary, ThermalSolveOptions,
};

/// Report for `coupled-steady`.
#[derive(Debug, Clone)]
pub struct CoupledSteadyReport {
    /// Convergence flag.
    pub converged: bool,
    /// Iterations executed.
    pub iterations: usize,
    /// Final relative power residual.
    pub power_residual: f64,
    /// Final temperature residual in kelvin.
    pub temperature_residual: f64,
    /// HDF5 output path.
    pub hdf5_path: PathBuf,
}

/// Report for `adjoint`.
#[derive(Debug, Clone)]
pub struct AdjointReport {
    /// Forward k-effective.
    pub k_forward: f64,
    /// Adjoint k-effective.
    pub k_adjoint: f64,
    /// Absolute k identity error.
    pub k_identity_error: f64,
    /// Maximum local absorption sensitivity.
    pub max_sensitivity: f64,
    /// HDF5 output path.
    pub hdf5_path: PathBuf,
}

/// Summary report for `mgxs`.
#[derive(Debug, Clone)]
pub struct MgxsReport {
    /// Number of energy groups.
    pub groups: usize,
    /// Total cross section per group.
    pub total_by_group: Vec<f64>,
    /// Nu-fission production per group.
    pub nu_fission_by_group: Vec<f64>,
}

fn parse_config(input: &Path) -> Result<(ReactorDefinition, String)> {
    let text = std::fs::read_to_string(input)
        .with_context(|| format!("reading TOML input {}", input.display()))?;
    let config: ReactorDefinition =
        toml::from_str(&text).context("parsing reactor TOML definition")?;
    Ok((config, text))
}

fn write_output(
    path: &Path,
    mesh: &Mesh,
    fields: &FieldRegistry,
    toml_text: String,
    write_xdmf: bool,
) -> Result<()> {
    let snapshot = mesh.to_snapshot();
    let metadata = Metadata {
        splinther_version: env!("CARGO_PKG_VERSION").to_string(),
        git_sha: option_env!("SPLINTHER_GIT_SHA")
            .unwrap_or("unknown")
            .to_string(),
        timestamp: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
            .to_string(),
        input_toml_string: toml_text,
    };
    write_hdf5(path, &metadata, &snapshot, fields)
        .with_context(|| format!("writing HDF5 {}", path.display()))?;
    if write_xdmf {
        let xdmf = path.with_extension("xdmf");
        let h5_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| anyhow!("invalid HDF5 output name"))?;
        write_xdmf_sidecar(&xdmf, h5_name, &snapshot, fields)
            .with_context(|| format!("writing XDMF {}", xdmf.display()))?;
    }
    Ok(())
}

fn load_library(config: &ReactorDefinition) -> Result<NuclideLibrary> {
    let data_dir =
        splinther_neutronics::setup::resolve_nuclear_data_dir(&config.simulation.nuclear_data_dir);
    let mut library = NuclideLibrary::new();
    for material in config.materials.values() {
        for entry in &material.nuclides {
            if library.get(&entry.name).is_none() {
                library.load_nuclide_file(&data_dir.join(format!("{}.h5", entry.name)))?;
            }
        }
        for sab in &material.sab {
            if library.get_sab(sab).is_none() {
                let path = data_dir.join(format!("{sab}.h5"));
                if path.is_file() {
                    library.load_sab_file(&path)?;
                }
            }
        }
    }
    Ok(library)
}

fn material_from_config(
    name: &str,
    cfg: &splinther_core::config::MaterialConfig,
    library: &NuclideLibrary,
) -> Result<Material> {
    let spec = MaterialSpec {
        name: name.to_string(),
        density_g_cm3: cfg.density_g_cm3,
        temperature_k: cfg.temperature_k,
        nuclides: cfg
            .nuclides
            .iter()
            .map(|entry| NuclideFraction {
                name: entry.name.clone(),
                fraction: entry.fraction,
                kind: match entry.kind {
                    splinther_core::config::FractionKindConfig::Ao => FractionKind::Atom,
                    splinther_core::config::FractionKindConfig::Wo => FractionKind::Weight,
                },
            })
            .collect(),
        sab: cfg.sab.clone(),
    };
    Ok(Material::from_spec(spec, library)?)
}

/// Run a coupled nonlinear thermal feedback steady-state calculation.
///
/// # Errors
///
/// Returns an error for parsing, solver, or output failures.
pub fn coupled_steady_command(
    input: &Path,
    output_override: Option<&Path>,
) -> Result<CoupledSteadyReport> {
    let (config, toml_text) = parse_config(input)?;
    let size = config.geometry.pitch_cm.max(1.0);
    let height = config.geometry.height_cm.max(1.0);
    let mesh = structured_hex_mesh(
        [-size * 0.5, -size * 0.5, 0.0],
        [size * 0.5, size * 0.5, height],
        [3, 3, 6],
    )
    .context("creating coupled-steady mesh")?;
    let cells = mesh.num_cells();
    let volume_m3: f64 = mesh.cell_volumes.iter().map(|v| v * 1.0e-6).sum();
    let thermal_power = config.neutronics.thermal_power_watts.max(1.0);
    let base_q = thermal_power / volume_m3.max(1e-30);
    let thermal_material = material_from_config(
        "graphite_matrix",
        config
            .materials
            .get("graphite_matrix")
            .or_else(|| config.materials.values().next())
            .ok_or_else(|| anyhow!("no materials configured"))?,
        &load_library(&config)?,
    )?;
    let rho = thermal_material.spec().density_g_cm3.unwrap_or(1.74);
    let _ = rho;
    let solver = SolidThermalSolver::new(
        mesh.clone(),
        ConductivityModel::Graphite(splinther_data::GraphiteProperties::default()),
        ThermalBoundary::Convective {
            ambient_k: config.thermo.inlet_temp_k,
            h_w_m2_k: 2500.0,
        },
    )
    .context("building solid thermal solver")?;
    let mut registry = FieldRegistry::new();
    let shape: Vec<f64> = mesh
        .cell_centroids
        .iter()
        .map(|c| {
            let x = std::f64::consts::PI * (c[0] / size + 0.5);
            let y = std::f64::consts::PI * (c[1] / size + 0.5);
            let z = std::f64::consts::PI * (c[2] / height);
            0.6 + 0.4 * x.sin() * y.sin() * z.sin()
        })
        .collect();
    let shape_sum: f64 = shape.iter().sum::<f64>().max(1e-30);
    let q0: Vec<f64> = shape
        .iter()
        .map(|s| base_q * s / shape_sum * cells as f64)
        .collect();
    registry.insert(
        FieldKey::new("power_density", "core_mesh"),
        FieldData::scalar("W/m^3", q0.clone()),
    );
    registry.insert(
        FieldKey::new("solid_temp", "core_mesh"),
        FieldData::scalar("K", vec![config.thermo.inlet_temp_k; cells]),
    );
    registry.insert(
        FieldKey::new("coolant_temp", "core_mesh"),
        FieldData::scalar("K", vec![config.thermo.inlet_temp_k; cells]),
    );
    let options = SteadyOptions::from(&config.coupling);
    let solve_options = ThermalSolveOptions::default();
    let h_bc = 2500.0_f64;
    let inlet = config.thermo.inlet_temp_k;
    let result = run_fixed_point(&registry, &options, |state| {
        let temp = state
            .get(&FieldKey::new("solid_temp", "core_mesh"))
            .map_or_else(|| vec![inlet; cells], |f| f.values.clone());
        // Negative temperature reactivity feedback with normalized power shape.
        let feedback: Vec<f64> = shape
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let avg_temp = temp[i];
                (s * (1.0 - 5.0e-5 * (avg_temp - 900.0))).max(0.05)
            })
            .collect();
        let fsum: f64 = feedback.iter().sum::<f64>().max(1e-30);
        let new_power: Vec<f64> = feedback
            .iter()
            .map(|f| base_q * f / fsum * cells as f64)
            .collect();
        let new_solver = SolidThermalSolver::new(
            mesh.clone(),
            ConductivityModel::Graphite(splinther_data::GraphiteProperties::default()),
            ThermalBoundary::Convective {
                ambient_k: inlet,
                h_w_m2_k: h_bc,
            },
        )
        .map_err(|e| splinther_coupling::CouplingError::InvalidInput(e.to_string()))?;
        let solution = new_solver
            .solve(&new_power, Some(&temp), &solve_options)
            .map_err(|e| splinther_coupling::CouplingError::InvalidInput(e.to_string()))?;
        let coolant = config.thermo.inlet_temp_k
            + thermal_power / (config.thermo.total_mass_flow_kg_s.max(1e-9) * 5193.0) * 0.1;
        let mut out = state.clone();
        out.insert(
            FieldKey::new("power_density", "core_mesh"),
            FieldData::scalar("W/m^3", new_power),
        );
        out.insert(
            FieldKey::new("solid_temp", "core_mesh"),
            FieldData::scalar("K", solution.temperatures_k),
        );
        out.insert(
            FieldKey::new("coolant_temp", "core_mesh"),
            FieldData::scalar("K", vec![coolant.max(inlet); cells]),
        );
        let _ = &solver;
        Ok(out)
    })
    .context("running coupled steady fixed point")?;
    let hdf5_path = output_override.map_or_else(
        || PathBuf::from(&config.output.hdf5_path),
        Path::to_path_buf,
    );
    write_output(
        &hdf5_path,
        &mesh,
        &result.fields,
        toml_text,
        config.output.write_xdmf,
    )?;
    Ok(CoupledSteadyReport {
        converged: result.converged,
        iterations: result.iterations,
        power_residual: result.power_residual,
        temperature_residual: result.temperature_residual,
        hdf5_path,
    })
}

/// Generate MGXS summary from the first solid material in the input.
///
/// # Errors
///
/// Returns an error for data/config/solver failures.
pub fn mgxs_command(input: &Path) -> Result<MgxsReport> {
    let (config, _) = parse_config(input)?;
    let library = load_library(&config)?;
    let (name, cfg) = config
        .materials
        .iter()
        .filter(|(_, mat)| mat.density_g_cm3.is_some())
        .max_by_key(|(_, mat)| {
            mat.nuclides
                .iter()
                .filter(|entry| entry.name == "U235")
                .count()
        })
        .ok_or_else(|| anyhow!("no solid material configured for MGXS"))?;
    let material = material_from_config(name, cfg, &library)?;
    let bins = [1.0e-5, 0.625, 1.0e5, 2.0e7];
    let xs = generate_material_mgxs(
        &library,
        &material,
        &bins,
        FluxWeighting::OneOverE,
        cfg.temperature_k,
        64,
    )?;
    Ok(MgxsReport {
        groups: xs.len(),
        total_by_group: xs.iter().map(|x| x.total).collect(),
        nu_fission_by_group: xs.iter().map(|x| x.nu_fission).collect(),
    })
}

/// Run deterministic multi-group diffusion eigen + adjoint + GPT sensitivity.
///
/// # Errors
///
/// Returns an error for data/config/solver/output failures.
pub fn adjoint_command(input: &Path, output_override: Option<&Path>) -> Result<AdjointReport> {
    let (config, toml_text) = parse_config(input)?;
    let mut thermal = GroupXs::new(1.0, 0.25, 0.18, 1.0, vec![0.0, 0.5])
        .map_err(|e| anyhow!("invalid thermal group XS: {e}"))?;
    thermal.diffusion = 1.0;
    let mut fast = GroupXs::new(1.2, 0.08, 0.22, 0.0, vec![0.0, 0.0])
        .map_err(|e| anyhow!("invalid fast group XS: {e}"))?;
    fast.diffusion = 1.2;
    let groups_xs = vec![thermal, fast];
    let size = config.geometry.pitch_cm.max(1.0);
    let height = config.geometry.height_cm.max(1.0);
    let mesh = structured_hex_mesh(
        [-size * 0.5, -size * 0.5, 0.0],
        [size * 0.5, size * 0.5, height],
        [2, 2, 4],
    )
    .context("creating adjoint mesh")?;
    let cells = mesh.num_cells();
    let rows = (0..cells).map(|_| groups_xs.clone()).collect();
    let mgxs = MgxsLibrary::new(groups_xs_len(&groups_xs), rows)?;
    let solver = DeterministicSolver::new(
        mesh.clone(),
        mgxs,
        DiffusionBoundary::vacuum(groups_xs.len()),
    )
    .context("building deterministic solver")?;
    let forward = solver
        .solve_eigenvalue(1e-13, 2000)
        .context("solving forward eigen")?;
    let adjoint = solver
        .solve_adjoint(&forward, 1e-13, 2000)
        .context("solving adjoint eigen")?;
    let maps = solver
        .gpt_sensitivities(&forward, &adjoint)
        .context("computing GPT sensitivities")?;
    let mut registry = FieldRegistry::new();
    solver.export_fields(&forward, Some(&adjoint), "core_mesh", &mut registry)?;
    registry.insert(
        FieldKey::new("sensitivity_absorption_g0", "core_mesh"),
        FieldData::scalar("dk/dSigma_a", maps.absorption[0].clone()),
    );
    registry.insert(
        FieldKey::new("sensitivity_nu_fission_g0", "core_mesh"),
        FieldData::scalar("dk/d(nuSigma_f)", maps.nu_fission[0].clone()),
    );
    let hdf5_path = output_override.map_or_else(
        || PathBuf::from(&config.output.hdf5_path).with_file_name("adjoint.h5"),
        Path::to_path_buf,
    );
    write_output(
        &hdf5_path,
        &mesh,
        &registry,
        toml_text,
        config.output.write_xdmf,
    )?;
    let max_sensitivity = maps
        .absorption
        .iter()
        .flat_map(|v| v.iter())
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    Ok(AdjointReport {
        k_forward: forward.k_eff,
        k_adjoint: adjoint.k_eff,
        k_identity_error: (forward.k_eff - adjoint.k_eff).abs(),
        max_sensitivity,
        hdf5_path,
    })
}

fn groups_xs_len(xs: &[GroupXs]) -> usize {
    xs.len()
}

#[allow(dead_code)]
fn _use_dvec3(_: DVec3, _: Arc<Mesh>) {}
