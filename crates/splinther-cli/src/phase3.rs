//! Phase 3 CLI runners: `transient`, `fuel`, and `mechanics`.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use splinther_core::config::ReactorDefinition;
use splinther_core::io::{Metadata, write_hdf5, write_xdmf_sidecar};
use splinther_coupling::transient::{TransientRunOptions, run_dlofc_transient, scalar_series};
use splinther_data::{GraphiteIrradiation, TrisoProperties};
use splinther_fuel::{FuelElementModel, TrisoFuelModel, WeibullParameters};
use splinther_geom::mesh::structured_hex_mesh;
use splinther_mechanics::{ElasticMaterial, ElasticSystem};

/// Transient CLI report.
#[derive(Debug, Clone)]
pub struct TransientReport {
    /// Peak fuel temperature in kelvin.
    pub peak_fuel_temp_k: f64,
    /// Final TRISO SiC failure fraction.
    pub max_failure_fraction: f64,
    /// Final Cs-137 release fraction.
    pub cs137_release: f64,
    /// Final Ag-110m release fraction.
    pub ag110m_release: f64,
    /// Peak graphite tensile stress in MPa.
    pub peak_graphite_stress_mpa: f64,
    /// Fast fluence in n/cm^2.
    pub fast_fluence: f64,
    /// Number of adaptive transient samples.
    pub samples: usize,
    /// Number of checkpoints written.
    pub checkpoints: usize,
    /// Final HDF5 output path.
    pub hdf5_path: PathBuf,
}

/// Fuel CLI report.
#[derive(Debug, Clone)]
pub struct FuelReport {
    /// Peak kernel temperature in kelvin.
    pub peak_kernel_temp_k: f64,
    /// Maximum SiC stress in MPa.
    pub sic_max_stress_mpa: f64,
    /// Weibull failure fraction.
    pub failure_fraction: f64,
    /// Cs-137 fractional release.
    pub cs137_release: f64,
}

/// Mechanics CLI report.
#[derive(Debug, Clone)]
pub struct MechanicsReport {
    /// Analytical Maxwell relaxed stress in MPa.
    pub relaxed_stress_mpa: f64,
    /// Minimum element Jacobian determinant after deformation.
    pub min_jacobian_det: f64,
    /// Maximum nodal displacement in metres from a small elastic solve.
    pub max_displacement_m: f64,
}

fn parse(input: &Path) -> Result<(ReactorDefinition, String)> {
    let text =
        std::fs::read_to_string(input).with_context(|| format!("reading {}", input.display()))?;
    let cfg: ReactorDefinition = toml::from_str(&text).context("parsing TOML")?;
    Ok((cfg, text))
}

/// Run a 72-hour DLOFC transient, checkpointing every configured interval.
///
/// # Errors
///
/// Returns an error on configuration, checkpoint, or output failure.
pub fn transient_command(input: &Path, output_override: Option<&Path>) -> Result<TransientReport> {
    let (config, toml_text) = parse(input)?;
    let ckpt_dir = PathBuf::from("out/checkpoints");
    let _ = std::fs::create_dir_all(&ckpt_dir);
    let result = run_dlofc_transient(
        &config,
        &TransientRunOptions {
            t_end_override_s: None,
            checkpoint_dir: Some(ckpt_dir),
            resume_from: None,
        },
    )
    .context("running DLOFC transient")?;
    let peak = result
        .history
        .iter()
        .map(|s| s.peak_fuel_temp_k)
        .fold(0.0_f64, f64::max);
    let mesh = structured_hex_mesh([-1.0, -1.0, 0.0], [1.0, 1.0, 4.0], [1, 1, 8])
        .context("creating transient output mesh")?;
    let hdf5_path = output_override.map_or_else(
        || PathBuf::from(&config.output.hdf5_path),
        Path::to_path_buf,
    );
    let meta = Metadata {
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
    write_hdf5(&hdf5_path, &meta, &mesh.to_snapshot(), &result.fields)
        .with_context(|| format!("writing {}", hdf5_path.display()))?;
    if config.output.write_xdmf {
        let xdmf = hdf5_path.with_extension("xdmf");
        write_xdmf_sidecar(
            &xdmf,
            hdf5_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("out.h5"),
            &mesh.to_snapshot(),
            &result.fields,
        )
        .with_context(|| format!("writing {}", xdmf.display()))?;
    }
    let _times = scalar_series(&result.history, "time_sec");
    Ok(TransientReport {
        peak_fuel_temp_k: peak,
        max_failure_fraction: result.state.failure_fraction,
        cs137_release: result.state.release_cs137,
        ag110m_release: result.state.release_ag110m,
        peak_graphite_stress_mpa: result.state.peak_graphite_stress_mpa,
        fast_fluence: result.state.fast_fluence,
        samples: result.history.len(),
        checkpoints: result.checkpoints.len(),
        hdf5_path,
    })
}

/// Standalone TRISO heating-ramp smoke run.
///
/// # Errors
///
/// Returns an error for model failures.
pub fn fuel_command(input: &Path) -> Result<FuelReport> {
    let (config, _) = parse(input)?;
    let triso = config
        .fuel
        .as_ref()
        .map_or_else(TrisoProperties::default, |f| {
            TrisoProperties::from_um(
                f.triso.kernel_radius_um,
                f.triso.buffer_thickness_um,
                f.triso.ipyc_thickness_um,
                f.triso.sic_thickness_um,
                f.triso.opyc_thickness_um,
            )
        });
    let mut model =
        TrisoFuelModel::new(triso, WeibullParameters::default(), 1).map_err(|e| anyhow!("{e}"))?;
    let mut last = None;
    for step in 0..20 {
        let temp = 1200.0 + 40.0 * f64::from(step);
        let out = model
            .advance_cell(0, 3600.0, 5.0e7, temp, 5.0e14)
            .map_err(|e| anyhow!("{e}"))?;
        last = Some(out);
    }
    let out = last.ok_or_else(|| anyhow!("no fuel output"))?;
    Ok(FuelReport {
        peak_kernel_temp_k: out.peak_kernel_temp_k,
        sic_max_stress_mpa: out.sic_max_hoop_stress_mpa,
        failure_fraction: out.sic_failure_fraction,
        cs137_release: out.fp_release_cs137,
    })
}

/// Standalone mechanics smoke run (irradiation creep + deformed mesh Jacobian).
///
/// # Errors
///
/// Returns an error for solver or mesh failure.
pub fn mechanics_command(input: &Path) -> Result<MechanicsReport> {
    let _ = parse(input)?;
    let laws = GraphiteIrradiation::default();
    let relaxed = laws.maxwell_relaxed_stress_mpa(10.0, 9_000.0, 1.0e21);
    let mesh = structured_hex_mesh([0.0; 3], [100.0; 3], [2, 2, 2]).map_err(|e| anyhow!("{e}"))?;
    let system = ElasticSystem::from_mesh(mesh.clone(), ElasticMaterial::default())
        .map_err(|e| anyhow!("{e}"))?;
    let dirichlet = |x: glam::DVec3| [0.0, 0.0, 1e-4 * x.z];
    let (load, fixed) = system
        .assemble_loads(|_| [0.0; 3], |_| 20.0, dirichlet)
        .map_err(|e| anyhow!("{e}"))?;
    let sol = system
        .solve(&load, &fixed, 1e-9, 3000)
        .map_err(|e| anyhow!("{e}"))?;
    let displacements: Vec<[f64; 3]> = sol
        .displacements_m
        .iter()
        .map(|u| [u[0] * 100.0, u[1] * 100.0, u[2] * 100.0])
        .collect();
    let deformed =
        splinther_geom::apply_displacements(&mesh, &displacements).map_err(|e| anyhow!("{e}"))?;
    let (_, min_det) =
        splinther_geom::minimum_jacobian_determinant(&deformed).map_err(|e| anyhow!("{e}"))?;
    let max_disp = sol
        .displacements_m
        .iter()
        .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
        .fold(0.0_f64, f64::max);
    Ok(MechanicsReport {
        relaxed_stress_mpa: relaxed,
        min_jacobian_det: min_det,
        max_displacement_m: max_disp,
    })
}

#[allow(dead_code)]
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_configs_parse_with_phase3_schema() {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        for name in [
            "benchmarks/mhtgr350_dlofc_transient.toml",
            "benchmarks/triso_lame_benchmark.toml",
            "benchmarks/mms_3d_thermoelasticity.toml",
        ] {
            let path = base.join(name);
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
            let _: ReactorDefinition =
                toml::from_str(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }
}
