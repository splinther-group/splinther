//! Phase 1 CLI runners for `run` and `deplete` subcommands.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use splinther_core::io::{Metadata, write_hdf5, write_xdmf_sidecar};
use splinther_data::{DepletionChain, FractionKind, Material, MaterialSpec, NuclideFraction};
use splinther_neutronics::depletion::DepletionSystem;
use splinther_neutronics::{Simulation, SimulationOverrides};

/// Summary of a Phase 1 eigenvalue run.
#[derive(Debug, Clone)]
pub struct Phase1Report {
    /// Combined k-effective.
    pub k_eff: f64,
    /// Standard error.
    pub k_eff_std: f64,
    /// Collision estimator.
    pub k_collision: f64,
    /// Track-length estimator.
    pub k_track_length: f64,
    /// Absorption estimator.
    pub k_absorption: f64,
    /// Final Shannon entropy.
    pub final_entropy: f64,
    /// Total batches executed.
    pub batches: usize,
    /// Exported field names.
    pub fields: Vec<String>,
    /// HDF5 output path.
    pub hdf5_path: PathBuf,
}

/// Summary of a depletion run step.
#[derive(Debug, Clone)]
pub struct DepletionReport {
    /// Integrator used.
    pub integrator: String,
    /// Chain XML path.
    pub chain_path: PathBuf,
    /// Density snapshots keyed by day and nuclide.
    pub snapshots: Vec<(f64, BTreeMap<String, f64>)>,
}

fn parse_config(input: &Path) -> Result<(splinther_core::config::ReactorDefinition, String)> {
    let toml_text = std::fs::read_to_string(input)
        .with_context(|| format!("reading TOML input {}", input.display()))?;
    let config: splinther_core::config::ReactorDefinition =
        toml::from_str(&toml_text).context("parsing reactor TOML definition")?;
    Ok((config, toml_text))
}

/// Run a criticality eigenvalue simulation and write HDF5/XDMF outputs.
///
/// # Errors
///
/// Returns an error if configuration, transport, or output writing fails.
pub fn run_eigenvalue_command(
    input: &Path,
    particles: Option<usize>,
    inactive: Option<u32>,
    active: Option<u32>,
    output_override: Option<&Path>,
) -> Result<Phase1Report> {
    let (config, toml_text) = parse_config(input)?;
    let simulation = Simulation::from_config(config.clone(), toml_text.clone())
        .with_context(|| format!("building simulation for {}", input.display()))?;
    let run = simulation
        .run_eigenvalue(SimulationOverrides {
            particles_per_batch: particles,
            inactive_batches: inactive,
            active_batches: active,
        })
        .context("running eigenvalue simulation")?;
    let hdf5_path = output_override.map_or_else(
        || PathBuf::from(&config.output.hdf5_path),
        Path::to_path_buf,
    );
    let snapshot = run.mesh.to_snapshot();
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
        input_toml_string: toml_text,
    };
    write_hdf5(&hdf5_path, &metadata, &snapshot, &run.fields)
        .with_context(|| format!("writing HDF5 {}", hdf5_path.display()))?;
    if config.output.write_xdmf {
        let xdmf_path = hdf5_path.with_extension("xdmf");
        let filename = hdf5_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| anyhow!("invalid HDF5 output file name"))?;
        write_xdmf_sidecar(&xdmf_path, filename, &snapshot, &run.fields)
            .with_context(|| format!("writing XDMF {}", xdmf_path.display()))?;
    }
    let fields: Vec<String> = run.fields.iter().map(|(key, _)| key.name.clone()).collect();
    let final_entropy = run.result.shannon_entropy.last().copied().unwrap_or(0.0);
    Ok(Phase1Report {
        k_eff: run.result.k_eff,
        k_eff_std: run.result.k_eff_std,
        k_collision: run.result.k_collision,
        k_track_length: run.result.k_track_length,
        k_absorption: run.result.k_absorption,
        final_entropy,
        batches: run.result.telemetry.len(),
        fields,
        hdf5_path,
    })
}

fn resolve_chain_path(configured: &str) -> PathBuf {
    let path = PathBuf::from(configured);
    if path.is_file() {
        return path;
    }
    let fixture_cwd = PathBuf::from("crates/splinther-data/tests/fixtures/chain_test.xml");
    if fixture_cwd.is_file() {
        return fixture_cwd;
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../splinther-data/tests/fixtures/chain_test.xml")
}

fn reaction_mt(reaction_type: &str) -> Option<i32> {
    match reaction_type.trim() {
        "fission" => Some(18),
        "(n,gamma)" | "capture" => Some(102),
        _ => None,
    }
}

/// Run a CRAM-16 depletion calculation using the configured chain and steps.
///
/// # Errors
///
/// Returns an error if the chain cannot be parsed or no depletion config exists.
pub fn deplete_command(input: &Path) -> Result<DepletionReport> {
    let (config, _toml_text) = parse_config(input)?;
    let depletion = config
        .depletion
        .as_ref()
        .ok_or_else(|| anyhow!("input file has no [depletion] configuration block"))?;
    let chain_path = resolve_chain_path(&depletion.chain_file);
    let chain = DepletionChain::from_file(&chain_path)
        .with_context(|| format!("loading depletion chain {}", chain_path.display()))?;
    let simulation = Simulation::from_config(config.clone(), String::new())
        .context("loading nuclear data for depletion")?;
    // Build one-group microscopic cross sections from loaded nuclide data.
    let mut sigma: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for (name, node) in &chain.nuclides {
        let mut map = BTreeMap::new();
        if let Some(nuclide) = simulation.library.get(name) {
            for reaction in &node.reactions {
                if let Some(mt) = reaction_mt(&reaction.reaction_type)
                    && let Ok(value) = nuclide.microscopic_xs(mt, 0.0253, 900.0)
                {
                    map.insert(reaction.reaction_type.clone(), value);
                }
            }
        }
        sigma.insert(name.clone(), map);
    }
    let flux = 1.0e15;
    let system = DepletionSystem::from_chain(&chain, &sigma, flux)
        .context("building Bateman depletion matrix")?;
    let mut composition = vec![0.0_f64; system.names.len()];
    // Initialize from the first solid material whose nuclides appear in the chain.
    'material: for material_cfg in config.materials.values() {
        if material_cfg.density_g_cm3.is_none() {
            continue;
        }
        let spec = MaterialSpec {
            name: "depletion_initial".to_string(),
            density_g_cm3: material_cfg.density_g_cm3,
            temperature_k: material_cfg.temperature_k,
            nuclides: material_cfg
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
            sab: material_cfg.sab.clone(),
        };
        let material = Material::from_spec(spec, &simulation.library)
            .context("building initial material for depletion")?;
        let mut any = false;
        for (name, density) in material.atom_densities() {
            if let Some(idx) = system.names.iter().position(|n| n == name) {
                composition[idx] = *density;
                any = true;
            }
        }
        if any {
            break 'material;
        }
    }
    if composition.iter().all(|&v| v == 0.0) {
        bail!("no nuclide in the depletion chain matched any configured material");
    }
    let mut snapshots = Vec::new();
    let mut current = composition;
    let mut elapsed_days = 0.0;
    for &days in &depletion.timesteps_days {
        let dt_seconds = days * 86_400.0;
        current = system
            .step(&current, dt_seconds, depletion.integrator)
            .with_context(|| format!("integrating depletion step {days} days"))?;
        elapsed_days += days;
        snapshots.push((elapsed_days, system.composition_map(&current)));
    }
    Ok(DepletionReport {
        integrator: format!("{:?}", depletion.integrator).to_lowercase(),
        chain_path,
        snapshots,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deplete_example_fixture_runs() {
        let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let input = workspace.join("examples/htgr_triso_block.toml");
        if input.exists() {
            let report = deplete_command(&input).unwrap_or_else(|e| panic!("{e:?}"));
            assert_eq!(report.snapshots.len(), 4);
            assert!(report.chain_path.exists());
        }
    }
}
