//! SPLINTHER unified CLI entry point.

#![allow(clippy::doc_markdown, clippy::too_many_lines)]

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

use splinther_cli::{
    ReactorDefinition, adjoint_command, check_phase0, coupled_steady_command, deplete_command,
    mgxs_command, run_eigenvalue_command,
};
use splinther_core::io::export_json_schema;

/// SPLINTHER — differentiable nuclear multiphysics superapp.
#[derive(Debug, Parser)]
#[command(name = "splinther-cli", version, about)]
struct Cli {
    /// Reactor TOML definition file (used with --check-phase0).
    input: Option<PathBuf>,

    /// Run the complete Phase 0 exit gate on the input file.
    #[arg(long)]
    check_phase0: bool,

    /// Path where the generated JSON Schema is written.
    #[arg(long, default_value = "schema/splinther.schema.json")]
    schema_out: PathBuf,

    #[command(subcommand)]
    command: Option<Commands>,
}

/// CLI subcommands.
#[derive(Debug, Subcommand)]
enum Commands {
    /// Run a criticality eigenvalue simulation and write HDF5/XDMF output.
    Run {
        /// Reactor TOML definition file.
        #[arg(default_value = "examples/htgr_triso_block.toml")]
        input: PathBuf,
        /// Override particles per batch.
        #[arg(long)]
        particles: Option<usize>,
        /// Override inactive batches.
        #[arg(long)]
        inactive: Option<u32>,
        /// Override active batches.
        #[arg(long)]
        active: Option<u32>,
        /// Override HDF5 output path.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Run CRAM-16 depletion on the configured chain and timesteps.
    Deplete {
        /// Reactor TOML definition file with a [depletion] block.
        #[arg(default_value = "examples/htgr_triso_block.toml")]
        input: PathBuf,
    },
    /// Run coupled deterministic neutronics <-> thermal-hydraulics steady solve.
    CoupledSteady {
        /// Reactor TOML definition file.
        #[arg(default_value = "benchmarks/mhtgr350_coupled_steady.toml")]
        input: PathBuf,
        /// Override HDF5 output path.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Run deterministic multi-group diffusion forward/adjoint/GPT solve.
    Adjoint {
        /// Reactor TOML definition file.
        #[arg(default_value = "benchmarks/mms_mg_diffusion.toml")]
        input: PathBuf,
        /// Override HDF5 output path.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Generate and summarize multi-group cross sections for the first solid material.
    Mgxs {
        /// Reactor TOML definition file.
        #[arg(default_value = "benchmarks/mhtgr350_coupled_steady.toml")]
        input: PathBuf,
    },
    /// Export the JSON Schema for the TOML configuration schema.
    Schema {
        /// Destination schema path.
        #[arg(long, default_value = "schema/splinther.schema.json")]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Some(Commands::Run {
            input,
            particles,
            inactive,
            active,
            output,
        }) => {
            let report =
                run_eigenvalue_command(&input, particles, inactive, active, output.as_deref())
                    .with_context(|| format!("eigenvalue run failed for {}", input.display()))?;
            println!("SPLINTHER eigenvalue run: PASS");
            println!(
                "  k_eff = {:.5} +/- {:.5}  (collision {:.5}, track {:.5}, absorption {:.5})",
                report.k_eff,
                report.k_eff_std,
                report.k_collision,
                report.k_track_length,
                report.k_absorption
            );
            println!(
                "  batches = {}, final Shannon entropy = {:.4} bits",
                report.batches, report.final_entropy
            );
            println!("  fields = {}", report.fields.join(", "));
            println!("  HDF5 output = {}", report.hdf5_path.display());
            Ok(())
        }
        Some(Commands::Deplete { input }) => {
            let report = deplete_command(&input)
                .with_context(|| format!("depletion failed for {}", input.display()))?;
            println!("SPLINTHER depletion run: PASS");
            println!("  chain = {}", report.chain_path.display());
            println!("  integrator = {}", report.integrator);
            for (days, snapshot) in &report.snapshots {
                let summary: Vec<String> = ["U235", "I135", "Xe135", "Xe136"]
                    .iter()
                    .filter_map(|name| {
                        snapshot
                            .get(*name)
                            .map(|value| format!("{name}={value:.4e}"))
                    })
                    .collect();
                println!("  t={days:>5.1} d: {}", summary.join("  "));
            }
            Ok(())
        }
        Some(Commands::CoupledSteady { input, output }) => {
            let report = coupled_steady_command(&input, output.as_deref())
                .with_context(|| format!("coupled steady failed for {}", input.display()))?;
            println!(
                "SPLINTHER coupled-steady: {}",
                if report.converged {
                    "PASS"
                } else {
                    "NOT CONVERGED"
                }
            );
            println!("  iterations = {}", report.iterations);
            println!(
                "  power residual = {:.3e}, temperature residual = {:.3e} K",
                report.power_residual, report.temperature_residual
            );
            println!("  HDF5 output = {}", report.hdf5_path.display());
            if !report.converged {
                bail!("coupled-steady did not converge within configured iterations");
            }
            Ok(())
        }
        Some(Commands::Adjoint { input, output }) => {
            let report = adjoint_command(&input, output.as_deref())
                .with_context(|| format!("adjoint solve failed for {}", input.display()))?;
            println!("SPLINTHER deterministic adjoint: PASS");
            println!(
                "  k_forward = {:.8}, k_adjoint = {:.8}, |diff| = {:.3e}",
                report.k_forward, report.k_adjoint, report.k_identity_error
            );
            println!("  max |GPT sensitivity| = {:.6e}", report.max_sensitivity);
            println!("  HDF5 output = {}", report.hdf5_path.display());
            Ok(())
        }
        Some(Commands::Mgxs { input }) => {
            let report = mgxs_command(&input)
                .with_context(|| format!("MGXS generation failed for {}", input.display()))?;
            println!("SPLINTHER MGXS: {} groups", report.groups);
            println!("  total by group = {:?}", report.total_by_group);
            println!("  nu-fission by group = {:?}", report.nu_fission_by_group);
            Ok(())
        }
        Some(Commands::Schema { out }) => {
            export_json_schema::<ReactorDefinition>(&out)
                .with_context(|| format!("exporting JSON schema to {}", out.display()))?;
            println!("wrote JSON schema to {}", out.display());
            Ok(())
        }
        None => {
            if cli.check_phase0 {
                let input = cli
                    .input
                    .unwrap_or_else(|| PathBuf::from("examples/htgr_pin_cell.toml"));
                let report = check_phase0(&input, &cli.schema_out)
                    .with_context(|| format!("Phase 0 check failed for {}", input.display()))?;
                println!("SPLINTHER Phase 0 exit gate: PASS");
                println!("  simulation        : {}", report.simulation_name);
                println!("  nuclides loaded   : {}", report.nuclides_loaded);
                println!("  schema            : {}", report.schema_path.display());
                println!(
                    "  ray/point checks  : {} (lost = {})",
                    report.ray_checks, report.lost_particles
                );
                for (material, sigma_t) in &report.macroscopic_total_xs {
                    println!("  Sigma_t(900 K, {material}) = {sigma_t:.6e} 1/cm");
                }
                if let Some(rho) = report.helium_density_kg_m3 {
                    println!("  helium density(7 MPa, 850 K) = {rho:.4} kg/m^3");
                }
                println!("  mesh cells        : {}", report.mesh_cells);
                println!("  HDF5 output       : {}", report.hdf5_path.display());
                Ok(())
            } else {
                bail!(
                    "specify a subcommand: `run`, `deplete`, `schema`, or pass `--check-phase0 <input.toml>`"
                )
            }
        }
    }
}
