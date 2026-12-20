//! AETHER unified CLI entry point.

#![allow(clippy::doc_markdown)]

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Parser;

use aether_cli::check_phase0;

/// AETHER — differentiable nuclear multiphysics superapp (Phase 0 foundation).
#[derive(Debug, Parser)]
#[command(name = "aether-cli", version, about)]
struct Cli {
    /// Reactor TOML definition file.
    input: Option<PathBuf>,

    /// Run the complete Phase 0 exit gate on the input file.
    #[arg(long)]
    check_phase0: bool,

    /// Path where the generated JSON Schema is written.
    #[arg(long, default_value = "schema/aether.schema.json")]
    schema_out: PathBuf,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let input = cli
        .input
        .unwrap_or_else(|| PathBuf::from("examples/htgr_pin_cell.toml"));
    if !cli.check_phase0 {
        bail!("Phase 0 CLI currently supports only `--check-phase0 <input.toml>`");
    }
    let report = check_phase0(&input, &cli.schema_out)
        .with_context(|| format!("Phase 0 check failed for {}", input.display()))?;

    println!("AETHER Phase 0 exit gate: PASS");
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
}
