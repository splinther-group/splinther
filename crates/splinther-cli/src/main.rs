//! SPLINTHER unified CLI entry point.

#![allow(clippy::doc_markdown, clippy::too_many_lines)]

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

use splinther_cli::{
    ReactorDefinition, adjoint_command, check_phase0, coupled_steady_command, deplete_command,
    export_cad_command, fuel_command, mechanics_command, mgxs_command, msr_command,
    optimize_command, pbmr_command, plant_command, run_eigenvalue_command, sfr_command,
    shielding_command, transient_command, verify_design_command,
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

    /// Adaptive hardware backend selector (`auto`, `cpu`, `wgpu`, `cuda`).
    #[arg(long, default_value = "auto")]
    backend: String,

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
    /// Run the multi-rate DLOFC transient with adaptive stepping and checkpoints.
    Transient {
        /// Reactor TOML definition file.
        #[arg(default_value = "benchmarks/mhtgr350_dlofc_transient.toml")]
        input: PathBuf,
        /// Override HDF5 output path.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Run standalone TRISO fuel heating-ramp verification.
    Fuel {
        /// TOML configuration file.
        #[arg(default_value = "benchmarks/triso_lame_benchmark.toml")]
        input: PathBuf,
    },
    /// Run standalone mechanics/irradiation/deformation verification.
    Mechanics {
        /// TOML configuration file.
        #[arg(default_value = "benchmarks/mms_3d_thermoelasticity.toml")]
        input: PathBuf,
    },
    /// Run Balance of Plant cycle and core-to-grid load-follow verification.
    Plant {
        /// Reactor TOML definition file.
        #[arg(default_value = "benchmarks/htgr_brayton_cycle.toml")]
        input: PathBuf,
    },
    /// Run shielding attenuation and CADIS variance-reduction verification.
    Shielding {
        /// Reactor TOML definition file.
        #[arg(default_value = "benchmarks/shielding_concrete_attenuation.toml")]
        input: PathBuf,
    },
    /// Run AI/adjoint SIMP topology optimization on the HTGR fuel block.
    Optimize {
        /// Reactor TOML definition file with [optimization].
        #[arg(default_value = "benchmarks/htgr_generative_topo_opt.toml")]
        input: PathBuf,
        /// Override output STL path.
        #[arg(long)]
        stl: Option<PathBuf>,
    },
    /// Verify an optimized design against a supplied high-fidelity MC k_eff.
    VerifyDesign {
        /// Reactor TOML definition file with [optimization].
        #[arg(default_value = "benchmarks/htgr_generative_topo_opt.toml")]
        input: PathBuf,
        /// High-fidelity Monte Carlo k_eff (pcm gate compares against deterministic).
        #[arg(long)]
        mc_keff: Option<f64>,
    },
    /// Export optimized density iso-surface to STL/OBJ CAD.
    ExportCad {
        /// Reactor TOML definition file with [optimization].
        #[arg(default_value = "benchmarks/htgr_generative_topo_opt.toml")]
        input: PathBuf,
        /// CAD output path (`.stl` or `.obj`).
        #[arg(long, default_value = "out/optimized_htgr_block.stl")]
        out: PathBuf,
    },
    /// Run PBMR-style pebble recirculation equilibrium benchmark.
    Pbmr {
        /// Reactor TOML definition file with [pbmr].
        #[arg(default_value = "benchmarks/pbmr400_equilibrium.toml")]
        input: PathBuf,
    },
    /// Run molten-salt precursor drift and xenon stripping benchmark.
    Msr {
        /// Reactor TOML definition file with [msr].
        #[arg(default_value = "benchmarks/msr_precursor_drift.toml")]
        input: PathBuf,
    },
    /// Run SFR core-flowering and metallic fuel benchmark.
    Sfr {
        /// Reactor TOML definition file with [sfr].
        #[arg(default_value = "benchmarks/sfr_core_flowering.toml")]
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
        Some(Commands::Transient { input, output }) => {
            let report = transient_command(&input, output.as_deref())
                .with_context(|| format!("transient failed for {}", input.display()))?;
            println!("SPLINTHER DLOFC transient: PASS");
            println!(
                "  peak fuel temperature = {:.2} K ({:.2} C)",
                report.peak_fuel_temp_k,
                report.peak_fuel_temp_k - 273.15
            );
            println!(
                "  max SiC failure fraction = {:.3e}, Cs-137 release = {:.3e}, Ag-110m release = {:.3e}",
                report.max_failure_fraction, report.cs137_release, report.ag110m_release
            );
            println!(
                "  peak graphite stress = {:.3} MPa, fast fluence = {:.3e} n/cm^2",
                report.peak_graphite_stress_mpa, report.fast_fluence
            );
            println!(
                "  samples = {}, checkpoints = {}, HDF5 = {}",
                report.samples,
                report.checkpoints,
                report.hdf5_path.display()
            );
            Ok(())
        }
        Some(Commands::Fuel { input }) => {
            let report = fuel_command(&input)
                .with_context(|| format!("fuel verification failed for {}", input.display()))?;
            println!("SPLINTHER TRISO fuel: PASS");
            println!(
                "  peak kernel temp = {:.2} K, max SiC stress = {:.2} MPa",
                report.peak_kernel_temp_k, report.sic_max_stress_mpa
            );
            println!(
                "  failure fraction = {:.3e}, Cs-137 release = {:.3e}",
                report.failure_fraction, report.cs137_release
            );
            Ok(())
        }
        Some(Commands::Mechanics { input }) => {
            let report = mechanics_command(&input).with_context(|| {
                format!("mechanics verification failed for {}", input.display())
            })?;
            println!("SPLINTHER mechanics: PASS");
            println!(
                "  Maxwell relaxed stress = {:.6} MPa, min det J = {:.6e}, max displacement = {:.3e} m",
                report.relaxed_stress_mpa, report.min_jacobian_det, report.max_displacement_m
            );
            Ok(())
        }
        Some(Commands::Plant { input }) => {
            let selected =
                splinther_core::hardware::BackendSelection::select(match cli.backend.as_str() {
                    "cpu" => splinther_core::hardware::BackendKind::Cpu,
                    "wgpu" => splinther_core::hardware::BackendKind::Wgpu,
                    "cuda" => splinther_core::hardware::BackendKind::Cuda,
                    _ => splinther_core::hardware::BackendKind::Auto,
                });
            let report = plant_command(&input)
                .with_context(|| format!("plant failed for {}", input.display()))?;
            println!("SPLINTHER Balance of Plant: PASS");
            println!(
                "  cycle = {}, efficiency = {:.5}",
                report.cycle_type, report.efficiency
            );
            println!(
                "  net electric = {:.2} MW, energy balance residual = {:.3e} W",
                report.net_power_w * 1e-6,
                report.energy_balance_w
            );
            println!(
                "  load-follow power range = {:.2} .. {:.2} MW",
                report.min_load_power_w * 1e-6,
                report.max_load_power_w * 1e-6
            );
            println!(
                "  selected backend = {} ({:?})",
                selected.name, selected.kind
            );
            Ok(())
        }
        Some(Commands::Shielding { input }) => {
            let report = shielding_command(&input)
                .with_context(|| format!("shielding failed for {}", input.display()))?;
            println!("SPLINTHER shielding: PASS");
            println!(
                "  variance reduction = {}, attenuation = {:.3e}",
                report.variance_reduction, report.attenuation_factor
            );
            println!(
                "  relative error: analog = {:.3e}, biased = {:.3e}, FOM improvement = {:.1}x",
                report.analog_relative_error, report.biased_relative_error, report.fom_improvement
            );
            println!(
                "  dose rate = {:.3e} mSv/hr, RPV DPA = {:.3e}",
                report.dose_rate_msv_hr, report.rpv_dpa
            );
            Ok(())
        }
        Some(Commands::Optimize { input, stl }) => {
            let report = optimize_command(&input)
                .with_context(|| format!("optimization failed for {}", input.display()))?;
            let mirror = if let Some(path) = stl {
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("stl")
                    .to_ascii_lowercase();
                let copied = if ext == "obj" {
                    export_cad_command(&input, &path)?
                } else {
                    if let Some(parent) = path.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::copy(&report.stl_path, &path)?;
                    path
                };
                Some(copied)
            } else {
                None
            };
            println!(
                "SPLINTHER generative topology optimization reduced surrogate: PASS (not full 3D/GPU-validated)"
            );
            println!(
                "  baseline peak fuel temp = {:.2} K, optimized = {:.2} K, reduction = {:.2} K",
                report.baseline_peak_temp_k,
                report.optimized_peak_temp_k,
                report.temperature_reduction_k
            );
            println!(
                "  optimized metrics: k_eff = {:.5}, dP = {:.1} Pa, stress = {:.2} MPa, feasible = {}",
                report.optimized_metrics.k_eff,
                report.optimized_metrics.pressure_drop_pa,
                report.optimized_metrics.peak_stress_mpa,
                report.feasible
            );
            println!(
                "  iterations = {}, converged = {}, r_min = {:.2} cm",
                report.iterations, report.converged, report.filter_radius_cm
            );
            println!(
                "  STL = {} (watertight = {})",
                report.stl_path.display(),
                report.stl_watertight
            );
            if let Some(path) = mirror {
                println!("  CAD mirror = {}", path.display());
            }
            if report.temperature_reduction_k < 50.0 || !report.feasible || !report.stl_watertight {
                bail!(
                    "generative benchmark did not meet the >=50 K reduction / feasibility / watertight-STL gate"
                );
            }
            Ok(())
        }
        Some(Commands::VerifyDesign { input, mc_keff }) => {
            let report = verify_design_command(&input, mc_keff)
                .with_context(|| format!("verify-design failed for {}", input.display()))?;
            println!(
                "SPLINTHER verification gate: deterministic k_eff = {:.5}",
                report.metrics.k_eff
            );
            if let Some(gate) = report.gate {
                println!(
                    "  MC k_eff = {:.5}, discrepancy = {:.1} pcm, passed = {}",
                    gate.monte_carlo_keff, gate.discrepancy_pcm, gate.passed
                );
                println!(
                    "  STL = {} (watertight = {})",
                    report.stl_path.display(),
                    gate.stl_watertight
                );
                if !gate.passed {
                    bail!("verification gate failed: discrepancy exceeds tolerance");
                }
            } else {
                println!(
                    "  SKIPPED: no --mc-keff supplied; GPU MC runtime is unavailable in CPU CI"
                );
                println!("  STL = {}", report.stl_path.display());
            }
            println!("  executed = {}", report.executed);
            Ok(())
        }
        Some(Commands::ExportCad { input, out }) => {
            let path = export_cad_command(&input, &out)
                .with_context(|| format!("export-cad failed for {}", input.display()))?;
            println!("SPLINTHER CAD export: {}", path.display());
            Ok(())
        }
        Some(Commands::Pbmr { input }) => {
            let report = pbmr_command(&input)
                .with_context(|| format!("pbmr failed for {}", input.display()))?;
            println!("SPLINTHER PBMR equilibrium reduced surrogate: PASS (not NEA-validated)");
            println!(
                "  k_eff = {:.5} (reference {:.5}, delta = {:.1} pcm)",
                report.k_eff, report.reference_k_eff, report.delta_pcm
            );
            println!(
                "  mean burnup = {:.3} at%, outlet coolant = {:.2} K, packing fraction = {:.3}, iterations = {}",
                report.mean_burnup_at_pct,
                report.outlet_temp_k,
                report.packing_fraction,
                report.iterations
            );
            Ok(())
        }
        Some(Commands::Msr { input }) => {
            let report = msr_command(&input)
                .with_context(|| format!("msr failed for {}", input.display()))?;
            println!("SPLINTHER MSR precursor drift reduced surrogate: PASS (not CNRS-validated)");
            println!(
                "  slow drift = {:.2} pcm, fast drift = {:.2} pcm",
                report.slow_drift_pcm, report.fast_drift_pcm
            );
            println!(
                "  Xe inventory = {:.4e}, stripped/unstripped = {:.4e}, salt density = {:.1} kg/m^3",
                report.xenon_inventory, report.xenon_ratio, report.salt_density_kg_m3
            );
            Ok(())
        }
        Some(Commands::Sfr { input }) => {
            let report = sfr_command(&input)
                .with_context(|| format!("sfr failed for {}", input.display()))?;
            println!(
                "SPLINTHER SFR core flowering reduced surrogate: PASS (not reference-validated)"
            );
            println!(
                "  d rho/dT_grid = {:.6} pcm/K (FD rel err = {:.2e}), rho_flower = {:.2} pcm",
                report.reactivity_coefficient_pcm_per_k,
                report.fd_relative_error,
                report.flowering_reactivity_pcm
            );
            println!(
                "  duct bow = {:.3} mm, metallic pin gas pressure = {:.4} MPa, Na k = {:.2} W/m K",
                report.duct_bow_mm, report.fuel_gas_pressure_mpa, report.sodium_conductivity_w_m_k
            );
            println!(
                "  representative correlations: Mikityuk Nu = {:.2}, Cheng-Todreas f = {:.4}",
                report.mikityuk_nusselt, report.cheng_todreas_friction
            );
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
