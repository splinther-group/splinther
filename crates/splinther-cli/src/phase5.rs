//! Phase 5 CLI runners: topology optimization, verification gate, CAD export,
//! and multi-reactor (PBMR/MSR/SFR) expansion benchmarks.
#![allow(clippy::type_complexity)]

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use splinther_core::config::{OptimizationConfig, ReactorDefinition};
use splinther_fuel::{MetallicFuelModel, MetallicFuelPin, MsrFuelChemistry};
use splinther_geom::stl::{SurfaceMesh, extract_voxel_isosurface, write_binary_stl, write_obj};
use splinther_mechanics::{CoreFloweringModel, HexDuctBowing};
use splinther_neutronics::{
    FlowingPrecursorModel, PebbleRecirculationModel, axial_coolant_temperature_k,
};
use splinther_opt::{
    BlockDesign, DesignLimits, HtgrBlockBenchmark, MmaOptimizer, MmaOptions, MmaResult,
    VerificationGate, VerificationReport,
};
use splinther_thermo::{LiquidMetalCorrelation, cheng_todreas_friction, liquid_metal_nusselt};

/// Topology-optimization CLI report.
#[derive(Debug, Clone)]
pub struct OptimizeReport {
    /// Baseline peak fuel temperature in K.
    pub baseline_peak_temp_k: f64,
    /// Optimized peak fuel temperature in K.
    pub optimized_peak_temp_k: f64,
    /// Reduction in peak fuel temperature in K.
    pub temperature_reduction_k: f64,
    /// Baseline metrics.
    pub baseline_metrics: splinther_opt::CandidateMetrics,
    /// Optimized metrics.
    pub optimized_metrics: splinther_opt::CandidateMetrics,
    /// Whether all limits are satisfied.
    pub feasible: bool,
    /// Optimizer iterations.
    pub iterations: usize,
    /// Optimizer convergence flag.
    pub converged: bool,
    /// Effective filter radius in cm.
    pub filter_radius_cm: f64,
    /// Exported STL path.
    pub stl_path: PathBuf,
    /// Whether the exported STL surface is watertight.
    pub stl_watertight: bool,
    /// Final projected densities.
    pub density: Vec<f64>,
    /// Grid dimensions.
    pub dims: [usize; 3],
    /// Grid spacing in cm.
    pub spacing_cm: f64,
}

/// Verification gate CLI report.
#[derive(Debug, Clone)]
pub struct VerifyReport {
    /// Whether the Monte Carlo verification check was executed.
    pub executed: bool,
    /// Gate result when executed.
    pub gate: Option<VerificationReport>,
    /// Optimized deterministic metrics.
    pub metrics: splinther_opt::CandidateMetrics,
    /// Exported STL path.
    pub stl_path: PathBuf,
}

/// PBMR equilibrium CLI report.
#[derive(Debug, Clone)]
pub struct PbmrReport {
    /// Equilibrium k-effective (reduced surrogate).
    pub k_eff: f64,
    /// Reference k-effective from config.
    pub reference_k_eff: f64,
    /// Difference in pcm.
    pub delta_pcm: f64,
    /// Mean burnup in atom percent.
    pub mean_burnup_at_pct: f64,
    /// Coolant outlet temperature in K.
    pub outlet_temp_k: f64,
    /// Achieved pebble packing fraction (representative mock-up).
    pub packing_fraction: f64,
    /// Solver iterations.
    pub iterations: usize,
}

/// MSR precursor drift CLI report.
#[derive(Debug, Clone)]
pub struct MsrReport {
    /// Drift reactivity at low flow in pcm.
    pub slow_drift_pcm: f64,
    /// Drift reactivity at high flow in pcm.
    pub fast_drift_pcm: f64,
    /// Xenon inventory after stripping.
    pub xenon_inventory: f64,
    /// Stripped/unstripped xenon ratio.
    pub xenon_ratio: f64,
    /// Salt density in kg/m^3.
    pub salt_density_kg_m3: f64,
}

/// SFR core-flowering CLI report.
#[derive(Debug, Clone)]
pub struct SfrReport {
    /// Analytical reactivity coefficient in pcm/K.
    pub reactivity_coefficient_pcm_per_k: f64,
    /// Finite-difference relative error.
    pub fd_relative_error: f64,
    /// Reactivity at operating grid temperature in pcm.
    pub flowering_reactivity_pcm: f64,
    /// Duct free bow in mm.
    pub duct_bow_mm: f64,
    /// Metallic pin gas pressure in MPa.
    pub fuel_gas_pressure_mpa: f64,
    /// Liquid sodium thermal conductivity at operating temperature.
    pub sodium_conductivity_w_m_k: f64,
    /// Representative Mikityuk liquid-metal Nusselt number.
    pub mikityuk_nusselt: f64,
    /// Representative Cheng-Todreas Darcy friction factor.
    pub cheng_todreas_friction: f64,
}

struct SolvedOptimization {
    bench: HtgrBlockBenchmark,
    baseline: BlockDesign,
    best: BlockDesign,
    result: MmaResult,
    mesh: SurfaceMesh,
    stl_path: PathBuf,
    watertight: bool,
}

fn parse(input: &Path) -> Result<ReactorDefinition> {
    let text =
        std::fs::read_to_string(input).with_context(|| format!("reading {}", input.display()))?;
    toml::from_str(&text).context("parsing TOML")
}

fn validate_beta_schedule(schedule: &[f64]) -> Result<()> {
    if schedule.is_empty() {
        bail!("optimization.heaviside_beta_schedule must not be empty");
    }
    if schedule.iter().any(|b| !b.is_finite() || *b <= 0.0) {
        bail!("optimization.heaviside_beta_schedule entries must be finite and positive");
    }
    if schedule.windows(2).any(|w| w[1] < w[0]) {
        bail!("optimization.heaviside_beta_schedule must be non-decreasing");
    }
    Ok(())
}

fn resolved_beta(schedule: &[f64]) -> Result<f64> {
    validate_beta_schedule(schedule)?;
    // Explicit middle-schedule stage for the reduced CPU benchmark; the upper
    // beta continuation stages remain deferred (see CAVEAT.md).
    let mid = schedule[schedule.len() / 2];
    Ok(mid.clamp(1.0, 4.0))
}

fn validate_optimization_config(opt: &OptimizationConfig) -> Result<()> {
    if opt.algorithm != "mma" {
        bail!(
            "unsupported optimization.algorithm `{}`; this reduced CLI supports only `mma`",
            opt.algorithm
        );
    }
    if opt.parameterization != "simp_density" {
        bail!(
            "unsupported optimization.parameterization `{}`; this CLI supports only `simp_density`",
            opt.parameterization
        );
    }
    if opt.objective.kind != "minimize_pnorm_fuel_temp" {
        bail!(
            "unsupported optimization.objective.type `{}`; expected `minimize_pnorm_fuel_temp`",
            opt.objective.kind
        );
    }
    if !opt.objective.p_norm.is_finite() || opt.objective.p_norm < 1.0 {
        bail!("optimization.objective.p_norm must be finite and >= 1");
    }
    if !opt.filter_radius_cm.is_finite() || opt.filter_radius_cm <= 0.0 {
        bail!("optimization.filter_radius_cm must be finite and positive");
    }
    if !opt.enforce_overhang_deg.is_finite()
        || opt.enforce_overhang_deg <= 0.0
        || opt.enforce_overhang_deg >= 90.0
    {
        bail!("optimization.enforce_overhang_deg must be in (0, 90)");
    }
    if opt.max_iterations == 0 {
        bail!("optimization.max_iterations must be positive");
    }
    validate_beta_schedule(&opt.heaviside_beta_schedule)?;
    let verification = &opt.verification;
    if verification.mc_particles_per_batch == 0 || verification.mc_active_batches == 0 {
        bail!("optimization.verification Monte Carlo counts must be positive");
    }
    if !verification.max_keff_discrepancy_pcm.is_finite()
        || verification.max_keff_discrepancy_pcm < 0.0
    {
        bail!("optimization.verification.max_keff_discrepancy_pcm must be finite and >= 0");
    }
    limits_from_optimization(opt)?;
    Ok(())
}

fn limits_from_optimization(opt: &OptimizationConfig) -> Result<DesignLimits> {
    let mut limits = DesignLimits {
        thermal_p_norm: opt.objective.p_norm,
        ..DesignLimits::default()
    };
    for c in &opt.constraints {
        if !c.value.is_finite() {
            bail!("optimization constraint `{}` has non-finite value", c.kind);
        }
        match c.kind.as_str() {
            "keff_min" => limits.k_eff_min = c.value,
            "pressure_drop_max_pa" => limits.pressure_drop_max_pa = c.value,
            "pnorm_graphite_stress_max_mpa" => {
                limits.stress_max_mpa = c.value;
                if let Some(p) = c.p_norm {
                    if !p.is_finite() || p < 1.0 {
                        bail!("stress p_norm must be finite and >= 1");
                    }
                    limits.stress_p_norm = p;
                }
            }
            "peak_fuel_temp_max_k" => limits.peak_temp_max_k = c.value,
            other => bail!(
                "unsupported optimization constraint type `{other}`; expected one of \
                 `keff_min`, `pressure_drop_max_pa`, \
                 `pnorm_graphite_stress_max_mpa`, `peak_fuel_temp_max_k`"
            ),
        }
    }
    Ok(limits)
}

fn limits_from_config(config: &ReactorDefinition) -> Result<DesignLimits> {
    match &config.optimization {
        Some(opt) => {
            validate_optimization_config(opt)?;
            limits_from_optimization(opt)
        }
        None => Ok(DesignLimits::default()),
    }
}

fn benchmark_from_config(config: &ReactorDefinition) -> Result<HtgrBlockBenchmark> {
    let limits = limits_from_config(config)?;
    let mut bench = HtgrBlockBenchmark {
        limits,
        ..HtgrBlockBenchmark::default()
    };
    if let Some(opt) = &config.optimization {
        let spacing = bench.spacing_cm;
        // Guardrail: Helmholtz filter radius must resolve at least two cells.
        bench.filter_radius_cm = opt.filter_radius_cm.max(2.0 * spacing);
        bench.overhang_deg = opt.enforce_overhang_deg.clamp(5.0, 85.0);
        bench.beta = resolved_beta(&opt.heaviside_beta_schedule)?;
    }
    Ok(bench)
}

fn printed_density_isosurface(
    rho_printed: &[f64],
    dims: [usize; 3],
    spacing_cm: f64,
) -> Result<SurfaceMesh> {
    if dims.contains(&0) {
        bail!("refusing to extract CAD surface from an empty design grid");
    }
    let expected = dims[0] * dims[1] * dims[2];
    if rho_printed.len() != expected {
        bail!(
            "density field length {} does not match grid cells {expected}",
            rho_printed.len()
        );
    }
    let max_density = rho_printed.iter().copied().fold(0.0_f64, f64::max);
    if max_density <= 0.0 || rho_printed.iter().any(|r| !r.is_finite()) {
        bail!("optimized density field has no finite positive material");
    }
    let mut phi: Vec<f64> = rho_printed.iter().map(|&r| 0.5 - r).collect();
    if phi.iter().all(|&v| v >= 0.0) {
        // Fallback threshold at half the maximum density keeps the densest
        // region as a closed solid when all densities stay below 0.5.
        let threshold = 0.5 * max_density;
        phi = rho_printed.iter().map(|&r| threshold - r).collect();
    }
    if !phi.iter().any(|&v| v < 0.0) {
        bail!("no solid region formed at the density iso-threshold");
    }
    extract_voxel_isosurface(&phi, dims, [0.0, 0.0, 0.0], spacing_cm, 0.0)
        .map_err(|e| anyhow::anyhow!("STL iso-surface failed: {e}"))
}

fn solve_optimization(config: &ReactorDefinition) -> Result<SolvedOptimization> {
    let bench = benchmark_from_config(config)?;
    if bench.cells() == 0 {
        bail!("HTGR topology benchmark grid has zero cells");
    }
    let base_raw = bench.baseline_raw();
    let baseline = bench
        .evaluate(&base_raw)
        .map_err(|e| anyhow::anyhow!("baseline evaluation failed: {e}"))?;
    let max_iterations = config
        .optimization
        .as_ref()
        .map_or(120, |o| o.max_iterations);
    let bounds = vec![(0.05, 0.95); bench.cells()];
    let eps = 1e-6;
    let cache: RefCell<Option<(Vec<f64>, BlockDesign, Vec<f64>, Vec<(f64, Vec<f64>)>)>> =
        RefCell::new(None);
    let eval = |x: &[f64]| -> Result<(BlockDesign, Vec<f64>, Vec<(f64, Vec<f64>)>)> {
        if let Some((cached_x, d, g, c)) = cache.borrow().as_ref()
            && cached_x == x
        {
            return Ok((d.clone(), g.clone(), c.clone()));
        }
        let (d, g, c) = bench
            .objective_constraints_and_gradients(x, eps)
            .map_err(|e| anyhow::anyhow!("design evaluation failed: {e}"))?;
        *cache.borrow_mut() = Some((x.to_vec(), d.clone(), g.clone(), c.clone()));
        Ok((d, g, c))
    };
    let eval_error: RefCell<Option<String>> = RefCell::new(None);
    let opt = MmaOptimizer::new(MmaOptions {
        max_iterations,
        outer_iterations: 8,
        ..MmaOptions::default()
    });
    let result = opt
        .minimize(
            &bounds,
            &base_raw,
            |x| match eval(x) {
                Ok((d, g, _)) => (d.peak_p_norm_temp_k, g),
                Err(e) => {
                    *eval_error.borrow_mut() = Some(e.to_string());
                    (1.0e30, vec![0.0; x.len()])
                }
            },
            |x| match eval(x) {
                Ok((_, _, c)) => c,
                Err(e) => {
                    *eval_error.borrow_mut() = Some(e.to_string());
                    Vec::new()
                }
            },
        )
        .map_err(|e| anyhow::anyhow!("optimizer failed: {e}"))?;
    if let Some(err) = eval_error.into_inner() {
        bail!("optimizer evaluation failed: {err}");
    }
    let optimized = bench
        .evaluate(&result.x)
        .map_err(|e| anyhow::anyhow!("optimized evaluation failed: {e}"))?;
    let mesh = printed_density_isosurface(&optimized.rho_printed, bench.dims, bench.spacing_cm)?;
    let watertight = mesh.is_watertight();
    let stl_path = config
        .optimization
        .as_ref()
        .and_then(|o| o.verification.export_stl_path.clone())
        .map_or_else(
            || PathBuf::from(config.output.hdf5_path.replace(".h5", ".stl")),
            PathBuf::from,
        );
    if let Some(parent) = stl_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    write_binary_stl(&stl_path, &mesh, "SPLINTHER optimized HTGR block")
        .map_err(|e| anyhow::anyhow!("STL export failed: {e}"))?;
    Ok(SolvedOptimization {
        bench,
        baseline,
        best: optimized,
        result,
        mesh,
        stl_path,
        watertight,
    })
}

/// Run topology optimization and export a watertight STL.
///
/// # Errors
///
/// Returns an error for configuration, optimizer, or export failures.
pub fn optimize_command(input: &Path) -> Result<OptimizeReport> {
    let config = parse(input)?;
    let solved = solve_optimization(&config)?;
    let feasible = solved.bench.limits.is_feasible(&solved.best.metrics, 1e-2);
    Ok(OptimizeReport {
        baseline_peak_temp_k: solved.baseline.metrics.peak_fuel_temp_k,
        optimized_peak_temp_k: solved.best.metrics.peak_fuel_temp_k,
        temperature_reduction_k: solved.baseline.metrics.peak_fuel_temp_k
            - solved.best.metrics.peak_fuel_temp_k,
        baseline_metrics: solved.baseline.metrics,
        optimized_metrics: solved.best.metrics,
        feasible,
        iterations: solved.result.iterations,
        converged: solved.result.converged,
        filter_radius_cm: solved.bench.filter_radius_cm,
        stl_path: solved.stl_path,
        stl_watertight: solved.watertight,
        density: solved.best.rho_printed,
        dims: solved.bench.dims,
        spacing_cm: solved.bench.spacing_cm,
    })
}

/// Execute the verification gate on an optimized design using a supplied
/// high-fidelity Monte Carlo k-effective.
///
/// # Errors
///
/// Returns an error for configuration/optimizer/verification failures.
pub fn verify_design_command(input: &Path, mc_keff: Option<f64>) -> Result<VerifyReport> {
    let config = parse(input)?;
    let solved = solve_optimization(&config)?;
    let gate_config = config
        .optimization
        .as_ref()
        .map_or_else(VerificationGate::default, |o| VerificationGate {
            max_keff_discrepancy_pcm: o.verification.max_keff_discrepancy_pcm,
            require_watertight_stl: true,
        });
    let Some(mc) = mc_keff else {
        return Ok(VerifyReport {
            executed: false,
            gate: None,
            metrics: solved.best.metrics,
            stl_path: solved.stl_path,
        });
    };
    let report = gate_config
        .evaluate(
            solved.best.metrics.k_eff,
            mc,
            Some(&solved.stl_path),
            solved.watertight,
        )
        .map_err(|e| anyhow::anyhow!("verification gate failed: {e}"))?;
    Ok(VerifyReport {
        executed: true,
        gate: Some(report),
        metrics: solved.best.metrics,
        stl_path: solved.stl_path,
    })
}

/// Export the optimized density iso-surface to STL and OBJ.
///
/// # Errors
///
/// Returns an error for configuration/optimizer/export failures.
pub fn export_cad_command(input: &Path, out_path: &Path) -> Result<PathBuf> {
    let config = parse(input)?;
    let solved = solve_optimization(&config)?;
    if !solved.watertight {
        bail!("refusing to export a non-watertight optimized surface");
    }
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let ext = out_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("stl")
        .to_ascii_lowercase();
    if ext == "obj" {
        write_obj(out_path, &solved.mesh, "splinther_optimized_block")
            .map_err(|e| anyhow::anyhow!("OBJ export failed: {e}"))?;
    } else {
        write_binary_stl(out_path, &solved.mesh, "SPLINTHER exported CAD geometry")
            .map_err(|e| anyhow::anyhow!("STL export failed: {e}"))?;
    }
    Ok(out_path.to_path_buf())
}

/// Run PBMR-style pebble recirculation equilibrium benchmark (reduced surrogate).
///
/// # Errors
///
/// Returns an error for configuration/solver failures.
pub fn pbmr_command(input: &Path) -> Result<PbmrReport> {
    let config = parse(input)?;
    let pbmr = config.pbmr.unwrap_or_default();
    let model = PebbleRecirculationModel {
        axial_zones: pbmr.axial_zones.max(1),
        passes_before_discharge: pbmr.passes_before_discharge.max(1),
        burnup_per_pass_at_pct: pbmr.burnup_per_pass_at_pct.max(0.0),
        ..PebbleRecirculationModel::default()
    };
    let result = model
        .solve(200, 1e-10)
        .map_err(|e| anyhow::anyhow!("PBMR solve failed: {e}"))?;
    let temps = axial_coolant_temperature_k(
        config.thermo.inlet_temp_k,
        config.neutronics.thermal_power_watts,
        config.thermo.total_mass_flow_kg_s,
        splinther_data::HeliumEos::properties(
            config.thermo.inlet_pressure_mpa,
            config.thermo.inlet_temp_k,
        )
        .map_err(|e| anyhow::anyhow!("helium EOS failed: {e}"))?
        .cp_j_kg_k,
        &result.axial_flux_shape,
    )
    .map_err(|e| anyhow::anyhow!("coolant profile failed: {e}"))?;
    let bed = splinther_geom::pack_pebbles(
        [40.0, 40.0, 40.0],
        pbmr.pebble_radius_cm,
        120,
        12_000,
        42,
        0.0,
    )
    .map_err(|e| anyhow::anyhow!("pebble packing failed: {e}"))?;
    Ok(PbmrReport {
        k_eff: result.k_eff,
        reference_k_eff: pbmr.reference_k_eff,
        delta_pcm: (result.k_eff - pbmr.reference_k_eff) * 1.0e5,
        mean_burnup_at_pct: result.mean_burnup_at_pct,
        outlet_temp_k: *temps.last().unwrap_or(&config.thermo.inlet_temp_k),
        packing_fraction: bed.packing_fraction,
        iterations: result.iterations,
    })
}

/// Run MSR flowing-fuel precursor drift and xenon-stripping benchmark (reduced surrogate).
///
/// # Errors
///
/// Returns an error for configuration/solver failures.
pub fn msr_command(input: &Path) -> Result<MsrReport> {
    let config = parse(input)?;
    let msr = config.msr.unwrap_or_default();
    let model = FlowingPrecursorModel::new(
        40,
        msr.length_m,
        msr.velocity_m_s,
        msr.diffusion_m2_s,
        0.0124,
        1.0e10,
        5.0,
        280.0,
    )
    .map_err(|e| anyhow::anyhow!("MSR precursor model failed: {e}"))?;
    let slow = model
        .steady_drift(Some(0.25 * msr.velocity_m_s))
        .map_err(|e| anyhow::anyhow!("slow drift failed: {e}"))?;
    let fast = model
        .steady_drift(Some(msr.velocity_m_s.max(0.1)))
        .map_err(|e| anyhow::anyhow!("fast drift failed: {e}"))?;
    let mut chemistry = MsrFuelChemistry::default();
    for _ in 0..50 {
        chemistry
            .advance(10.0, 1.0, msr.stripping_rate_per_s, msr.temperature_k)
            .map_err(|e| anyhow::anyhow!("MSR chemistry failed: {e}"))?;
    }
    let no_strip = chemistry.equilibrium_xenon(1.0, 0.0);
    let salt_kind = match msr.salt.as_str() {
        "flinak" => splinther_data::MoltenSaltKind::FliNaK,
        "nacl_ucl3" => splinther_data::MoltenSaltKind::NaclUcl3,
        "flibe" => splinther_data::MoltenSaltKind::FliBe,
        other => bail!("unsupported MSR salt `{other}`; expected flibe, flinak, or nacl_ucl3"),
    };
    let salt = splinther_data::MoltenSaltEos::properties(salt_kind, msr.temperature_k)
        .map_err(|e| anyhow::anyhow!("salt EOS failed: {e}"))?;
    Ok(MsrReport {
        slow_drift_pcm: slow.drift_reactivity_pcm,
        fast_drift_pcm: fast.drift_reactivity_pcm,
        xenon_inventory: chemistry.xenon,
        xenon_ratio: chemistry.xenon / no_strip.max(1e-30),
        salt_density_kg_m3: salt.density_kg_m3,
    })
}

/// Run SFR core-flowering and metallic-fuel benchmark (reduced surrogate).
///
/// # Errors
///
/// Returns an error for configuration/solver failures.
pub fn sfr_command(input: &Path) -> Result<SfrReport> {
    let config = parse(input)?;
    let sfr = config.sfr.unwrap_or_default();
    let model = CoreFloweringModel {
        reference_temp_k: sfr.reference_temp_k,
        thermal_expansion_per_k: sfr.thermal_expansion_per_k,
        ..CoreFloweringModel::default()
    };
    let coeff = model
        .reactivity_coefficient_pcm_per_k()
        .map_err(|e| anyhow::anyhow!("flowering coefficient failed: {e}"))?;
    let fd_err = model
        .finite_difference_relative_error(1.0)
        .map_err(|e| anyhow::anyhow!("flowering FD check failed: {e}"))?;
    let rho = model
        .reactivity_pcm(sfr.grid_temp_k)
        .map_err(|e| anyhow::anyhow!("flowering reactivity failed: {e}"))?;
    let mesh = splinther_geom::mesh::structured_hex_mesh(
        [-10.0, -10.0, -20.0],
        [10.0, 10.0, 20.0],
        [2, 2, 3],
    )
    .map_err(|e| anyhow::anyhow!("mesh failed: {e}"))?;
    let deformed = model
        .deform_mesh(&mesh, sfr.grid_temp_k)
        .map_err(|e| anyhow::anyhow!("deformation failed: {e}"))?;
    if deformed.total_volume() <= mesh.total_volume() {
        bail!("thermal expansion deformation did not increase mesh volume");
    }
    let duct = HexDuctBowing::default();
    let bow_mm = duct.free_bow_m() * 1000.0;
    let pin = MetallicFuelPin {
        burnup_at_pct: sfr.fuel_burnup_at_pct,
        fuel_temp_k: sfr.grid_temp_k + 100.0,
        ..MetallicFuelPin::default()
    };
    let gas_mpa = pin.fission_gas_pressure_pa() * 1e-6;
    let fuel_model = MetallicFuelModel::new(pin, 4)
        .map_err(|e| anyhow::anyhow!("metallic fuel model failed: {e}"))?;
    if fuel_model.cells() != 4 {
        bail!("metallic fuel model returned unexpected cell count");
    }
    let sodium = splinther_data::LiquidSodiumEos::properties(sfr.grid_temp_k)
        .map_err(|e| anyhow::anyhow!("sodium EOS failed: {e}"))?;
    let nu = liquid_metal_nusselt(LiquidMetalCorrelation::Mikityuk, 300.0);
    let friction = cheng_todreas_friction(20_000.0, 1.2, 20.0);
    Ok(SfrReport {
        reactivity_coefficient_pcm_per_k: coeff,
        fd_relative_error: fd_err,
        flowering_reactivity_pcm: rho,
        duct_bow_mm: bow_mm,
        fuel_gas_pressure_mpa: gas_mpa,
        sodium_conductivity_w_m_k: sodium.thermal_conductivity_w_m_k,
        mikityuk_nusselt: nu,
        cheng_todreas_friction: friction,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinther_core::config::OptimizationConstraintConfig;

    #[test]
    fn beta_schedule_uses_explicit_middle_stage() {
        let schedule = [1.0, 2.0, 4.0, 8.0, 16.0];
        let beta = resolved_beta(&schedule).unwrap_or_else(|e| panic!("{e}"));
        assert!((beta - 4.0).abs() < 1e-12, "beta {beta}");
        assert!(
            (resolved_beta(&[4.0, 8.0, 16.0]).unwrap_or_else(|e| panic!("{e}")) - 4.0).abs()
                < 1e-12
        );
        assert!(resolved_beta(&[]).is_err());
        assert!(resolved_beta(&[1.0, 0.0]).is_err());
        assert!(resolved_beta(&[4.0, 2.0]).is_err());
        assert!(resolved_beta(&[1.0, f64::NAN]).is_err());
    }

    #[test]
    fn unsupported_optimization_configs_return_errors() {
        let base = OptimizationConfig::default();
        assert!(validate_optimization_config(&base).is_ok());
        let mut bad_algorithm = base.clone();
        bad_algorithm.algorithm = "lbfgsb".to_string();
        assert!(validate_optimization_config(&bad_algorithm).is_err());
        let mut bad_param = base.clone();
        bad_param.parameterization = "sdf_parametric".to_string();
        assert!(validate_optimization_config(&bad_param).is_err());
        let mut bad_objective = base.clone();
        bad_objective.objective.kind = "something_else".to_string();
        assert!(validate_optimization_config(&bad_objective).is_err());
        let mut bad_constraint = base.clone();
        bad_constraint.constraints = vec![OptimizationConstraintConfig {
            kind: "keff_min_typo".to_string(),
            value: 1.5,
            p_norm: None,
        }];
        assert!(validate_optimization_config(&bad_constraint).is_err());
        let mut stress = base;
        stress.constraints = vec![OptimizationConstraintConfig {
            kind: "pnorm_graphite_stress_max_mpa".to_string(),
            value: 17.5,
            p_norm: Some(6.0),
        }];
        let limits = limits_from_optimization(&stress).unwrap_or_else(|e| panic!("{e}"));
        assert!((limits.stress_max_mpa - 17.5).abs() < 1e-12);
        assert!((limits.stress_p_norm - 6.0).abs() < 1e-12);
    }

    #[test]
    fn printed_density_isosurface_is_watertight_and_rejects_bad_grids() {
        let mesh = printed_density_isosurface(&[0.1; 12], [4, 1, 3], 10.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(mesh.is_watertight());
        assert!(printed_density_isosurface(&[], [0, 1, 3], 10.0).is_err());
        assert!(printed_density_isosurface(&[0.0; 12], [4, 1, 3], 10.0).is_err());
        assert!(printed_density_isosurface(&[0.2; 11], [4, 1, 3], 10.0).is_err());
    }
}
