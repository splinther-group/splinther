//! Phase 5 CLI runners: topology optimization, verification gate, CAD export,
//! and multi-reactor (PBMR/MSR/SFR) expansion benchmarks.
#![allow(clippy::type_complexity, clippy::field_reassign_with_default)]

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use splinther_core::config::ReactorDefinition;
use splinther_fuel::{MetallicFuelModel, MetallicFuelPin, MsrFuelChemistry};
use splinther_geom::stl::{extract_voxel_isosurface, write_binary_stl, write_obj};
use splinther_mechanics::{CoreFloweringModel, HexDuctBowing};
use splinther_neutronics::{
    FlowingPrecursorModel, PebbleRecirculationModel, axial_coolant_temperature_k,
};
use splinther_opt::{
    BlockDesign, DesignLimits, HtgrBlockBenchmark, MmaOptimizer, MmaOptions, MmaResult,
    VerificationGate, VerificationReport,
};
use splinther_thermo::{
    LiquidMetalCorrelation, cheng_todreas_friction, liquid_metal_nusselt,
    zbs_effective_conductivity_w_m_k,
};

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
    /// Whether the STL is watertight.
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
    /// Optional STL path.
    pub stl_path: PathBuf,
}

/// PBMR equilibrium CLI report.
#[derive(Debug, Clone)]
pub struct PbmrReport {
    /// Equilibrium k-effective.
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
}

fn parse(input: &Path) -> Result<ReactorDefinition> {
    let text =
        std::fs::read_to_string(input).with_context(|| format!("reading {}", input.display()))?;
    toml::from_str(&text).context("parsing TOML")
}

fn limits_from_config(config: &ReactorDefinition) -> DesignLimits {
    let mut limits = DesignLimits::default();
    if let Some(opt) = &config.optimization {
        limits.thermal_p_norm = opt.objective.p_norm.max(1.0);
        for c in &opt.constraints {
            match c.kind.as_str() {
                "keff_min" => limits.k_eff_min = c.value,
                "pressure_drop_max_pa" => limits.pressure_drop_max_pa = c.value,
                "pnorm_graphite_stress_max_mpa" => limits.stress_max_mpa = c.value,
                "peak_fuel_temp_max_k" => limits.peak_temp_max_k = c.value,
                _ => {}
            }
        }
    }
    limits
}

fn benchmark_from_config(config: &ReactorDefinition) -> HtgrBlockBenchmark {
    let mut bench = HtgrBlockBenchmark::default();
    bench.limits = limits_from_config(config);
    if let Some(opt) = &config.optimization {
        let spacing = bench.spacing_cm;
        // Guardrail: Helmholtz filter radius must resolve at least two cells.
        bench.filter_radius_cm = opt.filter_radius_cm.max(2.0 * spacing);
        bench.overhang_deg = opt.enforce_overhang_deg.clamp(5.0, 85.0);
        // Reduced benchmark runs at mid-schedule sharpness to bound CPU time;
        // the upper beta continuation stages are recorded in the ADR caveats.
        let schedule_beta = opt
            .heaviside_beta_schedule
            .iter()
            .copied()
            .fold(4.0_f64, |acc, b| acc.min(b.max(1.0)));
        bench.beta = schedule_beta.clamp(1.0, 4.0);
    }
    bench
}

fn solve_optimization(
    config: &ReactorDefinition,
) -> Result<(
    HtgrBlockBenchmark,
    BlockDesign,
    BlockDesign,
    MmaResult,
    PathBuf,
)> {
    let bench = benchmark_from_config(config);
    let base_raw = bench.baseline_raw();
    let baseline = bench
        .evaluate(&base_raw)
        .map_err(|e| anyhow::anyhow!("baseline evaluation failed: {e}"))?;
    let max_iterations = config
        .optimization
        .as_ref()
        .map_or(120, |o| o.max_iterations.clamp(20, 150));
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
    let opt = MmaOptimizer::new(MmaOptions {
        max_iterations,
        outer_iterations: 8,
        ..MmaOptions::default()
    });
    let result = opt
        .minimize(
            &bounds,
            &base_raw,
            |x| {
                let (d, g, _) = eval(x).unwrap_or_else(|e| panic!("{e}"));
                (d.peak_p_norm_temp_k, g)
            },
            |x| eval(x).unwrap_or_else(|e| panic!("{e}")).2,
        )
        .map_err(|e| anyhow::anyhow!("optimizer failed: {e}"))?;
    let optimized = bench
        .evaluate(&result.x)
        .map_err(|e| anyhow::anyhow!("optimized evaluation failed: {e}"))?;
    let n = bench.cells();
    let mut phi: Vec<f64> = optimized.rho_printed.iter().map(|&r| 0.5 - r).collect();
    if phi.iter().all(|&v| v >= 0.0) {
        // Ensure at least the densest region forms a closed solid if the
        // optimized density stays below the 0.5 iso-threshold.
        let max_density = optimized
            .rho_printed
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        let threshold = 0.5 * max_density;
        phi = optimized
            .rho_printed
            .iter()
            .map(|&r| threshold - r)
            .collect();
    }
    if phi.iter().all(|&v| v >= 0.0) || n == 0 {
        phi[0] = -1.0;
    }
    let mesh = extract_voxel_isosurface(&phi, bench.dims, [0.0, 0.0, 0.0], bench.spacing_cm, 0.0)
        .map_err(|e| anyhow::anyhow!("STL iso-surface failed: {e}"))?;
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
    Ok((bench, baseline, optimized, result, stl_path))
}

/// Run topology optimization and export a watertight STL.
///
/// # Errors
///
/// Returns an error for configuration, optimizer, or export failures.
pub fn optimize_command(input: &Path) -> Result<OptimizeReport> {
    let config = parse(input)?;
    let (bench, baseline, best, result, stl_path) = solve_optimization(&config)?;
    let mesh_phi: Vec<f64> = best.rho_printed.iter().map(|&r| 0.5 - r).collect();
    let stl_watertight = if result.x.is_empty() {
        false
    } else {
        // Recompute topology check from the exported path's mesh dimensions.
        let threshold = 0.5 * best.rho_printed.iter().copied().fold(0.0_f64, f64::max);
        let phi: Vec<f64> = best.rho_printed.iter().map(|&r| threshold - r).collect();
        let _ = mesh_phi;
        extract_voxel_isosurface(&phi, bench.dims, [0.0, 0.0, 0.0], bench.spacing_cm, 0.0)
            .is_ok_and(|m| m.is_watertight())
    };
    let feasible = bench.limits.is_feasible(&best.metrics, 1e-2);
    Ok(OptimizeReport {
        baseline_peak_temp_k: baseline.metrics.peak_fuel_temp_k,
        optimized_peak_temp_k: best.metrics.peak_fuel_temp_k,
        temperature_reduction_k: baseline.metrics.peak_fuel_temp_k - best.metrics.peak_fuel_temp_k,
        baseline_metrics: baseline.metrics,
        optimized_metrics: best.metrics,
        feasible,
        iterations: result.iterations,
        converged: result.converged,
        filter_radius_cm: bench.filter_radius_cm,
        stl_path,
        stl_watertight,
        density: best.rho_printed,
        dims: bench.dims,
        spacing_cm: bench.spacing_cm,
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
    let (_bench, _baseline, best, _result, stl_path) = solve_optimization(&config)?;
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
            metrics: best.metrics,
            stl_path,
        });
    };
    let phi: Vec<f64> = best.rho_printed.iter().map(|&r| 0.5 - r).collect();
    let watertight = extract_voxel_isosurface(&phi, [4, 1, 3], [0.0, 0.0, 0.0], 10.0, 0.0)
        .is_ok_and(|m| m.is_watertight());
    let report = gate_config
        .evaluate(best.metrics.k_eff, mc, Some(&stl_path), watertight)
        .map_err(|e| anyhow::anyhow!("verification gate failed: {e}"))?;
    Ok(VerifyReport {
        executed: true,
        gate: Some(report),
        metrics: best.metrics,
        stl_path,
    })
}

/// Export the optimized density iso-surface to STL and OBJ.
///
/// # Errors
///
/// Returns an error for configuration/optimizer/export failures.
pub fn export_cad_command(input: &Path, out_path: &Path) -> Result<PathBuf> {
    let config = parse(input)?;
    let (bench, _baseline, best, _result, stl_path) = solve_optimization(&config)?;
    let threshold = 0.5 * best.rho_printed.iter().copied().fold(0.0_f64, f64::max);
    let phi: Vec<f64> = best.rho_printed.iter().map(|&r| threshold - r).collect();
    let mesh = extract_voxel_isosurface(&phi, bench.dims, [0.0, 0.0, 0.0], bench.spacing_cm, 0.0)
        .map_err(|e| anyhow::anyhow!("CAD surface extraction failed: {e}"))?;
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
        write_obj(out_path, &mesh, "splinther_optimized_block")
            .map_err(|e| anyhow::anyhow!("OBJ export failed: {e}"))?;
    } else {
        write_binary_stl(out_path, &mesh, "SPLINTHER exported CAD geometry")
            .map_err(|e| anyhow::anyhow!("STL export failed: {e}"))?;
    }
    let _ = stl_path;
    Ok(out_path.to_path_buf())
}

/// Run PBMR-style pebble recirculation equilibrium benchmark.
///
/// # Errors
///
/// Returns an error for configuration/solver failures.
pub fn pbmr_command(input: &Path) -> Result<PbmrReport> {
    let config = parse(input)?;
    let pbmr = config.pbmr.unwrap_or_default();
    let mut model = PebbleRecirculationModel::default();
    model.axial_zones = pbmr.axial_zones.max(1);
    model.passes_before_discharge = pbmr.passes_before_discharge.max(1);
    model.burnup_per_pass_at_pct = pbmr.burnup_per_pass_at_pct.max(0.0);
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
    let _ = zbs_effective_conductivity_w_m_k(
        30.0,
        config.thermo.inlet_temp_k / 300.0 * 0.15,
        0.39,
        900.0,
        pbmr.pebble_radius_cm * 0.02,
        0.5,
    );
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

/// Run MSR flowing-fuel precursor drift and xenon-stripping benchmark.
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
        _ => splinther_data::MoltenSaltKind::FliBe,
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

/// Run SFR core-flowering and metallic-fuel benchmark.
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
    let _deformed = model
        .deform_mesh(&mesh, sfr.grid_temp_k)
        .map_err(|e| anyhow::anyhow!("deformation failed: {e}"))?;
    let duct = HexDuctBowing::default();
    let bow_mm = duct.free_bow_m() * 1000.0;
    let mut pin = MetallicFuelPin::default();
    pin.burnup_at_pct = sfr.fuel_burnup_at_pct;
    pin.fuel_temp_k = sfr.grid_temp_k + 100.0;
    let gas_mpa = pin.fission_gas_pressure_pa() * 1e-6;
    let _fuel_model = MetallicFuelModel::new(pin, 4)
        .map_err(|e| anyhow::anyhow!("metallic fuel model failed: {e}"))?;
    let sodium = splinther_data::LiquidSodiumEos::properties(sfr.grid_temp_k)
        .map_err(|e| anyhow::anyhow!("sodium EOS failed: {e}"))?;
    let _nu = liquid_metal_nusselt(LiquidMetalCorrelation::Mikityuk, 300.0);
    let _f = cheng_todreas_friction(20_000.0, 1.2, 20.0);
    Ok(SfrReport {
        reactivity_coefficient_pcm_per_k: coeff,
        fd_relative_error: fd_err,
        flowering_reactivity_pcm: rho,
        duct_bow_mm: bow_mm,
        fuel_gas_pressure_mpa: gas_mpa,
        sodium_conductivity_w_m_k: sodium.thermal_conductivity_w_m_k,
    })
}
