//! Phase 4 CLI runners: `plant` and `shielding`.

use std::path::Path;

use anyhow::{Context, Result};
use splinther_core::config::ReactorDefinition;
use splinther_plant::{RankineCycle, RecuperatedBrayton, core_to_grid_load_follow};
use splinther_shielding::{SlabShield, activation_inventory, shutdown_decay_gamma_fraction};

/// Plant CLI report.
#[derive(Debug, Clone)]
pub struct PlantReport {
    /// Selected cycle type.
    pub cycle_type: String,
    /// Thermal efficiency.
    pub efficiency: f64,
    /// Net electric power in W.
    pub net_power_w: f64,
    /// Energy balance residual in W.
    pub energy_balance_w: f64,
    /// Minimum load-follow net power in W.
    pub min_load_power_w: f64,
    /// Maximum load-follow net power in W.
    pub max_load_power_w: f64,
}

/// Shielding CLI report.
#[derive(Debug, Clone)]
pub struct ShieldingReport {
    /// Variance reduction mode.
    pub variance_reduction: String,
    /// Deep-penetration attenuation factor exp(-tau).
    pub attenuation_factor: f64,
    /// Analog relative error at benchmark slab.
    pub analog_relative_error: f64,
    /// Importance-biased relative error.
    pub biased_relative_error: f64,
    /// FOM improvement ratio.
    pub fom_improvement: f64,
    /// Dose rate estimate in mSv/hr for a nominal flux map.
    pub dose_rate_msv_hr: f64,
    /// RPV DPA at 60-year fluence.
    pub rpv_dpa: f64,
}

fn parse(input: &Path) -> Result<ReactorDefinition> {
    let text =
        std::fs::read_to_string(input).with_context(|| format!("reading {}", input.display()))?;
    toml::from_str(&text).context("parsing TOML")
}

/// Run Balance of Plant cycle and load-following verification.
///
/// # Errors
///
/// Returns an error on configuration/cycle failures.
pub fn plant_command(input: &Path) -> Result<PlantReport> {
    let config = parse(input)?;
    let plant = config.plant.clone().unwrap_or_default();
    let thermal_power = config.neutronics.thermal_power_watts.max(1.0);
    if plant.cycle_type == "rankine" {
        let result = RankineCycle::default()
            .evaluate()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        return Ok(PlantReport {
            cycle_type: plant.cycle_type,
            efficiency: result.thermal_efficiency,
            net_power_w: result.net_power_w,
            energy_balance_w: result.energy_balance_w,
            min_load_power_w: result.net_power_w,
            max_load_power_w: result.net_power_w,
        });
    }
    let brayton = RecuperatedBrayton::default();
    let schedule = [(0.0, 1.0), (600.0, 0.5), (1800.0, 1.0), (3600.0, 1.0)];
    let results = core_to_grid_load_follow(&brayton, thermal_power, &schedule)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let base = brayton
        .evaluate(thermal_power, 1.0)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let min_power = results
        .iter()
        .map(|(_, r)| r.net_electric_w)
        .fold(f64::INFINITY, f64::min);
    let max_power = results
        .iter()
        .map(|(_, r)| r.net_electric_w)
        .fold(0.0, f64::max);
    Ok(PlantReport {
        cycle_type: plant.cycle_type,
        efficiency: base.thermal_efficiency,
        net_power_w: base.net_electric_w,
        energy_balance_w: base.energy_balance_w,
        min_load_power_w: min_power,
        max_load_power_w: max_power,
    })
}

/// Run deep-penetration shielding / CADIS variance-reduction verification.
///
/// # Errors
///
/// Returns an error for shielding input/data failures.
pub fn shielding_command(input: &Path) -> Result<ShieldingReport> {
    let config = parse(input)?;
    let shielding = config.shielding.clone().unwrap_or_default();
    let slab = SlabShield::new(6.0, 1.0).map_err(|e| anyhow::anyhow!("{e}"))?;
    let histories = 20_000;
    let analog = slab.analog_transmission(histories, 12345);
    let biased = slab.biased_transmission(histories, 12345, 1.0 - 1.0 / 6.0);
    let fom_ratio = biased.figure_of_merit / analog.figure_of_merit.max(1e-30);
    let deep_tau = 20.0_f64;
    let dose_map = splinther_shielding::DoseMap {
        group_flux: vec![1.0e8, 1.0e7],
        group_energy_mev: vec![0.1, 1.0],
    };
    let dose_rate = dose_map
        .dose_rate_msv_hr()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let damage = splinther_shielding::RpvDamageModel::default();
    let fluence = damage.sixty_year_fluence(1.0e10, 60.0);
    let dpa = damage.dpa(fluence);
    let _activation = activation_inventory(1.0e13, 1.0e7, 0.0);
    let _cool = shutdown_decay_gamma_fraction(86_400.0);
    Ok(ShieldingReport {
        variance_reduction: shielding.variance_reduction,
        attenuation_factor: (-deep_tau).exp(),
        analog_relative_error: analog.relative_error,
        biased_relative_error: biased.relative_error,
        fom_improvement: fom_ratio,
        dose_rate_msv_hr: dose_rate,
        rpv_dpa: dpa,
    })
}
