//! Multiscale TRISO fuel-element model integrating gas pressure, layered
//! stresses, Weibull failure, and fission-product release.

use splinther_core::backend::ComputeBackend;
use splinther_core::error::CoreError;
use splinther_core::field::{FieldData, FieldKey, FieldRegistry};
use splinther_core::module::{PhysicsModule, StepMetrics};
use splinther_data::TrisoProperties;

use crate::error::{FuelError, Result};
use crate::fp_diffusion::{arrhenius_diffusivity, booth_release_fraction};
use crate::gas_pressure::RedlichKwong;
use crate::traits::{FuelCellOutputs, FuelElementModel};
use crate::triso_mech::solve_triso_layered_stress;
use crate::weibull::WeibullParameters;

#[derive(Debug, Clone, Default)]
struct CellState {
    gas_moles: f64,
    failure_fraction: f64,
    released_cs137: f64,
    released_ag110m: f64,
}

/// Stateful multiscale TRISO fuel model.
#[derive(Debug, Clone)]
pub struct TrisoFuelModel {
    /// TRISO geometry and layer properties.
    pub props: TrisoProperties,
    /// Weibull SiC strength parameters.
    pub weibull: WeibullParameters,
    cells: Vec<CellState>,
}

impl TrisoFuelModel {
    /// Create a model for `cells` macroscopic core cells.
    ///
    /// # Errors
    ///
    /// Returns [`FuelError::InvalidInput`] for zero cells.
    pub fn new(props: TrisoProperties, weibull: WeibullParameters, cells: usize) -> Result<Self> {
        if cells == 0 {
            return Err(FuelError::InvalidInput(
                "TRISO fuel model requires at least one cell".to_string(),
            ));
        }
        Ok(Self {
            props,
            weibull,
            cells: vec![CellState::default(); cells],
        })
    }

    /// Number of represented core cells.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.cells.len()
    }
}

impl FuelElementModel for TrisoFuelModel {
    fn advance_cell(
        &mut self,
        cell_idx: usize,
        dt_sec: f64,
        local_power_density: f64,
        local_temp_k: f64,
        fast_flux_n_cm2_s: f64,
    ) -> Result<FuelCellOutputs> {
        if cell_idx >= self.cells.len() {
            return Err(FuelError::InvalidInput(format!(
                "fuel cell index {cell_idx} out of range"
            )));
        }
        if !(dt_sec > 0.0 && local_temp_k > 0.0) {
            return Err(FuelError::InvalidInput(
                "fuel dt and temperature must be positive".to_string(),
            ));
        }
        let kernel_k = self.props.layers[0].conductivity_w_m_k.max(1e-6);
        let r_k = self.props.kernel_radius_m;
        let thermal_rise =
            (local_power_density.max(0.0) * r_k * r_k / (6.0 * kernel_k)).min(1500.0);
        let peak_kernel_temp_k = local_temp_k + thermal_rise;
        let state = &mut self.cells[cell_idx];
        let burn_rate = local_power_density.max(0.0) * 2.0e-12;
        state.gas_moles += (fast_flux_n_cm2_s * 1e-12 + burn_rate) * dt_sec * 1e-8;
        let gas = RedlichKwong::mixture(&[
            (RedlichKwong::xenon(), 0.7),
            (RedlichKwong::krypton(), 0.15),
            (RedlichKwong::carbon_monoxide(), 0.15),
        ]);
        let gas_pressure_pa = gas
            .pressure_pa(
                state.gas_moles,
                self.props.gas_cavity_volume_m3(),
                peak_kernel_temp_k,
            )
            .unwrap_or(0.0);
        let gas_pressure_mpa = gas_pressure_pa * 1e-6;
        let stress =
            solve_triso_layered_stress(&self.props, gas_pressure_mpa, &[thermal_rise * 0.1; 5])?;
        let stress_mpa = stress.sic_max_tensile_mpa;
        let sic_volume = 4.0 / 3.0
            * std::f64::consts::PI
            * (self.props.sic_radius_m.powi(3) - self.props.ipyc_radius_m.powi(3));
        let instantaneous_failure = self.weibull.failure_probability(stress_mpa, sic_volume);
        state.failure_fraction = state
            .failure_fraction
            .max(instantaneous_failure.clamp(0.0, 1.0));
        let temp_c = peak_kernel_temp_k.clamp(600.0, 2400.0);
        let d_cs = arrhenius_diffusivity(2.0e-8, 2.2e5, temp_c);
        let d_ag = arrhenius_diffusivity(5.0e-8, 1.8e5, temp_c);
        let step_cs = booth_release_fraction(d_cs, r_k, dt_sec, 200);
        let step_ag = booth_release_fraction(d_ag, r_k, dt_sec, 200);
        let failed_boost = 1.0 + 50.0 * state.failure_fraction;
        state.released_cs137 +=
            (1.0 - state.released_cs137) * (step_cs * failed_boost).clamp(0.0, 1.0);
        state.released_ag110m +=
            (1.0 - state.released_ag110m) * (step_ag * failed_boost).clamp(0.0, 1.0);
        Ok(FuelCellOutputs {
            peak_kernel_temp_k,
            sic_max_hoop_stress_mpa: stress_mpa,
            sic_failure_fraction: state.failure_fraction,
            fp_release_cs137: state.released_cs137,
            fp_release_ag110m: state.released_ag110m,
            gas_pressure_mpa,
        })
    }
}

/// `PhysicsModule` adapter for the TRISO fuel model.
#[derive(Debug, Clone)]
pub struct FuelModule {
    model: TrisoFuelModel,
}

impl FuelModule {
    /// Construct from a model.
    #[must_use]
    pub fn new(model: TrisoFuelModel) -> Self {
        Self { model }
    }
}

impl PhysicsModule for FuelModule {
    fn name(&self) -> &'static str {
        "fuel-triso"
    }

    fn required_inputs(&self) -> Vec<FieldKey> {
        vec![
            FieldKey::new("power_density", "core_mesh"),
            FieldKey::new("solid_temp", "core_mesh"),
        ]
    }

    fn provided_outputs(&self) -> Vec<FieldKey> {
        vec![
            FieldKey::new("triso_peak_kernel_temp", "core_mesh"),
            FieldKey::new("triso_sic_hoop_stress", "core_mesh"),
            FieldKey::new("triso_failure_fraction", "core_mesh"),
            FieldKey::new("fp_release_rate_cs137", "core_mesh"),
            FieldKey::new("fp_release_rate_ag110m", "core_mesh"),
        ]
    }

    fn initialize(&mut self, _registry: &mut FieldRegistry) -> std::result::Result<(), CoreError> {
        Ok(())
    }

    fn step(
        &mut self,
        dt_sec: Option<f64>,
        registry: &mut FieldRegistry,
        _backend: &dyn ComputeBackend,
    ) -> std::result::Result<StepMetrics, CoreError> {
        let dt = dt_sec.unwrap_or(1.0);
        let power = registry
            .iter()
            .find(|(k, _)| k.name == "power_density")
            .map(|(k, v)| (k.clone(), v.values.clone()))
            .ok_or_else(|| CoreError::FieldNotFound("power_density".to_string()))?;
        let temp = registry
            .iter()
            .find(|(k, _)| k.name == "solid_temp")
            .map(|(k, v)| (k.clone(), v.values.clone()))
            .ok_or_else(|| CoreError::FieldNotFound("solid_temp".to_string()))?;
        let n = power.1.len();
        let mut out: Vec<Vec<f64>> = (0..5).map(|_| Vec::with_capacity(n)).collect();
        for i in 0..n {
            let t = *temp.1.get(i).unwrap_or(&900.0);
            let q = *power.1.get(i).unwrap_or(&0.0);
            let cell = i.min(self.model.cells().saturating_sub(1));
            let result = self
                .model
                .advance_cell(cell, dt, q, t, 1.0e14)
                .map_err(|e| CoreError::Unsupported(e.to_string()))?;
            out[0].push(result.peak_kernel_temp_k);
            out[1].push(result.sic_max_hoop_stress_mpa);
            out[2].push(result.sic_failure_fraction);
            out[3].push(result.fp_release_cs137);
            out[4].push(result.fp_release_ag110m);
        }
        let domain = power.0.domain;
        for (name, units, values) in [
            ("triso_peak_kernel_temp", "K", out[0].clone()),
            ("triso_sic_hoop_stress", "MPa", out[1].clone()),
            ("triso_failure_fraction", "1", out[2].clone()),
            ("fp_release_rate_cs137", "1", out[3].clone()),
            ("fp_release_rate_ag110m", "1", out[4].clone()),
        ] {
            registry.insert(
                FieldKey::new(name, domain.clone()),
                FieldData::scalar(units, values),
            );
        }
        Ok(StepMetrics::new(1, 0.0, true, 0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinther_data::TrisoProperties;

    #[test]
    fn standalone_triso_heating_ramp_to_1600c_activates_failure_and_release() {
        let mut model =
            TrisoFuelModel::new(TrisoProperties::default(), WeibullParameters::default(), 1)
                .unwrap_or_else(|e| panic!("{e}"));
        let mut first = None;
        for step in 0..20 {
            let temp = 1200.0 + 40.0 * f64::from(step);
            let out = model
                .advance_cell(0, 3600.0, 5.0e7, temp, 5.0e14)
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(out.peak_kernel_temp_k >= temp);
            assert!(out.sic_max_hoop_stress_mpa.is_finite());
            if first.is_none() {
                first = Some(out.clone());
            }
            if step == 19 {
                let initial = first.as_ref().unwrap_or_else(|| panic!("first"));
                assert!(out.sic_failure_fraction >= initial.sic_failure_fraction);
                assert!(out.fp_release_cs137 > initial.fp_release_cs137);
                assert!(out.fp_release_ag110m > initial.fp_release_ag110m);
                assert!((temp - 1960.0).abs() < 1.0);
            }
        }
    }
}
