//! Homogenized dual-temperature porous-media core mode.

use crate::error::{Result, ThermoError};

/// Homogenized porous-media core model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PorousCoreModel {
    /// Volumetric interstitial solid-to-fluid heat transfer coefficient
    /// $h_{sf} a_v$ in W/(m^3 K).
    pub interstitial_h_av_w_m3_k: f64,
}

/// Axial cell-wise porous core result.
#[derive(Debug, Clone, PartialEq)]
pub struct PorousCoreSolution {
    /// Solid (graphite/fuel) cell temperatures in kelvin.
    pub solid_temperature_k: Vec<f64>,
    /// Fluid cell bulk temperatures in kelvin.
    pub fluid_temperature_k: Vec<f64>,
    /// Fluid outlet temperature in kelvin.
    pub fluid_outlet_k: f64,
    /// Total thermal power removed by the fluid in watts.
    pub total_power_w: f64,
}

impl PorousCoreModel {
    /// Construct a porous core model.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoError::InvalidInput`] for non-positive coupling coefficient.
    pub fn new(interstitial_h_av_w_m3_k: f64) -> Result<Self> {
        if !(interstitial_h_av_w_m3_k.is_finite() && interstitial_h_av_w_m3_k > 0.0) {
            return Err(ThermoError::InvalidInput(format!(
                "interstitial h_sf*a_v must be positive, got {interstitial_h_av_w_m3_k}"
            )));
        }
        Ok(Self {
            interstitial_h_av_w_m3_k,
        })
    }

    /// Solve the homogenized porous core with prescribed cell power densities.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoError::InvalidInput`] for mismatched lengths or invalid
    /// mass flow/temperature.
    pub fn solve(
        &self,
        power_density_w_m3: &[f64],
        cell_volumes_m3: &[f64],
        inlet_temperature_k: f64,
        mass_flow_kg_s: f64,
        specific_heat_j_kg_k: f64,
    ) -> Result<PorousCoreSolution> {
        let n = power_density_w_m3.len();
        if n == 0 || cell_volumes_m3.len() != n {
            return Err(ThermoError::InvalidInput(
                "porous power/volume length mismatch or empty".to_string(),
            ));
        }
        if !(mass_flow_kg_s > 0.0 && specific_heat_j_kg_k > 0.0) {
            return Err(ThermoError::InvalidInput(
                "mass flow and specific heat must be positive".to_string(),
            ));
        }
        let capacity = mass_flow_kg_s * specific_heat_j_kg_k;
        let mut t_fluid_in = inlet_temperature_k;
        let mut solid = Vec::with_capacity(n);
        let mut fluid = Vec::with_capacity(n);
        let mut total_power = 0.0;
        for (q, vol_cm3) in power_density_w_m3.iter().zip(cell_volumes_m3) {
            let volume_m3 = *vol_cm3;
            let cell_power = q * volume_m3;
            let t_out = t_fluid_in + cell_power / capacity;
            let t_fluid_avg = f64::midpoint(t_fluid_in, t_out);
            let t_solid = t_fluid_avg + q / self.interstitial_h_av_w_m3_k;
            fluid.push(t_fluid_avg);
            solid.push(t_solid);
            total_power += cell_power;
            t_fluid_in = t_out;
        }
        Ok(PorousCoreSolution {
            solid_temperature_k: solid,
            fluid_temperature_k: fluid,
            fluid_outlet_k: t_fluid_in,
            total_power_w: total_power,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn porous_core_conserves_energy() {
        let model = PorousCoreModel::new(2.0e5).unwrap_or_else(|e| panic!("{e}"));
        let q = vec![1.0e7; 10];
        let volumes = vec![1.0; 10]; // m^3
        let cp = 5193.0;
        let mdot = 10.0;
        let inlet = 600.0;
        let sol = model
            .solve(&q, &volumes, inlet, mdot, cp)
            .unwrap_or_else(|e| panic!("{e}"));
        let expected_power: f64 = q.iter().zip(&volumes).map(|(q, v)| q * v).sum();
        assert!((sol.total_power_w - expected_power).abs() / expected_power < 1e-12);
        let expected_outlet = inlet + expected_power / (mdot * cp);
        assert!((sol.fluid_outlet_k - expected_outlet).abs() < 1e-9);
        assert!(
            sol.solid_temperature_k
                .iter()
                .zip(&sol.fluid_temperature_k)
                .all(|(s, f)| s > f)
        );
    }
}
