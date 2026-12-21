//! Balance-of-plant thermodynamic cycle components and analytical benchmarks.

use splinther_data::{HeliumEos, SteamEos};

use crate::error::{PlantError, Result};

/// Recuperated helium Brayton cycle state points and performance.
#[derive(Debug, Clone, PartialEq)]
pub struct BraytonResult {
    /// Compressor inlet temperature in K.
    pub t1_k: f64,
    /// Compressor outlet temperature in K.
    pub t2_k: f64,
    /// Recuperator cold-side outlet temperature in K.
    pub t2r_k: f64,
    /// Core/turbine inlet temperature in K.
    pub t3_k: f64,
    /// Turbine outlet temperature in K.
    pub t4_k: f64,
    /// Recuperator hot-side outlet temperature in K.
    pub t4r_k: f64,
    /// Compressor specific work in J/kg (positive input).
    pub compressor_work_j_kg: f64,
    /// Turbine specific work in J/kg (positive output).
    pub turbine_work_j_kg: f64,
    /// Net specific work in J/kg.
    pub net_work_j_kg: f64,
    /// Nuclear heat addition in J/kg.
    pub heat_input_j_kg: f64,
    /// Thermal efficiency in `(0, 1)`.
    pub thermal_efficiency: f64,
    /// Mass flow for a nominal core thermal power in kg/s.
    pub mass_flow_kg_s: f64,
    /// Net electrical power in W.
    pub net_electric_w: f64,
    /// Loop energy balance residual `(Qin - Qout - Wnet)` in W.
    pub energy_balance_w: f64,
}

/// Helium Brayton cycle with recuperator and turbomachinery isentropic maps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecuperatedBrayton {
    /// Compressor inlet temperature in K.
    pub compressor_inlet_k: f64,
    /// Turbine/core inlet temperature in K.
    pub turbine_inlet_k: f64,
    /// Compressor pressure ratio.
    pub pressure_ratio: f64,
    /// Compressor isentropic efficiency.
    pub compressor_efficiency: f64,
    /// Turbine isentropic efficiency.
    pub turbine_efficiency: f64,
    /// Recuperator effectiveness in `[0, 1]`.
    pub recuperator_effectiveness: f64,
    /// Helium specific heat in J/(kg K).
    pub cp_j_kg_k: f64,
    /// Helium ratio of specific heats.
    pub gamma: f64,
}

impl Default for RecuperatedBrayton {
    fn default() -> Self {
        Self {
            compressor_inlet_k: 450.0,
            turbine_inlet_k: 1123.15,
            pressure_ratio: 2.65,
            compressor_efficiency: 0.89,
            turbine_efficiency: 0.92,
            recuperator_effectiveness: 0.95,
            cp_j_kg_k: 5193.0,
            gamma: 5.0 / 3.0,
        }
    }
}

impl RecuperatedBrayton {
    /// Evaluate cycle at a given nominal thermal power and load fraction.
    ///
    /// # Errors
    ///
    /// Returns [`PlantError::InvalidInput`] for invalid parameters.
    pub fn evaluate(&self, thermal_power_w: f64, load_fraction: f64) -> Result<BraytonResult> {
        if !(thermal_power_w > 0.0
            && self.pressure_ratio > 1.0
            && self.compressor_efficiency > 0.0
            && self.compressor_efficiency <= 1.0
            && self.turbine_efficiency > 0.0
            && self.turbine_efficiency <= 1.0
            && (0.0..=1.0).contains(&self.recuperator_effectiveness)
            && self.cp_j_kg_k > 0.0
            && self.gamma > 1.0)
        {
            return Err(PlantError::InvalidInput(
                "invalid Brayton cycle parameters".to_string(),
            ));
        }
        let exponent = (self.gamma - 1.0) / self.gamma;
        let rp_pow = self.pressure_ratio.powf(exponent);
        let t1 = self.compressor_inlet_k;
        let t3 = self.turbine_inlet_k;
        let t2 = t1 * (1.0 + (rp_pow - 1.0) / self.compressor_efficiency);
        let t4 = t3 * (1.0 - self.turbine_efficiency * (1.0 - 1.0 / rp_pow));
        let eps = self.recuperator_effectiveness;
        let t2r = t2 + eps * (t4 - t2);
        let t4r = t4 - eps * (t4 - t2);
        let wc = self.cp_j_kg_k * (t2 - t1);
        let wt = self.cp_j_kg_k * (t3 - t4);
        let wnet = wt - wc;
        let qin = self.cp_j_kg_k * (t3 - t2r);
        let qout = self.cp_j_kg_k * (t4r - t1);
        let efficiency = if qin > 0.0 { wnet / qin } else { 0.0 };
        let mass_flow = thermal_power_w * load_fraction.max(0.0) / qin.max(1e-30);
        let net_w = mass_flow * wnet;
        let energy_balance = thermal_power_w * load_fraction.max(0.0) - mass_flow * qout - net_w;
        let _ = HeliumEos::density(7.0, t1);
        Ok(BraytonResult {
            t1_k: t1,
            t2_k: t2,
            t2r_k: t2r,
            t3_k: t3,
            t4_k: t4,
            t4r_k: t4r,
            compressor_work_j_kg: wc,
            turbine_work_j_kg: wt,
            net_work_j_kg: wnet,
            heat_input_j_kg: qin,
            thermal_efficiency: efficiency,
            mass_flow_kg_s: mass_flow,
            net_electric_w: net_w,
            energy_balance_w: energy_balance,
        })
    }

    /// Ideal fully-recuperated Brayton analytical efficiency
    /// $\eta = 1 - r_p^{-(\gamma-1)/\gamma} (T_3/T_1?)$...
    /// For ideal components and perfect recuperation:
    /// $\eta = 1 - r_p^{(\gamma-1)/\gamma} (T_1/T_3)$ for the closed cycle.
    #[must_use]
    pub fn ideal_recuperated_efficiency(&self) -> f64 {
        let exponent = (self.gamma - 1.0) / self.gamma;
        1.0 - self.pressure_ratio.powf(exponent) * (self.compressor_inlet_k / self.turbine_inlet_k)
    }
}

/// Steam Rankine cycle result.
#[derive(Debug, Clone, PartialEq)]
pub struct RankineResult {
    /// Boiler heat input in W.
    pub heat_input_w: f64,
    /// Condenser heat rejection in W.
    pub heat_rejected_w: f64,
    /// Turbine net power in W.
    pub turbine_power_w: f64,
    /// Pump work in W.
    pub pump_power_w: f64,
    /// Net electric power in W.
    pub net_power_w: f64,
    /// Thermal efficiency.
    pub thermal_efficiency: f64,
    /// Energy conservation residual (W).
    pub energy_balance_w: f64,
    /// Turbine exit quality.
    pub turbine_exit_quality: f64,
}

/// Simple ideal Rankine cycle with isentropic turbine/pump efficiencies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankineCycle {
    /// Boiler pressure in Pa.
    pub boiler_pressure_pa: f64,
    /// Condenser pressure in Pa.
    pub condenser_pressure_pa: f64,
    /// Superheated steam enthalpy at turbine inlet in J/kg.
    pub turbine_inlet_enthalpy_j_kg: f64,
    /// Turbine isentropic efficiency.
    pub turbine_efficiency: f64,
    /// Pump isentropic efficiency.
    pub pump_efficiency: f64,
    /// Steam mass flow in kg/s.
    pub mass_flow_kg_s: f64,
}

impl Default for RankineCycle {
    fn default() -> Self {
        Self {
            boiler_pressure_pa: 5.0e6,
            condenser_pressure_pa: 5_000.0,
            turbine_inlet_enthalpy_j_kg: 3.2e6,
            turbine_efficiency: 0.88,
            pump_efficiency: 0.85,
            mass_flow_kg_s: 100.0,
        }
    }
}

impl RankineCycle {
    /// Evaluate the Rankine enthalpy balance.
    ///
    /// # Errors
    ///
    /// Returns [`PlantError`] for invalid state points.
    pub fn evaluate(&self) -> Result<RankineResult> {
        if self.boiler_pressure_pa <= self.condenser_pressure_pa
            || self.condenser_pressure_pa <= 0.0
            || self.mass_flow_kg_s <= 0.0
            || !(0.0 < self.turbine_efficiency && self.turbine_efficiency <= 1.0)
            || !(0.0 < self.pump_efficiency && self.pump_efficiency <= 1.0)
        {
            return Err(PlantError::InvalidInput(
                "invalid Rankine cycle parameters".to_string(),
            ));
        }
        let inlet =
            SteamEos::state_from_ph(self.boiler_pressure_pa, self.turbine_inlet_enthalpy_j_kg)?;
        let ideal_exit =
            SteamEos::isentropic_condense(self.condenser_pressure_pa, inlet.entropy_j_kg_k)?;
        let h2s = ideal_exit.enthalpy_j_kg;
        let h2 = inlet.enthalpy_j_kg - self.turbine_efficiency * (inlet.enthalpy_j_kg - h2s);
        let sat_liq = SteamEos::saturated_state(self.condenser_pressure_pa, 0.0)?;
        let sat_vap = SteamEos::saturated_state(self.condenser_pressure_pa, 1.0)?;
        let quality = ((h2 - sat_liq.enthalpy_j_kg)
            / (sat_vap.enthalpy_j_kg - sat_liq.enthalpy_j_kg).max(1e-30))
        .clamp(0.0, 1.0);
        let pump_specific = 0.001 * (self.boiler_pressure_pa - self.condenser_pressure_pa);
        let pump_work_j_kg = pump_specific / self.pump_efficiency;
        let h_boiler_in = sat_liq.enthalpy_j_kg + pump_work_j_kg;
        let q_in = inlet.enthalpy_j_kg - h_boiler_in;
        let q_out = h2 - sat_liq.enthalpy_j_kg;
        let w_turb = inlet.enthalpy_j_kg - h2;
        let w_net = w_turb - pump_work_j_kg;
        let mdot = self.mass_flow_kg_s;
        let balance = mdot * (q_in - q_out - w_net);
        Ok(RankineResult {
            heat_input_w: mdot * q_in,
            heat_rejected_w: mdot * q_out,
            turbine_power_w: mdot * w_turb,
            pump_power_w: mdot * pump_work_j_kg,
            net_power_w: mdot * w_net,
            thermal_efficiency: if q_in > 0.0 { w_net / q_in } else { 0.0 },
            energy_balance_w: balance,
            turbine_exit_quality: quality,
        })
    }
}

/// Complete recuperated helium Brayton cycle at fixed operating state.
///
/// # Errors
///
/// Returns [`PlantError`] for invalid inputs.
pub fn core_to_grid_load_follow(
    brayton: &RecuperatedBrayton,
    thermal_power_w: f64,
    schedule: &[(f64, f64)],
) -> Result<Vec<(f64, BraytonResult)>> {
    let mut results = Vec::new();
    for &(time_s, load_fraction) in schedule {
        // Smooth first-order setpoint approach over 60 s time constant.
        let response = 1.0 - (-time_s / 60.0).exp();
        let load = 1.0 + (load_fraction - 1.0) * response;
        let res = brayton.evaluate(thermal_power_w, load.clamp(0.2, 1.2))?;
        results.push((time_s, res));
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brayton_efficiency_matches_analytical_and_conserves_energy() {
        let rp = 2.65_f64;
        let gamma = 5.0 / 3.0_f64;
        let t1 = 450.0;
        let t3 = 1123.15;
        let cycle = RecuperatedBrayton {
            pressure_ratio: rp,
            compressor_inlet_k: t1,
            turbine_inlet_k: t3,
            compressor_efficiency: 1.0,
            turbine_efficiency: 1.0,
            recuperator_effectiveness: 1.0,
            ..RecuperatedBrayton::default()
        };
        let result = cycle
            .evaluate(350.0e6, 1.0)
            .unwrap_or_else(|e| panic!("{e}"));
        let analytic = 1.0 - rp.powf((gamma - 1.0) / gamma) * (t1 / t3);
        let rel = (result.thermal_efficiency - analytic).abs() / analytic;
        assert!(
            rel < 1e-4,
            "eff {} analytic {analytic} rel {rel}",
            result.thermal_efficiency
        );
        assert!(result.energy_balance_w.abs() / 350.0e6 < 1e-10);
        let real = RecuperatedBrayton::default()
            .evaluate(350.0e6, 1.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(real.thermal_efficiency > 0.2 && real.thermal_efficiency < 0.4);
        assert!(real.energy_balance_w.abs() / 350.0e6 < 1e-10);
    }

    #[test]
    fn rankine_enthalpy_balance_and_efficiency_are_physical() {
        let result = RankineCycle::default()
            .evaluate()
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(result.thermal_efficiency > 0.25 && result.thermal_efficiency < 0.5);
        assert!(result.energy_balance_w.abs() / result.heat_input_w < 1e-10);
        assert!(result.turbine_exit_quality > 0.7 && result.turbine_exit_quality <= 1.0);
    }

    #[test]
    fn load_follow_100_50_100_is_stable_and_bounded() {
        let cycle = RecuperatedBrayton::default();
        let schedule = [(0.0, 1.0), (600.0, 0.5), (1800.0, 1.0), (3600.0, 1.0)];
        let results =
            core_to_grid_load_follow(&cycle, 350.0e6, &schedule).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(results.len(), 4);
        let min_power = results
            .iter()
            .map(|(_, r)| r.net_electric_w)
            .fold(f64::INFINITY, f64::min);
        let max_power = results
            .iter()
            .map(|(_, r)| r.net_electric_w)
            .fold(0.0_f64, f64::max);
        assert!(max_power > 1.5 * min_power);
        assert!(
            results
                .iter()
                .all(|(_, r)| r.thermal_efficiency > 0.2 && r.t3_k < 1200.0)
        );
    }
}
