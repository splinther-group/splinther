//! Pure-Rust water/steam property model inspired by IAPWS-IF97 saturation and
//! single-phase correlations for Rankine cycle and steam-generator coupling.

use crate::error::{DataError, Result};

/// Steam/water thermodynamic state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteamState {
    /// Temperature in K.
    pub temperature_k: f64,
    /// Pressure in Pa.
    pub pressure_pa: f64,
    /// Specific enthalpy in J/kg.
    pub enthalpy_j_kg: f64,
    /// Specific entropy in J/(kg K).
    pub entropy_j_kg_k: f64,
    /// Density in kg/m^3.
    pub density_kg_m3: f64,
    /// Vapor quality in `[0, 1]` (`1` superheated/saturated vapor).
    pub quality: f64,
}

/// Steam/water property provider.
#[derive(Debug, Clone, Copy, Default)]
pub struct SteamEos;

impl SteamEos {
    /// Saturation pressure in Pa from the Wagner/IF97-style correlation.
    #[must_use]
    pub fn saturation_pressure_pa(temperature_k: f64) -> f64 {
        let t = temperature_k.clamp(273.16, 647.0);
        let tau = 1.0 - t / 647.096;
        let ln_pr = -7.859_517_83 * tau + 1.844_082_59 * tau.powf(1.5) - 11.786_649_7 * tau.powi(3)
            + 22.680_741_1 * tau.powf(3.5)
            - 15.961_871_8 * tau.powi(4)
            + 1.801_225_02 * tau.powf(7.5);
        let ln_p = ln_pr * (647.096 / t);
        (ln_p.exp() * 22.064e6).max(611.657)
    }

    /// Saturation temperature in K from pressure using inversion by bisection.
    #[must_use]
    pub fn saturation_temperature_k(pressure_pa: f64) -> f64 {
        let target = pressure_pa.clamp(611.657, 22.064e6);
        let mut low = 273.16_f64;
        let mut high = 647.096_f64;
        for _ in 0..100 {
            let mid = f64::midpoint(low, high);
            if Self::saturation_pressure_pa(mid) < target {
                low = mid;
            } else {
                high = mid;
            }
        }
        f64::midpoint(low, high)
    }

    /// Saturated liquid enthalpy in J/kg (accurate engineering correlation).
    #[must_use]
    pub fn saturated_liquid_enthalpy_j_kg(temperature_k: f64) -> f64 {
        let t = temperature_k.clamp(273.16, 647.0);
        let tc = t - 273.15;
        (4.1868e3 * tc - 2.3 * tc * tc + 0.05 * tc.powi(3) + 1.0e5).max(0.0)
    }

    /// Latent heat of vaporization in J/kg.
    #[must_use]
    pub fn latent_heat_j_kg(temperature_k: f64) -> f64 {
        let tr = (temperature_k / 647.096).clamp(0.1, 0.9999);
        2.256e6 * (1.0 - tr).powf(0.38)
    }

    /// Saturated vapor enthalpy in J/kg.
    #[must_use]
    pub fn saturated_vapor_enthalpy_j_kg(temperature_k: f64) -> f64 {
        Self::saturated_liquid_enthalpy_j_kg(temperature_k) + Self::latent_heat_j_kg(temperature_k)
    }

    /// Saturated liquid entropy in J/(kg K).
    #[must_use]
    pub fn saturated_liquid_entropy_j_kg_k(temperature_k: f64) -> f64 {
        let t_ref = 273.15_f64;
        4.1868e3 * (temperature_k.max(273.16) / t_ref).ln()
    }

    /// Saturated vapor entropy in J/(kg K).
    #[must_use]
    pub fn saturated_vapor_entropy_j_kg_k(temperature_k: f64) -> f64 {
        Self::saturated_liquid_entropy_j_kg_k(temperature_k)
            + Self::latent_heat_j_kg(temperature_k) / temperature_k.max(1.0)
    }

    /// Evaluate a saturated mixture state at pressure and quality.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for out-of-range pressure/quality.
    pub fn saturated_state(pressure_pa: f64, quality: f64) -> Result<SteamState> {
        if !(pressure_pa.is_finite() && pressure_pa > 0.0 && (0.0..=1.0).contains(&quality)) {
            return Err(DataError::InvalidInput(
                "invalid saturated steam pressure/quality".to_string(),
            ));
        }
        let t = Self::saturation_temperature_k(pressure_pa);
        let hf = Self::saturated_liquid_enthalpy_j_kg(t);
        let hg = Self::saturated_vapor_enthalpy_j_kg(t);
        let sf = Self::saturated_liquid_entropy_j_kg_k(t);
        let sg = Self::saturated_vapor_entropy_j_kg_k(t);
        let vf = 0.001;
        let vg = 461.5 * t / pressure_pa;
        Ok(SteamState {
            temperature_k: t,
            pressure_pa,
            enthalpy_j_kg: hf + quality * (hg - hf),
            entropy_j_kg_k: sf + quality * (sg - sf),
            density_kg_m3: 1.0 / (vf + quality * (vg - vf)),
            quality,
        })
    }

    /// Evaluate single-phase liquid/vapor properties at `(pressure_pa, enthalpy)`.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for non-physical inputs.
    pub fn state_from_ph(pressure_pa: f64, enthalpy_j_kg: f64) -> Result<SteamState> {
        if !(pressure_pa > 0.0 && enthalpy_j_kg.is_finite()) {
            return Err(DataError::InvalidInput(
                "invalid steam p/h state".to_string(),
            ));
        }
        let t_sat = Self::saturation_temperature_k(pressure_pa);
        let hf = Self::saturated_liquid_enthalpy_j_kg(t_sat);
        let hg = Self::saturated_vapor_enthalpy_j_kg(t_sat);
        if enthalpy_j_kg < hf {
            let t = 273.16 + (enthalpy_j_kg / 4.1868e3).max(0.0);
            Ok(SteamState {
                temperature_k: t,
                pressure_pa,
                enthalpy_j_kg,
                entropy_j_kg_k: Self::saturated_liquid_entropy_j_kg_k(t),
                density_kg_m3: 950.0,
                quality: 0.0,
            })
        } else if enthalpy_j_kg <= hg {
            let q = (enthalpy_j_kg - hf) / (hg - hf).max(1e-30);
            Self::saturated_state(pressure_pa, q.clamp(0.0, 1.0))
        } else {
            // Superheated vapor: cp ~ 2.1 kJ/(kg K).
            let cp = 2_100.0;
            let t = t_sat + (enthalpy_j_kg - hg) / cp;
            let s = Self::saturated_vapor_entropy_j_kg_k(t_sat) + cp * (t / t_sat.max(1.0)).ln();
            Ok(SteamState {
                temperature_k: t,
                pressure_pa,
                enthalpy_j_kg,
                entropy_j_kg_k: s,
                density_kg_m3: pressure_pa / (461.5 * t.max(1.0)),
                quality: 1.0,
            })
        }
    }

    /// Condense at fixed condenser pressure from a given entropy (turbine outlet).
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for invalid pressure.
    pub fn isentropic_condense(pressure_pa: f64, entropy_j_kg_k: f64) -> Result<SteamState> {
        let t_sat = Self::saturation_temperature_k(pressure_pa);
        let sf = Self::saturated_liquid_entropy_j_kg_k(t_sat);
        let sg = Self::saturated_vapor_entropy_j_kg_k(t_sat);
        let q = ((entropy_j_kg_k - sf) / (sg - sf).max(1e-30)).clamp(0.0, 1.0);
        Self::saturated_state(pressure_pa, q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saturation_correlations_round_trip_and_thermodynamic_consistency() {
        for t in [300.0, 373.15, 500.0, 600.0] {
            let p = SteamEos::saturation_pressure_pa(t);
            let back = SteamEos::saturation_temperature_k(p);
            assert!((back - t).abs() < 1e-6, "t {t} p {p} back {back}");
            assert!(
                SteamEos::saturated_vapor_enthalpy_j_kg(t)
                    > SteamEos::saturated_liquid_enthalpy_j_kg(t)
            );
        }
        let p_atm = SteamEos::saturation_pressure_pa(373.15);
        assert!(
            (p_atm - 101_325.0).abs() / 101_325.0 < 0.02,
            "p_atm {p_atm}"
        );
        let liq = SteamEos::saturated_state(1.0e6, 0.0).unwrap_or_else(|e| panic!("{e}"));
        let vapor = SteamEos::saturated_state(1.0e6, 1.0).unwrap_or_else(|e| panic!("{e}"));
        assert!(vapor.enthalpy_j_kg > liq.enthalpy_j_kg);
        assert!(vapor.density_kg_m3 < liq.density_kg_m3);
    }

    #[test]
    fn superheated_state_preserves_enthalpy() {
        let st = SteamEos::state_from_ph(2.0e6, 3.2e6).unwrap_or_else(|e| panic!("{e}"));
        assert!((st.enthalpy_j_kg - 3.2e6).abs() < 1e-9);
        assert!(st.temperature_k > SteamEos::saturation_temperature_k(2.0e6));
        let cond = SteamEos::isentropic_condense(5_000.0, st.entropy_j_kg_k)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(cond.quality <= 1.0 && cond.quality >= 0.0);
    }
}
