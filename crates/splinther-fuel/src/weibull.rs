//! Weibull stress-volume SiC failure probability model.

use serde::{Deserialize, Serialize};

/// Weibull parameters for TRISO SiC layer fracture.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WeibullParameters {
    /// Weibull modulus `m` (dimensionless).
    pub modulus: f64,
    /// Characteristic strength $\sigma_0$ in MPa at reference volume $V_0$.
    pub strength_mpa: f64,
    /// Reference stressed volume $V_0$ in m^3.
    pub reference_volume_m3: f64,
}

impl Default for WeibullParameters {
    fn default() -> Self {
        Self {
            modulus: 7.5,
            strength_mpa: 350.0,
            reference_volume_m3: 1.0e-12,
        }
    }
}

impl WeibullParameters {
    /// Failure probability for a uniformly stressed volume:
    /// $P_f = 1 - \exp(-V/V_0 (\max(\sigma,0)/\sigma_0)^m)$.
    #[must_use]
    pub fn failure_probability(&self, tensile_stress_mpa: f64, stressed_volume_m3: f64) -> f64 {
        if tensile_stress_mpa <= 0.0 || stressed_volume_m3 <= 0.0 {
            return 0.0;
        }
        let m = self.modulus.max(1e-6);
        let ratio = tensile_stress_mpa / self.strength_mpa.max(1e-12);
        let exponent = (stressed_volume_m3 / self.reference_volume_m3.max(1e-30)) * ratio.powf(m);
        1.0 - (-exponent).exp()
    }

    /// Failure probability using a discretized hoop-stress profile over
    /// spherical shell annuli `(radius_m, sigma_mpa)` integrated by shell volume.
    #[must_use]
    pub fn failure_probability_from_profile(
        &self,
        profile: &[(f64, f64)],
        inner_radius_m: f64,
    ) -> f64 {
        if profile.is_empty() || self.modulus <= 0.0 {
            return 0.0;
        }
        let mut r_prev = inner_radius_m.max(0.0);
        let mut exponent = 0.0;
        for &(r, stress) in profile {
            if r <= r_prev || stress <= 0.0 {
                r_prev = r_prev.max(r);
                continue;
            }
            let shell_volume = 4.0 / 3.0 * std::f64::consts::PI * (r.powi(3) - r_prev.powi(3));
            exponent += (shell_volume / self.reference_volume_m3.max(1e-30))
                * (stress / self.strength_mpa.max(1e-12)).powf(self.modulus);
            r_prev = r;
        }
        1.0 - (-exponent).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weibull_probability_monotonic_and_characteristic_point() {
        let w = WeibullParameters::default();
        let p_ref = w.failure_probability(350.0, 1.0e-12);
        assert!((p_ref - (1.0 - (-1.0_f64).exp())).abs() < 1e-12);
        assert_eq!(w.failure_probability(-10.0, 1e-9), 0.0);
        let p_low = w.failure_probability(100.0, 1e-10);
        let p_high = w.failure_probability(300.0, 1e-10);
        assert!(p_high > p_low && p_high <= 1.0);
        let profile = [(2.0e-4, 100.0), (3.0e-4, 200.0), (4.0e-4, 50.0)];
        assert!(w.failure_probability_from_profile(&profile, 1.0e-4) > 0.0);
    }
}
