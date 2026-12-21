//! Nuclear-grade graphite thermal properties and homogenized compact
//! effective-conductivity correlations.

use serde::{Deserialize, Serialize};

/// Homogenized graphite grade / temperature-property curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GraphiteProperties {
    /// Reference conductivity at 300 K in W/(m K).
    pub k_reference_w_m_k: f64,
    /// Conductivity temperature attenuation coefficient in 1/K.
    pub k_temperature_coefficient: f64,
    /// Reference specific heat at 300 K in J/(kg K).
    pub cp_reference_j_kg_k: f64,
    /// Specific-heat slope in J/(kg K^2).
    pub cp_slope_j_kg_k2: f64,
}

impl Default for GraphiteProperties {
    fn default() -> Self {
        // Representative IG-110 / H-451 response over HTGR operating range.
        Self {
            k_reference_w_m_k: 120.0,
            k_temperature_coefficient: 5.2e-4,
            cp_reference_j_kg_k: 710.0,
            cp_slope_j_kg_k2: 1.05,
        }
    }
}

impl GraphiteProperties {
    /// Construct a graphite property curve.
    #[must_use]
    pub const fn new(
        k_reference_w_m_k: f64,
        k_temperature_coefficient: f64,
        cp_reference_j_kg_k: f64,
        cp_slope_j_kg_k2: f64,
    ) -> Self {
        Self {
            k_reference_w_m_k,
            k_temperature_coefficient,
            cp_reference_j_kg_k,
            cp_slope_j_kg_k2,
        }
    }

    /// Temperature-dependent thermal conductivity $k(T)$ in W/(m K).
    ///
    /// Uses the physically motivated smooth attenuation
    /// $k(T) = k_{300} / (1 + c (T - 300))$ clamped at low temperature.
    #[must_use]
    pub fn conductivity(&self, temperature_k: f64) -> f64 {
        let t = temperature_k.max(1.0);
        let denominator = (1.0 + self.k_temperature_coefficient * (t - 300.0)).max(0.05);
        self.k_reference_w_m_k / denominator
    }

    /// Temperature-dependent specific heat $c_p(T)$ in J/(kg K).
    #[must_use]
    pub fn specific_heat(&self, temperature_k: f64) -> f64 {
        let t = temperature_k.max(1.0);
        (self.cp_reference_j_kg_k + self.cp_slope_j_kg_k2 * (t - 300.0)).max(1.0)
    }
}

/// Default graphite conductivity correlation $k(T)$ in W/(m K).
#[must_use]
pub fn graphite_conductivity(temperature_k: f64) -> f64 {
    GraphiteProperties::default().conductivity(temperature_k)
}

/// Default graphite specific heat $c_p(T)$ in J/(kg K).
#[must_use]
pub fn graphite_specific_heat(temperature_k: f64) -> f64 {
    GraphiteProperties::default().specific_heat(temperature_k)
}

/// Maxwell-Eucken homogenized effective conductivity of a matrix containing
/// spherical fuel/TRISO particles at packing fraction `packing_fraction`.
///
/// For a two-phase composite with continuous matrix conductivity $k_m$ and
/// dispersed phase $k_p$:
/// $$k_{\text{eff}} = k_m
/// \frac{k_p + 2 k_m + 2 f (k_p - k_m)}
///      {k_p + 2 k_m - f (k_p - k_m)}.$$
///
/// `packing_fraction` is clamped to `[0, 1)` for robustness during unconverged
/// Picard iterations.
#[must_use]
pub fn compact_effective_conductivity(
    k_matrix_w_m_k: f64,
    k_particle_w_m_k: f64,
    packing_fraction: f64,
) -> f64 {
    let f = packing_fraction.clamp(0.0, 0.999);
    let numerator =
        k_particle_w_m_k + 2.0 * k_matrix_w_m_k + 2.0 * f * (k_particle_w_m_k - k_matrix_w_m_k);
    let denominator = (k_particle_w_m_k + 2.0 * k_matrix_w_m_k
        - f * (k_particle_w_m_k - k_matrix_w_m_k))
        .max(1e-12);
    k_matrix_w_m_k * numerator / denominator
}

/// Chiew-Glandt style correction for a random dispersion of TRISO spheres in
/// graphite at packing fraction `f` (higher-order pair interaction factor).
#[must_use]
pub fn chiew_glandt_effective_conductivity(
    k_matrix_w_m_k: f64,
    k_particle_w_m_k: f64,
    packing_fraction: f64,
) -> f64 {
    let f = packing_fraction.clamp(0.0, 0.6);
    let maxwell = compact_effective_conductivity(k_matrix_w_m_k, k_particle_w_m_k, f);
    let beta = (k_particle_w_m_k - k_matrix_w_m_k) / (k_particle_w_m_k + 2.0 * k_matrix_w_m_k);
    let f2 = f * f;
    let denominator = (1.0 - f).powi(2) + 1e-12;
    let chiew = (1.0
        + 3.0 * f * beta
        + 3.0 * f2 * beta * beta
        + 2.0 * f2 * beta.powi(3) * (1.0 - f) / denominator)
        / (1.0 - f * beta * (1.0 + f * beta.powi(2)));
    maxwell * chiew.max(0.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphite_properties_are_positive_and_monotonic() {
        let props = GraphiteProperties::default();
        let k300 = props.conductivity(300.0);
        let k1200 = props.conductivity(1200.0);
        assert!((k300 - 120.0).abs() < 1e-12);
        assert!(k1200 > 50.0 && k1200 < k300);
        let cp300 = props.specific_heat(300.0);
        let cp1200 = props.specific_heat(1200.0);
        assert!((cp300 - 710.0).abs() < 1e-12);
        assert!(cp1200 > cp300 && cp1200.is_finite());
        assert!(graphite_conductivity(900.0) > 0.0);
        assert!(graphite_specific_heat(900.0) > 0.0);
    }

    #[test]
    fn effective_conductivity_brackets_phase_values() {
        let k_m = 30.0;
        let k_p = 500.0;
        for f in [0.0, 0.1, 0.3, 0.4] {
            let k_eff = compact_effective_conductivity(k_m, k_p, f);
            assert!(
                k_eff >= k_m - 1e-12 && k_eff <= k_p + 1e-12,
                "f={f} k={k_eff}"
            );
        }
        assert!((compact_effective_conductivity(k_m, k_p, 0.0) - k_m).abs() < 1e-12);
        assert!(chiew_glandt_effective_conductivity(k_m, k_p, 0.3) > k_m);
    }
}
