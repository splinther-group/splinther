//! Gray-body surface-to-surface thermal radiation exchange.

use serde::{Deserialize, Serialize};

/// Stefan-Boltzmann constant in W/(m^2 K^4).
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

/// Description of an isothermal gray radiating surface.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RadiationSurface {
    /// Surface temperature in kelvin.
    pub temperature_k: f64,
    /// Hemisphere total emissivity in `(0, 1]`.
    pub emissivity: f64,
    /// Surface area in square metres.
    pub area_m2: f64,
}

/// Net radiative heat flux leaving surface `i` toward surface `j` in W/m^2 of
/// surface `i`.
///
/// $$q''_{i\to j} = \frac{\sigma_{SB}(T_i^4 - T_j^4)}
/// {\frac{1-\varepsilon_i}{\varepsilon_i} + \frac{1}{F_{ij}}
///  + \frac{1-\varepsilon_j}{\varepsilon_j}\frac{A_i}{A_j}}$$
///
/// Returns `0.0` for invalid view factors or non-positive areas.
#[must_use]
pub fn net_exchange_flux_w_m2(
    surface_i: &RadiationSurface,
    surface_j: &RadiationSurface,
    view_factor_i_to_j: f64,
) -> f64 {
    if !view_factor_i_to_j.is_finite()
        || view_factor_i_to_j <= 0.0
        || surface_i.area_m2 <= 0.0
        || surface_j.area_m2 <= 0.0
    {
        return 0.0;
    }
    let eps_i = surface_i.emissivity.clamp(1e-4, 1.0);
    let eps_j = surface_j.emissivity.clamp(1e-4, 1.0);
    let denominator = (1.0 - eps_i) / eps_i
        + 1.0 / view_factor_i_to_j
        + (1.0 - eps_j) / eps_j * (surface_i.area_m2 / surface_j.area_m2);
    if !denominator.is_finite() || denominator <= 0.0 {
        return 0.0;
    }
    STEFAN_BOLTZMANN * (surface_i.temperature_k.powi(4) - surface_j.temperature_k.powi(4))
        / denominator
}

/// Net radiative exchange power in watts from surface `i` to surface `j`.
#[must_use]
pub fn net_exchange_power_w(
    surface_i: &RadiationSurface,
    surface_j: &RadiationSurface,
    view_factor_i_to_j: f64,
) -> f64 {
    surface_i.area_m2 * net_exchange_flux_w_m2(surface_i, surface_j, view_factor_i_to_j)
}

/// Linearized radiative conductance such that
/// $q''_{i\to j} \approx h_{rad}(T_i - T_j)$:
/// $h_{rad} = \sigma_{SB}(T_i^2+T_j^2)(T_i+T_j) / D$.
#[must_use]
pub fn linearized_radiative_conductance(
    surface_i: &RadiationSurface,
    surface_j: &RadiationSurface,
    view_factor_i_to_j: f64,
) -> f64 {
    if !view_factor_i_to_j.is_finite()
        || view_factor_i_to_j <= 0.0
        || surface_i.area_m2 <= 0.0
        || surface_j.area_m2 <= 0.0
    {
        return 0.0;
    }
    let eps_i = surface_i.emissivity.clamp(1e-4, 1.0);
    let eps_j = surface_j.emissivity.clamp(1e-4, 1.0);
    let denominator = (1.0 - eps_i) / eps_i
        + 1.0 / view_factor_i_to_j
        + (1.0 - eps_j) / eps_j * (surface_i.area_m2 / surface_j.area_m2);
    let ti = surface_i.temperature_k;
    let tj = surface_j.temperature_k;
    STEFAN_BOLTZMANN * (ti + tj) * (ti * ti + tj * tj) / denominator.max(1e-30)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn surf(t: f64, eps: f64, area: f64) -> RadiationSurface {
        RadiationSurface {
            temperature_k: t,
            emissivity: eps,
            area_m2: area,
        }
    }

    #[test]
    fn black_surface_exchange_matches_stefan_boltzmann_and_reciprocity() {
        let a = surf(1000.0, 1.0, 1.0);
        let b = surf(500.0, 1.0, 2.0);
        let f_ab = 0.4;
        let f_ba = f_ab * a.area_m2 / b.area_m2;
        let q_ab = net_exchange_flux_w_m2(&a, &b, f_ab);
        let expected = STEFAN_BOLTZMANN * (1000.0_f64.powi(4) - 500.0_f64.powi(4)) / (1.0 / f_ab);
        assert!((q_ab - expected).abs() / expected < 1e-12);
        let p_ab = net_exchange_power_w(&a, &b, f_ab);
        let p_ba = net_exchange_power_w(&b, &a, f_ba);
        assert!((p_ab + p_ba).abs() < 1e-9);
        assert!(p_ab > 0.0);
    }

    #[test]
    fn linearized_conductance_matches_flux() {
        let a = surf(1100.0, 0.8, 1.0);
        let b = surf(900.0, 0.7, 1.5);
        let h = linearized_radiative_conductance(&a, &b, 0.3);
        let approx = h * (a.temperature_k - b.temperature_k);
        let exact = net_exchange_flux_w_m2(&a, &b, 0.3);
        assert!(exact > 0.0 && approx > 0.0);
        assert!((approx / exact - 1.0).abs() < 0.8);
    }
}
