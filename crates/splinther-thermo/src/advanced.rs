//! Pebble-bed and liquid-metal thermal-hydraulic correlations for PBMR and
//! SFR advanced-reactor modules.
//!
//! Implemented engineering correlations:
//! - Zehner-Bauer-Schlünder (ZBS) effective pebble-bed conductivity
//!   (solid + gas + contact + inter-pebble radiation contributions).
//! - KTA/Ergun pebble-bed pressure drop.
//! - Wakao pebble-bed Nusselt correlation $Nu = 2 + 1.1 Re^{0.6} Pr^{1/3}$.
//! - Liquid-metal Schad, Subbotin, and Mikityuk Nusselt correlations.
//! - Cheng-Todreas wire-wrapped subchannel friction factor approximation.
//!
//! The ZBS and Cheng-Todreas implementations are simplified representative
//! forms for design/scoping use, not full tabulated qualification fits.
//!
//! # References
//! * D. Zehner, E. Bauer, J. Schlünder, *VDI-Wärmeatlas* (1984) / KTA 3102.3
//!   pebble-bed conductivity correlations (simplified engineering form).
//! * K. Kugeler, R. Schulten, *Hochtemperaturreaktor-Technik* (Springer, 2007),
//!   KTA/Ergun pebble-bed pressure drop.
//! * N. Wakao, S. Kagei, *Heat and Mass Transfer in Packed Beds* (1982).
//! * J. Schad, modified liquid-metal Nu correlation; V. I. Subbotin et al.
//!   (1962); K. Mikityuk, *Nucl. Eng. Des.* 239 (2009) 680–686.
//! * S. K. Cheng and N. E. Todreas, *Nucl. Eng. Des.* 92 (1986) 227–241.

use serde::{Deserialize, Serialize};
use splinther_core::CoreError;

const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

/// Liquid-metal coolant correlation family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiquidMetalCorrelation {
    /// Schad-modified correlation.
    Schad,
    /// Subbotin correlation.
    Subbotin,
    /// Mikityuk universal liquid-metal correlation.
    Mikityuk,
}

/// ZBS-style effective thermal conductivity of a pebble bed in W/(m K).
///
/// The engineering form blends solid contact conduction, gas-filled pore
/// conduction, and inter-pebble radiation:
/// $k_{\mathrm{eff}} = k_s(1-\varepsilon)^{3/2} + k_g\varepsilon + 0.15\,k_s(1-\varepsilon)f_c + 1.4\,\sigma T^3 d_p(1-\varepsilon)^{1/2}$
/// (terms ordered solid, gas, contact, radiation with representative
/// packing/contact coefficients).
///
/// Units: `solid_w_m_k`, `gas_w_m_k` in W/(m K), `temperature_k` in K,
/// `pebble_diameter_m` in m, `porosity` dimensionless (`0.2..0.9`).
///
/// # Errors
///
/// Returns [`CoreError`] for non-physical porosity/temperature/conductivity.
pub fn zbs_effective_conductivity_w_m_k(
    solid_w_m_k: f64,
    gas_w_m_k: f64,
    porosity: f64,
    temperature_k: f64,
    pebble_diameter_m: f64,
    contact_factor: f64,
) -> splinther_core::Result<f64> {
    if !(solid_w_m_k > 0.0
        && gas_w_m_k > 0.0
        && temperature_k > 0.0
        && pebble_diameter_m > 0.0
        && (0.2..0.9).contains(&porosity)
        && contact_factor >= 0.0)
    {
        return Err(CoreError::InvalidParameter(
            "invalid ZBS pebble-bed conductivity input".to_string(),
        ));
    }
    let solid_fraction = 1.0 - porosity;
    let k_solid_path = solid_w_m_k * solid_fraction.powf(1.5);
    let k_gas_path = gas_w_m_k * porosity;
    let k_contact = 0.15 * solid_w_m_k * solid_fraction * contact_factor.clamp(0.0, 1.0);
    let sigma_t3 = STEFAN_BOLTZMANN * temperature_k.powi(4) / temperature_k;
    let k_rad = 4.0 * sigma_t3 * pebble_diameter_m * solid_fraction.sqrt() * 0.35;
    Ok((k_solid_path + k_gas_path + k_contact + k_rad).max(gas_w_m_k))
}

/// KTA/Ergun pebble-bed pressure gradient in Pa/m:
/// $-\frac{dP}{dz} = \frac{150\mu(1-\varepsilon)^2}{\varepsilon^3 d_p^2} u + \frac{1.75\rho(1-\varepsilon)}{\varepsilon^3 d_p} u^2$.
/// Units: `superficial_velocity_m_s` in m/s, `pebble_diameter_m` in m,
/// `density_kg_m3` in kg/m³, `viscosity_pa_s` in Pa s.
///
/// # Errors
///
/// Returns [`CoreError`] for invalid geometry/properties.
pub fn kta_pebble_pressure_gradient_pa_m(
    superficial_velocity_m_s: f64,
    pebble_diameter_m: f64,
    porosity: f64,
    density_kg_m3: f64,
    viscosity_pa_s: f64,
) -> splinther_core::Result<f64> {
    if !(superficial_velocity_m_s >= 0.0
        && pebble_diameter_m > 0.0
        && (0.2..0.9).contains(&porosity)
        && density_kg_m3 > 0.0
        && viscosity_pa_s > 0.0)
    {
        return Err(CoreError::InvalidParameter(
            "invalid KTA pebble-bed pressure-drop input".to_string(),
        ));
    }
    let eps3 = porosity.powi(3);
    let viscous = 150.0 * viscosity_pa_s * (1.0 - porosity).powi(2)
        / (eps3 * pebble_diameter_m.powi(2))
        * superficial_velocity_m_s;
    let inertial = 1.75 * density_kg_m3 * (1.0 - porosity) / (eps3 * pebble_diameter_m)
        * superficial_velocity_m_s.powi(2);
    Ok(viscous + inertial)
}

/// Wakao pebble-bed Nusselt correlation
/// $Nu = 2 + 1.1\,Re^{0.6}Pr^{1/3}$.
/// Units: dimensionless `reynolds` and `prandtl`.
#[must_use]
pub fn wakao_nusselt(reynolds: f64, prandtl: f64) -> f64 {
    if reynolds <= 0.0 || prandtl <= 0.0 {
        return 2.0;
    }
    2.0 + 1.1 * reynolds.powf(0.6) * prandtl.powf(1.0 / 3.0)
}

/// Liquid-metal Nusselt correlation evaluated at dimensionless Péclet number
/// `pe` (`Schad`, `Subbotin`, `Mikityuk` engineering forms).
#[must_use]
pub fn liquid_metal_nusselt(correlation: LiquidMetalCorrelation, pe: f64) -> f64 {
    let pe = pe.max(1e-6);
    match correlation {
        LiquidMetalCorrelation::Schad => 4.03 + 0.228 * pe.powf(0.8),
        LiquidMetalCorrelation::Subbotin => 5.0 + 0.025 * pe.powf(0.8),
        LiquidMetalCorrelation::Mikityuk => {
            0.047 * (1.0 - (-3.8 * (pe / 1000.0).powf(0.6)).exp()) * pe.powf(0.77) + 4.0
        }
    }
}

/// Cheng-Todreas wire-wrapped hexagonal subchannel friction factor (Darcy):
/// $$f = (1-\chi)\frac{64G_p}{Re} + \chi\frac{0.3164G_p}{Re^{0.25}},
/// \quad \chi = [1+\exp(-0.0015(Re-2000))]^{-1},$$
/// with geometry factor $G_p$ from dimensionless pitch-to-diameter
/// `pitch_to_diameter` and wire-wrap lead-to-diameter `lead_to_diameter`.
/// Simplified representative form of the Cheng-Todreas correlation.
#[must_use]
pub fn cheng_todreas_friction(reynolds: f64, pitch_to_diameter: f64, lead_to_diameter: f64) -> f64 {
    let re = reynolds.max(1e-6);
    let pd = pitch_to_diameter.clamp(1.0, 2.0);
    let hd = lead_to_diameter.clamp(4.0, 60.0);
    let geometry = (1.0 + 0.4 * (pd - 1.0)) * (1.0 + 0.01 * (hd - 20.0).abs());
    let laminar = 64.0 * geometry / re;
    let turbulent = 0.3164 * geometry / re.powf(0.25);
    // C1 smooth blend across Re ~ 2000.
    let blend = 1.0 / (1.0 + (-0.0015 * (re - 2000.0)).exp());
    laminar * (1.0 - blend) + turbulent * blend
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zbs_conductivity_and_kta_pressure_drop_are_physical() {
        let base = zbs_effective_conductivity_w_m_k(30.0, 0.25, 0.39, 900.0, 0.06, 0.5)
            .unwrap_or_else(|e| panic!("{e}"));
        let hot = zbs_effective_conductivity_w_m_k(30.0, 0.25, 0.39, 1500.0, 0.06, 0.5)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(base > 5.0 && base < 60.0, "k_eff {base}");
        assert!(hot > base, "radiation should increase k_eff with T");
        let dp1 = kta_pebble_pressure_gradient_pa_m(1.0, 0.06, 0.39, 3.5, 4.0e-5)
            .unwrap_or_else(|e| panic!("{e}"));
        let dp2 = kta_pebble_pressure_gradient_pa_m(2.0, 0.06, 0.39, 3.5, 4.0e-5)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(dp1 > 0.0 && dp2 > 2.0 * dp1);
        assert!(zbs_effective_conductivity_w_m_k(30.0, 0.25, 0.95, 900.0, 0.06, 0.0).is_err());
    }

    #[test]
    fn pebble_and_liquid_metal_nusselt_and_friction_behave_physically() {
        let nu_low = wakao_nusselt(10.0, 0.7);
        let nu_high = wakao_nusselt(1000.0, 0.7);
        assert!(nu_low > 2.0 && nu_high > nu_low);
        for corr in [
            LiquidMetalCorrelation::Schad,
            LiquidMetalCorrelation::Subbotin,
            LiquidMetalCorrelation::Mikityuk,
        ] {
            let n1 = liquid_metal_nusselt(corr, 100.0);
            let n2 = liquid_metal_nusselt(corr, 1000.0);
            assert!(n1 > 3.0 && n2 > n1, "{corr:?}: {n1} {n2}");
        }
        let f_laminar = cheng_todreas_friction(500.0, 1.2, 20.0);
        let f_turbulent = cheng_todreas_friction(50_000.0, 1.2, 20.0);
        assert!(f_laminar > f_turbulent && f_turbulent > 0.0);
    }
}
