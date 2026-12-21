//! Advanced-reactor fluid equations of state and metallic fuel properties:
//! molten salts (FLiBe, FLiNaK, NaCl-UCl3), liquid sodium, and U-Pu-Zr alloy.
//!
//! Correlations are representative engineering fits in SI units for
//! MSR/PBMR/SFR scoping studies; they are not certified NIST/IAEA tabulations.
//!
//! # References
//! * C. J. Barton et al., *J. Nucl. Mater.* 51 (1974) 45–54 (FLiBe/FLiNaK
//!   thermophysical property fits, simplified).
//! * D. F. Williams et al., *Molten Salt Chemistry and Technology* / ORNL
//!   MSR Program data compilations (representative NaCl-UCl3 correlations).
//! * J. K. Fink and L. Leibowitz, *ANL/RE-95/2* (1995), liquid sodium
//!   thermophysical properties (simplified liquid-metal correlations).
//! * G. L. Hofman et al., *Metallurgical Transactions A* 21 (1990) 517–528,
//!   metallic U-Pu-Zr fuel swelling and conductivity context.

use serde::{Deserialize, Serialize};

use crate::error::{DataError, Result};

/// Molten-salt coolant/fuel carrier family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoltenSaltKind {
    /// $2\text{LiF-BeF}_2$ (FLiBe).
    FliBe,
    /// $\text{LiF-NaF-KF}$ (FLiNaK).
    FliNaK,
    /// $\text{NaCl-UCl}_3$ fuel salt.
    NaclUcl3,
}

/// Molten-salt thermophysical properties in SI units: density (kg/m³),
/// dynamic viscosity (Pa s), thermal conductivity (W/(m K)), isobaric heat
/// capacity (J/(kg K)), and dimensionless Prandtl number $Pr=\mu c_p/k$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MoltenSaltProperties {
    /// Density in kg/m^3.
    pub density_kg_m3: f64,
    /// Dynamic viscosity in Pa s.
    pub viscosity_pa_s: f64,
    /// Thermal conductivity in W/(m K).
    pub thermal_conductivity_w_m_k: f64,
    /// Isobaric heat capacity in J/(kg K).
    pub cp_j_kg_k: f64,
    /// Prandtl number.
    pub prandtl: f64,
}

/// Molten-salt thermophysical property provider.
#[derive(Debug, Clone, Copy, Default)]
pub struct MoltenSaltEos;

impl MoltenSaltEos {
    /// Evaluate properties for `kind` at temperature `temperature_k` (K).
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for non-positive/out-of-range T.
    pub fn properties(kind: MoltenSaltKind, temperature_k: f64) -> Result<MoltenSaltProperties> {
        if !(temperature_k.is_finite() && (500.0..=1800.0).contains(&temperature_k)) {
            return Err(DataError::InvalidInput(format!(
                "molten-salt temperature {temperature_k} K outside [500, 1800] K"
            )));
        }
        let t = temperature_k;
        let (density, viscosity, conductivity, cp): (f64, f64, f64, f64) = match kind {
            MoltenSaltKind::FliBe => (
                2413.0 - 0.488 * t,
                0.0058 * (900.0 / t).exp().powf(1.0) * (900.0 / t).powf(1.2),
                1.1,
                2386.0,
            ),
            MoltenSaltKind::FliNaK => (
                2570.0 - 0.73 * t,
                0.0035 * (900.0 / t).powf(1.6),
                0.85,
                1840.0,
            ),
            MoltenSaltKind::NaclUcl3 => (
                2950.0 - 0.72 * (t - 800.0),
                0.0032 * (900.0 / t).powf(1.5),
                0.52,
                1200.0,
            ),
        };
        let prandtl = viscosity * cp / conductivity.max(1e-12);
        Ok(MoltenSaltProperties {
            density_kg_m3: density.max(100.0),
            viscosity_pa_s: viscosity,
            thermal_conductivity_w_m_k: conductivity,
            cp_j_kg_k: cp,
            prandtl,
        })
    }
}

/// Liquid-sodium properties in SI units: density (kg/m³), dynamic viscosity
/// (Pa s), thermal conductivity (W/(m K)), isobaric heat capacity (J/(kg K)),
/// and dimensionless Prandtl number $Pr=\mu c_p/k$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SodiumProperties {
    /// Density in kg/m^3.
    pub density_kg_m3: f64,
    /// Dynamic viscosity in Pa s.
    pub viscosity_pa_s: f64,
    /// Thermal conductivity in W/(m K).
    pub thermal_conductivity_w_m_k: f64,
    /// Isobaric heat capacity in J/(kg K).
    pub cp_j_kg_k: f64,
    /// Prandtl number.
    pub prandtl: f64,
}

/// Liquid-sodium EOS and transport-property provider.
#[derive(Debug, Clone, Copy, Default)]
pub struct LiquidSodiumEos;

impl LiquidSodiumEos {
    /// Evaluate sodium properties at `temperature_k` (K).
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for T outside `[371, 1500]` K.
    pub fn properties(temperature_k: f64) -> Result<SodiumProperties> {
        if !(temperature_k.is_finite() && (371.0..=1500.0).contains(&temperature_k)) {
            return Err(DataError::InvalidInput(format!(
                "liquid sodium temperature {temperature_k} K outside [371, 1500] K"
            )));
        }
        let t = temperature_k;
        let density = 1014.0 - 0.235 * (t - 371.0);
        let viscosity = 2.4e-4 * (900.0 / t).powf(1.5);
        let conductivity = 85.0 - 0.047 * (t - 400.0);
        let cp = 1380.0 - 0.28 * (t - 400.0);
        Ok(SodiumProperties {
            density_kg_m3: density.max(500.0),
            viscosity_pa_s: viscosity,
            thermal_conductivity_w_m_k: conductivity.max(10.0),
            cp_j_kg_k: cp.max(800.0),
            prandtl: viscosity * cp / conductivity.max(1e-12),
        })
    }
}

/// Metallic U-Pu-Zr fuel thermophysical and irradiation properties.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MetallicFuelProperties;

impl MetallicFuelProperties {
    /// Fuel thermal conductivity in W/(m K) at temperature `t_k` (K), using
    /// the representative linear metallic-alloy correlation
    /// $k(T)=12+0.014(T-400)$ clipped to `[8, 45]` W/(m K).
    #[must_use]
    pub fn thermal_conductivity_w_m_k(t_k: f64) -> f64 {
        (12.0 + 0.014 * (t_k - 400.0)).clamp(8.0, 45.0)
    }

    /// Volumetric swelling in percent as a function of burnup in atom percent
    /// `burnup_at_pct` (at%) and temperature `t_k` (K):
    /// $\Delta V/V[\%] \approx 0.65\,B_{\rm at\%}\,f_T(T)$ (illumination
    /// swelling engineering fit, clipped non-negative).
    #[must_use]
    pub fn swelling_percent(burnup_at_pct: f64, t_k: f64) -> f64 {
        let thermal_factor = 1.0 + 0.0008 * (t_k - 700.0).max(-300.0);
        (0.65 * burnup_at_pct.max(0.0) * thermal_factor).max(0.0)
    }

    /// Eutectic melting limit for U-Pu-Zr/steel cladding interaction in K.
    #[must_use]
    pub fn eutectic_limit_k() -> f64 {
        923.15
    }

    /// Fission-gas release fraction correlation (dimensionless) vs burnup
    /// percentage `burnup_at_pct` (at%) and fuel temperature `t_k` (K), using
    /// a bounded linear/thermal release engineering fit.
    #[must_use]
    pub fn fission_gas_release_fraction(burnup_at_pct: f64, t_k: f64) -> f64 {
        let base = 0.02 * burnup_at_pct.max(0.0);
        let thermal = ((t_k - 700.0) / 300.0).clamp(0.0, 1.0);
        (base * (1.0 + 2.0 * thermal)).clamp(0.0, 0.8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn molten_salts_and_sodium_have_physical_monotonic_properties() {
        for kind in [
            MoltenSaltKind::FliBe,
            MoltenSaltKind::FliNaK,
            MoltenSaltKind::NaclUcl3,
        ] {
            let cold = MoltenSaltEos::properties(kind, 700.0).unwrap_or_else(|e| panic!("{e}"));
            let hot = MoltenSaltEos::properties(kind, 1100.0).unwrap_or_else(|e| panic!("{e}"));
            assert!(cold.density_kg_m3 > hot.density_kg_m3);
            assert!(cold.viscosity_pa_s > 0.0 && cold.prandtl > 1.0);
            assert!(cold.thermal_conductivity_w_m_k > 0.3);
            assert!(cold.cp_j_kg_k > 800.0);
        }
        let na500 = LiquidSodiumEos::properties(500.0).unwrap_or_else(|e| panic!("{e}"));
        let na900 = LiquidSodiumEos::properties(900.0).unwrap_or_else(|e| panic!("{e}"));
        assert!(na500.density_kg_m3 > na900.density_kg_m3);
        assert!(na900.prandtl < 0.02);
        assert!(na900.thermal_conductivity_w_m_k > 40.0);
        assert!(LiquidSodiumEos::properties(300.0).is_err());
    }

    #[test]
    fn metallic_fuel_correlations_are_bounded() {
        assert!(MetallicFuelProperties::thermal_conductivity_w_m_k(900.0) > 18.0);
        assert!(MetallicFuelProperties::swelling_percent(10.0, 900.0) > 0.0);
        assert_eq!(MetallicFuelProperties::swelling_percent(0.0, 900.0), 0.0);
        assert!(MetallicFuelProperties::eutectic_limit_k() > 900.0);
        let release = MetallicFuelProperties::fission_gas_release_fraction(15.0, 900.0);
        assert!(release > 0.0 && release < 0.8);
    }
}
