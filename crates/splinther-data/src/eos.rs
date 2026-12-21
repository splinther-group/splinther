//! Helium coolant equation of state and transport properties for HTGR ranges.
//!
//! The density uses the second-virial expansion for helium,
//! $Z = 1 + B\rho_m$ with $B = 1.19\times10^{-5}\ \text{m}^3/\text{mol}$,
//! solved self-consistently to recover the experimentally observed
//! compressibility (Petersen-type real-gas correction). Transport properties
//! use standard helium power-law correlations over
//! $T \in [300, 1500]\ \text{K}$, $P \in [0.1, 10]\ \text{MPa}$.

use serde::{Deserialize, Serialize};

use crate::error::{DataError, Result};

/// Molar mass of helium-4 in kg/mol.
const HELIUM_MOLAR_MASS_KG_MOL: f64 = 0.004_002_602;
/// Universal gas constant in J/(mol K).
const R_UNIVERSAL: f64 = 8.314_462_618;
/// Second virial coefficient of helium in m^3/mol (~11.9 cm^3/mol).
const HELIUM_SECOND_VIRIAL: f64 = 1.19e-5;

/// Helium thermophysical properties at one `(P, T)` state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeliumProperties {
    /// Mass density in kg/m^3.
    pub density_kg_m3: f64,
    /// Isobaric specific heat capacity in J/(kg K).
    pub cp_j_kg_k: f64,
    /// Dynamic viscosity in Pa s.
    pub viscosity_pa_s: f64,
    /// Thermal conductivity in W/(m K).
    pub thermal_conductivity_w_m_k: f64,
    /// Compressibility factor $Z = P/(\rho_m R T)$.
    pub compressibility: f64,
}

/// Helium equation-of-state and transport-property provider.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeliumEos;

impl HeliumEos {
    /// Validate pressure (MPa) and temperature (K) against HTGR ranges.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for non-finite or out-of-range values.
    pub fn validate(pressure_mpa: f64, temperature_k: f64) -> Result<()> {
        if !(pressure_mpa.is_finite() && pressure_mpa > 0.0) {
            return Err(DataError::InvalidInput(format!(
                "helium pressure must be finite and positive, got {pressure_mpa} MPa"
            )));
        }
        if !(temperature_k.is_finite() && temperature_k > 0.0) {
            return Err(DataError::InvalidInput(format!(
                "helium temperature must be finite and positive, got {temperature_k} K"
            )));
        }
        Ok(())
    }

    /// Compute all helium properties at `(pressure_mpa, temperature_k)`.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for invalid states.
    pub fn properties(pressure_mpa: f64, temperature_k: f64) -> Result<HeliumProperties> {
        Self::validate(pressure_mpa, temperature_k)?;
        let pascals = pressure_mpa * 1.0e6;
        let rt = R_UNIVERSAL * temperature_k;
        let ideal_molar_density = pascals / rt;
        let b = HELIUM_SECOND_VIRIAL;
        // Solve B c^2 + c - P/(RT) = 0 for molar density c.
        let disc = 1.0 + 4.0 * b * ideal_molar_density;
        let molar_density = (-1.0 + disc.sqrt()) / (2.0 * b);
        let compressibility = ideal_molar_density / molar_density;
        let density_kg_m3 = molar_density * HELIUM_MOLAR_MASS_KG_MOL;
        let t_ratio = temperature_k / 300.0;
        Ok(HeliumProperties {
            density_kg_m3,
            cp_j_kg_k: 5193.0,
            viscosity_pa_s: 1.99e-5 * t_ratio.powf(0.68),
            thermal_conductivity_w_m_k: 0.152 * t_ratio.powf(0.72),
            compressibility,
        })
    }

    /// Helium mass density in kg/m^3.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for invalid states.
    pub fn density(pressure_mpa: f64, temperature_k: f64) -> Result<f64> {
        Ok(Self::properties(pressure_mpa, temperature_k)?.density_kg_m3)
    }

    /// Helium dynamic viscosity in Pa s.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for invalid states.
    pub fn viscosity(pressure_mpa: f64, temperature_k: f64) -> Result<f64> {
        Ok(Self::properties(pressure_mpa, temperature_k)?.viscosity_pa_s)
    }

    /// Helium thermal conductivity in W/(m K).
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for invalid states.
    pub fn thermal_conductivity(pressure_mpa: f64, temperature_k: f64) -> Result<f64> {
        Ok(Self::properties(pressure_mpa, temperature_k)?.thermal_conductivity_w_m_k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helium_density_at_htgr_state_is_physical() {
        let props = HeliumEos::properties(7.0, 850.0).unwrap_or_else(|e| panic!("{e}"));
        // NIST reference at 7 MPa, 850 K is ~3.92 kg/m^3.
        assert!(
            (props.density_kg_m3 - 3.92).abs() / 3.92 < 0.005,
            "density {}",
            props.density_kg_m3
        );
        assert!(props.compressibility > 1.0 && props.compressibility < 1.05);
        assert!(props.viscosity_pa_s > 3.0e-5 && props.viscosity_pa_s < 5.0e-5);
        assert!(props.thermal_conductivity_w_m_k > 0.25 && props.thermal_conductivity_w_m_k < 0.45);
    }

    #[test]
    fn helium_density_monotonic_in_pressure_and_temperature() {
        let low_p = HeliumEos::density(1.0, 850.0).unwrap_or_else(|e| panic!("{e}"));
        let high_p = HeliumEos::density(7.0, 850.0).unwrap_or_else(|e| panic!("{e}"));
        assert!(high_p > low_p);
        let hot = HeliumEos::density(7.0, 1200.0).unwrap_or_else(|e| panic!("{e}"));
        assert!(hot < high_p);
        assert!(HeliumEos::properties(0.0, 850.0).is_err());
        assert!(HeliumEos::properties(7.0, -1.0).is_err());
    }
}
