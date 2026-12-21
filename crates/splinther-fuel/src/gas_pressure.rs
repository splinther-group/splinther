//! Redlich-Kwong real-gas pressure for TRISO internal fission gases (Xe, Kr,
//! CO) using layer cavity volumes.

use crate::error::{FuelError, Result};

const R_GAS: f64 = 8.314_462_618;

/// Redlich-Kwong gas constants for a species or pseudo-mixture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RedlichKwong {
    /// Attractive parameter `a` in Pa m^6 K^0.5 / mol^2.
    pub a: f64,
    /// Co-volume parameter `b` in m^3/mol.
    pub b: f64,
}

impl RedlichKwong {
    /// Construct from critical temperature (K) and pressure (Pa).
    #[must_use]
    pub fn from_critical(tc_k: f64, pc_pa: f64) -> Self {
        let a = 0.427_48 * R_GAS * R_GAS * tc_k.powf(2.5) / pc_pa;
        let b = 0.086_64 * R_GAS * tc_k / pc_pa;
        Self { a, b }
    }

    /// Parameters for xenon-135/136 pseudo-gas.
    #[must_use]
    pub fn xenon() -> Self {
        Self::from_critical(289.7, 5.84e6)
    }

    /// Parameters for carbon monoxide.
    #[must_use]
    pub fn carbon_monoxide() -> Self {
        Self::from_critical(132.9, 3.50e6)
    }

    /// Parameters for krypton.
    #[must_use]
    pub fn krypton() -> Self {
        Self::from_critical(209.4, 5.53e6)
    }

    /// Evaluate pressure in Pa for `n_mol` moles in `volume_m3` at `temp_k`.
    ///
    /// # Errors
    ///
    /// Returns [`FuelError::InvalidInput`] for non-positive volume/temperature.
    pub fn pressure_pa(&self, n_mol: f64, volume_m3: f64, temp_k: f64) -> Result<f64> {
        if !(volume_m3 > 0.0 && temp_k > 0.0 && n_mol >= 0.0) {
            return Err(FuelError::InvalidInput(
                "Redlich-Kwong requires positive V, T and non-negative moles".to_string(),
            ));
        }
        if n_mol == 0.0 {
            return Ok(0.0);
        }
        let vm = volume_m3 / n_mol;
        if vm <= self.b * 1.000_001 {
            return Err(FuelError::InvalidInput(
                "gas molar volume at or below Redlich-Kwong co-volume".to_string(),
            ));
        }
        let pressure =
            R_GAS * temp_k / (vm - self.b) - self.a / (temp_k.sqrt() * vm * (vm + self.b));
        Ok(pressure.max(0.0))
    }

    /// Mixed-gas pseudo parameters from mole fractions.
    #[must_use]
    pub fn mixture(components: &[(Self, f64)]) -> Self {
        let total: f64 = components
            .iter()
            .map(|(_, y)| y.max(0.0))
            .sum::<f64>()
            .max(1e-30);
        let mut a_mix = 0.0;
        let mut b_mix = 0.0;
        for (gas, fraction) in components {
            let y = fraction.max(0.0) / total;
            a_mix += y * gas.a;
            b_mix += y * gas.b;
        }
        Self { a: a_mix, b: b_mix }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_density_limit_is_ideal_gas() {
        let gas = RedlichKwong::xenon();
        let n = 1e-6;
        let v = 0.1; // large volume -> ideal gas limit
        let t = 900.0;
        let p = gas.pressure_pa(n, v, t).unwrap_or_else(|e| panic!("{e}"));
        let ideal = n * R_GAS * t / v;
        assert!((p - ideal).abs() / ideal < 1e-4);
        assert!(gas.pressure_pa(n, 1e-8, t).is_err() || gas.pressure_pa(n, 0.0, t).is_err());
    }

    #[test]
    fn pressure_increases_with_temperature_and_moles() {
        let gas = RedlichKwong::carbon_monoxide();
        let p1 = gas
            .pressure_pa(1e-7, 1e-11, 900.0)
            .unwrap_or_else(|e| panic!("{e}"));
        let p2 = gas
            .pressure_pa(1e-7, 1e-11, 1200.0)
            .unwrap_or_else(|e| panic!("{e}"));
        let p3 = gas
            .pressure_pa(2e-7, 1e-11, 900.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(p2 > p1 && p3 > p1);
    }
}
