//! Dose-rate conversion, RPV DPA, and shutdown structural activation.

use splinther_data::decay_heat::Ans51DecayHeat;
use splinther_data::icrp74_photon_flux_to_dose_factor;

/// Photon flux-to-dose spectrum with energy groups.
#[derive(Debug, Clone, PartialEq)]
pub struct DoseMap {
    /// Group fluxes in photons/(cm^2 s).
    pub group_flux: Vec<f64>,
    /// Group midpoint energies in MeV.
    pub group_energy_mev: Vec<f64>,
}

impl DoseMap {
    /// Dose rate in mSv/hr using ICRP-74/ANSI-ANS-6.1.1 conversion factors.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ShieldingError::InvalidInput`] for mismatched lengths.
    pub fn dose_rate_msv_hr(&self) -> crate::Result<f64> {
        if self.group_flux.len() != self.group_energy_mev.len() {
            return Err(crate::ShieldingError::InvalidInput(
                "dose flux/energy group mismatch".to_string(),
            ));
        }
        let rate_mrem_hr: f64 = self
            .group_flux
            .iter()
            .zip(&self.group_energy_mev)
            .map(|(f, e)| f.max(0.0) * icrp74_photon_flux_to_dose_factor(*e))
            .sum();
        // 1 mrem = 0.01 mSv.
        Ok(rate_mrem_hr * 0.01)
    }
}

/// Iron displacement-per-atom (DPA) model for RPV inner wall flux.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RpvDamageModel {
    /// Effective DPA cross section in barns for $E>1$ MeV.
    pub sigma_dpa_barns: f64,
}

impl Default for RpvDamageModel {
    fn default() -> Self {
        Self {
            sigma_dpa_barns: 1.0e-3,
        }
    }
}

impl RpvDamageModel {
    /// Fast-neutron fluence in n/cm^2 to DPA.
    #[must_use]
    pub fn dpa(&self, fast_fluence_n_cm2: f64) -> f64 {
        fast_fluence_n_cm2.max(0.0) * self.sigma_dpa_barns * 1.0e-24
    }

    /// 60-year fluence given fast flux in n/(cm^2 s) (using 365.25-day years).
    #[must_use]
    pub fn sixty_year_fluence(&self, fast_flux_n_cm2_s: f64, years: f64) -> f64 {
        fast_flux_n_cm2_s.max(0.0) * years.max(0.0) * 365.25 * 86_400.0
    }
}

/// Activation chain for structural steel radionuclides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActivationInventory {
    /// Co-60 inventory proxy (atoms/cm^3).
    pub co60: f64,
    /// Fe-55 inventory proxy.
    pub fe55: f64,
    /// Mn-54 inventory proxy.
    pub mn54: f64,
}

/// Simple saturation activation under constant flux for irradiation `t_irr`
/// seconds followed by decay `t_cool` seconds.
#[must_use]
pub fn activation_inventory(
    initial_flux_n_cm2_s: f64,
    t_irr_s: f64,
    t_cool_s: f64,
) -> ActivationInventory {
    let flux = initial_flux_n_cm2_s.max(0.0);
    let build = |rate_factor: f64, lambda: f64, half_life_s: f64| -> f64 {
        let _ = (lambda, half_life_s);
        let prod = flux * rate_factor * 1.0e-24;
        let l = std::f64::consts::LN_2 / half_life_s.max(1.0);
        let during = if t_irr_s > 0.0 {
            prod / l * (1.0 - (-l * t_irr_s).exp())
        } else {
            0.0
        };
        during * (-l * t_cool_s.max(0.0)).exp()
    };
    ActivationInventory {
        // Half-lives: Co-60 5.27 y, Fe-55 2.74 y, Mn-54 312.2 d.
        co60: build(1.0e-3, 0.0, 5.27 * 365.25 * 86_400.0),
        fe55: build(2.0e-3, 0.0, 2.74 * 365.25 * 86_400.0),
        mn54: build(5.0e-4, 0.0, 312.2 * 86_400.0),
    }
}

/// Residual decay gamma source power fraction after shutdown using the shared
/// ANS-5.1-style decay heat model.
#[must_use]
pub fn shutdown_decay_gamma_fraction(t_cool_s: f64) -> f64 {
    Ans51DecayHeat::default().heat_fraction(t_cool_s) * 0.4
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dose_conversion_and_dpa_activation_are_consistent() {
        let dose = DoseMap {
            group_flux: vec![1.0e8, 1.0e7],
            group_energy_mev: vec![0.1, 1.0],
        };
        let rate = dose.dose_rate_msv_hr().unwrap_or_else(|e| panic!("{e}"));
        assert!(rate > 0.0);
        let damage = RpvDamageModel::default();
        let fluence = damage.sixty_year_fluence(1.0e10, 60.0);
        assert!(damage.dpa(fluence) > 0.0);
        let inv = activation_inventory(1.0e13, 1.0e7, 0.0);
        let cooled = activation_inventory(1.0e13, 1.0e7, 1.0e7);
        assert!(inv.co60 > 0.0 && inv.fe55 > 0.0 && inv.mn54 > 0.0);
        assert!(cooled.co60 < inv.co60);
        let frac = shutdown_decay_gamma_fraction(86_400.0);
        assert!(frac > 0.0 && frac < 0.1);
    }
}
