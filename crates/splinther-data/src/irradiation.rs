//! Nuclear graphite irradiation-induced dimensional change, creep, and
//! property-degradation correlations used by structural mechanics and thermal
//! feedback models.

use serde::{Deserialize, Serialize};

/// Fast-neutron fluence in $10^{21}\ \text{n/cm}^2$ ($E > 0.18$ MeV) or the
/// corresponding SI-scaled fluence passed by callers; methods operate on the
/// raw fluence unit consistently.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GraphiteIrradiation {
    /// Conductivity degradation coefficient per unit fluence.
    pub conductivity_loss_coeff: f64,
    /// Young's modulus degradation coefficient per unit fluence.
    pub modulus_loss_coeff: f64,
    /// Irradiation creep coefficient $K_{cr}$ (1/(MPa fluence)).
    pub creep_coeff_per_mpa_fluence: f64,
    /// Shrinkage-to-turnaround fluence (same unit as input).
    pub turnaround_fluence: f64,
    /// Volumetric swelling rate after turnaround per unit fluence.
    pub swelling_rate: f64,
}

impl Default for GraphiteIrradiation {
    fn default() -> Self {
        Self {
            conductivity_loss_coeff: 0.18,
            modulus_loss_coeff: 0.12,
            creep_coeff_per_mpa_fluence: 2.5e-5,
            turnaround_fluence: 1.5e21,
            swelling_rate: 1.2e-23,
        }
    }
}

impl GraphiteIrradiation {
    /// Irradiation-induced linear dimensional strain as a function of fast
    /// fluence. Shrinks initially up to `turnaround_fluence`, then swells.
    #[must_use]
    pub fn dimensional_strain(&self, fluence: f64) -> f64 {
        let f = fluence.max(0.0);
        let ft = self.turnaround_fluence.max(1e-30);
        let normalized = f / ft;
        if normalized <= 1.0 {
            // Smooth initial shrinkage reaching about -0.6% at turnaround.
            -0.006 * (1.0 - (1.0 - normalized).max(0.0).powi(2))
        } else {
            -0.006 + self.swelling_rate * (f - ft)
        }
    }

    /// Irradiated Young's modulus degradation factor in `(0, 1]`.
    #[must_use]
    pub fn youngs_modulus_factor(&self, fluence: f64) -> f64 {
        (1.0 / (1.0 + self.modulus_loss_coeff * fluence.max(0.0) / 1.0e21)).clamp(0.05, 1.0)
    }

    /// Irradiated thermal conductivity degradation factor in `(0, 1]`.
    #[must_use]
    pub fn conductivity_factor(&self, fluence: f64) -> f64 {
        (1.0 / (1.0 + self.conductivity_loss_coeff * fluence.max(0.0) / 1.0e21)).clamp(0.05, 1.0)
    }

    /// Irradiation creep strain rate coefficient update under stress in MPa
    /// and fluence rate in 1/s.
    #[must_use]
    pub fn creep_strain_rate(&self, stress_mpa: f64, fluence_rate_per_s: f64) -> f64 {
        self.creep_coeff_per_mpa_fluence * stress_mpa * fluence_rate_per_s.max(0.0)
    }

    /// Analytical Maxwell irradiation-creep stress relaxation under fixed total
    /// strain: $\sigma(\Phi)=\sigma_0\exp(-E K_{cr}\Phi)$.
    #[must_use]
    pub fn maxwell_relaxed_stress_mpa(
        &self,
        initial_stress_mpa: f64,
        youngs_modulus_mpa: f64,
        fluence: f64,
    ) -> f64 {
        initial_stress_mpa
            * (-youngs_modulus_mpa * self.creep_coeff_per_mpa_fluence * fluence.max(0.0)).exp()
    }

    /// Backward-Euler-style step of Maxwell stress relaxation with exact
    /// exponential integrator over `d_fluence`.
    #[must_use]
    pub fn relax_stress_step(
        &self,
        stress_mpa: f64,
        youngs_modulus_mpa: f64,
        d_fluence: f64,
    ) -> f64 {
        self.maxwell_relaxed_stress_mpa(stress_mpa, youngs_modulus_mpa, d_fluence)
    }
}
