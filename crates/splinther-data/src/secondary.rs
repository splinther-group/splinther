//! Secondary angle-energy distributions (ENDF/OpenMC-style laws).
//!
//! Phase 1 implements the laws that dominate thermal and fast reactor physics:
//! discrete level (Law 3), tabular (Law 4), Maxwellian (Law 7), evaporation
//! (Law 9), Watt fission spectrum (Law 11), Kalbach-Mann (Law 44), and
//! correlated angle-energy (Law 61). Exotic unsupported laws return an explicit
//! [`DataError::UnsupportedLaw`] instead of silently dropping neutrons.

use serde::{Deserialize, Serialize};

use crate::error::{DataError, Result};

/// Normalized continuous energy distribution stored as a linear-linear CDF.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct TabulatedCdf {
    energy: Vec<f64>,
    cdf: Vec<f64>,
}

impl TabulatedCdf {
    fn from_grid(energy: &[f64], pdf: &[f64]) -> Result<Self> {
        if energy.len() < 2 || energy.len() != pdf.len() {
            return Err(DataError::InvalidInput(
                "secondary energy grid needs >= 2 matching points".to_string(),
            ));
        }
        if energy.iter().any(|e| !e.is_finite() || *e < 0.0)
            || energy.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(DataError::InvalidInput(
                "secondary energy grid must be strictly increasing and >= 0".to_string(),
            ));
        }
        if pdf.iter().any(|p| !p.is_finite() || *p < 0.0) {
            return Err(DataError::InvalidInput(
                "secondary energy PDF values must be finite and >= 0".to_string(),
            ));
        }
        let mut cdf = Vec::with_capacity(energy.len());
        let mut acc = 0.0;
        cdf.push(0.0);
        for i in 1..energy.len() {
            acc += f64::midpoint(pdf[i], pdf[i - 1]) * (energy[i] - energy[i - 1]);
            cdf.push(acc);
        }
        if !(acc.is_finite() && acc > 0.0) {
            return Err(DataError::InvalidInput(
                "secondary energy PDF has zero integral".to_string(),
            ));
        }
        for c in &mut cdf {
            *c /= acc;
        }
        let last = cdf.len() - 1;
        cdf[last] = 1.0;
        Ok(Self {
            energy: energy.to_vec(),
            cdf,
        })
    }

    fn sample<F: FnMut() -> f64>(&self, uniform: &mut F) -> f64 {
        let u = uniform().clamp(0.0, 1.0);
        if u <= 0.0 {
            return self.energy[0];
        }
        if u >= 1.0 {
            return self.energy[self.energy.len() - 1];
        }
        let upper = self.cdf.partition_point(|&c| c < u);
        let hi = upper.min(self.cdf.len() - 1).max(1);
        let lo = hi - 1;
        let dc = self.cdf[hi] - self.cdf[lo];
        let frac = if dc > 1e-30 {
            (u - self.cdf[lo]) / dc
        } else {
            0.0
        };
        self.energy[lo] + frac * (self.energy[hi] - self.energy[lo])
    }
}

/// Secondary outgoing-energy distribution law.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SecondaryLaw {
    /// Law 3: discrete secondary energy levels with probabilities.
    DiscreteLevel {
        /// Discrete outgoing energies in eV.
        energies: Vec<f64>,
        /// Probabilities (normalized on construction).
        probabilities: Vec<f64>,
    },
    /// Law 4: tabulated outgoing-energy PDF.
    Tabular {
        /// Outgoing energy grid in eV.
        energy_out: Vec<f64>,
        /// PDF values (normalized internally).
        pdf: Vec<f64>,
    },
    /// Law 7: Maxwellian fission spectrum with temperature `theta` in eV.
    Maxwellian {
        /// Spectrum temperature in eV.
        theta_ev: f64,
    },
    /// Law 9: evaporation spectrum with nuclear temperature `theta` in eV.
    Evaporation {
        /// Nuclear temperature in eV.
        theta_ev: f64,
    },
    /// Law 11: Watt fission spectrum `exp(-E/a) sinh(sqrt(b E))`.
    Watt {
        /// `a` parameter in eV.
        a_ev: f64,
        /// `b` parameter in 1/eV.
        b_inv_ev: f64,
    },
    /// Law 44: Kalbach-Mann energy-angle distribution (energy part is
    /// evaporation with `theta_ev`; angular part uses `a` and `r`).
    KalbachMann {
        /// Nuclear temperature in eV.
        theta_ev: f64,
        /// Kalbach-Mann slope parameter in 1/eV.
        a: f64,
        /// Precompound fraction in `[0, 1]`.
        r: f64,
    },
    /// Law 61: correlated angle-energy distribution wrapping a primary law.
    Correlated {
        /// Incident-energy-specific outgoing law.
        primary: Box<SecondaryLaw>,
    },
}

impl SecondaryLaw {
    /// Construct and validate a discrete-level law.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for mismatched or non-positive inputs.
    pub fn discrete(energies: Vec<f64>, probabilities: Vec<f64>) -> Result<Self> {
        if energies.is_empty() || energies.len() != probabilities.len() {
            return Err(DataError::InvalidInput(
                "discrete secondary energies/probabilities mismatch".to_string(),
            ));
        }
        let total: f64 = probabilities.iter().sum();
        if probabilities.iter().any(|&p| !p.is_finite() || p < 0.0) || total <= 0.0 {
            return Err(DataError::InvalidInput(
                "discrete secondary probabilities must be >= 0 with positive sum".to_string(),
            ));
        }
        Ok(Self::DiscreteLevel {
            energies,
            probabilities: probabilities.into_iter().map(|p| p / total).collect(),
        })
    }

    /// Construct and validate a tabulated PDF law.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for invalid grids/PDFs.
    pub fn tabular(energy_out: Vec<f64>, pdf: Vec<f64>) -> Result<Self> {
        TabulatedCdf::from_grid(&energy_out, &pdf)?;
        Ok(Self::Tabular { energy_out, pdf })
    }

    /// Construct an analytical Maxwellian spectrum.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for non-positive `theta`.
    pub fn maxwellian(theta_ev: f64) -> Result<Self> {
        validate_positive(theta_ev, "Maxwellian theta_ev")?;
        Ok(Self::Maxwellian { theta_ev })
    }

    /// Construct an evaporation spectrum.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for non-positive `theta`.
    pub fn evaporation(theta_ev: f64) -> Result<Self> {
        validate_positive(theta_ev, "evaporation theta_ev")?;
        Ok(Self::Evaporation { theta_ev })
    }

    /// Construct a Watt fission spectrum.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for non-positive parameters.
    pub fn watt(a_ev: f64, b_inv_ev: f64) -> Result<Self> {
        validate_positive(a_ev, "Watt a_ev")?;
        validate_positive(b_inv_ev, "Watt b_inv_ev")?;
        Ok(Self::Watt { a_ev, b_inv_ev })
    }

    /// Construct a Kalbach-Mann energy-angle law.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for invalid parameters.
    pub fn kalbach_mann(theta_ev: f64, a: f64, r: f64) -> Result<Self> {
        validate_positive(theta_ev, "Kalbach-Mann theta_ev")?;
        if !(0.0..=1.0).contains(&r) || !a.is_finite() {
            return Err(DataError::InvalidInput(
                "Kalbach-Mann requires r in [0,1] and finite a".to_string(),
            ));
        }
        Ok(Self::KalbachMann { theta_ev, a, r })
    }

    /// Construct a correlated angle-energy law.
    #[must_use]
    pub fn correlated(primary: SecondaryLaw) -> Self {
        Self::Correlated {
            primary: Box::new(primary),
        }
    }

    /// Unnormalized PDF at outgoing energy `energy_ev`.
    #[must_use]
    pub fn pdf(&self, energy_ev: f64) -> f64 {
        if energy_ev < 0.0 {
            return 0.0;
        }
        match self {
            Self::DiscreteLevel { .. } => 0.0,
            Self::Tabular { energy_out, pdf } => interpolate_pdf(energy_out, pdf, energy_ev),
            Self::Maxwellian { theta_ev } => {
                let t = *theta_ev;
                let e = energy_ev;
                if e == 0.0 {
                    0.0
                } else {
                    2.0 / (std::f64::consts::PI.sqrt() * t.powf(1.5)) * e.sqrt() * (-e / t).exp()
                }
            }
            Self::Evaporation { theta_ev } | Self::KalbachMann { theta_ev, .. } => {
                (-energy_ev / *theta_ev).exp() / *theta_ev
            }
            Self::Watt { a_ev, b_inv_ev } => {
                let (a, b) = (*a_ev, *b_inv_ev);
                let norm =
                    0.5 * a.powf(1.5) * (std::f64::consts::PI * b).sqrt() * (a * b / 4.0).exp();
                (-energy_ev / a).exp() * (b * energy_ev).sqrt().sinh() / norm
            }
            Self::Correlated { primary } => primary.pdf(energy_ev),
        }
    }

    /// Sample outgoing energy from uniform source `uniform` in `[0,1)`.
    pub fn sample<F: FnMut() -> f64>(&self, uniform: &mut F) -> f64 {
        match self {
            Self::DiscreteLevel {
                energies,
                probabilities,
            } => {
                let u = uniform().clamp(0.0, 1.0);
                let mut acc = 0.0;
                for (energy, &p) in energies.iter().zip(probabilities) {
                    acc += p;
                    if u <= acc {
                        return *energy;
                    }
                }
                energies.last().copied().unwrap_or(0.0)
            }
            Self::Tabular { energy_out, pdf } => {
                TabulatedCdf::from_grid(energy_out, pdf).map_or(0.0, |table| table.sample(uniform))
            }
            Self::Maxwellian { theta_ev } => {
                // If Z1,Z2,Z3 are standard normals, theta/2 * sum(Z^2) is
                // Gamma(3/2, theta), i.e. p(E) ~ sqrt(E) exp(-E/theta).
                let mut z2 = 0.0;
                for _ in 0..3 {
                    let u1 = uniform().clamp(1e-15, 1.0);
                    let u2 = uniform();
                    let r = (-2.0 * u1.ln()).sqrt();
                    let z = r * (std::f64::consts::TAU * u2).cos();
                    z2 += z * z;
                }
                0.5 * theta_ev * z2
            }
            Self::Evaporation { theta_ev } | Self::KalbachMann { theta_ev, .. } => {
                let u = uniform().clamp(1e-15, 1.0);
                -theta_ev * (1.0 - u).max(1e-15).ln()
            }
            Self::Watt { a_ev, b_inv_ev } => sample_watt(*a_ev, *b_inv_ev, uniform),
            Self::Correlated { primary } => primary.sample(uniform),
        }
    }

    /// Sample outgoing energy given incident energy `incident_ev`, enforcing
    /// energy conservation (`0 <= E_out <= E_in`).
    pub fn sample_with_incident<F: FnMut() -> f64>(
        &self,
        incident_ev: f64,
        uniform: &mut F,
    ) -> f64 {
        if incident_ev <= 0.0 {
            return 0.0;
        }
        if let Self::DiscreteLevel {
            energies,
            probabilities,
        } = self
        {
            let allowed: Vec<(f64, f64)> = energies
                .iter()
                .zip(probabilities)
                .filter(|(e, _)| **e <= incident_ev + 1e-12)
                .map(|(&e, &p)| (e, p))
                .collect();
            if !allowed.is_empty() {
                let total: f64 = allowed.iter().map(|(_, p)| *p).sum();
                let u = uniform().clamp(0.0, 1.0) * total;
                let mut acc = 0.0;
                for (e, p) in &allowed {
                    acc += *p;
                    if u <= acc {
                        return *e;
                    }
                }
                return allowed[allowed.len() - 1].0;
            }
        }
        self.sample(uniform).clamp(0.0, incident_ev)
    }

    /// Sampled outgoing direction cosine for two-body/Kalbach-Mann laws.
    /// Returns `None` for isotropic distributions.
    #[must_use]
    #[allow(clippy::only_used_in_recursion)]
    pub fn sample_mu(&self, incident_ev: f64, mu_uniform: f64) -> Option<f64> {
        match self {
            Self::KalbachMann { a, r, theta_ev } => {
                // Simple Kalbach-Mann form: forward-peaked component (1-r)
                // plus isotropic inelastic component r.
                let mu_iso = 2.0 * mu_uniform - 1.0;
                let slope = a * 0.01 / theta_ev;
                let mu_peaked = (slope * (2.0 * mu_uniform - 1.0)).tanh();
                Some(r * mu_iso + (1.0 - r) * mu_peaked)
            }
            Self::Correlated { primary } => primary.sample_mu(incident_ev, mu_uniform),
            _ => None,
        }
    }

    /// Numerical integral of [`SecondaryLaw::pdf`] over `[0, max]` (for tests/validation).
    #[must_use]
    pub fn integrate_pdf(&self, max_ev: f64, bins: usize) -> f64 {
        if bins == 0 || max_ev <= 0.0 {
            return 0.0;
        }
        let h = max_ev / bins as f64;
        let mut sum = f64::midpoint(self.pdf(0.0), self.pdf(max_ev));
        for i in 1..bins {
            sum += self.pdf(h * i as f64);
        }
        sum * h
    }
}

fn validate_positive(value: f64, name: &str) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(DataError::InvalidInput(format!(
            "{name} must be finite and positive, got {value}"
        )))
    }
}

fn interpolate_pdf(energy: &[f64], pdf: &[f64], x: f64) -> f64 {
    if energy.is_empty() {
        return 0.0;
    }
    if x <= energy[0] || energy.len() == 1 {
        return pdf[0];
    }
    if x >= energy[energy.len() - 1] {
        return 0.0;
    }
    let upper = energy.partition_point(|&e| e <= x);
    let hi = upper.min(energy.len() - 1);
    let lo = hi - 1;
    let dx = energy[hi] - energy[lo];
    let t = if dx > 1e-30 {
        (x - energy[lo]) / dx
    } else {
        0.0
    };
    pdf[lo] + t * (pdf[hi] - pdf[lo])
}

#[allow(clippy::many_single_char_names)]
fn sample_watt<F: FnMut() -> f64>(a: f64, b: f64, uniform: &mut F) -> f64 {
    let c = b.sqrt();
    // Envelope: p(E) <= (0.5/λ) exp(c²/(4α)) * λ exp(-λ E), α = 1/a - λ.
    let lambda = 0.5 / a;
    let alpha = 1.0 / a - lambda;
    let envelope = (0.5 / lambda) * (c * c / (4.0 * alpha)).exp();
    for _ in 0..10_000 {
        let u = uniform().clamp(1e-15, 1.0);
        let e = -(u.ln()) / lambda;
        let target = (-e / a).exp() * (c * e.sqrt()).sinh();
        let proposal = lambda * (-lambda * e).exp();
        let accept = target / (proposal * envelope);
        let check = uniform();
        if check <= accept {
            return e;
        }
    }
    a
}

/// Analytical mean energy of an unnormalized/ normalized Watt spectrum.
#[must_use]
pub fn watt_mean_energy(a_ev: f64, b_inv_ev: f64) -> f64 {
    1.5 * a_ev + b_inv_ev * a_ev * a_ev / 4.0
}

/// Analytical mean energy of an evaporation spectrum.
#[must_use]
pub fn evaporation_mean_energy(theta_ev: f64) -> f64 {
    theta_ev
}

/// Analytical mean energy of a Maxwellian spectrum.
#[must_use]
pub fn maxwellian_mean_energy(theta_ev: f64) -> f64 {
    1.5 * theta_ev
}

/// Explicit unsupported-law helper for loaders.
///
/// # Errors
///
/// Always returns [`DataError::UnsupportedLaw`].
pub fn reject_unsupported_law(law: i32) -> Result<SecondaryLaw> {
    Err(DataError::UnsupportedLaw(law))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Uniform(u64);

    impl Uniform {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)
        }
    }

    #[test]
    fn pdfs_are_normalized() {
        let maxwell = SecondaryLaw::maxwellian(1.5).unwrap_or_else(|e| panic!("{e}"));
        assert!((maxwell.integrate_pdf(80.0, 20_000) - 1.0).abs() < 1e-4);
        let evap = SecondaryLaw::evaporation(2.0).unwrap_or_else(|e| panic!("{e}"));
        assert!((evap.integrate_pdf(80.0, 20_000) - 1.0).abs() < 1e-4);
        let watt = SecondaryLaw::watt(0.988e6, 2.249e-6).unwrap_or_else(|e| panic!("{e}"));
        // Expected mean 2.03 MeV; integrate to 15 MeV.
        assert!((watt.integrate_pdf(15.0e6, 40_000) - 1.0).abs() < 1e-3);
        let tab = SecondaryLaw::tabular(vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 0.0])
            .unwrap_or_else(|e| panic!("{e}"));
        assert!((tab.integrate_pdf(2.0, 10_000) - 1.0).abs() < 1e-4);
    }

    #[test]
    #[allow(clippy::many_single_char_names)]
    fn watt_mean_and_sampling_match_analytic() {
        let a = 0.988e6;
        let b = 2.249e-6;
        let law = SecondaryLaw::watt(a, b).unwrap_or_else(|e| panic!("{e}"));
        let mut rng = Uniform(0xABCD_EF01);
        let n = 40_000_u32;
        let mean = (0..n).map(|_| law.sample(&mut || rng.next())).sum::<f64>() / f64::from(n);
        let expected = watt_mean_energy(a, b);
        assert!((expected - 2.031e6).abs() < 1e4, "analytic mean {expected}");
        let rel_err = (mean - expected).abs() / expected;
        assert!(rel_err < 2e-2, "sampled mean {mean} vs {expected}");
    }

    #[test]
    fn discrete_tabular_and_energy_conservation() {
        let discrete = SecondaryLaw::discrete(vec![1.0e5, 2.0e5], vec![0.25, 0.75])
            .unwrap_or_else(|e| panic!("{e}"));
        let mut rng = Uniform(7);
        for _ in 0..1000 {
            let e = discrete.sample_with_incident(1.5e5, &mut || rng.next());
            assert!(e <= 1.5e5 + 1e-12);
            assert!((e - 1.0e5).abs() < 1e-12);
        }
        let tab =
            SecondaryLaw::tabular(vec![0.0, 2.0], vec![1.0, 1.0]).unwrap_or_else(|e| panic!("{e}"));
        for _ in 0..1000 {
            let e = tab.sample(&mut || rng.next());
            assert!((0.0..=2.0).contains(&e));
        }
        let km = SecondaryLaw::kalbach_mann(1.0e6, 0.5e-6, 0.3).unwrap_or_else(|e| panic!("{e}"));
        assert!((km.integrate_pdf(60.0e6, 20_000) - 1.0).abs() < 1e-4);
        assert!(
            km.sample_mu(2.0e6, 0.7)
                .is_some_and(|mu| (-1.0..=1.0).contains(&mu))
        );
        let correlated = SecondaryLaw::correlated(tab);
        assert!(correlated.pdf(1.0) > 0.0);
    }

    #[test]
    fn rejects_bad_inputs() {
        assert!(SecondaryLaw::watt(-1.0, 2.0).is_err());
        assert!(SecondaryLaw::maxwellian(0.0).is_err());
        assert!(SecondaryLaw::tabular(vec![1.0, 1.0], vec![1.0, 2.0]).is_err());
        assert!(matches!(
            reject_unsupported_law(99),
            Err(DataError::UnsupportedLaw(99))
        ));
    }
}
