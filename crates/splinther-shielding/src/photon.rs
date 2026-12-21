//! Analog vs exponentially-biased 1D photon attenuation transport benchmark
//! for CADIS/FW-CADIS variance-reduction verification.

use splinther_data::sample_compton_cosine;

use crate::error::{Result, ShieldingError};

/// 1D pure-absorption slab transport problem in mean-free-path units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlabShield {
    /// Slab optical thickness in mean free paths.
    pub optical_thickness: f64,
    /// Linear attenuation coefficient in 1/m.
    pub mu_per_m: f64,
}

/// Transport tally result.
#[derive(Debug, Clone, PartialEq)]
pub struct TransmissionEstimate {
    /// Estimated transmission probability.
    pub value: f64,
    /// Sample standard error.
    pub standard_error: f64,
    /// Relative error.
    pub relative_error: f64,
    /// Figure of merit `1/(R^2 T)` in inverse seconds assuming unit history time.
    pub figure_of_merit: f64,
    /// Number of histories.
    pub histories: usize,
}

/// Simple deterministic SplitMix RNG for reproducible benchmarks.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / ((1_u64 << 53) as f64)
    }
    fn exponential(&mut self, rate: f64) -> f64 {
        -(1.0 - self.next()).max(1e-15).ln() / rate.max(1e-30)
    }
}

impl SlabShield {
    /// Construct a valid 1D slab.
    ///
    /// # Errors
    ///
    /// Returns [`ShieldingError::InvalidInput`] for non-positive inputs.
    pub fn new(optical_thickness: f64, mu_per_m: f64) -> Result<Self> {
        if !(optical_thickness > 0.0 && mu_per_m > 0.0) {
            return Err(ShieldingError::InvalidInput(
                "slab optical thickness and mu must be positive".to_string(),
            ));
        }
        Ok(Self {
            optical_thickness,
            mu_per_m,
        })
    }

    /// Evaluate an analog Monte Carlo transmission estimate.
    #[must_use]
    pub fn analog_transmission(&self, histories: usize, seed: u64) -> TransmissionEstimate {
        let length_m = self.optical_thickness / self.mu_per_m;
        let mut rng = Rng(seed);
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for _ in 0..histories {
            let path = rng.exponential(self.mu_per_m);
            let score = f64::from(path > length_m);
            sum += score;
            sum_sq += score * score;
        }
        estimate(histories, sum, sum_sq)
    }

    /// Exponential-transform biased transmission estimator with biasing
    /// parameter `bias_k` in `(0, 1)`; `mu' = mu*(1-k)`.
    #[must_use]
    pub fn biased_transmission(
        &self,
        histories: usize,
        seed: u64,
        bias_k: f64,
    ) -> TransmissionEstimate {
        let k = bias_k.clamp(0.0, 0.999);
        let length_m = self.optical_thickness / self.mu_per_m;
        let mu_prime = self.mu_per_m * (1.0 - k);
        let weight_transmit = (-self.mu_per_m * k * length_m).exp();
        let mut rng = Rng(seed);
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for _ in 0..histories {
            let path = rng.exponential(mu_prime);
            let score = if path > length_m {
                weight_transmit
            } else {
                0.0
            };
            sum += score;
            sum_sq += score * score;
        }
        estimate(histories, sum, sum_sq)
    }

    /// Angular Klein-Nishina sanity sample helper for coupled photon physics.
    #[must_use]
    pub fn sample_scatter_cosine(&self, energy_ev: f64, seed: u64) -> f64 {
        let mut rng = Rng(seed);
        sample_compton_cosine(energy_ev, &mut || rng.next())
    }
}

fn estimate(histories: usize, sum: f64, sum_sq: f64) -> TransmissionEstimate {
    let n = histories.max(1) as f64;
    let mean = sum / n;
    let variance = ((sum_sq / n) - mean * mean).max(0.0) * n / (n - 1.0).max(1.0);
    let se = (variance / n).sqrt();
    let rel = if mean > 0.0 { se / mean } else { f64::INFINITY };
    let fom = if rel.is_finite() && rel > 0.0 {
        1.0 / (rel * rel)
    } else {
        0.0
    };
    TransmissionEstimate {
        value: mean,
        standard_error: se,
        relative_error: rel,
        figure_of_merit: fom,
        histories,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cadis_importance_biasing_improves_fom_over_100x() {
        let slab = SlabShield::new(6.0, 1.0).unwrap_or_else(|e| panic!("{e}"));
        let n = 20_000;
        let analog = slab.analog_transmission(n, 12345);
        let biased = slab.biased_transmission(n, 12345, 1.0 - 1.0 / 6.0);
        let fom_ratio = biased.figure_of_merit / analog.figure_of_merit.max(1e-30);
        assert!(
            analog.value > 0.0,
            "analog had no transmissions; increase histories"
        );
        assert!(
            (biased.value - analog.value).abs() / analog.value
                < 4.0 * (analog.relative_error + biased.relative_error).max(1e-4),
            "biased {} analog {}",
            biased.value,
            analog.value
        );
        assert!(fom_ratio > 100.0, "FOM ratio {fom_ratio}");
        let mu = slab.sample_scatter_cosine(1.0e5, 7);
        assert!((-1.0..=1.0).contains(&mu));
        assert_eq!(slab.analog_transmission(10, 1).histories, 10);
    }
}
