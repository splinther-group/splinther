//! Photoatomic interaction data and Klein-Nishina Compton scattering helpers.

use serde::{Deserialize, Serialize};

/// Photoatomic cross sections at a photon energy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhotoatomicCrossSections {
    /// Photon energy grid in eV.
    pub energy_ev: Vec<f64>,
    /// Incoherent (Compton) cross section in barns.
    pub incoherent_barns: Vec<f64>,
    /// Coherent (Rayleigh) cross section in barns.
    pub coherent_barns: Vec<f64>,
    /// Photoelectric absorption cross section in barns.
    pub photoelectric_barns: Vec<f64>,
    /// Pair production cross section in barns.
    pub pair_barns: Vec<f64>,
}

impl PhotoatomicCrossSections {
    /// Total photoatomic interaction cross section at `energy_ev`.
    #[must_use]
    pub fn total_barns(&self, energy_ev: f64) -> f64 {
        let idx = self
            .energy_ev
            .partition_point(|&e| e <= energy_ev)
            .saturating_sub(1)
            .min(self.energy_ev.len().saturating_sub(1));
        self.incoherent_barns.get(idx).copied().unwrap_or(0.0)
            + self.coherent_barns.get(idx).copied().unwrap_or(0.0)
            + self.photoelectric_barns.get(idx).copied().unwrap_or(0.0)
            + self.pair_barns.get(idx).copied().unwrap_or(0.0)
    }
}

/// Classical electron radius squared times pi in barns (Thomson area / π etc.).
const PI_R_E2_BARNS: f64 = 0.024_896_5; // π r_e² in barns (approx)

/// Klein-Nishina differential cross section per electron per steradian
/// (in barns/sr) for incident photon energy `energy_ev`.
#[must_use]
pub fn klein_nishina_differential_barns_sr(energy_ev: f64, cos_theta: f64) -> f64 {
    let e_rest_ev = 510_998.95;
    let alpha = (energy_ev / e_rest_ev).max(1e-9);
    let k = 1.0 / (1.0 + alpha * (1.0 - cos_theta));
    let ratio = k + 1.0 / k - (1.0 - cos_theta * cos_theta);
    0.5 * PI_R_E2_BARNS * k * k * ratio
}

/// Total Klein-Nishina cross section per electron in barns by numerical
/// integration over the unit sphere.
#[must_use]
pub fn klein_nishina_total_barns(energy_ev: f64) -> f64 {
    let n = 512usize;
    let mut sum = 0.0;
    let dmu = 2.0 / n as f64;
    for i in 0..n {
        let mu = -1.0 + (i as f64 + 0.5) * dmu;
        sum +=
            klein_nishina_differential_barns_sr(energy_ev, mu) * dmu * 2.0 * std::f64::consts::PI;
    }
    sum
}

/// Sample a Compton scattering cosine using rejection against the maximum of
/// the Klein-Nishina differential cross section over `[-1, 1]`.
#[must_use]
pub fn sample_compton_cosine(energy_ev: f64, uniform: &mut impl FnMut() -> f64) -> f64 {
    let max_val = (0..64usize)
        .map(|i| klein_nishina_differential_barns_sr(energy_ev, -1.0 + 2.0 * i as f64 / 63.0))
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    for _ in 0..10_000 {
        let mu = 2.0 * uniform() - 1.0;
        if uniform() * max_val <= klein_nishina_differential_barns_sr(energy_ev, mu) {
            return mu;
        }
    }
    0.0
}

/// ICRP-74 effective-dose flux-to-dose conversion factor (approximate
/// interpolation in mrem/hr per photon/(cm^2 s)) for photons in MeV.
#[must_use]
pub fn icrp74_photon_flux_to_dose_factor(energy_mev: f64) -> f64 {
    // Shallow/deep effective dose curve representative values; ANSI/ANS-6.1.1
    // style log-log interpolation.
    let table: [(f64, f64); 11] = [
        (0.01, 0.008),
        (0.02, 0.021),
        (0.03, 0.042),
        (0.05, 0.11),
        (0.1, 0.31),
        (0.2, 0.71),
        (0.5, 2.2),
        (1.0, 4.0),
        (2.0, 6.1),
        (5.0, 12.0),
        (10.0, 22.0),
    ];
    let e = energy_mev.clamp(0.01, 10.0);
    for w in table.windows(2) {
        if e <= w[1].0 {
            let t = (e - w[0].0) / (w[1].0 - w[0].0);
            return w[0].1 * (w[1].1 / w[0].1).powf(t);
        }
    }
    table.last().map_or(0.0, |p| p.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)
        }
    }

    #[test]
    #[allow(clippy::manual_midpoint)]
    fn klein_nishina_angular_distribution_normalizes_and_decreases_with_energy() {
        let total_low = klein_nishina_total_barns(1.0e4);
        let total_high = klein_nishina_total_barns(1.0e6);
        assert!(total_low > total_high && total_high > 0.0);
        let n = 200_000usize;
        let mut rng = Lcg(12345);
        let mut sampled_forward = 0usize;
        let mut integral = 0.0;
        let dmu = 2.0 / n as f64;
        for i in 0..n {
            let mu = -1.0 + (i as f64 + 0.5) * dmu;
            integral +=
                klein_nishina_differential_barns_sr(1.0e5, mu) * 2.0 * std::f64::consts::PI * dmu;
            let sampled = sample_compton_cosine(1.0e5, &mut || rng.next());
            if sampled > 0.5 {
                sampled_forward += 1;
            }
        }
        let analytic = klein_nishina_total_barns(1.0e5);
        assert!((integral - analytic).abs() / analytic < 1e-4);
        // Forward scattering is preferred at 100 keV (plus isotropic-ish base).
        let fraction_forward = sampled_forward as f64 / n as f64;
        let analytic_forward = (0..n)
            .map(|i| {
                let index = i as f64;
                let mu = 0.5 + 0.5 * (index + 0.5) / n as f64;
                klein_nishina_differential_barns_sr(1.0e5, mu)
            })
            .sum::<f64>()
            * (0.5 / n as f64)
            * 2.0
            * std::f64::consts::PI
            / analytic;
        assert!((fraction_forward - analytic_forward).abs() < 0.01);
    }

    #[test]
    fn dose_conversion_increases_with_energy_and_is_positive() {
        let d1 = icrp74_photon_flux_to_dose_factor(0.1);
        let d2 = icrp74_photon_flux_to_dose_factor(1.0);
        assert!(d2 > d1 && d1 > 0.0);
    }
}
