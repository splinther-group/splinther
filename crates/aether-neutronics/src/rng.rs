//! Deterministic per-particle RNG streams.
//!
//! Each particle's stream is seeded from `(global_seed, batch_index, particle_id)`
//! using a splittable SplitMix/Xoshiro construction, so results are bit-exact
//! regardless of the number of worker threads.

use glam::DVec3;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

/// Mix a 64-bit value with the SplitMix64 finalizer.
#[must_use]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Combine global seed, batch, and particle id into a unique stream seed.
#[must_use]
pub fn stream_seed(global_seed: u64, batch_index: u32, particle_id: u64) -> u64 {
    let a = global_seed ^ splitmix64(u64::from(batch_index) + 0x9E37_79B9_7F4A_7C15);
    splitmix64(a ^ splitmix64(particle_id.wrapping_add(0xD1B5_4A32_D192_ED03)))
}

/// Per-particle random number generator.
#[derive(Debug, Clone)]
pub struct ParticleRng {
    inner: Xoshiro256PlusPlus,
}

impl ParticleRng {
    /// Construct a deterministic stream for a particle.
    #[must_use]
    pub fn new(global_seed: u64, batch_index: u32, particle_id: u64) -> Self {
        Self {
            inner: Xoshiro256PlusPlus::seed_from_u64(stream_seed(
                global_seed,
                batch_index,
                particle_id,
            )),
        }
    }

    /// Uniform random value in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        self.inner.random::<f64>()
    }

    /// Uniform random value strictly greater than 0 and `<= 1` for logarithms.
    pub fn uniform_open(&mut self) -> f64 {
        (1.0 - self.uniform()).clamp(f64::MIN_POSITIVE, 1.0)
    }

    /// Standard normal random variate via Box-Muller.
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform_open();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Sample a unit direction isotropically on the sphere.
    pub fn direction(&mut self) -> DVec3 {
        let mu = 2.0 * self.uniform() - 1.0;
        let sin_theta = (1.0 - mu * mu).max(0.0).sqrt();
        let phi = std::f64::consts::TAU * self.uniform();
        DVec3::new(sin_theta * phi.cos(), sin_theta * phi.sin(), mu)
    }

    /// Uniform integer in `0..n` (returns 0 when `n == 0`).
    pub fn index(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            ((self.uniform() * n as f64) as usize).min(n - 1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_are_deterministic_and_distinct() {
        let mut a = ParticleRng::new(42, 3, 7);
        let mut b = ParticleRng::new(42, 3, 7);
        let mut c = ParticleRng::new(42, 3, 8);
        let seq_a: Vec<f64> = (0..8).map(|_| a.uniform()).collect();
        let seq_b: Vec<f64> = (0..8).map(|_| b.uniform()).collect();
        let seq_c: Vec<f64> = (0..8).map(|_| c.uniform()).collect();
        assert_eq!(seq_a, seq_b);
        assert_ne!(seq_a, seq_c);
        assert!(seq_a.iter().all(|v| (0.0..1.0).contains(v)));
    }

    #[test]
    fn direction_is_unit_length_and_uniform_roughly() {
        let mut rng = ParticleRng::new(1, 0, 0);
        let n = 20_000_u32;
        let mut sum = DVec3::ZERO;
        for _ in 0..n {
            let d = rng.direction();
            assert!((d.length() - 1.0).abs() < 1e-12);
            sum += d;
        }
        assert!((sum.length() / f64::from(n)) < 0.02);
        let z = rng.normal();
        assert!(z.is_finite());
    }
}
