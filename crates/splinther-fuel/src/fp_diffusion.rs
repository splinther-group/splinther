//! 1D spherical Fickian fission-product diffusion with decay and surface sink.
//!
//! Crank-Nicolson finite-volume discretization on concentric spherical shells:
//! $\partial C/\partial t = r^{-2}\partial_r(r^2 D \partial_r C) - \lambda C$.

use crate::error::{FuelError, Result};

/// Radial spherical diffusion solver.
#[derive(Debug, Clone)]
pub struct SphericalDiffusion {
    /// Number of radial shells.
    pub cells: usize,
    /// Sphere radius in metres.
    pub radius_m: f64,
    /// Diffusivity in m^2/s.
    pub diffusivity_m2_s: f64,
    /// Radioactive decay constant in 1/s.
    pub decay_per_s: f64,
}

/// Result of a spherical diffusion time integration.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffusionResult {
    /// Radial shell concentrations (normalized initial mean = 1).
    pub concentration: Vec<f64>,
    /// Cumulative fraction released across the outer surface.
    pub release_fraction: f64,
    /// Radius coordinates of shell centres in metres.
    pub centers_m: Vec<f64>,
}

impl SphericalDiffusion {
    /// Construct a radial diffusion solver.
    ///
    /// # Errors
    ///
    /// Returns [`FuelError::InvalidInput`] for invalid geometry or cells.
    pub fn new(
        cells: usize,
        radius_m: f64,
        diffusivity_m2_s: f64,
        decay_per_s: f64,
    ) -> Result<Self> {
        if cells < 2
            || radius_m <= 0.0
            || !radius_m.is_finite()
            || diffusivity_m2_s < 0.0
            || decay_per_s < 0.0
        {
            return Err(FuelError::InvalidInput(
                "invalid spherical diffusion parameters".to_string(),
            ));
        }
        Ok(Self {
            cells,
            radius_m,
            diffusivity_m2_s,
            decay_per_s,
        })
    }

    fn shell_geometry(&self) -> (Vec<f64>, Vec<f64>) {
        let dr = self.radius_m / self.cells as f64;
        let volumes: Vec<f64> = (0..self.cells)
            .map(|i| {
                let r0 = i as f64 * dr;
                let r1 = (i + 1) as f64 * dr;
                4.0 / 3.0 * std::f64::consts::PI * (r1.powi(3) - r0.powi(3))
            })
            .collect();
        (volumes, vec![dr; self.cells])
    }

    fn apply_operator(&self, c: &[f64], volumes: &[f64], dr: f64, out: &mut [f64]) {
        let d = self.diffusivity_m2_s;
        let n = self.cells;
        let face_flux = |r: f64, diff: f64| 4.0 * std::f64::consts::PI * r * r * diff;
        for i in 0..n {
            let mut net = 0.0;
            if i + 1 < n {
                let r_face = (i + 1) as f64 * dr;
                let flux = face_flux(r_face, d) * (c[i + 1] - c[i]) / dr;
                net += flux;
            } else {
                // Dirichlet zero at outer sphere surface (distance dr/2).
                let r_face = self.radius_m;
                let flux = face_flux(r_face, d) * (0.0 - c[i]) / (0.5 * dr);
                net += flux;
            }
            if i > 0 {
                let r_face = i as f64 * dr;
                let flux = face_flux(r_face, d) * (c[i] - c[i - 1]) / dr;
                net -= flux;
            }
            out[i] = net / volumes[i] - self.decay_per_s * c[i];
        }
    }

    fn step_cn(&self, c: &[f64], volumes: &[f64], dr: f64, dt: f64) -> Result<Vec<f64>> {
        let n = self.cells;
        let mut lc = vec![0.0; n];
        self.apply_operator(c, volumes, dr, &mut lc);
        // RHS = C + dt/2 * L(C)
        let mut rhs: Vec<f64> = (0..n).map(|i| c[i] + 0.5 * dt * lc[i]).collect();
        // Build I - dt/2 L for tridiagonal Thomas solve using sparse matrix-vector coefficients.
        // Compute columns effect via direct formula.
        let mut lower = vec![0.0; n];
        let mut diag = vec![1.0; n];
        let mut upper = vec![0.0; n];
        let d = self.diffusivity_m2_s;
        for i in 0..n {
            let vol = volumes[i];
            let mut diag_l = -self.decay_per_s;
            if i + 1 < n {
                let r_face = (i + 1) as f64 * dr;
                let coeff = 4.0 * std::f64::consts::PI * r_face * r_face * d / dr / vol;
                diag_l -= coeff;
                // L contributes +coeff to row i col i+1
                upper[i] = -0.5 * dt * coeff;
            } else {
                let r_face = self.radius_m;
                let coeff = 4.0 * std::f64::consts::PI * r_face * r_face * d / (0.5 * dr) / vol;
                diag_l -= coeff;
            }
            if i > 0 {
                let r_face = i as f64 * dr;
                let coeff = 4.0 * std::f64::consts::PI * r_face * r_face * d / dr / vol;
                diag_l -= coeff;
                lower[i] = -0.5 * dt * coeff;
            }
            diag[i] = 1.0 - 0.5 * dt * diag_l;
        }
        // Thomas algorithm.
        for i in 1..n {
            let w = lower[i] / diag[i - 1];
            diag[i] -= w * upper[i - 1];
            rhs[i] -= w * rhs[i - 1];
        }
        let mut c_new = vec![0.0; n];
        c_new[n - 1] = rhs[n - 1] / diag[n - 1];
        for i in (0..n - 1).rev() {
            c_new[i] = (rhs[i] - upper[i] * c_new[i + 1]) / diag[i];
        }
        if c_new.iter().any(|v| !v.is_finite()) {
            return Err(FuelError::Solver(
                "non-finite spherical diffusion state".to_string(),
            ));
        }
        Ok(c_new)
    }

    /// Integrate from a normalized uniform initial concentration for `t_end_s`
    /// using `steps` Crank-Nicolson substeps.
    ///
    /// # Errors
    ///
    /// Returns [`FuelError::InvalidInput`] for non-positive time/steps or
    /// solver failure.
    pub fn evolve(&self, t_end_s: f64, steps: usize) -> Result<DiffusionResult> {
        if t_end_s <= 0.0 || !t_end_s.is_finite() || steps == 0 {
            return Err(FuelError::InvalidInput(
                "diffusion time and steps must be positive".to_string(),
            ));
        }
        let (volumes, _) = self.shell_geometry();
        let dr = self.radius_m / self.cells as f64;
        let mut c = vec![1.0; self.cells];
        let initial_total: f64 = c.iter().zip(&volumes).map(|(v, vol)| v * vol).sum();
        let dt = t_end_s / steps as f64;
        for _ in 0..steps {
            c = self.step_cn(&c, &volumes, dr, dt)?;
        }
        let remaining: f64 = c.iter().zip(&volumes).map(|(v, vol)| v * vol).sum();
        let release_fraction = (1.0 - remaining / initial_total).clamp(0.0, 1.0);
        let centers = (0..self.cells).map(|i| (i as f64 + 0.5) * dr).collect();
        Ok(DiffusionResult {
            concentration: c,
            release_fraction,
            centers_m: centers,
        })
    }
}

/// Analytical Crank/Booth spherical release fraction for constant diffusivity,
/// zero surface concentration and negligible decay:
/// $F = 1 - \frac{6}{\pi^2}\sum_{n\ge1} n^{-2}\exp(-n^2\pi^2 D t/a^2)$.
#[must_use]
pub fn booth_release_fraction(diffusivity_m2_s: f64, radius_m: f64, t_s: f64, terms: usize) -> f64 {
    if diffusivity_m2_s <= 0.0 || radius_m <= 0.0 || t_s <= 0.0 {
        return 0.0;
    }
    let tau = diffusivity_m2_s * t_s / (radius_m * radius_m);
    let pi2 = std::f64::consts::PI.powi(2);
    let mut sum = 0.0;
    for n in 1..=terms.max(1) {
        let nf = n as f64;
        sum += 1.0 / (nf * nf) * (-nf * nf * pi2 * tau).exp();
    }
    (1.0 - 6.0 / pi2 * sum).clamp(0.0, 1.0)
}

/// Arrhenius diffusivity $D(T)=D_0\exp(-Q/(RT))$ using `libm` exponential for
/// deterministic cross-platform behavior.
#[must_use]
pub fn arrhenius_diffusivity(pre_exponential_m2_s: f64, activation_j_mol: f64, temp_k: f64) -> f64 {
    const R_GAS: f64 = 8.314_462_618;
    pre_exponential_m2_s * libm::exp(-activation_j_mol / (R_GAS * temp_k.max(1.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spherical_diffusion_matches_crank_booth_series() {
        let radius = 4.0e-4;
        let d = 1.0e-11;
        let t = 0.1 * radius * radius / d; // dimensionless Fourier number 0.1
        let solver = SphericalDiffusion::new(400, radius, d, 0.0).unwrap_or_else(|e| panic!("{e}"));
        let result = solver.evolve(t, 400).unwrap_or_else(|e| panic!("{e}"));
        let analytic = booth_release_fraction(d, radius, t, 2000);
        let rel = (result.release_fraction - analytic).abs() / analytic.abs().max(1e-12);
        assert!(
            rel < 1e-4,
            "numeric {} analytic {analytic} rel {rel}",
            result.release_fraction
        );
    }

    #[test]
    fn arrhenius_diffusivity_increases_with_temperature() {
        let d1 = arrhenius_diffusivity(1e-8, 2.0e5, 900.0);
        let d2 = arrhenius_diffusivity(1e-8, 2.0e5, 1600.0);
        assert!(d2 > d1 && d1 > 0.0);
    }
}
