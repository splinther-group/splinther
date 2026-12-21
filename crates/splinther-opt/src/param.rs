//! SIMP density parameterization: Helmholtz PDE filter and smooth Heaviside
//! projection with exact chain-rule vector-Jacobian products.
//!
//! The density filter solves the screened Poisson (Helmholtz) equation
//! $$-r_{\min}^2 \nabla^2 \tilde{\theta} + \tilde{\theta} = \theta$$
//! with zero-gradient boundaries on a regular voxel grid. The filtered field
//! is projected with
//! $$\bar{\theta} = \frac{\tanh(\beta\eta) + \tanh(\beta(\tilde{\theta}-\eta))}
//! {\tanh(\beta\eta) + \tanh(\beta(1-\eta))}.$$
//!
//! # References
//! * O. Sigmund and J. Petersson, *Struct. Multidiscip. Optim.* 16 (1998)
//!   141–150 (density filter).
//! * F. Wang, B. S. Lazarov, O. Sigmund, *Struct. Multidiscip. Optim.* 43
//!   (2011) 767–784 (Heaviside projection and continuation).
//! * M. P. Bendsøe and O. Sigmund, *Topology Optimization: Theory, Methods,
//!   and Applications* (Springer, 2004).

use crate::error::{OptError, Result};

/// Regular-grid Helmholtz PDE density filter.
#[derive(Debug, Clone, PartialEq)]
pub struct HelmholtzFilter {
    /// Grid dimensions `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Uniform grid spacing in centimetres.
    pub spacing_cm: f64,
    /// Minimum filter/manufacturable feature radius in centimetres.
    pub radius_cm: f64,
}

impl HelmholtzFilter {
    /// Construct a validated filter.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidInput`] for zero dimensions or non-positive
    /// spacing/radius.
    pub fn new(dims: [usize; 3], spacing_cm: f64, radius_cm: f64) -> Result<Self> {
        if dims.contains(&0) || spacing_cm <= 0.0 || radius_cm <= 0.0 {
            return Err(OptError::InvalidInput(
                "Helmholtz filter requires positive dims, spacing and radius".to_string(),
            ));
        }
        Ok(Self {
            dims,
            spacing_cm,
            radius_cm,
        })
    }

    /// Number of voxels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// Whether the grid is empty (always false for validated filters).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn index(&self, i: usize, j: usize, k: usize) -> usize {
        k * self.dims[1] * self.dims[0] + j * self.dims[0] + i
    }

    /// Apply the SPD Helmholtz operator `H u`.
    #[must_use]
    pub fn operator(&self, u: &[f64]) -> Vec<f64> {
        let coeff = (self.radius_cm / self.spacing_cm).powi(2);
        let mut out = u.to_vec();
        for k in 0..self.dims[2] {
            for j in 0..self.dims[1] {
                for i in 0..self.dims[0] {
                    let idx = self.index(i, j, k);
                    let neighbors = usize::from(i > 0)
                        + usize::from(i + 1 < self.dims[0])
                        + usize::from(j > 0)
                        + usize::from(j + 1 < self.dims[1])
                        + usize::from(k > 0)
                        + usize::from(k + 1 < self.dims[2]);
                    out[idx] += coeff * (neighbors as f64) * u[idx];
                    if i > 0 {
                        out[idx] -= coeff * u[self.index(i - 1, j, k)];
                    }
                    if i + 1 < self.dims[0] {
                        out[idx] -= coeff * u[self.index(i + 1, j, k)];
                    }
                    if j > 0 {
                        out[idx] -= coeff * u[self.index(i, j - 1, k)];
                    }
                    if j + 1 < self.dims[1] {
                        out[idx] -= coeff * u[self.index(i, j + 1, k)];
                    }
                    if k > 0 {
                        out[idx] -= coeff * u[self.index(i, j, k - 1)];
                    }
                    if k + 1 < self.dims[2] {
                        out[idx] -= coeff * u[self.index(i, j, k + 1)];
                    }
                }
            }
        }
        out
    }

    /// Solve `H u = rhs` with Jacobi-preconditioned conjugate gradients.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidInput`] for dimension mismatch.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        let n = self.len();
        if rhs.len() != n {
            return Err(OptError::InvalidInput(format!(
                "Helmholtz rhs length {} != grid size {n}",
                rhs.len()
            )));
        }
        let coeff = (self.radius_cm / self.spacing_cm).powi(2);
        let mut diag = vec![1.0; n];
        for k in 0..self.dims[2] {
            for j in 0..self.dims[1] {
                for i in 0..self.dims[0] {
                    let neighbors = usize::from(i > 0)
                        + usize::from(i + 1 < self.dims[0])
                        + usize::from(j > 0)
                        + usize::from(j + 1 < self.dims[1])
                        + usize::from(k > 0)
                        + usize::from(k + 1 < self.dims[2]);
                    diag[self.index(i, j, k)] += coeff * neighbors as f64;
                }
            }
        }
        let mut x = vec![0.0; n];
        let mut r = rhs.to_vec();
        let mut z: Vec<f64> = (0..n).map(|i| r[i] / diag[i]).collect();
        let mut p = z.clone();
        let mut rz: f64 = dot(&r, &z);
        let rhs_norm = dot(rhs, rhs).sqrt().max(1.0);
        for _ in 0..(8 * n.max(1) + 20) {
            if r.iter().map(|v| v * v).sum::<f64>().sqrt() <= 1e-13 * rhs_norm {
                break;
            }
            let ap = self.operator(&p);
            let denom = dot(&p, &ap);
            if denom.abs() < 1e-300 {
                break;
            }
            let alpha = rz / denom;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            for i in 0..n {
                z[i] = r[i] / diag[i];
            }
            let rz_new = dot(&r, &z);
            let beta = rz_new / rz.max(1e-300);
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_new;
        }
        Ok(x)
    }

    /// Apply the filtered density operator `u = H^{-1} theta`.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidInput`] for dimension mismatch.
    pub fn filter(&self, theta: &[f64]) -> Result<Vec<f64>> {
        self.solve(theta)
    }

    /// Apply the transposed filter `H^{-T} g = H^{-1} g` (symmetric SPD).
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidInput`] for dimension mismatch.
    pub fn filter_transpose(&self, grad: &[f64]) -> Result<Vec<f64>> {
        self.solve(grad)
    }
}

/// Smooth Heaviside projection and its derivative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeavisideProjection {
    /// Threshold `eta` in `(0, 1)`.
    pub eta: f64,
    /// Sharpness `beta > 0`.
    pub beta: f64,
}

impl HeavisideProjection {
    /// Construct and validate projection parameters.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidInput`] for invalid `eta` or `beta`.
    pub fn new(eta: f64, beta: f64) -> Result<Self> {
        if !(0.0 < eta && eta < 1.0 && beta > 0.0) {
            return Err(OptError::InvalidInput(
                "Heaviside eta must be in (0,1) and beta > 0".to_string(),
            ));
        }
        Ok(Self { eta, beta })
    }

    fn denominator(&self) -> f64 {
        (self.beta * self.eta).tanh() + (self.beta * (1.0 - self.eta)).tanh()
    }

    /// Evaluate projected density.
    #[must_use]
    pub fn project(&self, rho_tilde: f64) -> f64 {
        let denom = self.denominator();
        if denom.abs() < 1e-30 {
            return rho_tilde;
        }
        ((self.beta * self.eta).tanh() + (self.beta * (rho_tilde - self.eta)).tanh()) / denom
    }

    /// Derivative `d rho_bar / d rho_tilde`.
    #[must_use]
    pub fn derivative(&self, rho_tilde: f64) -> f64 {
        let denom = self.denominator();
        if denom.abs() < 1e-30 {
            return 1.0;
        }
        let t = (self.beta * (rho_tilde - self.eta)).tanh();
        self.beta * (1.0 - t * t) / denom
    }
}

/// Full SIMP density parameterization with raw design densities, Helmholtz
/// filter, and Heaviside projection.
#[derive(Debug, Clone, PartialEq)]
pub struct SimpParameterization {
    /// Helmholtz filter.
    pub filter: HelmholtzFilter,
    /// Heaviside projection.
    pub projection: HeavisideProjection,
}

impl SimpParameterization {
    /// Construct a validated SIMP parameterization.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidInput`] for invalid filter/projection.
    pub fn new(
        dims: [usize; 3],
        spacing_cm: f64,
        radius_cm: f64,
        eta: f64,
        beta: f64,
    ) -> Result<Self> {
        Ok(Self {
            filter: HelmholtzFilter::new(dims, spacing_cm, radius_cm)?,
            projection: HeavisideProjection::new(eta, beta)?,
        })
    }

    /// Project raw densities `theta` to physical densities `rho_bar`.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidInput`] for wrong input length.
    pub fn project(&self, theta: &[f64]) -> Result<Vec<f64>> {
        let tilde = self.filter.filter(theta)?;
        Ok(tilde
            .iter()
            .map(|&t| self.projection.project(t.clamp(0.0, 1.0)))
            .collect())
    }

    /// Vector-Jacobian product pulling back a gradient with respect to
    /// projected densities to raw design densities.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidInput`] for wrong gradient length.
    pub fn vjp(&self, theta: &[f64], grad_rho_bar: &[f64]) -> Result<Vec<f64>> {
        let n = self.filter.len();
        if theta.len() != n || grad_rho_bar.len() != n {
            return Err(OptError::InvalidInput(
                "SIMP parameter and gradient lengths must match grid".to_string(),
            ));
        }
        let tilde = self.filter.filter(theta)?;
        let grad_tilde: Vec<f64> = (0..n)
            .map(|i| {
                let clamped = tilde[i].clamp(0.0, 1.0);
                let deriv = if (0.0..=1.0).contains(&tilde[i]) {
                    self.projection.derivative(clamped)
                } else {
                    0.0
                };
                grad_rho_bar[i] * deriv
            })
            .collect();
        self.filter.filter_transpose(&grad_tilde)
    }

    /// Analytic chain-rule directional derivative of an objective
    /// `J(rho_bar)` with respect to all raw densities `theta`.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidInput`] for wrong input length.
    pub fn total_gradient(&self, theta: &[f64], grad_rho_bar: &[f64]) -> Result<Vec<f64>> {
        self.vjp(theta, grad_rho_bar)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn theta_field(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64 / ((1_u64 << 53) as f64)).clamp(0.05, 0.95)
            })
            .collect()
    }

    #[test]
    fn helmholtz_filter_is_symmetric_positive_and_smooths() {
        let filter = HelmholtzFilter::new([4, 3, 2], 0.1, 0.4).unwrap_or_else(|e| panic!("{e}"));
        let n = filter.len();
        let x = theta_field(n, 11);
        let y = theta_field(n, 29);
        let hx = filter.operator(&x);
        let hy = filter.operator(&y);
        let lhs: f64 = hx.iter().zip(&y).map(|(a, b)| a * b).sum();
        let rhs: f64 = x.iter().zip(&hy).map(|(a, b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-12);
        assert!(x.iter().zip(&hx).map(|(a, b)| a * b).sum::<f64>() > 0.0);
        let impulse: Vec<f64> = (0..n)
            .map(|i| if i == (n / 2) { 1.0 } else { 0.0 })
            .collect();
        let smoothed = filter.filter(&impulse).unwrap_or_else(|e| panic!("{e}"));
        assert!(smoothed.iter().all(|&v| v > 0.0));
        assert!(smoothed[n / 2] < 1.0);
    }

    #[test]
    fn simp_chain_rule_matches_central_finite_differences() {
        let param = SimpParameterization::new([4, 3, 2], 0.25, 0.55, 0.5, 4.0)
            .unwrap_or_else(|e| panic!("{e}"));
        let n = param.filter.len();
        let theta = theta_field(n, 7);
        let weights = theta_field(n, 97);
        let objective = |t: &[f64]| -> f64 {
            let rho = param.project(t).unwrap_or_else(|e| panic!("{e}"));
            rho.iter().zip(&weights).map(|(r, w)| w * r * r).sum()
        };
        let rho = param.project(&theta).unwrap_or_else(|e| panic!("{e}"));
        let grad_rho: Vec<f64> = rho.iter().zip(&weights).map(|(r, w)| 2.0 * w * r).collect();
        let analytic = param
            .total_gradient(&theta, &grad_rho)
            .unwrap_or_else(|e| panic!("{e}"));
        let eps = 1e-6;
        let mut max_rel = 0.0_f64;
        for i in 0..n {
            let mut plus = theta.clone();
            let mut minus = theta.clone();
            plus[i] += eps;
            minus[i] -= eps;
            let fd = (objective(&plus) - objective(&minus)) / (2.0 * eps);
            let rel = (analytic[i] - fd).abs() / fd.abs().max(1e-12);
            max_rel = max_rel.max(rel);
            assert!(
                rel < 1e-7,
                "cell {i}: analytic {} fd {fd} rel {rel}",
                analytic[i]
            );
        }
        assert!(max_rel < 1e-7);
    }
}
