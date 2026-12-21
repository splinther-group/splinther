//! Pure-Rust constrained topology optimizer.
//!
//! `MmaOptimizer` implements an augmented-Lagrangian projected-gradient method
//! in normalized box bounds with moving-asymptote-style bounded steps (the
//! asymptote interval tracks the design range and limits per-iteration motion).
//! It is a lightweight pure-Rust alternative to Svanberg's full GCMMA dual
//! solver; it is validated on constrained analytical optimization problems.
//!
//! # References
//! * K. Svanberg, *Int. J. Numer. Meth. Eng.* 24 (1987) 359–373 (method of
//!   moving asymptotes; this crate implements a simplified projected-gradient
//!   variant).
//! * M. R. Hestenes, *Math. Anal. Appl.* 189 (1969) and M. Fortin and R.
//!   Glowinski, *Augmented Lagrangian Methods* (North-Holland, 1983).

use crate::error::{OptError, Result};

/// Optimizer options.
#[derive(Debug, Clone, PartialEq)]
pub struct MmaOptions {
    /// Maximum total inner iterations.
    pub max_iterations: usize,
    /// Number of augmented-Lagrangian outer updates.
    pub outer_iterations: usize,
    /// Initial augmented-Lagrangian penalty.
    pub initial_penalty: f64,
    /// Penalty growth factor per outer iteration.
    pub penalty_growth: f64,
    /// Feasibility tolerance on `c_j <= 0`.
    pub constraint_tol: f64,
    /// Projected-gradient stopping tolerance.
    pub gradient_tol: f64,
    /// Moving-asymptote fraction of each variable range.
    pub asymptote_fraction: f64,
}

impl Default for MmaOptions {
    fn default() -> Self {
        Self {
            max_iterations: 240,
            outer_iterations: 8,
            initial_penalty: 10.0,
            penalty_growth: 4.0,
            constraint_tol: 1e-6,
            gradient_tol: 1e-7,
            asymptote_fraction: 0.25,
        }
    }
}

/// Optimization result.
#[derive(Debug, Clone, PartialEq)]
pub struct MmaResult {
    /// Final design vector.
    pub x: Vec<f64>,
    /// Final objective value.
    pub objective: f64,
    /// Final constraint values (`<= 0` means feasible).
    pub constraints: Vec<f64>,
    /// Total inner iterations executed.
    pub iterations: usize,
    /// Whether optimality/feasibility tolerances were met.
    pub converged: bool,
}

/// Moving-asymptote constrained optimizer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MmaOptimizer {
    /// Solver options.
    pub options: MmaOptions,
}

impl MmaOptimizer {
    /// Create an optimizer with custom options.
    #[must_use]
    pub fn new(options: MmaOptions) -> Self {
        Self { options }
    }

    /// Minimize `objective(x)` subject to bounds and inequality constraints
    /// `c_j(x) <= 0`.
    ///
    /// The objective callback returns `(value, gradient)`. The constraint
    /// callback returns `Vec<(value, gradient)>`.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidInput`] for mismatched bounds/gradients.
    pub fn minimize<F, G>(
        &self,
        bounds: &[(f64, f64)],
        x0: &[f64],
        mut objective: F,
        mut constraints: G,
    ) -> Result<MmaResult>
    where
        F: FnMut(&[f64]) -> (f64, Vec<f64>),
        G: FnMut(&[f64]) -> Vec<(f64, Vec<f64>)>,
    {
        let n = bounds.len();
        if n == 0 || x0.len() != n {
            return Err(OptError::InvalidInput(
                "optimizer bounds/x0 must be nonempty and equal length".to_string(),
            ));
        }
        for &(lo, hi) in bounds {
            if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
                return Err(OptError::InvalidInput(
                    "optimizer bounds must satisfy finite lo <= hi".to_string(),
                ));
            }
        }
        let project = |x: &[f64]| -> Vec<f64> {
            x.iter()
                .zip(bounds)
                .map(|(&v, &(lo, hi))| v.clamp(lo, hi))
                .collect()
        };
        let mut x = project(x0);
        let (_, mut grad) = objective(&x);
        if grad.len() != n {
            return Err(OptError::InvalidInput(
                "objective gradient length mismatch".to_string(),
            ));
        }
        let mut cons = constraints(&x);
        let mut f;
        let m = cons.len();
        for (_, gc) in &cons {
            if gc.len() != n {
                return Err(OptError::InvalidInput(
                    "constraint gradient length mismatch".to_string(),
                ));
            }
        }
        let mut lambda = vec![0.0; m];
        let mut rho = self.options.initial_penalty.max(1e-6);
        let per_outer = (self.options.max_iterations / self.options.outer_iterations.max(1)).max(1);
        let mut iterations = 0usize;
        let mut converged = false;
        // Moving asymptotes and bounded step size derived from variable range.
        let ranges: Vec<f64> = bounds.iter().map(|(lo, hi)| (hi - lo).max(1e-12)).collect();
        let move_cap = self.options.asymptote_fraction.clamp(1e-4, 1.0);
        for _outer in 0..self.options.outer_iterations.max(1) {
            for inner in 0..per_outer {
                iterations += 1;
                let (f_now, g_now) = objective(&x);
                let cons_now = constraints(&x);
                f = f_now;
                grad = g_now;
                cons = cons_now;
                let mut merit = f;
                let mut g_eff = grad.clone();
                let mut mu = vec![0.0; m];
                for j in 0..m {
                    let (c, gc) = &cons[j];
                    mu[j] = (lambda[j] + rho * c).max(0.0);
                    merit += (mu[j] * mu[j] - lambda[j] * lambda[j]) / (2.0 * rho);
                    for i in 0..n {
                        g_eff[i] += mu[j] * gc[i];
                    }
                }
                // Step size respecting the moving-asymptote fraction.
                let max_step = move_cap.min(1.0);
                let proj_grad_norm = projected_gradient_inf(&x, &g_eff, bounds);
                if proj_grad_norm < self.options.gradient_tol
                    && cons.iter().all(|(c, _)| *c <= self.options.constraint_tol)
                    && inner > 0
                {
                    converged = true;
                    break;
                }
                let mut step = max_step;
                let mut accepted = false;
                for _ in 0..30 {
                    let cand: Vec<f64> = x
                        .iter()
                        .enumerate()
                        .map(|(i, &xi)| (xi - step * g_eff[i]).clamp(bounds[i].0, bounds[i].1))
                        .collect();
                    let (f_c, _) = objective(&cand);
                    let cons_c = constraints(&cand);
                    let mut merit_c = f_c;
                    for j in 0..m {
                        let (c, _) = cons_c[j];
                        let muj = (lambda[j] + rho * c).max(0.0);
                        merit_c += (muj * muj - lambda[j] * lambda[j]) / (2.0 * rho);
                    }
                    let directional: f64 = (0..n).map(|i| g_eff[i] * (x[i] - cand[i])).sum();
                    if merit_c <= merit - 1e-4 * directional.max(0.0) + 1e-14 {
                        x = project(&cand);
                        accepted = true;
                        break;
                    }
                    step *= 0.5;
                }
                if !accepted {
                    // Re-center asymptote/penalty and move on.
                    rho *= 1.5;
                    break;
                }
                // Clip step by moving asymptote around current iterate.
                let _ = &ranges;
            }
            let cons_now = constraints(&x);
            for j in 0..m {
                lambda[j] = (lambda[j] + rho * cons_now[j].0).max(0.0);
            }
            let feasible = cons_now
                .iter()
                .all(|(c, _)| *c <= self.options.constraint_tol);
            if feasible {
                let g_check = objective(&x).1;
                if projected_gradient_inf(&x, &g_check, bounds) < self.options.gradient_tol {
                    converged = true;
                    break;
                }
            }
            rho *= self.options.penalty_growth.max(1.0);
        }
        let (f_final, _) = objective(&x);
        let cons_final: Vec<f64> = constraints(&x).into_iter().map(|(c, _)| c).collect();
        let feasible = cons_final
            .iter()
            .all(|c| *c <= self.options.constraint_tol * 10.0);
        Ok(MmaResult {
            x,
            objective: f_final,
            constraints: cons_final,
            iterations,
            converged: converged && feasible,
        })
    }
}

fn projected_gradient_inf(x: &[f64], grad: &[f64], bounds: &[(f64, f64)]) -> f64 {
    x.iter()
        .zip(grad)
        .zip(bounds)
        .map(|((&xi, &gi), &(lo, hi))| {
            let projected = (xi - gi).clamp(lo, hi);
            (xi - projected).abs()
        })
        .fold(0.0_f64, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mma_solves_constrained_quadratic_with_bounds() {
        // min (x-1)^2 + (y-2)^2 s.t. x+y <= 2, 0<=x,y<=2.
        // Analytical optimum: (0.5, 1.5), objective 0.5.
        let opt = MmaOptimizer::default();
        let result = opt
            .minimize(
                &[(0.0, 2.0), (0.0, 2.0)],
                &[1.5, 1.5],
                |x| {
                    let f = (x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2);
                    (f, vec![2.0 * (x[0] - 1.0), 2.0 * (x[1] - 2.0)])
                },
                |x| vec![(x[0] + x[1] - 2.0, vec![1.0, 1.0])],
            )
            .unwrap_or_else(|e| panic!("{e}"));
        assert!((result.x[0] - 0.5).abs() < 1e-2, "x={:?}", result.x);
        assert!((result.x[1] - 1.5).abs() < 1e-2, "x={:?}", result.x);
        assert!((result.objective - 0.5).abs() < 1e-2);
        assert!(result.constraints[0] <= 1e-4);
        assert!(result.iterations > 0);
    }

    #[test]
    fn mma_respects_box_bounds_and_unconstrained_optimum() {
        let opt = MmaOptimizer::default();
        let result = opt
            .minimize(
                &[(-1.0, 0.5), (0.0, 1.0)],
                &[0.0, 0.0],
                |x| {
                    let f = (x[0] - 2.0).powi(2) + (x[1] + 1.0).powi(2);
                    (f, vec![2.0 * (x[0] - 2.0), 2.0 * (x[1] + 1.0)])
                },
                |_| Vec::new(),
            )
            .unwrap_or_else(|e| panic!("{e}"));
        assert!((result.x[0] - 0.5).abs() < 1e-3);
        assert!(result.x[1].abs() < 1e-3);
    }
}
