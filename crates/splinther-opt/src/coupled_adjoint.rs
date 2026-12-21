//! Coupled three-physics (neutronics flux `phi`, thermal temperature rise
//! `tau = T - T_ref`, mechanics displacement `d`) discrete block-adjoint
//! solver for topology optimization.
//!
//! The reduced nonlinear residual is
//! $$\mathbf{R}(\mathbf{u},\boldsymbol{\theta}) = [\mathbf{R}_N,
//! \mathbf{R}_{TH}, \mathbf{R}_M]^T = \mathbf{0}$$
//! with state $\mathbf{u} = [\boldsymbol{\phi}, \boldsymbol{\tau}, \mathbf{d}]^T$.
//! The total derivative of a functional $J(\mathbf{u}, \boldsymbol{\theta})$ is
//! $$\frac{dJ}{d\boldsymbol{\theta}} =
//! \frac{\partial J}{\partial \boldsymbol{\theta}} +
//! \boldsymbol{\lambda}^T \frac{\partial \mathbf{R}}{\partial \boldsymbol{\theta}},
//! \qquad
//! \left(\frac{\partial \mathbf{R}}{\partial \mathbf{u}}\right)^T
//! \boldsymbol{\lambda} = -\left(\frac{\partial J}{\partial \mathbf{u}}\right)^T.$$
//! Cross-physics blocks (`R_N<-tau`, `R_N<-d`, `R_TH<-phi`, `R_M<-tau`) are
//! assembled analytically and solved with a dense partial-pivot LU for small
//! verification cells; this is a self-contained coupled-adjoint verification
//! kernel, not a full-core sparse Jacobian assembly.

use crate::error::{OptError, Result};

/// Reduced coupled neutronics/thermal/mechanics model.
#[derive(Debug, Clone, PartialEq)]
pub struct CoupledBlockModel {
    /// Number of 1D core cells.
    pub cells: usize,
    /// Reference temperature in kelvin.
    pub t_ref_k: f64,
    /// Coolant sink temperature rise relative to reference in kelvin.
    pub tau_cool_k: f64,
}

impl CoupledBlockModel {
    /// Construct a model with `cells` cells.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidInput`] for zero cells.
    pub fn new(cells: usize, t_ref_k: f64, tau_cool_k: f64) -> Result<Self> {
        if cells == 0 || t_ref_k <= 0.0 {
            return Err(OptError::InvalidInput(
                "coupled block model requires cells > 0 and T_ref > 0".to_string(),
            ));
        }
        Ok(Self {
            cells,
            t_ref_k,
            tau_cool_k,
        })
    }

    fn state_index(&self, block: usize, cell: usize) -> usize {
        block * self.cells + cell
    }

    fn neighbors(&self, cell: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(2);
        if cell > 0 {
            out.push(cell - 1);
        }
        if cell + 1 < self.cells {
            out.push(cell + 1);
        }
        out
    }

    /// Evaluate nonlinear residual `R(u, theta)` of length `3*cells`.
    #[must_use]
    pub fn residual(&self, u: &[f64], theta: &[f64]) -> Vec<f64> {
        let n = self.cells;
        let mut r = vec![0.0; 3 * n];
        for i in 0..n {
            let phi = u[self.state_index(0, i)];
            let tau = u[self.state_index(1, i)];
            let d = u[self.state_index(2, i)];
            let temp = self.t_ref_k + tau;
            let th = theta[i];
            let nb = self.neighbors(i);
            let lap_phi = 2.0 * phi - nb.iter().map(|&j| u[self.state_index(0, j)]).sum::<f64>();
            let lap_tau = 2.0 * tau - nb.iter().map(|&j| u[self.state_index(1, j)]).sum::<f64>();
            let lap_d = 2.0 * d - nb.iter().map(|&j| u[self.state_index(2, j)]).sum::<f64>();
            let sigma_phi = 1.0 + 0.0015 * temp - 0.15 * th;
            r[self.state_index(0, i)] =
                lap_phi + sigma_phi * phi + 0.08 * phi.powi(3) - 1.0 - 0.4 * th - 0.02 * d;
            let k = 1.0 + 0.0005 * tau;
            r[self.state_index(1, i)] =
                k * lap_tau + 0.2 * (tau - self.tau_cool_k) - 40.0 * th * phi * phi;
            r[self.state_index(2, i)] = lap_d + (0.2 + 0.1 * th) * d - 0.002 * tau - 0.05 * th;
        }
        r
    }

    /// Assemble the full `3N x 3N` coupled Jacobian `dR/du` (row-major).
    #[must_use]
    pub fn jacobian_state(&self, u: &[f64], theta: &[f64]) -> Vec<Vec<f64>> {
        let n = self.cells;
        let m = 3 * n;
        let mut jac = vec![vec![0.0; m]; m];
        for i in 0..n {
            let phi = u[self.state_index(0, i)];
            let tau = u[self.state_index(1, i)];
            let d = u[self.state_index(2, i)];
            let temp = self.t_ref_k + tau;
            let th = theta[i];
            let nb = self.neighbors(i);
            let row_n = self.state_index(0, i);
            let row_t = self.state_index(1, i);
            let row_m = self.state_index(2, i);

            // R_N derivatives.
            jac[row_n][self.state_index(0, i)] +=
                2.0 + (1.0 + 0.0015 * temp - 0.15 * th) + 0.24 * phi * phi;
            for &j in &nb {
                jac[row_n][self.state_index(0, j)] -= 1.0;
            }
            jac[row_n][self.state_index(1, i)] += 0.0015 * phi;
            jac[row_n][self.state_index(2, i)] -= 0.02;

            // R_TH derivatives with k(T) = 1 + 0.0005*tau and L_tau = lap_tau.
            let lap_tau = 2.0 * tau - nb.iter().map(|&j| u[self.state_index(1, j)]).sum::<f64>();
            let k = 1.0 + 0.0005 * tau;
            jac[row_t][self.state_index(1, i)] += k * 2.0 + 0.0005 * lap_tau + 0.2;
            for &j in &nb {
                jac[row_t][self.state_index(1, j)] -= k;
            }
            jac[row_t][self.state_index(0, i)] += -80.0 * th * phi;

            // R_M derivatives.
            jac[row_m][self.state_index(2, i)] += 2.0 + (0.2 + 0.1 * th);
            for &j in &nb {
                jac[row_m][self.state_index(2, j)] -= 1.0;
            }
            jac[row_m][self.state_index(1, i)] -= 0.002;
            let _ = d;
        }
        jac
    }

    /// Partial derivative `dR/dtheta` (only diagonal entries are nonzero).
    #[must_use]
    pub fn jacobian_design(&self, u: &[f64], theta: &[f64]) -> Vec<Vec<f64>> {
        let n = self.cells;
        let m = 3 * n;
        let mut jac = vec![vec![0.0; n]; m];
        for i in 0..n {
            let phi = u[self.state_index(0, i)];
            let d = u[self.state_index(2, i)];
            jac[self.state_index(0, i)][i] = -0.15 * phi - 0.4;
            jac[self.state_index(1, i)][i] = -40.0 * phi * phi;
            jac[self.state_index(2, i)][i] = 0.1 * d - 0.05;
            let _ = theta;
        }
        jac
    }

    /// Solve the nonlinear forward problem `R(u, theta) = 0` using Newton's
    /// method with a backtracking line search.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::Solver`] if Newton fails to converge.
    pub fn solve_forward(&self, theta: &[f64]) -> Result<Vec<f64>> {
        if theta.len() != self.cells {
            return Err(OptError::InvalidInput(
                "theta length must equal number of cells".to_string(),
            ));
        }
        let n = self.cells;
        let mut u = vec![0.0; 3 * n];
        for i in 0..n {
            u[self.state_index(0, i)] = 1.0;
            u[self.state_index(1, i)] = 0.0;
            u[self.state_index(2, i)] = 0.0;
        }
        let mut r = self.residual(&u, theta);
        for _ in 0..40 {
            let norm = max_abs(&r);
            if norm < 1e-12 {
                return Ok(u);
            }
            let jac = self.jacobian_state(&u, theta);
            let neg_r: Vec<f64> = r.iter().map(|v| -v).collect();
            let delta = linear_solve(&jac, &neg_r)?;
            let mut step = 1.0;
            let mut accepted = false;
            for _ in 0..20 {
                let candidate: Vec<f64> = u.iter().zip(&delta).map(|(a, b)| a + step * b).collect();
                let r_new = self.residual(&candidate, theta);
                if max_abs(&r_new) < norm || step < 1e-6 {
                    u = candidate;
                    r = r_new;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                return Err(OptError::Solver(
                    "Newton line search failed to reduce residual".to_string(),
                ));
            }
        }
        Err(OptError::Solver(
            "Newton did not converge within 40 iterations".to_string(),
        ))
    }

    /// Solve the adjoint system `J_u^T lambda = -g_u` for a functional with
    /// state gradient `g_u`.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::Solver`] for singular Jacobian or dimension errors.
    pub fn solve_adjoint_linearized(
        &self,
        u: &[f64],
        theta: &[f64],
        grad_u: &[f64],
    ) -> Result<Vec<f64>> {
        let m = 3 * self.cells;
        if u.len() != m || grad_u.len() != m || theta.len() != self.cells {
            return Err(OptError::InvalidInput(
                "adjoint input dimensions mismatch".to_string(),
            ));
        }
        let jac = self.jacobian_state(u, theta);
        let jt = transpose(&jac);
        let rhs: Vec<f64> = grad_u.iter().map(|v| -v).collect();
        linear_solve(&jt, &rhs)
    }

    /// Compute total design gradient `dJ/dtheta` of functional
    /// `J(u,theta)` with state/design gradients `(grad_u, grad_theta)`.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::Solver`] for adjoint solve failure.
    pub fn total_gradient(
        &self,
        u: &[f64],
        theta: &[f64],
        grad_u: &[f64],
        grad_theta: &[f64],
    ) -> Result<Vec<f64>> {
        let lambda = self.solve_adjoint_linearized(u, theta, grad_u)?;
        let dr_dtheta = self.jacobian_design(u, theta);
        let mut grad = grad_theta.to_vec();
        for (j, slot) in grad.iter_mut().enumerate() {
            let contribution: f64 = (0..lambda.len())
                .map(|row| lambda[row] * dr_dtheta[row][j])
                .sum();
            *slot += contribution;
        }
        Ok(grad)
    }

    /// Evaluate the coupled objective and its gradients with respect to state
    /// and design variables for the quadratic/linear functional
    /// $$J = \sum_i \left[\frac{w_\phi}{2}(\phi_i-1)^2 + \frac{w_\tau}{2}\tau_i^2
    /// + \frac{w_d}{2}d_i^2 + c_i\theta_i\phi_i + \frac{w_\theta}{2}\theta_i^2\right].$$
    #[must_use]
    pub fn objective_and_gradients(&self, u: &[f64], theta: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let n = self.cells;
        let mut j = 0.0;
        let mut grad_u = vec![0.0; 3 * n];
        let mut grad_theta = vec![0.0; n];
        for i in 0..n {
            let phi = u[self.state_index(0, i)];
            let tau = u[self.state_index(1, i)];
            let d = u[self.state_index(2, i)];
            let th = theta[i];
            let c = 0.03;
            j += 0.5 * 0.1 * (phi - 1.0).powi(2)
                + 0.5 * 0.001 * tau * tau
                + 0.5 * 0.5 * d * d
                + c * th * phi
                + 0.5 * 0.01 * th * th;
            grad_u[self.state_index(0, i)] += 0.1 * (phi - 1.0) + c * th;
            grad_u[self.state_index(1, i)] += 0.001 * tau;
            grad_u[self.state_index(2, i)] += 0.5 * d;
            grad_theta[i] = c * phi + 0.01 * th;
        }
        (j, grad_u, grad_theta)
    }
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|v| v.abs()).fold(0.0_f64, f64::max)
}

fn transpose(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = matrix.len();
    let cols = matrix.first().map_or(0, Vec::len);
    let mut out = vec![vec![0.0; rows]; cols];
    for (i, row) in matrix.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            out[j][i] = v;
        }
    }
    out
}

/// Dense linear solve by Gaussian elimination with partial pivoting.
///
/// # Errors
///
/// Returns [`OptError::Solver`] for dimension mismatch or singular matrix.
pub fn linear_solve(matrix: &[Vec<f64>], rhs: &[f64]) -> Result<Vec<f64>> {
    let n = matrix.len();
    if n == 0 || rhs.len() != n || matrix.iter().any(|row| row.len() != n) {
        return Err(OptError::InvalidInput(
            "linear solve requires square nonempty matrix matching rhs".to_string(),
        ));
    }
    let mut a = matrix.to_vec();
    let mut b = rhs.to_vec();
    for pivot_col in 0..n {
        let mut pivot_row = pivot_col;
        let mut pivot_value = a[pivot_col][pivot_col].abs();
        for row in (pivot_col + 1)..n {
            let candidate = a[row][pivot_col].abs();
            if candidate > pivot_value {
                pivot_value = candidate;
                pivot_row = row;
            }
        }
        if pivot_value < 1e-15 {
            return Err(OptError::Solver(format!(
                "singular matrix at column {pivot_col} (pivot {pivot_value:.3e})"
            )));
        }
        if pivot_row != pivot_col {
            a.swap(pivot_row, pivot_col);
            b.swap(pivot_row, pivot_col);
        }
        let pivot = a[pivot_col][pivot_col];
        for row in (pivot_col + 1)..n {
            let factor = a[row][pivot_col] / pivot;
            if factor == 0.0 {
                continue;
            }
            a[row][pivot_col] = 0.0;
            for col in (pivot_col + 1)..n {
                a[row][col] -= factor * a[pivot_col][col];
            }
            b[row] -= factor * b[pivot_col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let sum: f64 = ((row + 1)..n).map(|col| a[row][col] * x[col]).sum();
        x[row] = (b[row] - sum) / a[row][row];
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_thetas(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(2862933555777941757)
                    .wrapping_add(3037000493);
                let u = (state >> 11) as f64 / ((1_u64 << 53) as f64);
                0.25 + 0.5 * u
            })
            .collect()
    }

    #[test]
    fn coupled_total_gradient_matches_central_finite_differences_20_cells() {
        let n = 20;
        let model = CoupledBlockModel::new(n, 900.0, -80.0).unwrap_or_else(|e| panic!("{e}"));
        let theta = model_thetas(n, 42);
        let u = model
            .solve_forward(&theta)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(u.len(), 3 * n);
        let (j0, grad_u, grad_theta) = model.objective_and_gradients(&u, &theta);
        let analytic = model
            .total_gradient(&u, &theta, &grad_u, &grad_theta)
            .unwrap_or_else(|e| panic!("{e}"));
        let eps = 1e-6;
        let mut max_rel = 0.0_f64;
        for i in 0..n {
            let mut plus = theta.clone();
            let mut minus = theta.clone();
            plus[i] += eps;
            minus[i] -= eps;
            let u_plus = model.solve_forward(&plus).unwrap_or_else(|e| panic!("{e}"));
            let u_minus = model
                .solve_forward(&minus)
                .unwrap_or_else(|e| panic!("{e}"));
            let (j_plus, _, _) = model.objective_and_gradients(&u_plus, &plus);
            let (j_minus, _, _) = model.objective_and_gradients(&u_minus, &minus);
            let fd = (j_plus - j_minus) / (2.0 * eps);
            let rel = (analytic[i] - fd).abs() / fd.abs().max(1e-10);
            max_rel = max_rel.max(rel);
            assert!(
                rel < 1e-5,
                "cell {i}: analytic {} fd {fd} j0 {j0} rel {rel}",
                analytic[i]
            );
        }
        assert!(max_rel < 1e-5);
    }
}
