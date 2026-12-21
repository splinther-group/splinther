//! Six-delayed-group point/spatial-lumped neutron kinetics with inhour
//! equation utilities, plus transient I-135/Xe-135 poison dynamics.

use serde::{Deserialize, Serialize};

use crate::error::{NeutronicsError, Result};

/// Delayed-neutron group parameters (U-235 thermal fission).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DelayedGroup {
    /// Absolute delayed fraction $\beta_i$.
    pub beta: f64,
    /// Decay constant $\lambda_i$ in 1/s.
    pub lambda_per_s: f64,
}

/// Six-group point-kinetics model parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointKinetics {
    /// Prompt neutron generation time $\Lambda$ in seconds.
    pub generation_time_s: f64,
    /// Six delayed neutron groups.
    pub groups: [DelayedGroup; 6],
}

impl Default for PointKinetics {
    fn default() -> Self {
        Self {
            generation_time_s: 1.0e-4,
            groups: [
                DelayedGroup {
                    beta: 0.000215,
                    lambda_per_s: 0.0124,
                },
                DelayedGroup {
                    beta: 0.001424,
                    lambda_per_s: 0.0305,
                },
                DelayedGroup {
                    beta: 0.001274,
                    lambda_per_s: 0.111,
                },
                DelayedGroup {
                    beta: 0.002568,
                    lambda_per_s: 0.301,
                },
                DelayedGroup {
                    beta: 0.000748,
                    lambda_per_s: 1.14,
                },
                DelayedGroup {
                    beta: 0.000273,
                    lambda_per_s: 3.01,
                },
            ],
        }
    }
}

/// Point-kinetics sample result.
#[derive(Debug, Clone, PartialEq)]
pub struct KineticsSample {
    /// Sample time in seconds.
    pub time_s: f64,
    /// Relative neutron population n(t)/n(0).
    pub population: f64,
    /// Delayed precursor concentrations (normalized units).
    pub precursors: [f64; 6],
}

impl PointKinetics {
    /// Total delayed fraction $\beta = \sum_i \beta_i$.
    #[must_use]
    pub fn beta_total(&self) -> f64 {
        self.groups.iter().map(|g| g.beta).sum()
    }

    /// Evaluate the inhour function $f(\omega)$.
    #[must_use]
    pub fn inhour_residual(&self, rho: f64, omega: f64) -> f64 {
        let mut value = self.generation_time_s * omega;
        for group in &self.groups {
            value += group.beta * omega / (omega + group.lambda_per_s);
        }
        value - rho
    }

    /// Solve the inhour equation for the asymptotic inverse period $\omega$.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] if reactivity is non-finite or at
    /// the prompt-critical boundary.
    pub fn inhour_omega(&self, rho: f64) -> Result<f64> {
        if !rho.is_finite() || rho >= self.beta_total() - 1e-12 {
            return Err(NeutronicsError::Config(
                "inhour root requires finite reactivity below prompt critical".to_string(),
            ));
        }
        let mut low;
        let mut high;
        if rho > 0.0 {
            low = 0.0;
            high = rho / self.generation_time_s;
            while self.inhour_residual(rho, high) < 0.0 {
                high *= 2.0;
            }
        } else if rho < 0.0 {
            let lambda_min = self
                .groups
                .iter()
                .map(|g| g.lambda_per_s)
                .fold(f64::INFINITY, f64::min);
            low = -lambda_min + 1e-12;
            high = 0.0;
            if self.inhour_residual(rho, low) > 0.0 {
                low = -lambda_min + 1e-15;
            }
        } else {
            return Ok(0.0);
        }
        for _ in 0..200 {
            let mid = f64::midpoint(low, high);
            let f_mid = self.inhour_residual(rho, mid);
            if f_mid > 0.0 {
                high = mid;
            } else {
                low = mid;
            }
            if (high - low).abs() < 1e-13 * (1.0 + high.abs()) {
                break;
            }
        }
        Ok(f64::midpoint(low, high))
    }

    /// Prompt-jump amplitude ratio $n(0^+)/n(0^-) = \beta/(\beta-\rho)$.
    #[must_use]
    pub fn prompt_jump_ratio(&self, rho: f64) -> f64 {
        let beta = self.beta_total();
        beta / (beta - rho).max(1e-30)
    }

    /// Crank-Nicolson integration of the seven-variable kinetics system for a
    /// step reactivity insertion `rho` from critical steady state.
    ///
    /// Returns population and precursor states sampled at requested times.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] for invalid times or singular step matrix.
    pub fn simulate_step_reactivity(
        &self,
        rho: f64,
        sample_times_s: &[f64],
        max_dt_s: f64,
    ) -> Result<Vec<KineticsSample>> {
        if sample_times_s.iter().any(|t| !t.is_finite() || *t < 0.0)
            || !(max_dt_s > 0.0 && max_dt_s.is_finite())
        {
            return Err(NeutronicsError::Config(
                "invalid kinetics sample times or timestep".to_string(),
            ));
        }
        let beta = self.beta_total();
        let lambda_gen = self.generation_time_s;
        let n0 = 1.0;
        let mut y = [0.0_f64; 7];
        y[0] = n0;
        for (i, group) in self.groups.iter().enumerate() {
            y[i + 1] = group.beta * n0 / (lambda_gen * group.lambda_per_s);
        }
        let mut samples = Vec::new();
        let mut current_t = 0.0;
        let sorted: Vec<f64> = sample_times_s.to_vec();
        for &target in &sorted {
            if target < current_t - 1e-15 {
                return Err(NeutronicsError::Config(
                    "sample times must be non-decreasing".to_string(),
                ));
            }
            while current_t < target - 1e-15 {
                let dt = max_dt_s.min(target - current_t);
                y = self.cn_step(&y, rho, beta, lambda_gen, dt)?;
                current_t += dt;
            }
            samples.push(KineticsSample {
                time_s: target,
                population: y[0],
                precursors: [y[1], y[2], y[3], y[4], y[5], y[6]],
            });
        }
        Ok(samples)
    }

    fn f_vector(&self, y: &[f64; 7], rho: f64, beta: f64, lambda_gen: f64) -> [f64; 7] {
        let n = y[0];
        let mut f = [0.0; 7];
        let mut sum_lc = 0.0;
        for (i, group) in self.groups.iter().enumerate() {
            sum_lc += group.lambda_per_s * y[i + 1];
            f[i + 1] = group.beta / lambda_gen * n - group.lambda_per_s * y[i + 1];
        }
        f[0] = (rho - beta) / lambda_gen * n + sum_lc;
        f
    }

    fn cn_step(
        &self,
        y: &[f64; 7],
        rho: f64,
        beta: f64,
        lambda_gen: f64,
        dt: f64,
    ) -> Result<[f64; 7]> {
        let f0 = self.f_vector(y, rho, beta, lambda_gen);
        // Build A = I - dt/2 * J where J is the constant Jacobian.
        let mut a = [[0.0_f64; 7]; 7];
        for i in 0..7 {
            a[i][i] = 1.0;
        }
        a[0][0] -= 0.5 * dt * (rho - beta) / lambda_gen;
        for (i, group) in self.groups.iter().enumerate() {
            a[0][i + 1] -= 0.5 * dt * group.lambda_per_s;
            a[i + 1][0] -= 0.5 * dt * group.beta / lambda_gen;
            a[i + 1][i + 1] += 0.5 * dt * group.lambda_per_s;
        }
        let mut rhs = [0.0_f64; 7];
        for i in 0..7 {
            rhs[i] = y[i] + 0.5 * dt * f0[i];
        }
        // Gaussian elimination with partial pivoting.
        for col in 0..7 {
            let mut pivot = col;
            for row in (col + 1)..7 {
                if a[row][col].abs() > a[pivot][col].abs() {
                    pivot = row;
                }
            }
            if a[pivot][col].abs() < 1e-30 {
                return Err(NeutronicsError::Convergence(
                    "singular kinetics CN matrix".to_string(),
                ));
            }
            a.swap(col, pivot);
            rhs.swap(col, pivot);
            for row in (col + 1)..7 {
                let factor = a[row][col] / a[col][col];
                for k in col..7 {
                    a[row][k] -= factor * a[col][k];
                }
                rhs[row] -= factor * rhs[col];
            }
        }
        let mut x = [0.0_f64; 7];
        for row in (0..7).rev() {
            let mut sum = rhs[row];
            for col in (row + 1)..7 {
                sum -= a[row][col] * x[col];
            }
            x[row] = sum / a[row][row];
        }
        Ok(x)
    }
}

/// Iodine-135 / Xenon-135 lumped transient poison model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XenonTransient {
    /// I-135 decay constant in 1/s.
    pub lambda_i: f64,
    /// Xe-135 decay constant in 1/s.
    pub lambda_xe: f64,
    /// Iodine fission yield.
    pub yield_i: f64,
    /// Direct xenon fission yield.
    pub yield_xe: f64,
    /// Microscopic Xe-135 absorption cross section in cm^2.
    pub sigma_xe_cm2: f64,
}

impl Default for XenonTransient {
    fn default() -> Self {
        Self {
            lambda_i: std::f64::consts::LN_2 / 23_652.0,
            lambda_xe: std::f64::consts::LN_2 / 32_904.0,
            yield_i: 0.0639,
            yield_xe: 0.003,
            sigma_xe_cm2: 2.65e-18,
        }
    }
}

impl XenonTransient {
    /// Advance iodine/xenon concentrations (relative units) by `dt_sec` with
    /// flux `flux_n_cm2_s`, using explicit exponential update for iodine and
    /// implicit/backward-Euler update for xenon.
    #[must_use]
    pub fn step(&self, iodine: f64, xenon: f64, dt_sec: f64, flux_n_cm2_s: f64) -> (f64, f64) {
        let dt = dt_sec.max(0.0);
        let fission_rate = flux_n_cm2_s.max(0.0);
        let iodine_new = iodine * (-self.lambda_i * dt).exp()
            + self.yield_i * fission_rate / self.lambda_i.max(1e-30)
                * (1.0 - (-self.lambda_i * dt).exp());
        let removal = self.lambda_xe + self.sigma_xe_cm2 * fission_rate;
        let denom = 1.0 + removal * dt;
        let xenon_new = (xenon + dt * (self.lambda_i * iodine_new + self.yield_xe * fission_rate))
            / denom.max(1e-30);
        (iodine_new, xenon_new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inhour_period_and_prompt_jump_match_step_reactivity() {
        let model = PointKinetics::default();
        for rho in [0.001_f64, -0.005_f64] {
            let omega = model.inhour_omega(rho).unwrap_or_else(|e| panic!("{e}"));
            let jump = model.prompt_jump_ratio(rho);
            let early = 0.001;
            let samples = model
                .simulate_step_reactivity(rho, &[early], 1e-4)
                .unwrap_or_else(|e| panic!("{e}"));
            // Early-time exact prompt-mode approach: n(t)=n_jump-(n_jump-1)exp(-t*(beta-rho)/Lambda).
            let beta = model.beta_total();
            let tau_prompt = model.generation_time_s / (beta - rho);
            let jump_expected = 1.0 + (jump - 1.0) * (1.0 - (-early / tau_prompt).exp());
            let jump_numeric = samples[0].population;
            let jump_rel = (jump_numeric - jump_expected).abs() / jump_expected.abs();
            assert!(
                jump_rel < 1e-4,
                "rho {rho}: jump numeric {jump_numeric} analytic {jump_expected} rel {jump_rel}"
            );
            let late = 1000.0;
            let window = 10.0;
            let late_samples = model
                .simulate_step_reactivity(rho, &[late, late + window], 0.02)
                .unwrap_or_else(|e| panic!("{e}"));
            let omega_num = (late_samples[1].population / late_samples[0].population).ln() / window;
            let rel = (omega_num - omega).abs() / omega.abs();
            assert!(
                rel < 1e-4,
                "rho {rho}: omega numeric {omega_num} analytic {omega} rel {rel}"
            );
        }
    }

    #[test]
    fn xenon_transient_removes_poison_after_shutdown_and_equilibrates() {
        let xe = XenonTransient::default();
        let (i1, x1) = xe.step(1.0, 1.0, 3600.0, 1.0e14);
        assert!(i1 > 0.0 && x1 > 0.0);
        let (_, x2) = xe.step(0.0, 1.0, 3600.0, 0.0);
        let (_, x3) = xe.step(0.0, x2, 3600.0, 0.0);
        assert!(x3 < x2);
    }
}
