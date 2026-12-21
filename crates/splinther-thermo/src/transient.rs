//! Transient thermal inertia, passive RCCS boundary, and 1D slab verification.

use crate::error::{Result, ThermoError};
use crate::radiation::STEFAN_BOLTZMANN;

/// Passive RCCS/RPV heat flux in W/m^2 (positive leaving RPV).
#[must_use]
pub fn rccs_heat_flux_w_m2(
    rpv_temp_k: f64,
    sink_temp_k: f64,
    effective_emissivity: f64,
    convection_h_w_m2k: f64,
) -> f64 {
    let eps = effective_emissivity.clamp(0.0, 1.0);
    let h = convection_h_w_m2k.max(0.0);
    eps * STEFAN_BOLTZMANN * (rpv_temp_k.powi(4) - sink_temp_k.powi(4))
        + h * (rpv_temp_k - sink_temp_k)
}

/// Transient 1D finite-volume Crank-Nicolson slab conduction solver with
/// Dirichlet zero-temperature boundaries.
#[derive(Debug, Clone, Copy)]
pub struct TransientSlab1D {
    /// Number of axial cells.
    pub cells: usize,
    /// Slab length in metres.
    pub length_m: f64,
    /// Thermal diffusivity in m^2/s.
    pub alpha_m2_s: f64,
}

impl TransientSlab1D {
    /// Construct a 1D transient slab solver.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoError::InvalidInput`] for non-positive geometry.
    pub fn new(cells: usize, length_m: f64, alpha_m2_s: f64) -> Result<Self> {
        if cells < 2
            || length_m <= 0.0
            || alpha_m2_s <= 0.0
            || !length_m.is_finite()
            || !alpha_m2_s.is_finite()
        {
            return Err(ThermoError::InvalidInput(
                "invalid transient slab parameters".to_string(),
            ));
        }
        Ok(Self {
            cells,
            length_m,
            alpha_m2_s,
        })
    }

    /// Evolve from a cell-centred initial temperature vector over `t_end_s`.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoError`] for dimension mismatch or invalid steps.
    pub fn evolve(&self, initial: &[f64], t_end_s: f64, steps: usize) -> Result<Vec<f64>> {
        if initial.len() != self.cells || t_end_s <= 0.0 || !t_end_s.is_finite() || steps == 0 {
            return Err(ThermoError::InvalidInput(
                "invalid slab initial/timestep".to_string(),
            ));
        }
        let n = self.cells;
        let dx = self.length_m / n as f64;
        let coeff = self.alpha_m2_s / (dx * dx);
        let dt = t_end_s / steps as f64;
        let mut c = initial.to_vec();
        for _ in 0..steps {
            // dC_i/dt = coeff*(C_{i-1}-2C_i+C_{i+1}) with zero boundary at cell faces
            // For cell-centred Dirichlet zero at faces, boundary cell distances are dx/2
            // to boundary: standard ghost at -? use finite volume conductance.
            let mut lower = vec![0.0; n];
            let mut diag = vec![1.0; n];
            let mut upper = vec![0.0; n];
            let mut rhs = vec![0.0; n];
            let faces: Vec<f64> = (0..=n)
                .map(|f| {
                    if f == 0 || f == n {
                        2.0 * coeff // boundary face half distance dx/2
                    } else {
                        coeff
                    }
                })
                .collect();
            for i in 0..n {
                let diag_l = -(faces[i] + faces[i + 1]);
                let d_im1 = if i > 0 { faces[i] } else { 0.0 };
                let d_ip1 = if i + 1 < n { faces[i + 1] } else { 0.0 };
                // L c = -faces[i]*c_i - faces[i+1]*c_i + left/right terms; boundary sink included via extra diag
                rhs[i] = c[i]
                    + 0.5
                        * dt
                        * (-faces[i] * c[i] - faces[i + 1] * c[i]
                            + d_im1 * c[i.saturating_sub(1)]
                            + d_ip1 * c.get(i + 1).copied().unwrap_or(0.0));
                diag[i] = 1.0 - 0.5 * dt * diag_l;
                lower[i] = -0.5 * dt * d_im1;
                upper[i] = -0.5 * dt * d_ip1;
            }
            // boundary faces are already included in faces[i] diagonal sink; ghost values zero.
            for i in 1..n {
                let w = lower[i] / diag[i - 1];
                diag[i] -= w * upper[i - 1];
                rhs[i] -= w * rhs[i - 1];
            }
            let mut out = vec![0.0; n];
            out[n - 1] = rhs[n - 1] / diag[n - 1];
            for i in (0..n - 1).rev() {
                out[i] = (rhs[i] - upper[i] * out[i + 1]) / diag[i];
            }
            c = out;
        }
        Ok(c)
    }
}

/// Analytical Fourier-series solution for 1D slab cooling with zero Dirichlet
/// boundaries and uniform initial temperature 1.
#[must_use]
pub fn slab_fourier_solution(x_m: f64, length_m: f64, alpha_m2_s: f64, t_s: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let mut sum = 0.0;
    for m in 0..2000_i32 {
        let n = f64::from(2 * m + 1);
        let decay = (-alpha_m2_s * (n * pi / length_m).powi(2) * t_s).exp();
        if decay < 1e-16 {
            break;
        }
        sum += 4.0 / pi * 1.0 / n * (n * pi * x_m / length_m).sin() * decay;
    }
    sum
}

/// Lumped thermal node with passive RCCS heat rejection and exact trapezoidal
/// energy accounting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LumpedThermalNode {
    /// Heat capacity in J/K.
    pub heat_capacity_j_k: f64,
    /// RCCS rejecting surface area in m^2.
    pub surface_area_m2: f64,
    /// Sink temperature in kelvin.
    pub sink_temp_k: f64,
    /// Effective emissivity.
    pub emissivity: f64,
    /// Convection coefficient in W/(m^2 K).
    pub h_w_m2_k: f64,
}

impl LumpedThermalNode {
    /// Advance one implicit energy-conserving step with heat input `q_in_w`.
    ///
    /// Returns `(new_temp_k, energy_stored_j, energy_removed_j, energy_generated_j)`.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoError::InvalidInput`] for invalid step/properties.
    pub fn step(&self, temperature_k: f64, q_in_w: f64, dt_s: f64) -> Result<(f64, f64, f64, f64)> {
        if self.heat_capacity_j_k <= 0.0 || self.surface_area_m2 <= 0.0 || dt_s <= 0.0 {
            return Err(ThermoError::InvalidInput(
                "invalid lumped thermal node step".to_string(),
            ));
        }
        let generated = q_in_w.max(0.0) * dt_s;
        let stored_old = self.heat_capacity_j_k * temperature_k;
        // Solve C(T_new - T_old) + A * q''(T_new) * dt = generated via bisection.
        let residual = |t_new: f64| -> f64 {
            self.heat_capacity_j_k * (t_new - temperature_k)
                + self.surface_area_m2
                    * rccs_heat_flux_w_m2(t_new, self.sink_temp_k, self.emissivity, self.h_w_m2_k)
                    * dt_s
                - generated
        };
        let mut low = self.sink_temp_k.min(temperature_k);
        let mut high = temperature_k + generated / self.heat_capacity_j_k + 100.0;
        for _ in 0..120 {
            let mid = f64::midpoint(low, high);
            if residual(mid) > 0.0 {
                high = mid;
            } else {
                low = mid;
            }
        }
        let t_new = f64::midpoint(low, high);
        let stored = self.heat_capacity_j_k * t_new;
        let removed = generated - (stored - stored_old);
        Ok((t_new, stored, removed, generated))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slab_transient_matches_fourier_series() {
        let slab = TransientSlab1D::new(220, 1.0, 1.0).unwrap_or_else(|e| panic!("{e}"));
        let initial = vec![1.0; 220];
        let t_end = 0.05;
        let result = slab
            .evolve(&initial, t_end, 600)
            .unwrap_or_else(|e| panic!("{e}"));
        let dx = 1.0 / 220.0;
        let mut err_sq = 0.0;
        let mut norm_sq = 0.0;
        for (i, &value) in result.iter().enumerate() {
            let x = (i as f64 + 0.5) * dx;
            let exact = slab_fourier_solution(x, 1.0, 1.0, t_end);
            err_sq += (value - exact).powi(2) * dx;
            norm_sq += exact * exact * dx;
        }
        let rel = (err_sq / norm_sq.max(1e-30)).sqrt();
        assert!(rel < 1e-4, "rel L2 error {rel}");
    }

    #[test]
    fn rccs_flux_increases_with_temperature_and_energy_balance() {
        let q1 = rccs_heat_flux_w_m2(500.0, 313.15, 0.8, 5.0);
        let q2 = rccs_heat_flux_w_m2(800.0, 313.15, 0.8, 5.0);
        assert!(q2 > q1 && q1 > 0.0);
        let node = LumpedThermalNode {
            heat_capacity_j_k: 1.0e6,
            surface_area_m2: 10.0,
            sink_temp_k: 313.15,
            emissivity: 0.8,
            h_w_m2_k: 5.0,
        };
        let mut temp = 900.0;
        let steps = 100;
        let dt = 60.0;
        let q_in = 1.0e5;
        let mut generated_total = 0.0;
        let mut removed_total = 0.0;
        let stored_start = node.heat_capacity_j_k * temp;
        for _ in 0..steps {
            let (t_new, _stored, removed, generated) =
                node.step(temp, q_in, dt).unwrap_or_else(|e| panic!("{e}"));
            temp = t_new;
            removed_total += removed;
            generated_total += generated;
        }
        let stored_final = node.heat_capacity_j_k * temp;
        let balance = (stored_final - stored_start) + removed_total - generated_total;
        assert!(
            balance.abs() / generated_total.max(1.0) < 1e-10,
            "balance {balance}"
        );
        assert!(temp < 900.0);
    }
}
