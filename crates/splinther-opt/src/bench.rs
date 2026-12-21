//! Reduced HTGR fuel-block generative design model used by CLI benchmarks.
//!
//! A regular voxel block is parameterized by SIMP densities routed through the
//! Helmholtz filter, smooth Heaviside projection, and 45-degree overhang
//! projection. Local coolant channel fraction controls a film/conduction
//! temperature-rise surrogate, while criticality, pressure drop, and graphite
//! stress are smooth algebraic responses. This is a fast deterministic design
//! benchmark; independent GPU continuous-energy Monte Carlo verification is a
//! separate gate (see [`crate::verify`]) and is not executed by this model.
//!
//! # References
//! * M. P. Bendsøe and O. Sigmund, *Topology Optimization* (Springer, 2004)
//!   and K. Svanberg (1987) for SIMP parameterization/optimizer context.
//! * IAEA TECDOC-1694 / OECD/NEA MHTGR-350 benchmark descriptions for the
//!   prismatic HTGR operating parameter scales (reduced surrogate only).

use crate::constraints::{CandidateMetrics, DesignLimits, ks_max, overhang_projection, p_norm};
use crate::error::{OptError, Result};
use crate::param::{HeavisideProjection, HelmholtzFilter};

/// Design candidate evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockDesign {
    /// Projected physical densities.
    pub rho_bar: Vec<f64>,
    /// Overhang-filtered densities.
    pub rho_printed: Vec<f64>,
    /// Cell temperatures in kelvin.
    pub temperatures_k: Vec<f64>,
    /// p-norm peak temperature in kelvin.
    pub peak_p_norm_temp_k: f64,
    /// Aggregated constraints and performance metrics.
    pub metrics: CandidateMetrics,
}

/// Reduced HTGR fuel-block benchmark model.
#[derive(Debug, Clone, PartialEq)]
pub struct HtgrBlockBenchmark {
    /// Voxel grid dimensions.
    pub dims: [usize; 3],
    /// Grid spacing in centimetres.
    pub spacing_cm: f64,
    /// Helmholtz minimum feature radius in centimetres.
    pub filter_radius_cm: f64,
    /// Heaviside sharpness beta.
    pub beta: f64,
    /// Heaviside threshold eta.
    pub eta: f64,
    /// Overhang limit in degrees.
    pub overhang_deg: f64,
    /// Design limits.
    pub limits: DesignLimits,
    /// Inlet coolant temperature in kelvin.
    pub inlet_temp_k: f64,
    /// Nominal local heat flux scale.
    pub q_scale: f64,
    /// Nominal film coefficient scale.
    pub h_scale: f64,
    /// Baseline pressure drop in pascals at uniform density 0.5.
    pub baseline_dp_pa: f64,
    /// Baseline cold pressure drop normalisation.
    pub baseline_coolant: f64,
    /// Reference k-effective at uniform density 0.5.
    pub baseline_keff: f64,
    /// Reactivity slope with mean density.
    pub keff_slope: f64,
}

impl Default for HtgrBlockBenchmark {
    fn default() -> Self {
        Self {
            dims: [4, 1, 3],
            spacing_cm: 10.0,
            filter_radius_cm: 20.0,
            beta: 4.0,
            eta: 0.5,
            overhang_deg: 45.0,
            limits: DesignLimits::default(),
            inlet_temp_k: 780.0,
            q_scale: 21.0,
            h_scale: 0.25,
            baseline_dp_pa: 25_000.0,
            baseline_coolant: 0.25 + 0.55 * 0.5,
            baseline_keff: 1.14,
            keff_slope: 0.8,
        }
    }
}

impl HtgrBlockBenchmark {
    /// Number of design and state cells.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// Uniform baseline design vector (circular-channel reference).
    #[must_use]
    pub fn baseline_raw(&self) -> Vec<f64> {
        vec![0.5; self.cells()]
    }

    /// Project a raw SIMP design vector to physical/printed densities and
    /// evaluate the reduced thermal and constraint model.
    ///
    /// # Errors
    ///
    /// Returns [`OptError`] for invalid dimensions/configuration.
    pub fn evaluate(&self, raw: &[f64]) -> Result<BlockDesign> {
        let n = self.cells();
        if raw.len() != n || self.dims.contains(&0) {
            return Err(OptError::InvalidInput(
                "block design raw vector length does not match grid".to_string(),
            ));
        }
        let filter = HelmholtzFilter::new(self.dims, self.spacing_cm, self.filter_radius_cm)?;
        let projection = HeavisideProjection::new(self.eta, self.beta)?;
        let tilde = filter.filter(raw)?;
        let rho_bar: Vec<f64> = tilde
            .iter()
            .map(|&t| projection.project(t.clamp(0.0, 1.0)))
            .collect();
        let rho_printed = overhang_projection(&rho_bar, self.dims, self.overhang_deg, 8.0)?;

        let [nx, ny, nz] = self.dims;
        let cx = (nx as f64 - 1.0) * 0.5;
        let cz = (nz as f64 - 1.0) * 0.5;
        let sx = (nx as f64 * 0.28).max(1.0);
        let sz = (nz as f64 * 0.32).max(1.0);
        let mut temperatures = vec![0.0; n];
        let mut ratios_coolant = vec![0.0; n];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = k * ny * nx + j * nx + i;
                    let dx = (i as f64 - cx) / sx;
                    let dz = (k as f64 - cz) / sz;
                    let q_profile = 0.85 + 0.65 * (-(dx * dx + dz * dz)).exp();
                    let coolant = (0.25 + 0.55 * rho_printed[idx]).clamp(0.2, 0.9);
                    let h = self.h_scale * coolant.powf(1.5);
                    let q = self.q_scale * q_profile;
                    temperatures[idx] = self.inlet_temp_k + q / h.max(1e-12);
                    ratios_coolant[idx] = (self.baseline_coolant / coolant).powi(2);
                }
            }
        }
        let peak_temp = p_norm(&temperatures, self.limits.thermal_p_norm);
        let ks_temp = ks_max(&temperatures, 0.5);
        let mean_rho = rho_bar.iter().sum::<f64>() / n as f64;
        let keff = self.baseline_keff - self.keff_slope * (mean_rho - 0.5);
        let pressure_drop = self.baseline_dp_pa * ratios_coolant.iter().sum::<f64>() / n as f64;
        let local_stress: Vec<f64> = temperatures
            .iter()
            .map(|&t| 0.05 * (t - self.inlet_temp_k).max(0.0))
            .collect();
        let stress = p_norm(&local_stress, self.limits.stress_p_norm);
        Ok(BlockDesign {
            rho_bar,
            rho_printed,
            temperatures_k: temperatures,
            peak_p_norm_temp_k: peak_temp,
            metrics: CandidateMetrics {
                k_eff: keff,
                peak_fuel_temp_k: ks_temp,
                pressure_drop_pa: pressure_drop,
                peak_stress_mpa: stress,
            },
        })
    }

    /// Evaluate objective, all constraint residuals, and central finite-difference
    /// gradients with respect to raw design densities in one sweep.
    ///
    /// # Errors
    ///
    /// Returns [`OptError`] for evaluation failures.
    pub fn objective_constraints_and_gradients(
        &self,
        raw: &[f64],
        eps: f64,
    ) -> Result<(BlockDesign, Vec<f64>, Vec<(f64, Vec<f64>)>)> {
        let design = self.evaluate(raw)?;
        let n = raw.len();
        let constraints = self.limits.residuals(&design.metrics);
        let m = constraints.len();
        let mut grad_obj = vec![0.0; n];
        let mut grad_cons = vec![vec![0.0; n]; m];
        for i in 0..n {
            let mut plus = raw.to_vec();
            let mut minus = raw.to_vec();
            plus[i] += eps;
            minus[i] -= eps;
            let dp = self.evaluate(&plus)?;
            let dm = self.evaluate(&minus)?;
            grad_obj[i] = (dp.peak_p_norm_temp_k - dm.peak_p_norm_temp_k) / (2.0 * eps);
            let cp = self.limits.residuals(&dp.metrics);
            let cm = self.limits.residuals(&dm.metrics);
            for j in 0..m {
                grad_cons[j][i] = (cp[j] - cm[j]) / (2.0 * eps);
            }
        }
        let cons = (0..m)
            .map(|j| (constraints[j], grad_cons[j].clone()))
            .collect();
        Ok((design, grad_obj, cons))
    }

    /// Evaluate constraints `<= 0` feasible for the optimizer.
    ///
    /// # Errors
    ///
    /// Returns [`OptError`] for evaluation failures.
    pub fn constraint_residuals(&self, raw: &[f64]) -> Result<Vec<f64>> {
        let design = self.evaluate(raw)?;
        Ok(self.limits.residuals(&design.metrics).to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_design_is_feasible_and_optimization_improves_temperature() {
        use crate::optimizers::{MmaOptimizer, MmaOptions};
        let bench = HtgrBlockBenchmark::default();
        let base_raw = bench.baseline_raw();
        let base = bench.evaluate(&base_raw).unwrap_or_else(|e| panic!("{e}"));
        assert!(base.metrics.k_eff > 1.1);
        assert!(base.metrics.pressure_drop_pa > 20_000.0);
        let bounds = vec![(0.05, 0.95); bench.cells()];
        let eps = 1e-6;
        let opt = MmaOptimizer::new(MmaOptions {
            max_iterations: 120,
            outer_iterations: 8,
            ..MmaOptions::default()
        });
        let result = opt
            .minimize(
                &bounds,
                &base_raw,
                |x| {
                    let (_, grad, _) = bench
                        .objective_constraints_and_gradients(x, eps)
                        .unwrap_or_else(|e| panic!("{e}"));
                    let obj = bench
                        .evaluate(x)
                        .unwrap_or_else(|e| panic!("{e}"))
                        .peak_p_norm_temp_k;
                    (obj, grad)
                },
                |x| {
                    bench
                        .objective_constraints_and_gradients(x, eps)
                        .unwrap_or_else(|e| panic!("{e}"))
                        .2
                },
            )
            .unwrap_or_else(|e| panic!("{e}"));
        let best = bench.evaluate(&result.x).unwrap_or_else(|e| panic!("{e}"));
        let reduction = base.metrics.peak_fuel_temp_k - best.metrics.peak_fuel_temp_k;
        assert!(
            reduction >= 50.0,
            "surrogate peak temperature reduction {reduction:.2} K (base {:.2}, best {:.2}, metrics {:?})",
            base.metrics.peak_fuel_temp_k,
            best.metrics.peak_fuel_temp_k,
            best.metrics
        );
        assert!(
            bench.limits.is_feasible(&best.metrics, 1e-2),
            "optimized metrics infeasible: {:?}",
            best.metrics
        );
    }
}
