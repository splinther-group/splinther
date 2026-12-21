//! Nuclear engineering and additive-manufacturing constraints:
//! criticality floor, thermal-hydraulic limits, structural stress, smooth
//! $p$-norm / Kreisselmeier-Steinhauser aggregation, and overhang filtering.

use crate::error::{OptError, Result};

/// Smooth $p$-norm upper bound over positive values:
/// $$\left(\sum_i v_i^p\right)^{1/p} \ge \max_i v_i.$$
#[must_use]
pub fn p_norm(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let exponent = p.max(1.0);
    values
        .iter()
        .map(|v| v.max(0.0).powf(exponent))
        .sum::<f64>()
        .powf(1.0 / exponent)
}

/// Kreisselmeier-Steinhauser smooth maximum with parameter `rho > 0`.
#[must_use]
pub fn ks_max(values: &[f64], rho: f64) -> f64 {
    if values.is_empty() {
        return f64::NEG_INFINITY;
    }
    let r = rho.max(1e-6);
    let max_v = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    max_v + (values.iter().map(|v| ((v - max_v) * r).exp()).sum::<f64>()).ln() / r
}

/// Directional overhang projection for additive manufacturing.
///
/// Densities live on a regular `[nx, ny, nz]` grid with `nz` build layers.
/// Material in layer `k > 0` is smoothly supported only when underlying
/// material in layer `k-1` lies within the lateral reach
/// `floor(tan(angle))`; unsupported overhangs are driven to zero by a
/// logistic factor with sharpness `beta`.
///
/// # Errors
///
/// Returns [`OptError::InvalidInput`] for dimension mismatch or invalid angle.
pub fn overhang_projection(
    density: &[f64],
    dims: [usize; 3],
    angle_deg: f64,
    beta: f64,
) -> Result<Vec<f64>> {
    let [nx, ny, nz] = dims;
    if density.len() != nx * ny * nz || dims.contains(&0) {
        return Err(OptError::InvalidInput(
            "overhang density/dims mismatch or zero dimension".to_string(),
        ));
    }
    if !(0.0 < angle_deg && angle_deg < 90.0) || beta <= 0.0 {
        return Err(OptError::InvalidInput(
            "overhang angle must be in (0,90) and beta > 0".to_string(),
        ));
    }
    let reach = (angle_deg.to_radians().tan()).max(1.0).floor() as isize;
    let idx = |i: usize, j: usize, k: usize| k * ny * nx + j * nx + i;
    let mut out = vec![0.0; density.len()];
    for j in 0..ny {
        for i in 0..nx {
            out[idx(i, j, 0)] = density[idx(i, j, 0)];
        }
    }
    for k in 1..nz {
        for j in 0..ny {
            for i in 0..nx {
                let mut support = 0.0_f64;
                for dj in -reach..=reach {
                    let jj = j as isize + dj;
                    if jj < 0 || jj >= ny as isize {
                        continue;
                    }
                    for di in -reach..=reach {
                        let ii = i as isize + di;
                        if ii < 0 || ii >= nx as isize {
                            continue;
                        }
                        if di * di + dj * dj <= reach * reach {
                            support = support.max(density[idx(ii as usize, jj as usize, k - 1)]);
                        }
                    }
                }
                let gate = 1.0 - (-beta * support).exp();
                out[idx(i, j, k)] = density[idx(i, j, k)] * gate;
            }
        }
    }
    Ok(out)
}

/// Scalar limit values evaluated by a generative design candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateMetrics {
    /// Effective multiplication factor.
    pub k_eff: f64,
    /// Peak fuel temperature in kelvin.
    pub peak_fuel_temp_k: f64,
    /// Primary-loop pressure drop in pascals.
    pub pressure_drop_pa: f64,
    /// Peak graphite tensile stress in MPa.
    pub peak_stress_mpa: f64,
}

/// Nuclear and additive-manufacturing constraint limits.
#[derive(Debug, Clone, PartialEq)]
pub struct DesignLimits {
    /// Minimum allowable $k_{\text{eff}}$.
    pub k_eff_min: f64,
    /// Maximum allowable peak fuel temperature in K.
    pub peak_temp_max_k: f64,
    /// Maximum allowable pressure drop in Pa.
    pub pressure_drop_max_pa: f64,
    /// Maximum allowable stress in MPa.
    pub stress_max_mpa: f64,
    /// Exponent used for thermal p-norm aggregation.
    pub thermal_p_norm: f64,
    /// Exponent used for graphite stress p-norm aggregation.
    pub stress_p_norm: f64,
}

impl Default for DesignLimits {
    fn default() -> Self {
        Self {
            k_eff_min: 1.05,
            peak_temp_max_k: 1150.0,
            pressure_drop_max_pa: 45_000.0,
            stress_max_mpa: 18.0,
            thermal_p_norm: 12.0,
            stress_p_norm: 8.0,
        }
    }
}

impl DesignLimits {
    /// Return constraint residuals in `(<= 0 feasible)` form.
    #[must_use]
    pub fn residuals(&self, metrics: &CandidateMetrics) -> [f64; 4] {
        [
            self.k_eff_min - metrics.k_eff,
            (metrics.peak_fuel_temp_k - self.peak_temp_max_k) / self.peak_temp_max_k,
            (metrics.pressure_drop_pa - self.pressure_drop_max_pa) / self.pressure_drop_max_pa,
            (metrics.peak_stress_mpa - self.stress_max_mpa) / self.stress_max_mpa,
        ]
    }

    /// Whether all constraints are satisfied within `tol`.
    #[must_use]
    pub fn is_feasible(&self, metrics: &CandidateMetrics, tol: f64) -> bool {
        self.residuals(metrics).iter().all(|r| *r <= tol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p_norm_and_ks_bound_maximum() {
        let values = [1.0, 3.0, 2.0];
        let pn = p_norm(&values, 12.0);
        assert!((3.0..3.005).contains(&pn));
        let ks = ks_max(&values, 20.0);
        assert!((3.0..3.2).contains(&ks));
    }

    #[test]
    fn overhang_projection_suppresses_floating_material() {
        // 3x1x2 column: solid bottom at x=0, floating top blob at x=2
        // (2 cells laterally away, beyond the 45-degree reach of 1 cell).
        let dims = [3, 1, 2];
        let density = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let projected =
            overhang_projection(&density, dims, 45.0, 8.0).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(projected[0], 1.0);
        assert!(projected[5] < 1e-6, "floating top {}", projected[5]);
        // Supported stack transmits material.
        let supported = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let projected_supported =
            overhang_projection(&supported, dims, 45.0, 8.0).unwrap_or_else(|e| panic!("{e}"));
        assert!(projected_supported[3] > 0.99);
        assert!(overhang_projection(&density, [0, 1, 1], 45.0, 4.0).is_err());
    }

    #[test]
    fn nuclear_limits_flag_violations() {
        let limits = DesignLimits::default();
        let good = CandidateMetrics {
            k_eff: 1.08,
            peak_fuel_temp_k: 1000.0,
            pressure_drop_pa: 30_000.0,
            peak_stress_mpa: 12.0,
        };
        assert!(limits.is_feasible(&good, 1e-12));
        let bad = CandidateMetrics { k_eff: 1.0, ..good };
        assert!(!limits.is_feasible(&bad, 1e-12));
    }
}
