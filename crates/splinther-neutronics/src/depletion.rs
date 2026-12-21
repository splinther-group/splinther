//! Bateman depletion solver using the 16th-order Chebyshev Rational
//! Approximation Method (CRAM-16) with IPF pole iteration and predictor /
//! constant-extrapolation constant-midpoint (CE/CM) integrators.

use std::collections::BTreeMap;

use num_complex::Complex64;
use splinther_core::config::DepletionIntegrator;
use splinther_data::DepletionChain;

use crate::error::{NeutronicsError, Result};

/// CRAM-16 poles (8 complex values).
const CRAM16_THETA: [(f64, f64); 8] = [
    (3.509103608414918, 8.436198985884374),
    (5.948152268951177, 3.587457362018322),
    (-5.264971343442647, 16.22022147316793),
    (1.419375897185666, 10.92536348449672),
    (6.416177699099435, 1.194122393370139),
    (4.993174737717997, 5.996881713603942),
    (-1.413928462488886, 13.49772569889275),
    (-10.84391707869699, 19.27744616718165),
];

/// CRAM-16 residues (8 complex values paired with the poles).
const CRAM16_ALPHA: [(f64, f64); 8] = [
    (5.464930576870210e3, -3.797983575308356e4),
    (9.045112476907548e1, -1.115537522430261e3),
    (2.344818070467641e2, -4.228020157070496e2),
    (9.453304067358312e1, -2.951294291446048e2),
    (7.283792954673409e2, -1.205646080220011e5),
    (3.648229059594851e1, -1.155509621409682e2),
    (2.547321630156819e1, -2.639500283021502e1),
    (2.394538338734709e1, -5.650522971778156),
];

/// CRAM-16 constant term.
const CRAM16_ALPHA0: f64 = 2.124853710495224e-16;

/// Solve a dense complex linear system with partial pivoting.
fn solve_complex(matrix: &mut [Vec<Complex64>], rhs: &mut [Complex64]) -> Result<Vec<Complex64>> {
    let n = rhs.len();
    if matrix.len() != n || matrix.iter().any(|row| row.len() != n) {
        return Err(NeutronicsError::Depletion(
            "complex linear system dimension mismatch".to_string(),
        ));
    }
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_norm = matrix[col][col].norm_sqr();
        for row in (col + 1)..n {
            let norm = matrix[row][col].norm_sqr();
            if norm > pivot_norm {
                pivot_norm = norm;
                pivot_row = row;
            }
        }
        if pivot_norm < 1e-300 {
            return Err(NeutronicsError::Depletion(format!(
                "singular CRAM pole matrix at column {col}"
            )));
        }
        if pivot_row != col {
            matrix.swap(col, pivot_row);
            rhs.swap(col, pivot_row);
        }
        let pivot = matrix[col][col];
        for row in (col + 1)..n {
            let factor = matrix[row][col] / pivot;
            if factor.norm_sqr() == 0.0 {
                continue;
            }
            matrix[row][col] = Complex64::new(0.0, 0.0);
            for k in (col + 1)..n {
                let value = matrix[col][k] * factor;
                matrix[row][k] -= value;
            }
            rhs[row] -= rhs[col] * factor;
        }
    }
    let mut solution = vec![Complex64::new(0.0, 0.0); n];
    for row in (0..n).rev() {
        let mut sum = rhs[row];
        for col in (row + 1)..n {
            sum -= matrix[row][col] * solution[col];
        }
        solution[row] = sum / matrix[row][row];
    }
    Ok(solution)
}

/// Apply the CRAM-16 matrix exponential to a real initial composition.
///
/// Uses the IPF pole iteration
/// $y \leftarrow y + 2\operatorname{Re}(\alpha_k (A\Delta t - \theta_k I)^{-1} y)$
/// followed by multiplication by $\alpha_0$.
///
/// # Errors
///
/// Returns [`NeutronicsError::Depletion`] for dimension mismatch or singular solves.
pub fn cram16(matrix: &[Vec<f64>], n0: &[f64], dt: f64) -> Result<Vec<f64>> {
    let n = n0.len();
    if matrix.len() != n || matrix.iter().any(|row| row.len() != n) {
        return Err(NeutronicsError::Depletion(
            "CRAM matrix dimension mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut y: Vec<Complex64> = n0.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    for (theta, alpha) in CRAM16_THETA.iter().zip(CRAM16_ALPHA.iter()) {
        let theta = Complex64::new(theta.0, theta.1);
        let alpha = Complex64::new(alpha.0, alpha.1);
        let mut a: Vec<Vec<Complex64>> = matrix
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .map(|(j, &v)| {
                        let mut value = Complex64::new(v * dt, 0.0);
                        if i == j {
                            value -= theta;
                        }
                        value
                    })
                    .collect()
            })
            .collect();
        let mut rhs = y.clone();
        let x = solve_complex(&mut a, &mut rhs)?;
        for i in 0..n {
            y[i] += Complex64::new(2.0 * (alpha * x[i]).re, 0.0);
        }
    }
    Ok(y.into_iter().map(|v| v.re * CRAM16_ALPHA0).collect())
}

/// Apply a linear operator `A` to a real vector.
fn matvec(matrix: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    matrix
        .iter()
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

/// Integrate one depletion step with the selected predictor or CE/CM scheme.
///
/// `build_matrix` receives a composition and returns the Bateman matrix
/// `A(N)` (in 1/s) for that composition, enabling composition-dependent
/// reaction rates.
///
/// # Errors
///
/// Returns [`NeutronicsError::Depletion`] for dimension mismatch or solver failure.
pub fn integrate_step<F>(
    n0: &[f64],
    dt_seconds: f64,
    integrator: DepletionIntegrator,
    build_matrix: F,
) -> Result<Vec<f64>>
where
    F: Fn(&[f64]) -> Result<Vec<Vec<f64>>>,
{
    if !(dt_seconds.is_finite() && dt_seconds > 0.0) {
        return Err(NeutronicsError::Depletion(
            "depletion timestep must be finite and positive".to_string(),
        ));
    }
    let matrix0 = build_matrix(n0)?;
    let predicted = cram16(&matrix0, n0, dt_seconds)?;
    match integrator {
        DepletionIntegrator::Predictor => Ok(predicted),
        DepletionIntegrator::Cecm => {
            let midpoint: Vec<f64> = n0
                .iter()
                .zip(&predicted)
                .map(|(a, b)| 0.5 * (a + b))
                .collect();
            let matrix_mid = build_matrix(&midpoint)?;
            cram16(&matrix_mid, n0, dt_seconds)
        }
    }
}

/// Bateman matrix built from a depletion chain and one-group microscopic
/// cross sections.
#[derive(Debug, Clone)]
pub struct DepletionSystem {
    /// Ordered nuclide names matching matrix rows/columns.
    pub names: Vec<String>,
    /// Real Bateman matrix `A` with `dN_i/dt = sum_j A_ij N_j` (1/s).
    pub matrix: Vec<Vec<f64>>,
}

impl DepletionSystem {
    /// Build a one-group Bateman matrix from a chain XML definition.
    ///
    /// `one_group_sigma` maps nuclide name -> reaction type (`(n,gamma)`,
    /// `(n,2n)`, `(n,alpha)`, `(n,p)`, `fission`) -> microscopic cross section
    /// in barns. `flux` is in neutrons/(cm^2 s), converted to 1/cm^2 with
    /// `1e-24 cm^2/barn`.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Depletion`] for inconsistent data.
    pub fn from_chain(
        chain: &DepletionChain,
        one_group_sigma: &BTreeMap<String, BTreeMap<String, f64>>,
        flux: f64,
    ) -> Result<Self> {
        let names: Vec<String> = chain.nuclides.keys().cloned().collect();
        let index: BTreeMap<&str, usize> = names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.as_str(), i))
            .collect();
        let n = names.len();
        let mut matrix = vec![vec![0.0_f64; n]; n];
        let flux_cm2 = flux.max(0.0) * 1.0e-24;
        for (col, name) in names.iter().enumerate() {
            let Some(node) = chain.get(name) else {
                continue;
            };
            let lambda = node.decay_constant();
            if lambda > 0.0 {
                matrix[col][col] -= lambda;
                for branch in &node.decays {
                    if let Some(&row) = index.get(branch.target.as_str()) {
                        matrix[row][col] += lambda * branch.branching_ratio;
                    }
                }
            }
            let mut removals = 0.0;
            for reaction in &node.reactions {
                let rtype = reaction.reaction_type.as_str();
                let sigma = one_group_sigma
                    .get(name)
                    .and_then(|map| {
                        map.get(rtype).copied().or_else(|| {
                            if rtype == "(n,gamma)" {
                                map.get("capture").copied()
                            } else {
                                None
                            }
                        })
                    })
                    .unwrap_or(0.0);
                let rate = flux_cm2 * sigma.max(0.0);
                if rate <= 0.0 {
                    continue;
                }
                if rtype == "fission" {
                    removals += rate;
                    for yield_set in &node.fission_yields {
                        for (product, y) in &yield_set.products {
                            if let Some(&row) = index.get(product.as_str()) {
                                matrix[row][col] += rate * y;
                            }
                        }
                    }
                } else {
                    removals += rate * reaction.branching_ratio;
                    if let Some(target) = &reaction.target
                        && target != "Nothing"
                        && let Some(&row) = index.get(target.as_str())
                    {
                        matrix[row][col] += rate * reaction.branching_ratio;
                    }
                }
            }
            matrix[col][col] -= removals;
        }
        Ok(Self { names, matrix })
    }

    /// Integrate this system for one timestep using the given integrator.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Depletion`] if integration fails.
    pub fn step(
        &self,
        n0: &[f64],
        dt_seconds: f64,
        integrator: DepletionIntegrator,
    ) -> Result<Vec<f64>> {
        let matrix = &self.matrix;
        integrate_step(n0, dt_seconds, integrator, |_| Ok(matrix.clone()))
    }

    /// Build a lookup from nuclide name to its density from a composition vector.
    #[must_use]
    pub fn composition_map(&self, n: &[f64]) -> BTreeMap<String, f64> {
        self.names.iter().cloned().zip(n.iter().copied()).collect()
    }
}

// Keep matvec used by tests/validation of linear operator semantics.
#[allow(dead_code)]
fn _matvec_checked(matrix: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    matvec(matrix, x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cram16_matches_openmc_reference_matrix() {
        let matrix = vec![vec![-1.0, 0.0], vec![-2.0, -3.0]];
        let n0 = [1.0, 1.0];
        let result = cram16(&matrix, &n0, 0.1).unwrap_or_else(|e| panic!("{e}"));
        assert!(
            (result[0] - 0.904_837_418_035_960).abs() < 1e-10,
            "{result:?}"
        );
        assert!(
            (result[1] - 0.576_799_023_327_476).abs() < 1e-10,
            "{result:?}"
        );
    }

    #[test]
    fn cram16_matches_analytical_i135_xe135_xe136_chain() {
        let lambda_i = std::f64::consts::LN_2 / (6.57 * 3600.0);
        let lambda_xe = std::f64::consts::LN_2 / (9.14 * 3600.0);
        let matrix = vec![
            vec![-lambda_i, 0.0, 0.0],
            vec![lambda_i, -lambda_xe, 0.0],
            vec![0.0, lambda_xe, 0.0],
        ];
        let n0 = [1.0, 0.0, 0.0];
        for days in [1.0_f64, 5.0, 10.0] {
            let seconds = days * 86_400.0;
            let result = cram16(&matrix, &n0, seconds).unwrap_or_else(|e| panic!("{e}"));
            let e_i = (-lambda_i * seconds).exp();
            let e_xe = (-lambda_xe * seconds).exp();
            let xe = lambda_i / (lambda_xe - lambda_i) * (e_i - e_xe);
            let xe136 = 1.0 - e_i - xe;
            let expected = [e_i, xe, xe136];
            for (idx, (got, want)) in result.iter().zip(expected).enumerate() {
                let abs_err = (got - want).abs();
                let rel = abs_err / want.abs().max(1e-30);
                assert!(
                    abs_err <= 1e-8 * want.abs() + 1e-12,
                    "day {days} idx {idx}: got {got}, want {want}, rel {rel}"
                );
            }
            let total: f64 = result.iter().sum();
            assert!((total - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn predictor_and_cecm_integrate_linear_chain() {
        let matrix = vec![vec![-1.0, 0.0], vec![-2.0, -3.0]];
        let n0 = [1.0, 1.0];
        let build = |_composition: &[f64]| Ok(matrix.clone());
        for integrator in [DepletionIntegrator::Predictor, DepletionIntegrator::Cecm] {
            let result =
                integrate_step(&n0, 0.1, integrator, build).unwrap_or_else(|e| panic!("{e}"));
            assert!((result[0] - 0.904_837_418_035_960).abs() < 1e-10);
            assert!((result[1] - 0.576_799_023_327_476).abs() < 1e-10);
        }
        assert!(integrate_step(&n0, 0.0, DepletionIntegrator::Predictor, build).is_err());
    }

    #[test]
    fn builds_chain_matrix_from_xml_fixture() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../splinther-data/tests/fixtures/chain_test.xml");
        let chain = DepletionChain::from_file(&path).unwrap_or_else(|e| panic!("{e}"));
        let mut sigma = BTreeMap::new();
        let mut i135 = BTreeMap::new();
        i135.insert("(n,gamma)".to_string(), 1.0);
        sigma.insert("I135".to_string(), i135);
        let system =
            DepletionSystem::from_chain(&chain, &sigma, 1.0e12).unwrap_or_else(|e| panic!("{e}"));
        let idx_i = system.names.iter().position(|n| n == "I135").unwrap_or(0);
        let idx_xe136 = system.names.iter().position(|n| n == "Xe136").unwrap_or(0);
        assert!(system.matrix[idx_i][idx_i] < 0.0);
        let mut n0 = vec![0.0; system.names.len()];
        n0[idx_i] = 1.0;
        let result = system
            .step(&n0, 3600.0, DepletionIntegrator::Predictor)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(result[idx_xe136] > 0.0);
        assert!((result.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
}
