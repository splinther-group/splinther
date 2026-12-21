//! Proper Orthogonal Decomposition (POD) reduced-order model surrogate.
//!
//! Snapshots are centered, the small `m x m` snapshot Gram covariance is
//! eigendecomposed with cyclic Jacobi rotations, and leading eigenvectors are
//! mapped back to physical space to form orthonormal POD modes.

use crate::error::{OptError, Result};

/// POD reduced-order model with affine mean and orthogonal modes.
#[derive(Debug, Clone, PartialEq)]
pub struct PodRom {
    /// Mean snapshot in physical state space.
    pub mean: Vec<f64>,
    /// Orthonormal spatial modes (length `state_dim` each).
    pub modes: Vec<Vec<f64>>,
    /// Retained singular values (descending).
    pub singular_values: Vec<f64>,
    /// Relative snapshot energy captured by retained modes.
    pub captured_energy_fraction: f64,
}

impl PodRom {
    /// Fit `modes` POD modes to `snapshots` (all same length).
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidInput`] for empty/mismatched snapshots or
    /// requesting more modes than available snapshots.
    pub fn fit(snapshots: &[Vec<f64>], modes: usize) -> Result<Self> {
        if snapshots.is_empty() || modes == 0 || modes > snapshots.len() {
            return Err(OptError::InvalidInput(
                "POD fit requires 1..=snapshot_count modes".to_string(),
            ));
        }
        let state_dim = snapshots[0].len();
        if state_dim == 0 || snapshots.iter().any(|s| s.len() != state_dim) {
            return Err(OptError::InvalidInput(
                "POD snapshots must have equal positive length".to_string(),
            ));
        }
        let m = snapshots.len();
        let mut mean = vec![0.0; state_dim];
        for snap in snapshots {
            for (slot, &v) in mean.iter_mut().zip(snap) {
                *slot += v;
            }
        }
        for slot in &mut mean {
            *slot /= m as f64;
        }
        let mut centered = Vec::with_capacity(m);
        for snap in snapshots {
            centered.push(
                snap.iter()
                    .zip(&mean)
                    .map(|(&v, &mu)| v - mu)
                    .collect::<Vec<f64>>(),
            );
        }
        // Gram covariance C_ij = <snap_i, snap_j>.
        let mut covariance = vec![vec![0.0; m]; m];
        for i in 0..m {
            for j in i..m {
                let value: f64 = centered[i]
                    .iter()
                    .zip(&centered[j])
                    .map(|(a, b)| a * b)
                    .sum();
                covariance[i][j] = value;
                covariance[j][i] = value;
            }
        }
        let (eigenvalues, eigenvectors) = symmetric_eigen_jacobi(&covariance)?;
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| {
            eigenvalues[b]
                .partial_cmp(&eigenvalues[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let total: f64 = eigenvalues.iter().map(|v| v.max(0.0)).sum();
        let mut out_modes = Vec::with_capacity(modes);
        let mut singular_values = Vec::with_capacity(modes);
        let mut captured = 0.0;
        for &idx in order.iter().take(modes) {
            let sigma = eigenvalues[idx].max(0.0).sqrt();
            singular_values.push(sigma);
            captured += eigenvalues[idx].max(0.0);
            let mut mode = vec![0.0; state_dim];
            if sigma > 1e-14 {
                for (s, snap) in centered.iter().enumerate() {
                    let weight = eigenvectors[s][idx] / sigma;
                    for (slot, &v) in mode.iter_mut().zip(snap) {
                        *slot += weight * v;
                    }
                }
            }
            out_modes.push(mode);
        }
        Ok(Self {
            mean,
            modes: out_modes,
            singular_values,
            captured_energy_fraction: if total > 0.0 { captured / total } else { 1.0 },
        })
    }

    /// Project a physical state onto POD modal coefficients.
    #[must_use]
    pub fn project(&self, state: &[f64]) -> Vec<f64> {
        let centered: Vec<f64> = state.iter().zip(&self.mean).map(|(v, mu)| v - mu).collect();
        self.modes
            .iter()
            .map(|mode| centered.iter().zip(mode).map(|(a, b)| a * b).sum())
            .collect()
    }

    /// Reconstruct a physical state from modal coefficients.
    #[must_use]
    pub fn reconstruct(&self, coefficients: &[f64]) -> Vec<f64> {
        let mut state = self.mean.clone();
        for (coeff, mode) in coefficients.iter().zip(&self.modes) {
            for (slot, &v) in state.iter_mut().zip(mode) {
                *slot += coeff * v;
            }
        }
        state
    }

    /// Relative L2 reconstruction error for a state.
    #[must_use]
    pub fn relative_error(&self, state: &[f64]) -> f64 {
        let coeffs = self.project(state);
        let recon = self.reconstruct(&coeffs);
        let num = recon
            .iter()
            .zip(state)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        let den = state.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
        num / den
    }
}

fn symmetric_eigen_jacobi(input: &[Vec<f64>]) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = input.len();
    if n == 0 || input.iter().any(|row| row.len() != n) {
        return Err(OptError::InvalidInput(
            "Jacobi eigendecomposition requires square matrix".to_string(),
        ));
    }
    let mut a = input.to_vec();
    let mut v = vec![vec![0.0; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _sweep in 0..100 {
        let mut off = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                off += a[i][j] * a[i][j];
            }
        }
        if off.sqrt() < 1e-14 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                if a[p][q].abs() < 1e-18 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k][p];
                    let akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p][k];
                    let aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k][p];
                    let vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let eigenvalues = (0..n).map(|i| a[i][i]).collect();
    Ok((eigenvalues, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pod_rom_reconstructs_low_rank_snapshots_to_high_accuracy() {
        let state_dim = 12_i32;
        let mut snapshots = Vec::new();
        for k in 0..8_i32 {
            let a = f64::from(k) * 0.1;
            let b = (f64::from(k) * 0.3).sin();
            let snapshot = (0..state_dim)
                .map(|i| {
                    let x = f64::from(i) / f64::from(state_dim);
                    500.0 + a * (std::f64::consts::PI * x).sin() + b * x * x
                })
                .collect();
            snapshots.push(snapshot);
        }
        let rom = PodRom::fit(&snapshots, 2).unwrap_or_else(|e| panic!("{e}"));
        assert!(rom.captured_energy_fraction > 0.999999);
        for snap in &snapshots {
            assert!(rom.relative_error(snap) < 1e-9);
        }
    }
}
