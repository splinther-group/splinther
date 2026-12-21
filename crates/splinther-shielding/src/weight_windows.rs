//! Deterministic-adjoint CADIS/FW-CADIS source biasing and weight windows.

use crate::error::{Result, ShieldingError};

/// Variance-reduction mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarianceReductionMode {
    /// Analog transport with no biasing.
    Analog,
    /// Consistent Adjoint-Driven Importance Sampling.
    Cadis,
    /// Forward-Weighted CADIS for global dose maps.
    FwCadis,
}

/// Weight-window and source-biasing configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightWindowConfig {
    /// Response weighting factor `R` in the lower-bound formula.
    pub response_scale: f64,
    /// Parameter `c_u` controlling the window width.
    pub c_u: f64,
    /// Floor clamp on deterministic adjoint importance.
    pub adjoint_floor: f64,
    /// Maximum particle split ratio per event.
    pub max_split: u32,
}

impl Default for WeightWindowConfig {
    fn default() -> Self {
        Self {
            response_scale: 1.0,
            c_u: 3.0,
            adjoint_floor: 1.0e-6,
            max_split: 5,
        }
    }
}

/// 1D space-energy weight window grid generated from deterministic adjoint
/// importance values.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightWindows {
    /// Spatial positions in metres.
    pub positions_m: Vec<f64>,
    /// Importance values $\phi^\dagger(x)$ after floor clamping.
    pub adjoint_importance: Vec<f64>,
    /// Lower weight bounds $w_L(x)$.
    pub lower_bounds: Vec<f64>,
    /// Biased source probability density normalized to one.
    pub biased_source: Vec<f64>,
    /// Configuration used.
    pub config: WeightWindowConfig,
    /// Mode.
    pub mode: VarianceReductionMode,
}

impl WeightWindows {
    /// Build space-energy weight windows from deterministic adjoint importance
    /// and forward source distribution on a coarse 1D mesh.
    ///
    /// # Errors
    ///
    /// Returns [`ShieldingError::InvalidInput`] for dimension/shape errors.
    pub fn build(
        positions_m: Vec<f64>,
        forward_source: &[f64],
        adjoint_importance_raw: &[f64],
        mode: VarianceReductionMode,
        config: WeightWindowConfig,
    ) -> Result<Self> {
        let n = positions_m.len();
        if n == 0 || forward_source.len() != n || adjoint_importance_raw.len() != n {
            return Err(ShieldingError::InvalidInput(
                "weight-window mesh/source/adjoint dimensions mismatch".to_string(),
            ));
        }
        if config.adjoint_floor <= 0.0 || config.max_split == 0 {
            return Err(ShieldingError::InvalidInput(
                "adjoint floor and max_split must be positive".to_string(),
            ));
        }
        let adjoint_importance: Vec<f64> = adjoint_importance_raw
            .iter()
            .map(|v| v.max(config.adjoint_floor))
            .collect();
        let lower_bounds: Vec<f64> = adjoint_importance
            .iter()
            .map(|phi| {
                let raw = config.response_scale / (phi * (config.c_u + 1.0) * 0.5);
                if raw.is_finite() {
                    raw.max(1e-30)
                } else {
                    1e-30
                }
            })
            .collect();
        let biased_source = match mode {
            VarianceReductionMode::Analog => {
                let total: f64 = forward_source.iter().map(|v| v.max(0.0)).sum();
                forward_source
                    .iter()
                    .map(|v| {
                        if total > 0.0 {
                            v.max(0.0) / total
                        } else {
                            1.0 / n as f64
                        }
                    })
                    .collect()
            }
            VarianceReductionMode::Cadis | VarianceReductionMode::FwCadis => {
                let response_weight: Vec<f64> = if mode == VarianceReductionMode::FwCadis {
                    (0..n)
                        .map(|i| 1.0 / (forward_source[i].max(0.0) + 1e-30) / adjoint_importance[i])
                        .collect()
                } else {
                    vec![1.0; n]
                };
                let raw: Vec<f64> = (0..n)
                    .map(|i| {
                        forward_source[i].max(0.0) * adjoint_importance[i] * response_weight[i]
                    })
                    .collect();
                let total: f64 = raw.iter().sum();
                raw.into_iter()
                    .map(|v| {
                        if total > 0.0 {
                            v / total
                        } else {
                            1.0 / n as f64
                        }
                    })
                    .collect()
            }
        };
        Ok(Self {
            positions_m,
            adjoint_importance,
            lower_bounds,
            biased_source,
            config,
            mode,
        })
    }

    /// Determine particle split count or roulette survival for crossing into
    /// a region with weight window ratio `importance_in / importance_out`.
    #[must_use]
    pub fn split_factor(&self, importance_ratio: f64) -> u32 {
        if !importance_ratio.is_finite() || importance_ratio <= 0.0 {
            return 0;
        }
        (importance_ratio.round() as u32).clamp(0, self.config.max_split)
    }

    /// Sample a biased source position index from `biased_source` using a
    /// uniform variate.
    #[must_use]
    pub fn sample_source_index(&self, uniform: f64) -> usize {
        let mut acc = 0.0;
        let u = uniform.clamp(0.0, 1.0 - 1e-15);
        for (idx, &p) in self.biased_source.iter().enumerate() {
            acc += p;
            if u <= acc {
                return idx;
            }
        }
        self.biased_source.len().saturating_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cadis_windows_clamp_floor_splits_and_normalize_source() {
        let positions = vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
        let source = vec![1.0, 0.8, 0.5, 0.2, 0.05, 0.0];
        let adjoint = vec![1e-12, 1e-5, 1e-3, 1e-2, 0.1, 1.0];
        let windows = WeightWindows::build(
            positions,
            &source,
            &adjoint,
            VarianceReductionMode::Cadis,
            WeightWindowConfig::default(),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(windows.adjoint_importance[0], windows.config.adjoint_floor);
        assert_eq!(windows.lower_bounds.len(), 6);
        assert_eq!(windows.split_factor(20.0), windows.config.max_split);
        assert_eq!(windows.split_factor(0.0), 0);
        let sum: f64 = windows.biased_source.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert_eq!(windows.biased_source[5], 0.0);
        assert_eq!(windows.sample_source_index(0.0), 0);
        assert!(windows.sample_source_index(0.999) < 6);
        let fw = WeightWindows::build(
            vec![0.0, 1.0],
            &[1.0, 1.0],
            &[1.0, 1e-4],
            VarianceReductionMode::FwCadis,
            WeightWindowConfig::default(),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert!((fw.biased_source.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
}
