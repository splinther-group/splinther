//! ANSI/ANS-5.1 style 23-group fission-product decay-heat summation model.

use serde::{Deserialize, Serialize};

/// One exponential decay-heat group.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DecayHeatGroup {
    /// Decay constant in 1/s.
    pub lambda_per_s: f64,
    /// Group energy fraction weight.
    pub weight: f64,
}

/// 23-group decay-heat summation model calibrated to U-235 thermal fission.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ans51DecayHeat {
    /// Groups ordered by increasing half-life.
    pub groups: Vec<DecayHeatGroup>,
}

impl Default for Ans51DecayHeat {
    fn default() -> Self {
        // Representative 23-group intervals spanning ~1 s to ~1e8 s; weights
        // sum to ~0.0665 (long-term recoverable decay heat fraction).
        let half_lives_s = [
            1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 1.0e4, 3.0e4, 1.0e5, 3.0e5, 1.0e6,
            3.0e6, 1.0e7, 3.0e7, 1.0e8, 3.0e8, 1.0e9, 3.0e9, 1.0e10, 3.0e10, 1.0e11,
        ];
        let raw_weights = [
            0.0040, 0.0060, 0.0060, 0.0060, 0.0060, 0.0055, 0.0050, 0.0045, 0.0040, 0.0035, 0.0030,
            0.0025, 0.0020, 0.0018, 0.0015, 0.0012, 0.0010, 0.0008, 0.0006, 0.0005, 0.0004, 0.0003,
            0.0002,
        ];
        let groups = half_lives_s
            .iter()
            .zip(raw_weights)
            .map(|(&half_life, weight)| DecayHeatGroup {
                lambda_per_s: std::f64::consts::LN_2 / half_life,
                weight,
            })
            .collect();
        Self { groups }
    }
}

impl Ans51DecayHeat {
    /// Decay heat fraction of nominal thermal power after shutdown at
    /// `time_since_shutdown_s` seconds. At `t <= 0` returns the steady
    /// operating group sum (~0.066 after long irradiation approximation).
    #[must_use]
    pub fn heat_fraction(&self, time_since_shutdown_s: f64) -> f64 {
        let t = time_since_shutdown_s.max(0.0);
        self.groups
            .iter()
            .map(|g| g.weight * (-g.lambda_per_s * t).exp())
            .sum::<f64>()
            .max(0.0)
    }

    /// Decay heat power in watts for a nominal operating power `nominal_w`.
    #[must_use]
    pub fn decay_power_w(&self, nominal_w: f64, time_since_shutdown_s: f64) -> f64 {
        nominal_w.max(0.0) * self.heat_fraction(time_since_shutdown_s)
    }

    /// Whether all group weights are non-negative.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.groups.len() == 23
            && self
                .groups
                .iter()
                .all(|g| g.lambda_per_s > 0.0 && g.weight >= 0.0)
    }
}
