//! Automated high-fidelity verification gate for optimized geometries.
//!
//! Compares deterministic-optimizer predictions against a higher-fidelity
//! (Monte Carlo/T-H) result and rejects designs whose discrepancy exceeds the
//! configured tolerance. The gate itself is solver-agnostic; GPU continuous-
//! energy MC execution is supplied by the caller/CLI.

use std::path::{Path, PathBuf};

use crate::error::{OptError, Result};

/// Verification settings.
#[derive(Debug, Clone, PartialEq)]
pub struct VerificationGate {
    /// Maximum allowable $|k_{\text{eff}}^{MC}-k_{\text{eff}}^{det}|$ in pcm.
    pub max_keff_discrepancy_pcm: f64,
    /// Whether STL export is required.
    pub require_watertight_stl: bool,
}

impl Default for VerificationGate {
    fn default() -> Self {
        Self {
            max_keff_discrepancy_pcm: 300.0,
            require_watertight_stl: true,
        }
    }
}

/// Result of verifying a candidate design.
#[derive(Debug, Clone, PartialEq)]
pub struct VerificationReport {
    /// Deterministic multi-group k-effective.
    pub deterministic_keff: f64,
    /// High-fidelity Monte Carlo k-effective.
    pub monte_carlo_keff: f64,
    /// Absolute discrepancy in pcm.
    pub discrepancy_pcm: f64,
    /// Whether resulting metrics remain within the configured tolerance.
    pub passed: bool,
    /// Optional exported watertight STL path.
    pub stl_path: Option<PathBuf>,
    /// Whether the STL topology check passed.
    pub stl_watertight: bool,
}

impl VerificationGate {
    /// Evaluate the verification discrepancy for supplied solver results.
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidInput`] for non-finite k-effective values.
    pub fn evaluate(
        &self,
        deterministic_keff: f64,
        monte_carlo_keff: f64,
        stl_path: Option<&Path>,
        stl_watertight: bool,
    ) -> Result<VerificationReport> {
        if !(deterministic_keff.is_finite() && monte_carlo_keff.is_finite()) {
            return Err(OptError::InvalidInput(
                "verification k-effective values must be finite".to_string(),
            ));
        }
        let discrepancy_pcm = (monte_carlo_keff - deterministic_keff).abs() * 1.0e5;
        let stl_ok = !self.require_watertight_stl || stl_watertight;
        Ok(VerificationReport {
            deterministic_keff,
            monte_carlo_keff,
            discrepancy_pcm,
            passed: discrepancy_pcm <= self.max_keff_discrepancy_pcm && stl_ok,
            stl_path: stl_path.map(Path::to_path_buf),
            stl_watertight,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_gate_accepts_and_rejects_keff_discrepancy() {
        let gate = VerificationGate::default();
        let pass = gate
            .evaluate(1.10, 1.101, None, true)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(pass.passed);
        assert!((pass.discrepancy_pcm - 100.0).abs() < 1e-6);
        let fail = gate
            .evaluate(1.10, 1.15, None, true)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(!fail.passed);
        // Missing watertight STL fails when required.
        let stl_fail = gate
            .evaluate(1.10, 1.10, None, false)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(!stl_fail.passed);
    }
}
