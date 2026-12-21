//! Extensible fuel-element abstraction implemented by TRISO (and future
//! LWR/SFR/MSR fuel models).

use serde::{Deserialize, Serialize};

use crate::error::Result;

/// Local fuel micro-structure outputs for one macroscopic core cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FuelCellOutputs {
    /// Peak TRISO kernel temperature in kelvin.
    pub peak_kernel_temp_k: f64,
    /// Maximum SiC hoop/tensile stress in MPa.
    pub sic_max_hoop_stress_mpa: f64,
    /// Instantaneous Weibull SiC failure probability.
    pub sic_failure_fraction: f64,
    /// Fractional release rate/inventory proxy for Cs-137.
    pub fp_release_cs137: f64,
    /// Fractional release rate/inventory proxy for Ag-110m.
    pub fp_release_ag110m: f64,
    /// Internal fission-gas pressure in MPa.
    pub gas_pressure_mpa: f64,
}

/// Abstraction for any fuel microstructure evaluated at core mesh cells.
pub trait FuelElementModel: Send + Sync {
    /// Advances local fuel thermo-mechanics and fission-product inventory by
    /// `dt_sec` at one core cell.
    ///
    /// # Errors
    ///
    /// Returns [`crate::FuelError`] for invalid local state or solver failure.
    fn advance_cell(
        &mut self,
        cell_idx: usize,
        dt_sec: f64,
        local_power_density: f64,
        local_temp_k: f64,
        fast_flux_n_cm2_s: f64,
    ) -> Result<FuelCellOutputs>;
}
