//! Thermal scattering law $S(\alpha,\beta)$ table loader.
//!
//! Phase 0 loads the identity, temperature list, and optional elastic/inelastic
//! cross-section grids from an OpenMC-style HDF5 SAB file (e.g. `c_Graphite.h5`).
//! Full $S(\alpha,\beta)$ sampling is scheduled for Phase 1.

use std::path::Path;

use hdf5::File;
use hdf5::types::VarLenUnicode;
use hdf5_metno as hdf5;
use serde::{Deserialize, Serialize};

use crate::error::{DataError, Result};

/// Loaded thermal scattering table metadata and optional cross sections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SabTable {
    /// Table name (e.g. `"c_Graphite"`).
    pub name: String,
    /// Temperatures in kelvin at which $S(\alpha,\beta)$ is tabulated.
    pub temperatures: Vec<f64>,
    /// Optional inelastic scattering cross section on `energy`.
    pub inelastic_xs: Vec<f64>,
    /// Energy grid in eV for `inelastic_xs`.
    pub energy: Vec<f64>,
}

impl SabTable {
    /// Load a SAB table from HDF5.
    ///
    /// # Errors
    ///
    /// Returns [`DataError`] when the file cannot be opened or is malformed.
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let name = file
            .attr("name")
            .ok()
            .and_then(|attr| attr.read_scalar::<VarLenUnicode>().ok())
            .map(|s| s.to_string())
            .or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .map(ToString::to_string)
            })
            .unwrap_or_else(|| "unknown_sab".to_string());

        let temperatures = if let Ok(ds) = file.dataset("temperatures") {
            let mut t = ds.read_raw::<f64>()?;
            t.sort_by(f64::total_cmp);
            t
        } else if let Ok(attr) = file.attr("temperature") {
            vec![attr.read_scalar::<f64>()?]
        } else {
            vec![293.6]
        };

        let (energy, inelastic_xs) =
            if let (Ok(e), Ok(x)) = (file.dataset("energy"), file.dataset("inelastic_xs")) {
                let energy = e.read_raw::<f64>()?;
                let xs = x.read_raw::<f64>()?;
                if energy.len() != xs.len() {
                    return Err(DataError::InvalidInput(
                        "SAB energy/inelastic_xs length mismatch".to_string(),
                    ));
                }
                (energy, xs)
            } else {
                (Vec::new(), Vec::new())
            };

        Ok(Self {
            name,
            temperatures,
            inelastic_xs,
            energy,
        })
    }
}
