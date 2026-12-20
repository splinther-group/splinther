//! OpenMC-compatible HDF5 nuclear data loader and energy-grid lookup.
//!
//! # Supported OpenMC HDF5 subset
//!
//! - Root attributes: `filetype = "nuclide"`, `atomic_weight_ratio` (or `awr`),
//!   `nuclide` (optional; falls back to the file stem).
//! - Temperatures: dataset `temperatures` (`[K]`), or scalar attribute
//!   `temperature` (K), or attribute `kTs` (eV, converted to K).
//! - Reactions: groups under `/reactions` (e.g. `/reactions/reaction_001`) with
//!   attribute `MT` and datasets `grid` or `energy` for the union energy grid
//!   and `xs` (1D for one temperature, or 2D `[n_temps, n_energy]`).
//! - Optional fissile data: group `/nu_fission` with `energy` and `nu` datasets.
//!
//! Energy lookup uses `O(1)` logarithmic bucket selection followed by a binary
//! search inside a narrow bucket.

use std::collections::BTreeMap;
use std::path::Path;

use hdf5::File;
use hdf5::types::VarLenUnicode;
use hdf5_metno as hdf5;
use serde::{Deserialize, Serialize};

use crate::error::{DataError, Result};
use crate::secondary::SecondaryLaw;

/// Number of logarithmic buckets used by [`EnergyGrid`].
const BUCKETS: usize = 256;

/// Fast lookup table for a reaction cross section on one temperature grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnergyGrid {
    /// Strictly increasing energy grid in eV.
    pub energy: Vec<f64>,
    /// Microscopic cross section in barns at each energy.
    pub xs: Vec<f64>,
    /// Start index of each logarithmic bucket (length `BUCKETS + 1`).
    bucket_offsets: Vec<usize>,
    log_min: f64,
    log_max: f64,
}

impl EnergyGrid {
    /// Build a grid and its logarithmic bucket index.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for empty, mismatched, or non-positive grids.
    pub fn new(energy: Vec<f64>, xs: Vec<f64>) -> Result<Self> {
        if energy.is_empty() || energy.len() != xs.len() {
            return Err(DataError::InvalidInput(format!(
                "energy/xs grid lengths mismatch or empty: {} vs {}",
                energy.len(),
                xs.len()
            )));
        }
        if energy.iter().any(|&e| !e.is_finite() || e <= 0.0) {
            return Err(DataError::InvalidInput(
                "energy grid values must be finite and positive".to_string(),
            ));
        }
        if energy.windows(2).any(|w| w[1] <= w[0]) {
            return Err(DataError::InvalidInput(
                "energy grid must be strictly increasing".to_string(),
            ));
        }
        let log_min = energy[0].ln();
        let log_max = energy[energy.len() - 1].ln();
        let mut counts = vec![0usize; BUCKETS];
        for &e in &energy {
            counts[bucket_for_log(e.ln(), log_min, log_max)] += 1;
        }
        let mut bucket_offsets = vec![0usize; BUCKETS + 1];
        let mut acc = 0usize;
        for b in 0..BUCKETS {
            bucket_offsets[b] = acc;
            acc += counts[b];
        }
        bucket_offsets[BUCKETS] = acc;
        Ok(Self {
            energy,
            xs,
            bucket_offsets,
            log_min,
            log_max,
        })
    }

    /// Interpolate the cross section (linear-linear) at `energy_ev`.
    #[must_use]
    pub fn evaluate(&self, energy_ev: f64) -> f64 {
        let n = self.energy.len();
        if n == 1 || energy_ev <= self.energy[0] {
            return self.xs[0];
        }
        if energy_ev >= self.energy[n - 1] {
            return self.xs[n - 1];
        }
        let b = bucket_for_log(energy_ev.ln(), self.log_min, self.log_max);
        // Search a window covering the bucket plus one neighbour on each side
        // so empty buckets and exact-boundary values still bracket correctly.
        let lo = self.bucket_offsets[b].saturating_sub(1);
        let hi_exclusive = (self.bucket_offsets[b + 1] + 1).min(n).max(lo + 1);
        let slice = &self.energy[lo..hi_exclusive];
        let count_le = slice.partition_point(|&e| e <= energy_ev);
        let mut idx = lo + count_le.saturating_sub(1);
        if idx >= n - 1 {
            idx = n - 2;
        }
        let e0 = self.energy[idx];
        let e1 = self.energy[idx + 1];
        let t = if (e1 - e0).abs() > 1e-30 {
            (energy_ev - e0) / (e1 - e0)
        } else {
            0.0
        };
        self.xs[idx] + (self.xs[idx + 1] - self.xs[idx]) * t
    }
}

fn bucket_for_log(log_e: f64, log_min: f64, log_max: f64) -> usize {
    if log_max <= log_min {
        return 0;
    }
    let frac = (log_e - log_min) / (log_max - log_min);
    if frac <= 0.0 {
        0
    } else if frac >= 1.0 {
        BUCKETS - 1
    } else {
        ((frac * BUCKETS as f64) as usize).min(BUCKETS - 1)
    }
}

/// Cross sections for one MT reaction across all available temperatures.
#[derive(Debug, Clone, PartialEq)]
pub struct ReactionData {
    /// ENDF MT reaction number (1 total, 2 elastic, 18 fission, 102 capture).
    pub mt: i32,
    /// One energy grid per tabulated temperature.
    pub grids: Vec<EnergyGrid>,
    /// Optional secondary angle-energy distribution.
    pub secondary: Option<SecondaryLaw>,
}

impl ReactionData {
    /// Evaluate the reaction cross section in barns at energy `E` and
    /// temperature `T`, linearly interpolating in temperature.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] if no grids are stored.
    pub fn evaluate(
        &self,
        energy_ev: f64,
        temperature_k: f64,
        temperatures: &[f64],
    ) -> Result<f64> {
        if self.grids.is_empty() || temperatures.is_empty() {
            return Err(DataError::InvalidInput(
                "reaction has no temperature grids".to_string(),
            ));
        }
        if self.grids.len() == 1 || temperatures.len() == 1 {
            return Ok(self.grids[0].evaluate(energy_ev));
        }
        let temps = &temperatures[..temperatures.len().min(self.grids.len())];
        if temperature_k <= temps[0] {
            return Ok(self.grids[0].evaluate(energy_ev));
        }
        let last = temps.len() - 1;
        if temperature_k >= temps[last] {
            return Ok(self.grids[last].evaluate(energy_ev));
        }
        let upper = temps.partition_point(|&t| t <= temperature_k);
        let lo = upper.saturating_sub(1).min(last - 1);
        let hi = lo + 1;
        let t0 = temps[lo];
        let t1 = temps[hi];
        let w = if (t1 - t0).abs() > 1e-30 {
            (temperature_k - t0) / (t1 - t0)
        } else {
            0.0
        };
        let x0 = self.grids[lo].evaluate(energy_ev);
        let x1 = self.grids[hi].evaluate(energy_ev);
        Ok(x0 + (x1 - x0) * w)
    }
}

/// Prompt/delayed average neutrons per fission on an energy grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NuBarData {
    /// Incident neutron energy grid in eV.
    pub energy: Vec<f64>,
    /// Total average neutrons produced per fission.
    pub nu: Vec<f64>,
}

impl NuBarData {
    /// Linearly interpolate $\bar{\nu}(E)$.
    #[must_use]
    pub fn evaluate(&self, energy_ev: f64) -> f64 {
        let n = self.energy.len();
        if n == 0 {
            return 0.0;
        }
        if n == 1 || energy_ev <= self.energy[0] {
            return self.nu[0];
        }
        if energy_ev >= self.energy[n - 1] {
            return self.nu[n - 1];
        }
        let upper = self.energy.partition_point(|&e| e <= energy_ev);
        let lo = upper.saturating_sub(1).min(n - 2);
        let e0 = self.energy[lo];
        let e1 = self.energy[lo + 1];
        let t = if (e1 - e0).abs() > 1e-30 {
            (energy_ev - e0) / (e1 - e0)
        } else {
            0.0
        };
        self.nu[lo] + (self.nu[lo + 1] - self.nu[lo]) * t
    }
}

/// Complete continuous-energy nuclide dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct NuclideData {
    /// Nuclide name (e.g. `"U235"`).
    pub name: String,
    /// Atomic weight ratio (atomic mass relative to the neutron mass).
    pub awr: f64,
    /// Available temperatures in kelvin, ascending.
    pub temperatures: Vec<f64>,
    /// Reactions keyed by ENDF MT number.
    pub reactions: BTreeMap<i32, ReactionData>,
    /// Optional $\bar{\nu}(E)$ data for fissile nuclides.
    pub nu_bar: Option<NuBarData>,
}

impl NuclideData {
    /// Evaluate microscopic cross section $\sigma_{MT}(E, T)$ in barns.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::ReactionNotFound`] when `mt` is absent.
    pub fn microscopic_xs(&self, mt: i32, energy_ev: f64, temperature_k: f64) -> Result<f64> {
        let reaction = self
            .reactions
            .get(&mt)
            .ok_or_else(|| DataError::ReactionNotFound {
                nuclide: self.name.clone(),
                mt,
            })?;
        reaction.evaluate(energy_ev, temperature_k, &self.temperatures)
    }

    /// Fissile flag: true when fission (MT=18) data is present.
    #[must_use]
    pub fn is_fissionable(&self) -> bool {
        self.reactions.contains_key(&18)
    }
}

/// Load a nuclide HDF5 file.
///
/// # Errors
///
/// Returns [`DataError`] when the file cannot be opened or lacks required datasets.
pub fn load_nuclide(path: &Path) -> Result<NuclideData> {
    let file = File::open(path)?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    let name = read_string_attr_optional(&file, "nuclide")
        .or_else(|| read_string_attr_optional(&file, "name"))
        .unwrap_or(stem);
    let awr = read_f64_attr(&file, "atomic_weight_ratio")
        .or_else(|| read_f64_attr(&file, "awr"))
        .unwrap_or(1.0);
    let temperatures = read_temperatures(&file)?;
    let reactions = read_reactions(&file, &temperatures)?;
    let nu_bar = read_nu_bar(&file).ok();
    Ok(NuclideData {
        name,
        awr,
        temperatures,
        reactions,
        nu_bar,
    })
}

fn read_string_attr_optional(location: &hdf5::Location, name: &str) -> Option<String> {
    let attr = location.attr(name).ok()?;
    let value: VarLenUnicode = attr.read_scalar().ok()?;
    Some(value.to_string())
}

fn read_f64_attr(location: &hdf5::Location, name: &str) -> Option<f64> {
    location.attr(name).ok()?.read_scalar::<f64>().ok()
}

fn read_temperatures(file: &File) -> Result<Vec<f64>> {
    if let Ok(temp_ds) = file.dataset("temperatures") {
        let mut temps = temp_ds.read_raw::<f64>()?;
        temps.sort_by(f64::total_cmp);
        if !temps.is_empty() {
            return Ok(temps);
        }
    }
    if let Ok(temp_ds) = file.dataset("kTs") {
        let mut temps: Vec<f64> = temp_ds
            .read_raw::<f64>()?
            .into_iter()
            .map(|kt_ev| kt_ev * crate::nuclide::EV_TO_KELVIN)
            .collect();
        temps.sort_by(f64::total_cmp);
        if !temps.is_empty() {
            return Ok(temps);
        }
    }
    if let Some(temp) = read_f64_attr(file, "temperature") {
        return Ok(vec![temp]);
    }
    Ok(vec![293.6])
}

/// Boltzmann constant in eV per kelvin (`k_B / e`), used for OpenMC `kTs` attrs.
pub(crate) const EV_TO_KELVIN: f64 = 11_604.518_12;

fn read_reactions(file: &File, temperatures: &[f64]) -> Result<BTreeMap<i32, ReactionData>> {
    let reactions_group = file.group("reactions")?;
    let mut reactions = BTreeMap::new();
    for member in reactions_group.member_names()? {
        let group = reactions_group.group(&member)?;
        let mt = match group.attr("MT").and_then(|attr| attr.read_scalar::<i32>()) {
            Ok(value) => value,
            Err(_) => member
                .rsplit('_')
                .next()
                .and_then(|s| s.parse::<i32>().ok())
                .ok_or_else(|| {
                    DataError::InvalidInput(format!(
                        "reaction group `{member}` has no readable MT attribute"
                    ))
                })?,
        };
        let energy = if let Ok(ds) = group.dataset("grid") {
            ds.read_raw::<f64>()?
        } else if let Ok(ds) = group.dataset("energy") {
            ds.read_raw::<f64>()?
        } else {
            return Err(DataError::InvalidInput(format!(
                "reaction group `{member}` lacks `grid`/`energy` dataset"
            )));
        };
        let xs_ds = group.dataset("xs")?;
        let xs_shape = xs_ds.shape();
        let xs_raw = xs_ds.read_raw::<f64>()?;
        let n_energy = energy.len();
        let mut grids = Vec::new();
        if xs_shape.len() == 1 {
            grids.push(EnergyGrid::new(energy.clone(), xs_raw)?);
        } else if xs_shape.len() == 2 && xs_shape[1] == n_energy {
            let n_temps = xs_shape[0];
            for row in 0..n_temps {
                let start = row * n_energy;
                let xs = xs_raw[start..start + n_energy].to_vec();
                grids.push(EnergyGrid::new(energy.clone(), xs)?);
            }
        } else if xs_shape.len() == 2 && xs_shape[0] == n_energy {
            let n_temps = xs_shape[1];
            for col in 0..n_temps {
                let xs: Vec<f64> = (0..n_energy)
                    .map(|row| xs_raw[row * n_temps + col])
                    .collect();
                grids.push(EnergyGrid::new(energy.clone(), xs)?);
            }
        } else {
            return Err(DataError::InvalidInput(format!(
                "reaction MT={mt} has unsupported xs shape {xs_shape:?}"
            )));
        }
        // Map grids to temperatures; if fewer grids than temperatures, keep the
        // leading temperatures so slicing in evaluate stays aligned.
        let temps_len = temperatures.len();
        if grids.len() > temps_len && temps_len > 0 {
            grids.truncate(temps_len);
        }
        let secondary = read_secondary_distribution(&group)?;
        reactions.insert(
            mt,
            ReactionData {
                mt,
                grids,
                secondary,
            },
        );
    }
    Ok(reactions)
}

fn read_secondary_distribution(group: &hdf5::Group) -> Result<Option<SecondaryLaw>> {
    let Ok(sec) = group.group("secondary") else {
        return Ok(None);
    };
    read_secondary_group(&sec).map(Some)
}

fn read_secondary_group(sec: &hdf5::Group) -> Result<SecondaryLaw> {
    let law = if let Ok(attr) = sec.attr("law") {
        attr.read_scalar::<i32>()?
    } else if let Ok(attr) = sec.attr("type") {
        let text: VarLenUnicode = attr.read_scalar()?;
        text.to_string().parse::<i32>().map_err(|_| {
            DataError::InvalidInput("secondary law attr is not an integer".to_string())
        })?
    } else {
        return Err(DataError::InvalidInput(
            "secondary group missing integer `law` attribute".to_string(),
        ));
    };
    let f64_attr = |name: &str| -> Result<f64> {
        sec.attr(name)?
            .read_scalar::<f64>()
            .map_err(DataError::from)
    };
    let read_pair = |a: &str, b: &str| -> Result<(Vec<f64>, Vec<f64>)> {
        let first = sec.dataset(a)?.read_raw::<f64>()?;
        let second = sec.dataset(b)?.read_raw::<f64>()?;
        Ok((first, second))
    };
    match law {
        3 => {
            let (energies, probabilities) =
                if let (Ok(e), Ok(p)) = (sec.dataset("energies"), sec.dataset("probabilities")) {
                    (e.read_raw::<f64>()?, p.read_raw::<f64>()?)
                } else {
                    read_pair("energy", "probabilities")?
                };
            SecondaryLaw::discrete(energies, probabilities)
        }
        4 => {
            let (energy_out, pdf) =
                if let (Ok(e), Ok(p)) = (sec.dataset("energy_out"), sec.dataset("pdf")) {
                    (e.read_raw::<f64>()?, p.read_raw::<f64>()?)
                } else {
                    read_pair("energy", "pdf")?
                };
            SecondaryLaw::tabular(energy_out, pdf)
        }
        7 => SecondaryLaw::maxwellian(f64_attr("theta_ev").or_else(|_| f64_attr("theta"))?),
        9 => SecondaryLaw::evaporation(f64_attr("theta_ev").or_else(|_| f64_attr("theta"))?),
        11 => {
            let a = f64_attr("a_ev").or_else(|_| f64_attr("a"))?;
            let b = f64_attr("b_inv_ev").or_else(|_| f64_attr("b"))?;
            SecondaryLaw::watt(a, b)
        }
        44 => {
            let theta = f64_attr("theta_ev").or_else(|_| f64_attr("theta"))?;
            let a = f64_attr("a")?;
            let r = f64_attr("r")?;
            SecondaryLaw::kalbach_mann(theta, a, r)
        }
        61 => {
            let primary_group = sec.group("primary")?;
            let primary = read_secondary_group(&primary_group)?;
            Ok(SecondaryLaw::correlated(primary))
        }
        other => Err(DataError::UnsupportedLaw(other)),
    }
}

fn read_nu_bar(file: &File) -> Result<NuBarData> {
    let group = file.group("nu_fission")?;
    let energy = group.dataset("energy")?.read_raw::<f64>()?;
    let nu = group.dataset("nu")?.read_raw::<f64>()?;
    if energy.len() != nu.len() {
        return Err(DataError::InvalidInput(
            "nu_fission energy/nu length mismatch".to_string(),
        ));
    }
    Ok(NuBarData { energy, nu })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> EnergyGrid {
        let energy: Vec<f64> = (0..200_i32)
            .map(|i| 1e-5 * (2e12_f64).powf(f64::from(i) / 199.0))
            .collect();
        let xs: Vec<f64> = energy.iter().map(|e| 10.0 + 1.0 / e.sqrt()).collect();
        EnergyGrid::new(energy, xs).unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn grid_lookup_matches_linear_interpolation_and_clamps() {
        let g = grid();
        assert!((g.evaluate(1e-9) - g.xs[0]).abs() < 1e-12);
        assert!((g.evaluate(1e12) - g.xs[g.xs.len() - 1]).abs() < 1e-12);
        // Evaluate exactly on a grid point.
        let idx = 73;
        assert!((g.evaluate(g.energy[idx]) - g.xs[idx]).abs() < 1e-10);
        // Evaluate at midpoint between two points.
        let e0 = g.energy[40];
        let e1 = g.energy[41];
        let mid = f64::midpoint(e0, e1);
        let expected = f64::midpoint(g.xs[40], g.xs[41]);
        assert!((g.evaluate(mid) - expected).abs() < 1e-10);
    }

    #[test]
    fn energy_grid_rejects_bad_input() {
        assert!(EnergyGrid::new(vec![1.0, 1.0], vec![1.0, 2.0]).is_err());
        assert!(EnergyGrid::new(vec![0.0, 1.0], vec![1.0, 2.0]).is_err());
        assert!(EnergyGrid::new(vec![], vec![]).is_err());
    }
}
