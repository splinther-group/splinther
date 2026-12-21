//! Automated multi-group cross-section (MGXS) representation and generator.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use splinther_data::{Material, NuclideLibrary};

use crate::error::{NeutronicsError, Result};

/// Multi-group macroscopic cross sections for one material/cell region.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupXs {
    /// Total macroscopic cross section in 1/cm.
    pub total: f64,
    /// Absorption macroscopic cross section in 1/cm.
    pub absorption: f64,
    /// Production cross section $\nu\Sigma_f$ in 1/cm.
    pub nu_fission: f64,
    /// Fission spectrum fraction $\chi_g$ (sums to 1 over groups for each cell).
    pub chi: f64,
    /// In-group scattering sources: `scatter[g_prime]` is
    /// $\Sigma_{s,g'\to g}$ (1/cm) from source group `g_prime` into this group.
    pub scatter: Vec<f64>,
    /// Diffusion coefficient in cm (explicit so perturbations can hold it fixed).
    pub diffusion: f64,
}

impl GroupXs {
    /// Construct group cross sections with diffusion coefficient
    /// $D = 1/(3\Sigma_t)$.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] for non-finite/negative values or
    /// non-positive total cross section.
    pub fn new(
        total: f64,
        absorption: f64,
        nu_fission: f64,
        chi: f64,
        scatter: Vec<f64>,
    ) -> Result<Self> {
        let valid = total.is_finite()
            && total > 0.0
            && absorption.is_finite()
            && absorption >= 0.0
            && nu_fission.is_finite()
            && nu_fission >= 0.0
            && chi.is_finite()
            && chi >= 0.0
            && scatter.iter().all(|s| s.is_finite() && *s >= 0.0);
        if !valid {
            return Err(NeutronicsError::Config(
                "invalid multi-group cross section values".to_string(),
            ));
        }
        Ok(Self {
            total,
            absorption,
            nu_fission,
            chi,
            scatter,
            diffusion: 1.0 / (3.0 * total),
        })
    }

    /// Override the diffusion coefficient explicitly in cm.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] if `diffusion` is not positive finite.
    pub fn with_diffusion(mut self, diffusion: f64) -> Result<Self> {
        if !(diffusion.is_finite() && diffusion > 0.0) {
            return Err(NeutronicsError::Config(
                "diffusion coefficient must be positive and finite".to_string(),
            ));
        }
        self.diffusion = diffusion;
        Ok(self)
    }
}

/// Cell-wise multi-group cross-section library.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MgxsLibrary {
    /// Number of energy groups.
    pub groups: usize,
    /// Cross sections indexed `[cell][group]`.
    pub cell_xs: Vec<Vec<GroupXs>>,
}

impl MgxsLibrary {
    /// Construct a library from cell-wise group cross sections.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] for empty/mismatched dimensions.
    pub fn new(groups: usize, cell_xs: Vec<Vec<GroupXs>>) -> Result<Self> {
        if groups == 0 || cell_xs.is_empty() {
            return Err(NeutronicsError::Config(
                "MgxsLibrary requires groups > 0 and at least one cell".to_string(),
            ));
        }
        if cell_xs.iter().any(|cell| cell.len() != groups) {
            return Err(NeutronicsError::Config(
                "MgxsLibrary cell group count mismatch".to_string(),
            ));
        }
        Ok(Self { groups, cell_xs })
    }

    /// Build a spatially uniform library for `cells` identical cells.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] if per-cell group count is zero.
    pub fn uniform(cells: usize, per_group: &[GroupXs]) -> Result<Self> {
        if cells == 0 {
            return Err(NeutronicsError::Config(
                "MgxsLibrary requires at least one cell".to_string(),
            ));
        }
        let groups = per_group.len();
        let cell_xs = (0..cells).map(|_| per_group.to_vec()).collect();
        Self::new(groups, cell_xs)
    }

    /// Number of spatial cells.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.cell_xs.len()
    }

    /// Mutate one group cross section of one cell.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] for out-of-range indices.
    pub fn set_group_xs(&mut self, cell: usize, group: usize, xs: GroupXs) -> Result<()> {
        let row = self.cell_xs.get_mut(cell).ok_or_else(|| {
            NeutronicsError::Config(format!("cell index {cell} out of range in MgxsLibrary"))
        })?;
        let slot = row.get_mut(group).ok_or_else(|| {
            NeutronicsError::Config(format!("group index {group} out of range in MgxsLibrary"))
        })?;
        *slot = xs;
        Ok(())
    }
}

/// Energy weighting spectrum used when collapsing pointwise cross sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FluxWeighting {
    /// Flat flux per unit lethargy (`1/E` weighting).
    OneOverE,
    /// Flat flux per unit energy.
    Flat,
    /// U-235 thermal Watt fission spectrum.
    WattFission,
}

fn weight_at(energy_ev: f64, weighting: FluxWeighting) -> f64 {
    match weighting {
        FluxWeighting::OneOverE => 1.0 / energy_ev.max(1e-11),
        FluxWeighting::Flat => 1.0,
        FluxWeighting::WattFission => {
            let a = 0.988e6_f64;
            let b = 2.249e-6_f64;
            let value = (-energy_ev / a).exp() * (b * energy_ev).sqrt().sinh();
            value.max(0.0)
        }
    }
}

/// Collapse a material's pointwise cross sections into group constants using
/// numerical quadrature on a logarithmic energy mesh within each group.
///
/// # Errors
///
/// Returns [`NeutronicsError`] for invalid energy bins, missing data, or
/// material density.
pub fn generate_material_mgxs(
    library: &NuclideLibrary,
    material: &Material,
    energy_bins_ev: &[f64],
    weighting: FluxWeighting,
    temperature_k: f64,
    points_per_group: usize,
) -> Result<Vec<GroupXs>> {
    if energy_bins_ev.len() < 2
        || energy_bins_ev
            .windows(2)
            .any(|w| !(w[1] > w[0] && w[0] > 0.0))
    {
        return Err(NeutronicsError::Config(
            "MGXS energy bins must be strictly increasing positive values".to_string(),
        ));
    }
    let groups = energy_bins_ev.len() - 1;
    let samples = points_per_group.max(16);
    let mut group_xs = Vec::with_capacity(groups);
    for group in 0..groups {
        let e_lo = energy_bins_ev[group];
        let e_hi = energy_bins_ev[group + 1];
        let log_lo = e_lo.ln();
        let log_hi = e_hi.ln();
        let mut integral_weight = 0.0;
        let mut integral_total = 0.0;
        let mut integral_abs = 0.0;
        let mut integral_nufission = 0.0;
        for sample in 0..samples {
            let frac = (sample as f64 + 0.5) / samples as f64;
            let energy = (log_lo + frac * (log_hi - log_lo)).exp();
            let dlog = (log_hi - log_lo) / samples as f64;
            let w = weight_at(energy, weighting) * dlog;
            let mut total = 0.0;
            let mut absorption = 0.0;
            let mut nu_fission = 0.0;
            for (name, density) in material.atom_densities() {
                let nuclide = library
                    .get(name)
                    .ok_or_else(|| splinther_data::DataError::NuclideNotFound(name.clone()))?;
                let sigma_t = nuclide
                    .microscopic_xs(1, energy, temperature_k)
                    .unwrap_or(0.0);
                let sigma_c = nuclide
                    .microscopic_xs(102, energy, temperature_k)
                    .unwrap_or(0.0);
                let sigma_f = if nuclide.is_fissionable() {
                    nuclide
                        .microscopic_xs(18, energy, temperature_k)
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                let nu = if sigma_f > 0.0 {
                    nuclide.nu_bar.as_ref().map_or(2.43, |d| d.evaluate(energy))
                } else {
                    0.0
                };
                total += density * sigma_t;
                absorption += density * (sigma_c + sigma_f);
                nu_fission += density * sigma_f * nu;
            }
            integral_weight += w;
            integral_total += total * w;
            integral_abs += absorption * w;
            integral_nufission += nu_fission * w;
        }
        let norm = integral_weight.max(1e-30);
        let total = (integral_total / norm).max(1e-12);
        let absorption = (integral_abs / norm).min(total);
        let nu_fission = (integral_nufission / norm).max(0.0);
        let chi = if group == groups - 1 { 1.0 } else { 0.0 };
        let mut xs = GroupXs::new(total, absorption, nu_fission, chi, vec![0.0; groups])?;
        // Preserve the total-based diffusion coefficient.
        xs.diffusion = 1.0 / (3.0 * total);
        group_xs.push(xs);
    }
    Ok(group_xs)
}

/// Compact summary of a multi-group library useful for CLI reports.
#[derive(Debug, Clone, PartialEq)]
pub struct MgxsSummary {
    /// Number of groups.
    pub groups: usize,
    /// Number of cells/materials.
    pub cells: usize,
    /// Total cross section per group for cell 0.
    pub total_by_group: Vec<f64>,
    /// Nu-fission production per group for cell 0.
    pub nu_fission_by_group: Vec<f64>,
}

impl MgxsLibrary {
    /// Summarize cell 0 group constants.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] if the library is empty.
    pub fn summary(&self) -> Result<MgxsSummary> {
        let first = self
            .cell_xs
            .first()
            .ok_or_else(|| NeutronicsError::Config("empty MGXS library".to_string()))?;
        Ok(MgxsSummary {
            groups: self.groups,
            cells: self.cell_xs.len(),
            total_by_group: first.iter().map(|x| x.total).collect(),
            nu_fission_by_group: first.iter().map(|x| x.nu_fission).collect(),
        })
    }
}

/// Convenience: build MGXS from TOML-like nuclide densities keyed by material.
///
/// # Errors
///
/// Returns [`NeutronicsError`] for invalid bins/group generation failures.
pub fn generate_library_from_materials(
    library: &NuclideLibrary,
    materials: &BTreeMap<String, Material>,
    energy_bins_ev: &[f64],
    weighting: FluxWeighting,
    temperature_k: f64,
) -> Result<(Vec<String>, Vec<Vec<GroupXs>>)> {
    let mut names = Vec::new();
    let mut rows = Vec::new();
    for (name, material) in materials {
        names.push(name.clone());
        rows.push(generate_material_mgxs(
            library,
            material,
            energy_bins_ev,
            weighting,
            temperature_k,
            64,
        )?);
    }
    Ok((names, rows))
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinther_data::{FractionKind, MaterialSpec, NuclideFraction};
    use std::path::PathBuf;

    fn library() -> NuclideLibrary {
        let dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../splinther-data/tests/fixtures");
        let mut lib = NuclideLibrary::new();
        for name in ["U235", "U238", "O16", "C12"] {
            lib.load_nuclide_file(&dir.join(format!("{name}.h5")))
                .unwrap_or_else(|e| panic!("{e}"));
        }
        lib
    }

    #[test]
    fn group_constants_are_positive_and_ordered() {
        let lib = library();
        let spec = MaterialSpec {
            name: "fuel".to_string(),
            density_g_cm3: Some(10.4),
            temperature_k: 900.0,
            nuclides: vec![
                NuclideFraction {
                    name: "U235".to_string(),
                    fraction: 0.05,
                    kind: FractionKind::Atom,
                },
                NuclideFraction {
                    name: "U238".to_string(),
                    fraction: 0.85,
                    kind: FractionKind::Atom,
                },
                NuclideFraction {
                    name: "O16".to_string(),
                    fraction: 0.10,
                    kind: FractionKind::Atom,
                },
            ],
            sab: vec![],
        };
        let material = Material::from_spec(spec, &lib).unwrap_or_else(|e| panic!("{e}"));
        let bins = [1.0e-5, 0.625, 1.0e5, 2.0e7];
        let xs = generate_material_mgxs(&lib, &material, &bins, FluxWeighting::OneOverE, 900.0, 64)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(xs.len(), 3);
        for group in &xs {
            assert!(group.total > 0.0 && group.total.is_finite());
            assert!(group.absorption <= group.total + 1e-12);
            assert!(group.nu_fission >= 0.0);
            assert!(group.diffusion > 0.0);
        }
        assert!(xs[0].nu_fission > 0.0);
        assert_eq!(xs.iter().map(|g| g.chi).sum::<f64>(), 1.0);
    }
}
