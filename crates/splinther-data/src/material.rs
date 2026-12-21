//! Material composition and macroscopic cross-section builder.
//!
//! Atom densities are computed in OpenMC units of `atoms / (barn * cm)`:
//!
//! - Weight fraction `wo_i`: $N_i = \rho \, N_A \, w_i / A_i \times 10^{-24}$
//! - Atom fraction `ao_i`: $\bar{A} = \sum_i a_i A_i$, $N_i = \rho \, N_A \, a_i / \bar{A} \times 10^{-24}$
//!
//! where $\rho$ is in g/cm3, $A_i$ in g/mol, and $N_A \times 10^{-24} = 0.602214076$.
//! Macroscopic cross sections follow $\Sigma_x(E,T) = \sum_i N_i \sigma_{x,i}(E,T)$.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{DataError, Result};
use crate::nuclide::{NuclideData, load_nuclide};
use crate::sab::SabTable;

/// Avogadro's number times `1e-24 cm^2/barn`.
pub const AVOGADRO_BARN_CM: f64 = 0.602_214_076;

/// Neutron mass in atomic mass units, used to convert AWR to g/mol.
pub const NEUTRON_MASS_AMU: f64 = 1.008_664_916;

/// How a nuclide fraction is specified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FractionKind {
    /// Atom fraction (`ao`).
    Atom,
    /// Weight fraction (`wo`).
    Weight,
}

/// One nuclide entry in a [`MaterialSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NuclideFraction {
    /// Nuclide identifier (e.g. `"U235"`).
    pub name: String,
    /// Fraction value (normalized internally to sum to 1).
    pub fraction: f64,
    /// Whether `fraction` is atomic or weight based.
    pub kind: FractionKind,
}

/// User-facing material definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialSpec {
    /// Material name.
    pub name: String,
    /// Mass density in g/cm3 (required for fissile/moderator solids).
    pub density_g_cm3: Option<f64>,
    /// Material temperature in kelvin.
    pub temperature_k: f64,
    /// Nuclide composition.
    pub nuclides: Vec<NuclideFraction>,
    /// Thermal scattering tables bound to this material.
    pub sab: Vec<String>,
}

/// Loaded collection of nuclide datasets keyed by name.
#[derive(Debug, Clone, Default)]
pub struct NuclideLibrary {
    nuclides: BTreeMap<String, NuclideData>,
    sabs: BTreeMap<String, SabTable>,
}

impl NuclideLibrary {
    /// Create an empty library.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a nuclide dataset.
    pub fn insert(&mut self, nuclide: NuclideData) {
        self.nuclides.insert(nuclide.name.clone(), nuclide);
    }

    /// Insert a thermal scattering table.
    pub fn insert_sab(&mut self, table: SabTable) {
        self.sabs.insert(table.name.clone(), table);
    }

    /// Load a single nuclide file and insert it.
    ///
    /// # Errors
    ///
    /// Returns [`DataError`] on file or schema errors.
    pub fn load_nuclide_file(&mut self, path: &Path) -> Result<()> {
        let nuclide = load_nuclide(path)?;
        self.insert(nuclide);
        Ok(())
    }

    /// Load a SAB file and insert it.
    ///
    /// # Errors
    ///
    /// Returns [`DataError`] on file or schema errors.
    pub fn load_sab_file(&mut self, path: &Path) -> Result<()> {
        let table = SabTable::load(path)?;
        self.insert_sab(table);
        Ok(())
    }

    /// Borrow a loaded nuclide by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&NuclideData> {
        self.nuclides.get(name)
    }

    /// Borrow a loaded SAB table by name.
    #[must_use]
    pub fn get_sab(&self, name: &str) -> Option<&SabTable> {
        self.sabs.get(name)
    }

    /// Number of loaded nuclides.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nuclides.len()
    }

    /// Returns `true` when no nuclides are loaded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nuclides.is_empty()
    }

    /// Iterate over loaded nuclide names.
    pub fn nuclide_names(&self) -> impl Iterator<Item = &str> {
        self.nuclides.keys().map(String::as_str)
    }
}

/// Material with resolved atom densities.
#[derive(Debug, Clone)]
pub struct Material {
    spec: MaterialSpec,
    atom_densities: Vec<(String, f64)>,
}

impl Material {
    /// Build a material and resolve atom densities against `library`.
    ///
    /// # Errors
    ///
    /// Returns [`DataError`] for missing nuclides, missing density, empty or
    /// mixed-kind compositions, or non-positive fractions.
    pub fn from_spec(spec: MaterialSpec, library: &NuclideLibrary) -> Result<Self> {
        if spec.nuclides.is_empty() {
            return Err(DataError::InvalidInput(format!(
                "material `{}` has no nuclides",
                spec.name
            )));
        }
        let density = match spec.density_g_cm3 {
            Some(d) if d.is_finite() && d > 0.0 => d,
            Some(d) => {
                return Err(DataError::InvalidInput(format!(
                    "material `{}` density must be positive, got {d}",
                    spec.name
                )));
            }
            None => {
                return Err(DataError::InvalidInput(format!(
                    "material `{}` requires density_g_cm3 to build macroscopic cross sections",
                    spec.name
                )));
            }
        };
        let kind = spec.nuclides[0].kind;
        if spec.nuclides.iter().any(|n| n.kind != kind) {
            return Err(DataError::InvalidInput(format!(
                "material `{}` mixes ao and wo fractions; use a single kind",
                spec.name
            )));
        }
        let total_fraction: f64 = spec.nuclides.iter().map(|n| n.fraction).sum();
        if !(total_fraction.is_finite() && total_fraction > 0.0) {
            return Err(DataError::InvalidInput(format!(
                "material `{}` fractions must sum to a positive finite value",
                spec.name
            )));
        }
        let mut awrs = Vec::with_capacity(spec.nuclides.len());
        for entry in &spec.nuclides {
            if !(entry.fraction.is_finite() && entry.fraction > 0.0) {
                return Err(DataError::InvalidInput(format!(
                    "material `{}` nuclide `{}` has invalid fraction {}",
                    spec.name, entry.name, entry.fraction
                )));
            }
            let nuclide = library
                .get(&entry.name)
                .ok_or_else(|| DataError::NuclideNotFound(entry.name.clone()))?;
            awrs.push(nuclide.awr);
        }

        let mut atom_densities = Vec::with_capacity(spec.nuclides.len());
        match kind {
            FractionKind::Weight => {
                for (entry, &awr) in spec.nuclides.iter().zip(&awrs) {
                    let w = entry.fraction / total_fraction;
                    let molar_mass_g_mol = awr * NEUTRON_MASS_AMU;
                    let n = density * AVOGADRO_BARN_CM * w / molar_mass_g_mol;
                    atom_densities.push((entry.name.clone(), n));
                }
            }
            FractionKind::Atom => {
                let mean_molar_mass: f64 = spec
                    .nuclides
                    .iter()
                    .zip(&awrs)
                    .map(|(entry, &awr)| (entry.fraction / total_fraction) * awr * NEUTRON_MASS_AMU)
                    .sum();
                let total_n = density * AVOGADRO_BARN_CM / mean_molar_mass;
                for (entry, _) in spec.nuclides.iter().zip(&awrs) {
                    let a = entry.fraction / total_fraction;
                    atom_densities.push((entry.name.clone(), total_n * a));
                }
            }
        }

        Ok(Self {
            spec,
            atom_densities,
        })
    }

    /// Material name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.spec.name
    }

    /// Material specification used to build this material.
    #[must_use]
    pub fn spec(&self) -> &MaterialSpec {
        &self.spec
    }

    /// Resolved atom densities `(nuclide, atoms/(b cm))`.
    #[must_use]
    pub fn atom_densities(&self) -> &[(String, f64)] {
        &self.atom_densities
    }

    /// Total atom density in `atoms/(b cm)`.
    #[must_use]
    pub fn total_atom_density(&self) -> f64 {
        self.atom_densities.iter().map(|(_, n)| n).sum()
    }

    /// Compute macroscopic cross section for reaction `mt` at `(energy_ev, T)`.
    ///
    /// # Errors
    ///
    /// Returns [`DataError`] if a constituent nuclide or reaction is missing.
    pub fn macroscopic_xs(
        &self,
        library: &NuclideLibrary,
        mt: i32,
        energy_ev: f64,
        temperature_k: f64,
    ) -> Result<f64> {
        let mut total = 0.0;
        for (name, density) in &self.atom_densities {
            let nuclide = library
                .get(name)
                .ok_or_else(|| DataError::NuclideNotFound(name.clone()))?;
            let sigma = nuclide.microscopic_xs(mt, energy_ev, temperature_k)?;
            total += density * sigma;
        }
        Ok(total)
    }
}
