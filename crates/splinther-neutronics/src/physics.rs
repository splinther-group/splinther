//! Cross-section physics models for continuous-energy transport.
//!
//! [`PhysicsModel`] decouples the transport kernel from the data backend.
//! [`DataPhysics`] evaluates macroscopic cross sections from loaded
//! [`splinther_data::NuclideLibrary`] data; [`AnalyticPhysics`] supplies constant
//! one-group cross sections for analytical benchmarks and unit tests.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use splinther_data::{FractionKind, Material, MaterialSpec, NuclideLibrary, SecondaryLaw};
use splinther_geom::traits::RegionId;

use crate::error::{NeutronicsError, Result};
use crate::rng::ParticleRng;

/// Recoverable energy per fission (200 MeV) in joules.
pub const FISSION_ENERGY_JOULES: f64 = 200.0e6 * 1.602_176_634e-19;
/// Boltzmann constant in eV per kelvin.
const KB_EV_PER_K: f64 = 8.617_333_262e-5;
/// Neutron mass in atomic mass units (AWR to g/mol conversion).
const NEUTRON_MASS_AMU: f64 = 1.008_664_916;

/// Macroscopic cross sections for one region at one energy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MacroscopicXs {
    /// Total macroscopic cross section (1/cm).
    pub total: f64,
    /// Elastic scattering macroscopic cross section (1/cm).
    pub elastic: f64,
    /// Radiative capture macroscopic cross section (1/cm).
    pub capture: f64,
    /// Fission macroscopic cross section (1/cm).
    pub fission: f64,
    /// Average neutrons produced per fission.
    pub nu_bar: f64,
}

impl MacroscopicXs {
    /// Absorption cross section `capture + fission`.
    #[must_use]
    pub fn absorption(&self) -> f64 {
        self.capture + self.fission
    }

    /// Non-absorption (scattering) cross section.
    #[must_use]
    pub fn scattering(&self) -> f64 {
        (self.total - self.absorption()).max(0.0)
    }
}

/// Physics provider used by the transport kernel.
pub trait PhysicsModel: Send + Sync {
    /// Macroscopic cross sections for `region` at `energy_ev`, or `None` if
    /// the region has no material.
    fn macroscopic(&self, region: RegionId, energy_ev: f64) -> Option<MacroscopicXs>;

    /// Optional upper bound on total cross section for delta-tracking.
    fn majorant_total(&self, _region: RegionId) -> Option<f64> {
        None
    }

    /// Sample post-scatter energy (defaults to energy-preserving scattering).
    fn sample_scatter(
        &self,
        _region: RegionId,
        incident_ev: f64,
        _rng: &mut ParticleRng,
    ) -> Option<f64> {
        Some(incident_ev)
    }

    /// Sample a fission neutron energy.
    fn sample_fission_energy(
        &self,
        _region: RegionId,
        _incident_ev: f64,
        rng: &mut ParticleRng,
    ) -> f64 {
        default_watt_fission_energy(rng)
    }

    /// Sample isotropic initial source energy for a region.
    fn initial_energy(&self, region: RegionId, rng: &mut ParticleRng) -> f64 {
        self.sample_fission_energy(region, 2.0e6, rng)
    }
}

/// Default U-235 thermal Watt fission spectrum in eV.
#[must_use]
pub fn default_watt_fission_energy(rng: &mut ParticleRng) -> f64 {
    let mut uniform = || rng.uniform();
    SecondaryLaw::watt(0.988e6, 2.249e-6).map_or(2.0e6, |law| law.sample(&mut uniform))
}

/// Sample a Maxwellian energy distribution with temperature `theta_ev`.
#[must_use]
pub fn sample_maxwellian_energy(theta_ev: f64, rng: &mut ParticleRng) -> f64 {
    let mut sum_sq = 0.0;
    for _ in 0..3 {
        let z = rng.normal();
        sum_sq += z * z;
    }
    0.5 * theta_ev * sum_sq
}

/// Constant one-group cross-section model for analytical benchmarks.
#[derive(Debug, Clone)]
pub struct AnalyticPhysics {
    regions: BTreeMap<RegionId, MacroscopicXs>,
    fission_spectrum: SecondaryLaw,
}

impl AnalyticPhysics {
    /// Construct an analytic model with one or more constant-XS regions.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] if the Watt spectrum fails validation.
    pub fn new(regions: BTreeMap<RegionId, MacroscopicXs>) -> Result<Self> {
        Ok(Self {
            regions,
            fission_spectrum: SecondaryLaw::watt(0.988e6, 2.249e-6)
                .map_err(|e| NeutronicsError::Config(e.to_string()))?,
        })
    }

    /// Construct a single-region model.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] on invalid spectrum parameters.
    pub fn one_group(region: RegionId, xs: MacroscopicXs) -> Result<Self> {
        let mut map = BTreeMap::new();
        map.insert(region, xs);
        Self::new(map)
    }

    /// Borrow the region map.
    #[must_use]
    pub fn regions(&self) -> &BTreeMap<RegionId, MacroscopicXs> {
        &self.regions
    }
}

impl PhysicsModel for AnalyticPhysics {
    fn macroscopic(&self, region: RegionId, _energy_ev: f64) -> Option<MacroscopicXs> {
        self.regions.get(&region).copied()
    }

    fn majorant_total(&self, region: RegionId) -> Option<f64> {
        self.regions.get(&region).map(|xs| xs.total)
    }

    fn sample_scatter(
        &self,
        _region: RegionId,
        incident_ev: f64,
        _rng: &mut ParticleRng,
    ) -> Option<f64> {
        Some(incident_ev)
    }

    fn sample_fission_energy(
        &self,
        _region: RegionId,
        _incident_ev: f64,
        rng: &mut ParticleRng,
    ) -> f64 {
        let mut uniform = || rng.uniform();
        self.fission_spectrum.sample(&mut uniform)
    }

    fn initial_energy(&self, region: RegionId, rng: &mut ParticleRng) -> f64 {
        self.sample_fission_energy(region, 2.0e6, rng)
    }
}

#[derive(Debug, Clone)]
struct PhysicsMaterial {
    temperature_k: f64,
    atom_densities: Vec<(String, f64)>,
    sab: Vec<String>,
    max_total: f64,
    fission_law: SecondaryLaw,
}

/// Data-backed continuous-energy physics model built from loaded nuclear data.
#[derive(Debug, Clone)]
pub struct DataPhysics {
    library: Arc<NuclideLibrary>,
    materials: Vec<PhysicsMaterial>,
    region_material: BTreeMap<RegionId, usize>,
}

impl DataPhysics {
    /// Build physics for regions mapped to loaded [`Material`] objects.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Data`] or [`NeutronicsError::Config`] for
    /// invalid data or empty region mappings.
    pub fn new(
        library: Arc<NuclideLibrary>,
        region_materials: &[(RegionId, Material)],
    ) -> Result<Self> {
        if region_materials.is_empty() {
            return Err(NeutronicsError::Config(
                "DataPhysics requires at least one region-material mapping".to_string(),
            ));
        }
        let mut materials = Vec::new();
        let mut region_material = BTreeMap::new();
        let default_law = SecondaryLaw::watt(0.988e6, 2.249e-6)
            .map_err(|e| NeutronicsError::Config(e.to_string()))?;
        for (region, material) in region_materials {
            let spec = material.spec();
            let mut max_total = 0.0_f64;
            let mut fission_law: Option<SecondaryLaw> = None;
            for (name, density) in material.atom_densities() {
                let nuclide = library
                    .get(name)
                    .ok_or_else(|| splinther_data::DataError::NuclideNotFound(name.clone()))?;
                if let Some(reaction) = nuclide.reactions.get(&1) {
                    let max_xs = reaction
                        .grids
                        .iter()
                        .flat_map(|g| g.xs.iter().copied())
                        .fold(0.0_f64, f64::max);
                    max_total += density * max_xs;
                }
                if fission_law.is_none()
                    && let Some(reaction) = nuclide.reactions.get(&18)
                    && let Some(law) = &reaction.secondary
                {
                    fission_law = Some(law.clone());
                }
            }
            if !(max_total.is_finite() && max_total > 0.0) {
                return Err(NeutronicsError::Config(format!(
                    "material `{}` has no total cross-section data",
                    material.name()
                )));
            }
            let idx = materials.len();
            materials.push(PhysicsMaterial {
                temperature_k: spec.temperature_k,
                atom_densities: material.atom_densities().to_vec(),
                sab: spec.sab.clone(),
                max_total: max_total * 1.000_001,
                fission_law: fission_law.unwrap_or_else(|| default_law.clone()),
            });
            region_material.insert(*region, idx);
        }
        Ok(Self {
            library,
            materials,
            region_material,
        })
    }

    /// Borrow the shared nuclide library.
    #[must_use]
    pub fn library(&self) -> &Arc<NuclideLibrary> {
        &self.library
    }

    /// Material index used by a region.
    #[must_use]
    pub fn material_index(&self, region: RegionId) -> Option<usize> {
        self.region_material.get(&region).copied()
    }

    fn material_for_region(&self, region: RegionId) -> Option<&PhysicsMaterial> {
        self.material_index(region)
            .and_then(|idx| self.materials.get(idx))
    }
}

impl PhysicsModel for DataPhysics {
    fn macroscopic(&self, region: RegionId, energy_ev: f64) -> Option<MacroscopicXs> {
        let material = self.material_for_region(region)?;
        let temperature = material.temperature_k;
        let mut total = 0.0;
        let mut elastic = 0.0;
        let mut capture = 0.0;
        let mut fission = 0.0;
        let mut nu_weighted = 0.0;
        for (name, density) in &material.atom_densities {
            let Some(nuclide) = self.library.get(name) else {
                continue;
            };
            let sigma_t = nuclide
                .microscopic_xs(1, energy_ev, temperature)
                .unwrap_or(0.0);
            let sigma_el = nuclide
                .microscopic_xs(2, energy_ev, temperature)
                .unwrap_or(0.0);
            let sigma_c = nuclide
                .microscopic_xs(102, energy_ev, temperature)
                .unwrap_or(0.0);
            let sigma_f = if nuclide.is_fissionable() {
                nuclide
                    .microscopic_xs(18, energy_ev, temperature)
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            let nu = if sigma_f > 0.0 {
                nuclide
                    .nu_bar
                    .as_ref()
                    .map_or(2.43, |nu_data| nu_data.evaluate(energy_ev))
            } else {
                0.0
            };
            total += density * sigma_t;
            elastic += density * sigma_el;
            capture += density * sigma_c;
            fission += density * sigma_f;
            nu_weighted += density * sigma_f * nu;
        }
        if !(total.is_finite() && total > 0.0) {
            return None;
        }
        let nu_bar = if fission > 0.0 {
            nu_weighted / fission
        } else {
            0.0
        };
        Some(MacroscopicXs {
            total,
            elastic,
            capture,
            fission,
            nu_bar,
        })
    }

    fn majorant_total(&self, region: RegionId) -> Option<f64> {
        self.material_for_region(region).map(|m| m.max_total)
    }

    fn sample_scatter(
        &self,
        region: RegionId,
        incident_ev: f64,
        rng: &mut ParticleRng,
    ) -> Option<f64> {
        let material = self.material_for_region(region)?;
        let temperature = material.temperature_k;
        // Thermal scattering S(alpha,beta) regime: resample from a thermal
        // Maxwellian at the material temperature for graphite/ moderator.
        if !material.sab.is_empty() && incident_ev < 4.0 {
            let theta_ev = KB_EV_PER_K * temperature;
            return Some(sample_maxwellian_energy(theta_ev, rng).max(1e-11));
        }
        // Free-gas elastic scattering, nuclide selected by elastic weight.
        let mut weights = Vec::with_capacity(material.atom_densities.len());
        let mut total_weight = 0.0;
        for (name, density) in &material.atom_densities {
            let Some(nuclide) = self.library.get(name) else {
                continue;
            };
            let sigma_el = nuclide
                .microscopic_xs(2, incident_ev, temperature)
                .unwrap_or(0.0);
            let w = density * sigma_el;
            if w > 0.0 {
                weights.push((name.as_str(), w));
                total_weight += w;
            }
        }
        if total_weight <= 0.0 {
            return Some(incident_ev);
        }
        let mut pick = rng.uniform() * total_weight;
        let mut chosen = weights.last().map_or("", |(n, _)| *n);
        for (name, w) in &weights {
            if pick <= *w {
                chosen = *name;
                break;
            }
            pick -= *w;
        }
        let Some(nuclide) = self.library.get(chosen) else {
            return Some(incident_ev);
        };
        let big_a = (nuclide.awr * NEUTRON_MASS_AMU).max(1.000_1);
        let alpha = ((big_a - 1.0) / (big_a + 1.0)).powi(2);
        let mu_cm = 2.0 * rng.uniform() - 1.0;
        let outgoing = incident_ev * 0.5 * (1.0 + alpha + (1.0 - alpha) * mu_cm);
        Some(outgoing.max(1e-11))
    }

    fn sample_fission_energy(
        &self,
        region: RegionId,
        _incident_ev: f64,
        rng: &mut ParticleRng,
    ) -> f64 {
        if let Some(material) = self.material_for_region(region) {
            let mut uniform = || rng.uniform();
            let law = &material.fission_law;
            // A sampled fission spectrum is independent of incident energy
            // except for energy conservation; use a generous upper clamp.
            law.sample(&mut uniform).clamp(1e-11, 20.0e6)
        } else {
            default_watt_fission_energy(rng)
        }
    }
}

/// Convert a TOML material configuration into an `splinther-data` [`Material`].
///
/// # Errors
///
/// Returns [`NeutronicsError::Data`] when nuclides are missing or invalid.
pub fn build_material_from_config(
    name: &str,
    cfg: &splinther_core::config::MaterialConfig,
    library: &NuclideLibrary,
) -> Result<Material> {
    let spec = MaterialSpec {
        name: name.to_string(),
        density_g_cm3: cfg.density_g_cm3,
        temperature_k: cfg.temperature_k,
        nuclides: cfg
            .nuclides
            .iter()
            .map(|entry| splinther_data::NuclideFraction {
                name: entry.name.clone(),
                fraction: entry.fraction,
                kind: match entry.kind {
                    splinther_core::config::FractionKindConfig::Ao => FractionKind::Atom,
                    splinther_core::config::FractionKindConfig::Wo => FractionKind::Weight,
                },
            })
            .collect(),
        sab: cfg.sab.clone(),
    };
    Ok(Material::from_spec(spec, library)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_model_returns_constant_xs_and_samples_fission() {
        let xs = MacroscopicXs {
            total: 1.0,
            elastic: 0.6,
            capture: 0.1,
            fission: 0.3,
            nu_bar: 2.5,
        };
        let physics = AnalyticPhysics::one_group(RegionId(1), xs).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(physics.macroscopic(RegionId(1), 1.0), Some(xs));
        assert_eq!(physics.macroscopic(RegionId(2), 1.0), None);
        assert_eq!(xs.absorption(), 0.4);
        assert_eq!(xs.scattering(), 0.6);
        assert_eq!(physics.majorant_total(RegionId(1)), Some(1.0));
        let mut rng = ParticleRng::new(1, 0, 0);
        let e = physics.sample_fission_energy(RegionId(1), 1.0, &mut rng);
        assert!(e > 0.0 && e < 20.0e6);
    }

    #[test]
    fn maxwellian_sampling_mean_matches_three_halves_theta() {
        let theta = 0.1;
        let mut rng = ParticleRng::new(7, 0, 0);
        let n = 50_000_u32;
        let mean = (0..n)
            .map(|_| sample_maxwellian_energy(theta, &mut rng))
            .sum::<f64>()
            / f64::from(n);
        assert!((mean - 1.5 * theta).abs() / (1.5 * theta) < 0.02);
    }
}
