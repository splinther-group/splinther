//! Mesh tallies, deterministic chunk reduction, and `FieldRegistry` export.

use std::sync::Arc;

use glam::DVec3;
use splinther_core::config::TallyConfig;
use splinther_core::field::{FieldData, FieldKey, FieldRegistry};
use splinther_geom::mesh::Mesh;

use crate::error::{NeutronicsError, Result};
use crate::physics::{FISSION_ENERGY_JOULES, MacroscopicXs};

/// Track-length mesh tally with score and energy-group axes.
#[derive(Debug, Clone)]
pub struct MeshTally {
    /// Tally name.
    pub name: String,
    /// Configured scores.
    pub scores: Vec<String>,
    /// Mesh domain identifier.
    pub mesh_domain: String,
    /// Energy bin boundaries in eV.
    pub energy_bins_ev: Vec<f64>,
    /// Spatial mesh.
    pub mesh: Arc<Mesh>,
    /// Accumulated values `[score][group][cell]`.
    pub values: Vec<f64>,
}

impl MeshTally {
    /// Number of energy groups (1 when no bins are configured).
    #[must_use]
    pub fn groups(&self) -> usize {
        if self.energy_bins_ev.len() >= 2 {
            self.energy_bins_ev.len() - 1
        } else {
            1
        }
    }

    /// Number of stored bins.
    #[must_use]
    pub fn values_len(&self) -> usize {
        self.scores.len() * self.groups() * self.mesh.num_cells()
    }

    fn energy_group(&self, energy_ev: f64) -> usize {
        if self.energy_bins_ev.len() < 2 {
            return 0;
        }
        let upper = self
            .energy_bins_ev
            .partition_point(|&bound| bound <= energy_ev);
        upper.saturating_sub(1).min(self.groups() - 1)
    }

    fn cell_index(&self, point: &[f64; 3]) -> usize {
        let mut best = 0usize;
        let mut best_dist = f64::INFINITY;
        for (idx, centroid) in self.mesh.cell_centroids.iter().enumerate() {
            let dx = centroid[0] - point[0];
            let dy = centroid[1] - point[1];
            let dz = centroid[2] - point[2];
            let dist = dx * dx + dy * dy + dz * dz;
            if dist < best_dist {
                best_dist = dist;
                best = idx;
            }
        }
        best
    }
}

/// Engine owning all configured tallies plus fixed-size per-chunk buffers.
#[derive(Debug, Clone)]
pub struct TallyEngine {
    /// Tallies accumulated across active batches.
    pub tallies: Vec<MeshTally>,
}

/// Per-chunk local tally buffers; merged in deterministic chunk order.
#[derive(Debug, Clone, Default)]
pub struct TallyBuffers {
    /// One flat buffer per tally matching [`MeshTally::values_len`].
    pub per_tally: Vec<Vec<f64>>,
}

impl TallyEngine {
    /// Build tallies from TOML specs using the provided spatial mesh.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] for empty meshes or invalid energy bins.
    pub fn new(specs: &[TallyConfig], mesh: &Arc<Mesh>) -> Result<Self> {
        if mesh.num_cells() == 0 {
            return Err(NeutronicsError::Config(
                "tally mesh must contain at least one cell".to_string(),
            ));
        }
        let mut tallies = Vec::with_capacity(specs.len());
        for spec in specs {
            if spec.scores.is_empty() {
                return Err(NeutronicsError::Config(format!(
                    "tally `{}` has no scores",
                    spec.name
                )));
            }
            if spec.energy_bins_ev.len() == 1
                || spec
                    .energy_bins_ev
                    .windows(2)
                    .any(|w| w[1] <= w[0] || !w[0].is_finite() || !w[1].is_finite())
            {
                return Err(NeutronicsError::Config(format!(
                    "tally `{}` energy_bins_ev must be strictly increasing and empty or >=2 entries",
                    spec.name
                )));
            }
            let placeholder = MeshTally {
                name: spec.name.clone(),
                scores: spec.scores.clone(),
                mesh_domain: spec.mesh_domain.clone(),
                energy_bins_ev: spec.energy_bins_ev.clone(),
                mesh: Arc::clone(mesh),
                values: Vec::new(),
            };
            let len = placeholder.values_len();
            let mut tally = placeholder;
            tally.values = vec![0.0; len];
            tallies.push(tally);
        }
        Ok(Self { tallies })
    }

    /// Create empty local buffers for one worker chunk.
    #[must_use]
    pub fn new_buffers(&self) -> TallyBuffers {
        TallyBuffers {
            per_tally: self
                .tallies
                .iter()
                .map(|tally| vec![0.0; tally.values_len()])
                .collect(),
        }
    }

    /// Score a track-length flight segment.
    pub fn score_segment(
        &self,
        buffers: &mut TallyBuffers,
        point: DVec3,
        energy_ev: f64,
        weight_length: f64,
        xs: &MacroscopicXs,
    ) {
        let p = [point.x, point.y, point.z];
        for (tally_idx, tally) in self.tallies.iter().enumerate() {
            let Some(buffer) = buffers.per_tally.get_mut(tally_idx) else {
                continue;
            };
            let cell = tally.cell_index(&p);
            let group = tally.energy_group(energy_ev);
            let groups = tally.groups();
            let cells = tally.mesh.num_cells();
            for (score_idx, score) in tally.scores.iter().enumerate() {
                let value = match score.as_str() {
                    "flux" => weight_length,
                    "fission" => weight_length * xs.fission,
                    "nu-fission" | "nu_fission" => weight_length * xs.fission * xs.nu_bar,
                    "absorption" => weight_length * xs.absorption(),
                    "heating" => weight_length * xs.fission * FISSION_ENERGY_JOULES,
                    _ => continue,
                };
                let idx = (score_idx * groups + group) * cells + cell;
                if let Some(slot) = buffer.get_mut(idx) {
                    *slot += value;
                }
            }
        }
    }

    /// Add one chunk's buffers into the engine accumulators.
    pub fn add_buffers(&mut self, buffers: &TallyBuffers) {
        for (tally, chunk) in self.tallies.iter_mut().zip(&buffers.per_tally) {
            for (dst, src) in tally.values.iter_mut().zip(chunk) {
                *dst += *src;
            }
        }
    }

    fn total_for_score(&self, score: &str) -> f64 {
        self.tallies
            .iter()
            .filter_map(|tally| {
                let score_idx = tally.scores.iter().position(|s| s == score)?;
                let groups = tally.groups();
                let cells = tally.mesh.num_cells();
                let start = score_idx * groups * cells;
                Some(
                    tally.values[start..start + groups * cells]
                        .iter()
                        .sum::<f64>(),
                )
            })
            .sum()
    }

    /// Export normalized `power_density`, `neutron_flux`, and other scored
    /// fields into the shared in-memory [`FieldRegistry`].
    ///
    /// Heating tallies are normalized so total deposited power equals
    /// `thermal_power_watts`; flux fields use the resulting source-rate scale.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] for inconsistent tally/mesh shapes.
    pub fn finalize_fields(
        &self,
        thermal_power_watts: f64,
        registry: &mut FieldRegistry,
    ) -> Result<()> {
        let total_heating = self.total_for_score("heating");
        let source_rate_scale = if total_heating > 0.0 {
            thermal_power_watts / total_heating
        } else {
            1.0
        };
        for tally in &self.tallies {
            let cells = tally.mesh.num_cells();
            if tally.mesh.cell_volumes.len() != cells {
                return Err(NeutronicsError::Config(format!(
                    "tally `{}` mesh is missing cell volumes",
                    tally.name
                )));
            }
            let groups = tally.groups();
            for (score_idx, score) in tally.scores.iter().enumerate() {
                let (field_name, units) = match score.as_str() {
                    "flux" => ("neutron_flux", "1/(cm^2 s)"),
                    "heating" => ("power_density", "W/m^3"),
                    "fission" => ("fission_rate", "fissions/(cm^3 s)"),
                    "nu-fission" | "nu_fission" => ("nu_fission_rate", "neutrons/(cm^3 s)"),
                    "absorption" => ("absorption_rate", "reactions/(cm^3 s)"),
                    _ => continue,
                };
                let mut per_cell = vec![0.0_f64; cells];
                let base = score_idx * groups * cells;
                for group in 0..groups {
                    for cell in 0..cells {
                        per_cell[cell] += tally.values[base + group * cells + cell];
                    }
                }
                let mut values = Vec::with_capacity(cells);
                for (cell, raw) in per_cell.into_iter().enumerate() {
                    let volume_m3 = tally.mesh.cell_volumes[cell] * 1.0e-6;
                    let value = if score == "heating" {
                        raw * source_rate_scale / volume_m3
                    } else if score == "flux" {
                        raw * source_rate_scale / (tally.mesh.cell_volumes[cell] * 1.0)
                    } else {
                        raw * source_rate_scale / tally.mesh.cell_volumes[cell]
                    };
                    values.push(if value.is_finite() { value } else { 0.0 });
                }
                let mut key = FieldKey::new(field_name, tally.mesh_domain.clone());
                if self.tallies.len() > 1 && registry.get(&key).is_some() {
                    key = FieldKey::new(
                        format!("{field_name}_{}", tally.name),
                        tally.mesh_domain.clone(),
                    );
                }
                registry.insert(key, FieldData::scalar(units, values));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinther_geom::mesh::structured_hex_mesh;

    fn mesh() -> Arc<Mesh> {
        Arc::new(
            structured_hex_mesh([0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [2, 2, 1])
                .unwrap_or_else(|e| panic!("{e}")),
        )
    }

    #[test]
    fn tallies_score_and_export_power_density() {
        let cfg = TallyConfig {
            name: "power".to_string(),
            estimator: splinther_core::config::EstimatorConfig::TrackLength,
            scores: vec!["flux".to_string(), "heating".to_string()],
            mesh_domain: "core_mesh".to_string(),
            energy_bins_ev: vec![1e-5, 0.625, 2e7],
        };
        let mesh = mesh();
        let mut engine = TallyEngine::new(&[cfg], &mesh).unwrap_or_else(|e| panic!("{e}"));
        let xs = MacroscopicXs {
            total: 1.0,
            elastic: 0.6,
            capture: 0.1,
            fission: 0.3,
            nu_bar: 2.5,
        };
        let mut buffers = engine.new_buffers();
        engine.score_segment(&mut buffers, DVec3::new(0.5, 0.5, 0.5), 0.0253, 2.0, &xs);
        engine.score_segment(&mut buffers, DVec3::new(1.5, 1.5, 1.5), 2.0e6, 1.0, &xs);
        engine.add_buffers(&buffers);
        let mut registry = FieldRegistry::new();
        engine
            .finalize_fields(2500.0, &mut registry)
            .unwrap_or_else(|e| panic!("{e}"));
        let key = FieldKey::new("power_density", "core_mesh");
        let power = registry
            .get(&key)
            .unwrap_or_else(|| panic!("missing power"));
        assert_eq!(power.values.len(), mesh.num_cells());
        let total_power: f64 = power
            .values
            .iter()
            .zip(&mesh.cell_volumes)
            .map(|(v, vol)| v * vol * 1.0e-6)
            .sum();
        assert!(
            (total_power - 2500.0).abs() / 2500.0 < 1e-10,
            "{total_power}"
        );
        assert!(
            registry
                .get(&FieldKey::new("neutron_flux", "core_mesh"))
                .is_some()
        );
    }
}
