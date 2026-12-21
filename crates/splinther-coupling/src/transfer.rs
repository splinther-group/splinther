//! Conservative mesh-to-mesh field transfer using cell-overlap quadrature.
//!
//! The overlap matrix $O_{ij} = \mathrm{Vol}(\Omega_i^{src}\cap\Omega_j^{tgt})$
//! is computed by deterministic tetrahedral quadrature over source cells and is
//! row-normalized to the exact source cell volume. Density projection
//! $$q_{tgt,j} = \frac{1}{V_j^{tgt}}\sum_i O_{ij} q_{src,i}$$
//! therefore conserves integrated power to machine precision whenever the
//! source domain is covered by the target mesh.

use glam::DVec3;
use splinther_geom::mesh::{CELL_HEX8, Mesh};

use crate::error::{CouplingError, Result};

/// Precomputed sparse conservative transfer operator.
#[derive(Debug, Clone)]
pub struct ConservativeTransfer {
    /// Source cell count.
    pub source_cells: usize,
    /// Target cell count.
    pub target_cells: usize,
    /// Normalized overlap volumes per source cell: `(target_cell, volume_cm3)`.
    pub overlaps: Vec<Vec<(usize, f64)>>,
    /// Sum of overlap volumes per target cell (for intensive weighted-averaging).
    pub target_overlap_volumes: Vec<f64>,
    /// Target cell volumes in cm^3.
    pub target_volumes: Vec<f64>,
    /// Source cell volumes in cm^3.
    pub source_volumes: Vec<f64>,
}

#[derive(Debug, Clone)]
struct Tet {
    vertices: [DVec3; 4],
    volume: f64,
    min: DVec3,
    max: DVec3,
}

fn cell_tets(mesh: &Mesh) -> Result<Vec<Vec<Tet>>> {
    let mut out = Vec::with_capacity(mesh.num_cells());
    let hex_tets = [
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
        [0, 5, 1, 6],
    ];
    for cell in 0..mesh.num_cells() {
        let start = cell * mesh.cells_per_element;
        let ids = &mesh.connectivity[start..start + mesh.cells_per_element];
        let mut cell_tets = Vec::new();
        if mesh.cells_per_element == 8 && mesh.cell_types[cell] == CELL_HEX8 {
            for indices in hex_tets {
                let vertices = [
                    DVec3::from_array(mesh.nodes[ids[indices[0]] as usize]),
                    DVec3::from_array(mesh.nodes[ids[indices[1]] as usize]),
                    DVec3::from_array(mesh.nodes[ids[indices[2]] as usize]),
                    DVec3::from_array(mesh.nodes[ids[indices[3]] as usize]),
                ];
                cell_tets.push(make_tet(vertices));
            }
        } else if mesh.cells_per_element == 4 {
            let vertices = [
                DVec3::from_array(mesh.nodes[ids[0] as usize]),
                DVec3::from_array(mesh.nodes[ids[1] as usize]),
                DVec3::from_array(mesh.nodes[ids[2] as usize]),
                DVec3::from_array(mesh.nodes[ids[3] as usize]),
            ];
            cell_tets.push(make_tet(vertices));
        } else {
            return Err(CouplingError::InvalidInput(format!(
                "unsupported mesh cell type at cell {cell}"
            )));
        }
        out.push(cell_tets);
    }
    Ok(out)
}

fn make_tet(v: [DVec3; 4]) -> Tet {
    let volume = tet_volume(v).abs();
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    for p in v {
        min = min.min(p);
        max = max.max(p);
    }
    Tet {
        vertices: v,
        volume,
        min,
        max,
    }
}

fn tet_volume(v: [DVec3; 4]) -> f64 {
    let a = v[1] - v[0];
    let b = v[2] - v[0];
    let c = v[3] - v[0];
    a.dot(b.cross(c)) / 6.0
}

/// Test whether `point` lies inside tetrahedron `tet` (inclusive tolerance).
fn point_in_tet(point: DVec3, tet: &Tet) -> bool {
    if point.x < tet.min.x - 1e-9
        || point.x > tet.max.x + 1e-9
        || point.y < tet.min.y - 1e-9
        || point.y > tet.max.y + 1e-9
        || point.z < tet.min.z - 1e-9
        || point.z > tet.max.z + 1e-9
    {
        return false;
    }
    let v = tet.vertices;
    let e1 = v[1] - v[0];
    let e2 = v[2] - v[0];
    let e3 = v[3] - v[0];
    let p = point - v[0];
    let det = e1.dot(e2.cross(e3));
    if det.abs() < 1e-30 {
        return false;
    }
    let u = p.dot(e2.cross(e3)) / det;
    let w = e1.dot(p.cross(e3)) / det;
    let t = e1.dot(e2.cross(p)) / det;
    let tol = 1e-8;
    u >= -tol && w >= -tol && t >= -tol && u + w + t <= 1.0 + tol
}

impl ConservativeTransfer {
    /// Build a conservative overlap operator from source to target mesh.
    ///
    /// # Errors
    ///
    /// Returns [`CouplingError`] for malformed meshes or uncovered source cells.
    pub fn build(source: &Mesh, target: &Mesh, samples_per_tet: usize) -> Result<Self> {
        if source.num_cells() == 0 || target.num_cells() == 0 {
            return Err(CouplingError::InvalidInput(
                "source and target meshes must be non-empty".to_string(),
            ));
        }
        if source.cell_volumes.len() != source.num_cells()
            || target.cell_volumes.len() != target.num_cells()
        {
            return Err(CouplingError::InvalidInput(
                "mesh volumes must be computed before transfer construction".to_string(),
            ));
        }
        let target_tets = cell_tets(target)?;
        let source_tets = cell_tets(source)?;
        let samples = samples_per_tet.max(1);
        // Flatten target tets to avoid nested scanning.
        let flat_target_tets: Vec<(usize, Tet)> = target_tets
            .iter()
            .enumerate()
            .flat_map(|(cell, tets)| tets.iter().cloned().map(move |tet| (cell, tet)))
            .collect();
        let mut overlaps = vec![Vec::<(usize, f64)>::new(); source.num_cells()];
        let mut rng_state = 0xD1B5_4A32_D192_ED03_u64;
        let mut next_sample = || -> [f64; 3] {
            let mut vals = [0.0; 3];
            for val in &mut vals {
                rng_state = rng_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                *val = ((rng_state >> 11) as f64) / ((1_u64 << 53) as f64);
            }
            vals
        };
        for (source_cell, tets) in source_tets.iter().enumerate() {
            let mut accum: std::collections::BTreeMap<usize, f64> =
                std::collections::BTreeMap::new();
            let mut covered_volume = 0.0;
            for tet in tets {
                let sample_weight = tet.volume / samples as f64;
                for _ in 0..samples {
                    let mut u = next_sample();
                    let sum = u[0] + u[1] + u[2];
                    if sum > 1.0 {
                        u = [1.0 - u[0], 1.0 - u[1], 1.0 - u[2]];
                    }
                    let r1 = u[0].max(0.0);
                    let r2 = u[1].max(0.0);
                    let r3 = u[2].max(0.0);
                    let r0 = (1.0 - r1 - r2 - r3).max(0.0);
                    let norm = r0 + r1 + r2 + r3;
                    let p = (tet.vertices[0] * r0
                        + tet.vertices[1] * r1
                        + tet.vertices[2] * r2
                        + tet.vertices[3] * r3)
                        / norm.max(1e-30);
                    // Find first containing target cell (tets of one cell are disjoint).
                    let mut owner = None;
                    for (cell, target_tet) in &flat_target_tets {
                        if point_in_tet(p, target_tet) {
                            owner = Some(*cell);
                            break;
                        }
                    }
                    if let Some(cell) = owner {
                        *accum.entry(cell).or_insert(0.0) += sample_weight;
                        covered_volume += sample_weight;
                    }
                }
            }
            if covered_volume <= 0.0 {
                return Err(CouplingError::InvalidInput(format!(
                    "source cell {source_cell} has no overlap with target mesh"
                )));
            }
            let source_volume = source.cell_volumes[source_cell];
            let scale = source_volume / covered_volume;
            overlaps[source_cell] = accum
                .into_iter()
                .filter(|(_, v)| *v > 0.0)
                .map(|(cell, v)| (cell, v * scale))
                .collect();
        }
        let mut target_overlap_volumes = vec![0.0; target.num_cells()];
        for row in &overlaps {
            for &(target_cell, volume) in row {
                target_overlap_volumes[target_cell] += volume;
            }
        }
        Ok(Self {
            source_cells: source.num_cells(),
            target_cells: target.num_cells(),
            overlaps,
            target_overlap_volumes,
            target_volumes: target.cell_volumes.clone(),
            source_volumes: source.cell_volumes.clone(),
        })
    }

    /// Project an extensive density field (e.g. `power_density` in W/m^3)
    /// conserving total integral to machine precision.
    ///
    /// # Errors
    ///
    /// Returns [`CouplingError::InvalidInput`] for source length mismatch.
    pub fn project_density(&self, source_values: &[f64]) -> Result<Vec<f64>> {
        if source_values.len() != self.source_cells {
            return Err(CouplingError::InvalidInput(format!(
                "source field length {} does not match source cells {}",
                source_values.len(),
                self.source_cells
            )));
        }
        let mut target = vec![0.0; self.target_cells];
        for (src, &value) in source_values.iter().enumerate() {
            for &(tgt, overlap_volume) in &self.overlaps[src] {
                target[tgt] += overlap_volume * value;
            }
        }
        for (tgt, value) in target.iter_mut().enumerate() {
            *value /= self.target_volumes[tgt].max(1e-30);
        }
        Ok(target)
    }

    /// Project an intensive quantity (e.g. temperature) by volume-weighted
    /// averaging over overlaps.
    ///
    /// # Errors
    ///
    /// Returns [`CouplingError::InvalidInput`] for source length mismatch.
    pub fn project_intensive(&self, source_values: &[f64]) -> Result<Vec<f64>> {
        if source_values.len() != self.source_cells {
            return Err(CouplingError::InvalidInput(format!(
                "source field length {} does not match source cells {}",
                source_values.len(),
                self.source_cells
            )));
        }
        let mut numerator = vec![0.0; self.target_cells];
        for (src, &value) in source_values.iter().enumerate() {
            for &(tgt, overlap_volume) in &self.overlaps[src] {
                numerator[tgt] += overlap_volume * value;
            }
        }
        Ok(numerator
            .into_iter()
            .zip(&self.target_overlap_volumes)
            .map(|(num, denom)| if *denom > 0.0 { num / denom } else { 0.0 })
            .collect())
    }

    /// Total integrated source power (W) for comparison diagnostics.
    #[must_use]
    pub fn integrated_source(&self, source_values: &[f64]) -> f64 {
        source_values
            .iter()
            .zip(&self.source_volumes)
            .map(|(v, volume)| v * volume * 1.0e-6)
            .sum()
    }

    /// Total integrated target power (W).
    #[must_use]
    pub fn integrated_target(&self, target_values: &[f64]) -> f64 {
        target_values
            .iter()
            .zip(&self.target_volumes)
            .map(|(v, volume)| v * volume * 1.0e-6)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinther_geom::mesh::structured_hex_mesh;

    fn rotated_mesh(mesh: &Mesh, angle_rad: f64, scale: f64) -> Mesh {
        let c = angle_rad.cos();
        let s = angle_rad.sin();
        let nodes: Vec<[f64; 3]> = mesh
            .nodes
            .iter()
            .map(|p| {
                [
                    (p[0] * c - p[1] * s) * scale,
                    (p[0] * s + p[1] * c) * scale,
                    p[2] * scale,
                ]
            })
            .collect();
        Mesh::new(
            nodes,
            mesh.connectivity.clone(),
            mesh.cells_per_element,
            mesh.cell_types.clone(),
        )
        .unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn nonconforming_same_domain_uniform_field_and_power_conservation() {
        let source =
            structured_hex_mesh([0.0; 3], [10.0; 3], [2, 2, 2]).unwrap_or_else(|e| panic!("{e}"));
        let target =
            structured_hex_mesh([0.0; 3], [10.0; 3], [3, 3, 3]).unwrap_or_else(|e| panic!("{e}"));
        let transfer =
            ConservativeTransfer::build(&source, &target, 16).unwrap_or_else(|e| panic!("{e}"));
        let source_values: Vec<f64> = (0..source.num_cells())
            .map(|i| 1.0e6 * (1.0 + 0.2 * i as f64))
            .collect();
        let target_values = transfer
            .project_density(&source_values)
            .unwrap_or_else(|e| panic!("{e}"));
        let p_src = transfer.integrated_source(&source_values);
        let p_tgt = transfer.integrated_target(&target_values);
        assert!(
            (p_src - p_tgt).abs() / p_src < 1e-12,
            "p_src {p_src} p_tgt {p_tgt}"
        );
        let uniform = vec![123.0; source.num_cells()];
        let mapped = transfer
            .project_density(&uniform)
            .unwrap_or_else(|e| panic!("{e}"));
        let mean = mapped.iter().sum::<f64>() / mapped.len() as f64;
        assert!((mean - 123.0).abs() / 123.0 < 1e-10, "mean {mean}");
        let intensive = transfer
            .project_intensive(&uniform)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(intensive.iter().all(|v| (v - 123.0).abs() < 1e-12));
    }

    #[test]
    fn rotated_containing_target_conserves_power() {
        let source = structured_hex_mesh([-5.0, -3.0, -2.0], [5.0, 3.0, 2.0], [2, 2, 2])
            .unwrap_or_else(|e| panic!("{e}"));
        let base_target = structured_hex_mesh([-10.0, -10.0, -10.0], [10.0, 10.0, 10.0], [3, 3, 3])
            .unwrap_or_else(|e| panic!("{e}"));
        let target = rotated_mesh(&base_target, std::f64::consts::FRAC_PI_6, 1.0);
        let transfer =
            ConservativeTransfer::build(&source, &target, 16).unwrap_or_else(|e| panic!("{e}"));
        let source_values: Vec<f64> = (0..source.num_cells())
            .map(|i| 2.0e5 + 1.0e4 * i as f64)
            .collect();
        let target_values = transfer
            .project_density(&source_values)
            .unwrap_or_else(|e| panic!("{e}"));
        let p_src = transfer.integrated_source(&source_values);
        let p_tgt = transfer.integrated_target(&target_values);
        assert!(
            (p_src - p_tgt).abs() / p_src < 1e-12,
            "p_src {p_src} p_tgt {p_tgt}"
        );
    }
}
