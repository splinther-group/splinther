//! Unstructured 3D mesh storage and built-in mesh generators.
//!
//! Cells are stored as flat SoA arrays (`connectivity`, `cell_types`) with
//! supported element types `Hex8` and `Tet4`. Built-in generators avoid any
//! external Gmsh dependency while producing valid meshes for Phase 0 tests.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{GeomError, Result};

/// Cell tag for 8-node hexahedral cells.
pub const CELL_HEX8: u8 = 1;
/// Cell tag for 4-node tetrahedral cells.
pub const CELL_TET4: u8 = 2;

/// Unstructured 3D mesh with precomputed cell volumes and centroids.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mesh {
    /// Node coordinates in centimetres.
    pub nodes: Vec<[f64; 3]>,
    /// Flat row-major element connectivity.
    pub connectivity: Vec<u32>,
    /// Nodes per element (8 for `Hex8`, 4 for `Tet4`).
    pub cells_per_element: usize,
    /// Cell type tag per cell.
    pub cell_types: Vec<u8>,
    /// Cell volume in cubic centimetres.
    pub cell_volumes: Vec<f64>,
    /// Cell centroid coordinates in centimetres.
    pub cell_centroids: Vec<[f64; 3]>,
}

impl Mesh {
    /// Construct a mesh and compute cell volumes and centroids.
    ///
    /// # Errors
    ///
    /// Returns [`GeomError::InvalidParameter`] for shape mismatches or
    /// out-of-range connectivity.
    pub fn new(
        nodes: Vec<[f64; 3]>,
        connectivity: Vec<u32>,
        cells_per_element: usize,
        cell_types: Vec<u8>,
    ) -> Result<Self> {
        if cells_per_element != 8 && cells_per_element != 4 {
            return Err(GeomError::InvalidParameter(format!(
                "unsupported cells_per_element={cells_per_element}; expected 4 or 8"
            )));
        }
        if connectivity.len() % cells_per_element != 0 {
            return Err(GeomError::InvalidParameter(
                "connectivity length is not a multiple of cells_per_element".to_string(),
            ));
        }
        let num_cells = connectivity.len() / cells_per_element;
        if cell_types.len() != num_cells {
            return Err(GeomError::InvalidParameter(
                "cell_types length must equal number of cells".to_string(),
            ));
        }
        for &idx in &connectivity {
            if idx as usize >= nodes.len() {
                return Err(GeomError::InvalidParameter(format!(
                    "connectivity references out-of-range node {idx}"
                )));
            }
        }
        let mut mesh = Self {
            nodes,
            connectivity,
            cells_per_element,
            cell_types,
            cell_volumes: Vec::new(),
            cell_centroids: Vec::new(),
        };
        mesh.compute_geometry();
        Ok(mesh)
    }

    /// Number of cells.
    #[must_use]
    pub fn num_cells(&self) -> usize {
        self.connectivity
            .len()
            .checked_div(self.cells_per_element)
            .unwrap_or(0)
    }

    /// Number of nodes.
    #[must_use]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Total meshed volume in cubic centimetres.
    #[must_use]
    pub fn total_volume(&self) -> f64 {
        self.cell_volumes.iter().sum()
    }

    /// Recompute cell volumes and centroids from node coordinates.
    pub fn compute_geometry(&mut self) {
        let n = self.num_cells();
        self.cell_volumes.clear();
        self.cell_volumes.reserve(n);
        self.cell_centroids.clear();
        self.cell_centroids.reserve(n);
        for cell in 0..n {
            let start = cell * self.cells_per_element;
            let ids = &self.connectivity[start..start + self.cells_per_element];
            let mut centroid = [0.0_f64; 3];
            for &id in ids {
                let node = self.nodes[id as usize];
                centroid[0] += node[0];
                centroid[1] += node[1];
                centroid[2] += node[2];
            }
            let inv = 1.0 / ids.len() as f64;
            centroid[0] *= inv;
            centroid[1] *= inv;
            centroid[2] *= inv;

            let volume = if self.cells_per_element == 8 {
                hex8_volume(&self.nodes, ids)
            } else if self.cell_types[cell] == CELL_TET4 {
                tet4_volume(
                    self.nodes[ids[0] as usize],
                    self.nodes[ids[1] as usize],
                    self.nodes[ids[2] as usize],
                    self.nodes[ids[3] as usize],
                )
            } else {
                0.0
            };
            self.cell_volumes.push(volume);
            self.cell_centroids.push(centroid);
        }
    }

    /// Convert to a plain snapshot suitable for `splinther-core` HDF5 I/O.
    #[must_use]
    pub fn to_snapshot(&self) -> splinther_core::io::MeshSnapshot {
        let cell_types = self
            .cell_types
            .iter()
            .map(|&tag| {
                if tag == CELL_TET4 {
                    splinther_core::io::CELL_TYPE_TET4
                } else {
                    splinther_core::io::CELL_TYPE_HEX8
                }
            })
            .collect();
        splinther_core::io::MeshSnapshot {
            nodes: self.nodes.clone(),
            connectivity: self.connectivity.clone(),
            cells_per_element: self.cells_per_element,
            cell_types,
        }
    }
}

fn tet_volume(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ad = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
    let det = ab[0] * (ac[1] * ad[2] - ac[2] * ad[1]) - ab[1] * (ac[0] * ad[2] - ac[2] * ad[0])
        + ab[2] * (ac[0] * ad[1] - ac[1] * ad[0]);
    det / 6.0
}

fn tet4_volume(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    tet_volume(a, b, c, d).abs()
}

fn hex8_volume(nodes: &[[f64; 3]], ids: &[u32]) -> f64 {
    let p = |i: usize| nodes[ids[i] as usize];
    // Standard 6-tet decomposition sharing the 0-6 body diagonal.
    let tets = [
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
        [0, 5, 1, 6],
    ];
    tets.iter()
        .map(|t| tet_volume(p(t[0]), p(t[1]), p(t[2]), p(t[3])))
        .sum::<f64>()
        .abs()
}

/// Generate a structured `Hex8` mesh on an axis-aligned box.
///
/// # Errors
///
/// Returns [`GeomError::InvalidParameter`] if any division count is zero or
/// bounds are degenerate.
pub fn structured_hex_mesh(min: [f64; 3], max: [f64; 3], divisions: [usize; 3]) -> Result<Mesh> {
    let [nx, ny, nz] = divisions;
    if nx == 0 || ny == 0 || nz == 0 {
        return Err(GeomError::InvalidParameter(
            "mesh divisions must be > 0".to_string(),
        ));
    }
    if (0..3).any(|axis| max[axis] <= min[axis]) {
        return Err(GeomError::InvalidParameter(
            "mesh max bounds must exceed min bounds".to_string(),
        ));
    }
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    let index = |i: usize, j: usize, k: usize| -> u32 {
        (k * (ny + 1) * (nx + 1) + j * (nx + 1) + i) as u32
    };
    for k in 0..=nz {
        let z = min[2] + (max[2] - min[2]) * (k as f64 / nz as f64);
        for j in 0..=ny {
            let y = min[1] + (max[1] - min[1]) * (j as f64 / ny as f64);
            for i in 0..=nx {
                let x = min[0] + (max[0] - min[0]) * (i as f64 / nx as f64);
                nodes.push([x, y, z]);
            }
        }
    }
    let mut connectivity = Vec::with_capacity(nx * ny * nz * 8);
    let mut cell_types = Vec::with_capacity(nx * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                connectivity.extend_from_slice(&[
                    index(i, j, k),
                    index(i + 1, j, k),
                    index(i + 1, j + 1, k),
                    index(i, j + 1, k),
                    index(i, j, k + 1),
                    index(i + 1, j, k + 1),
                    index(i + 1, j + 1, k + 1),
                    index(i, j + 1, k + 1),
                ]);
                cell_types.push(CELL_HEX8);
            }
        }
    }
    Mesh::new(nodes, connectivity, 8, cell_types)
}

/// Generate a conformal `Hex8` mesh of a regular hexagonal prism extruded in z.
///
/// The hexagon is decomposed into three rhombi (each split into
/// `radial_divisions x radial_divisions` quads) and extruded through
/// `axial_divisions` layers. The hexagon flats are perpendicular to x and the
/// prism spans `z in [z_min, z_min + height]`.
///
/// # Errors
///
/// Returns [`GeomError::InvalidParameter`] for non-positive sizes/divisions.
pub fn hex_prism_hex_mesh(
    flat_to_flat: f64,
    height: f64,
    radial_divisions: usize,
    axial_divisions: usize,
    z_min: f64,
) -> Result<Mesh> {
    if !(flat_to_flat.is_finite() && flat_to_flat > 0.0) {
        return Err(GeomError::InvalidParameter(format!(
            "flat_to_flat must be positive, got {flat_to_flat}"
        )));
    }
    if !(height.is_finite() && height > 0.0) {
        return Err(GeomError::InvalidParameter(format!(
            "height must be positive, got {height}"
        )));
    }
    if radial_divisions == 0 || axial_divisions == 0 {
        return Err(GeomError::InvalidParameter(
            "radial_divisions and axial_divisions must be > 0".to_string(),
        ));
    }

    let a = flat_to_flat * 0.5;
    let h = a / 3.0_f64.sqrt();
    let v0 = [a, h];
    let v1 = [0.0, 2.0 * h];
    let v2 = [-a, h];
    let v3 = [-a, -h];
    let v4 = [0.0, -2.0 * h];
    let v5 = [a, -h];
    let rhombi = [
        ([0.0, 0.0], v0, v1, v2),
        ([0.0, 0.0], v2, v3, v4),
        ([0.0, 0.0], v4, v5, v0),
    ];

    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut node_map: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let mut connectivity: Vec<u32> = Vec::new();

    let quant = 1e9_f64;
    let mut intern = |x: f64, y: f64, z: f64, nodes: &mut Vec<[f64; 3]>| -> u32 {
        let key = (
            (x * quant).round() as i64,
            (y * quant).round() as i64,
            (z * quant).round() as i64,
        );
        if let Some(&id) = node_map.get(&key) {
            id
        } else {
            let id = nodes.len() as u32;
            nodes.push([x, y, z]);
            node_map.insert(key, id);
            id
        }
    };

    let mut cell_types = Vec::new();
    let m = radial_divisions;
    for ([ax, ay], [bx, by], _c, [dx, dy]) in rhombi {
        let uvec = [bx - ax, by - ay];
        let vvec = [dx - ax, dy - ay];
        let point = |si: usize, ti: usize| -> [f64; 2] {
            let s = si as f64 / m as f64;
            let t = ti as f64 / m as f64;
            [
                ax + s * uvec[0] + t * vvec[0],
                ay + s * uvec[1] + t * vvec[1],
            ]
        };
        for k in 0..axial_divisions {
            let z0 = z_min + height * (k as f64 / axial_divisions as f64);
            let z1 = z_min + height * ((k + 1) as f64 / axial_divisions as f64);
            for si in 0..m {
                for ti in 0..m {
                    let p00 = point(si, ti);
                    let p10 = point(si + 1, ti);
                    let p11 = point(si + 1, ti + 1);
                    let p01 = point(si, ti + 1);
                    let n0 = intern(p00[0], p00[1], z0, &mut nodes);
                    let n1 = intern(p10[0], p10[1], z0, &mut nodes);
                    let n2 = intern(p11[0], p11[1], z0, &mut nodes);
                    let n3 = intern(p01[0], p01[1], z0, &mut nodes);
                    let n4 = intern(p00[0], p00[1], z1, &mut nodes);
                    let n5 = intern(p10[0], p10[1], z1, &mut nodes);
                    let n6 = intern(p11[0], p11[1], z1, &mut nodes);
                    let n7 = intern(p01[0], p01[1], z1, &mut nodes);
                    connectivity.extend_from_slice(&[n0, n1, n2, n3, n4, n5, n6, n7]);
                    cell_types.push(CELL_HEX8);
                }
            }
        }
    }

    Mesh::new(nodes, connectivity, 8, cell_types)
}

/// Stub for reading Gmsh v4 ASCII `.msh` files (planned for Phase 1).
///
/// # Errors
///
/// Always returns [`GeomError::Unsupported`] in Phase 0.
pub fn read_gmsh_v4_ascii(path: &Path) -> Result<Mesh> {
    Err(GeomError::Unsupported(format!(
        "Gmsh v4 ASCII reader is a Phase 0 stub; cannot read {}",
        path.display()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_box_volume_and_centroids() {
        let mesh = structured_hex_mesh([0.0, 0.0, 0.0], [2.0, 3.0, 4.0], [2, 3, 4])
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(mesh.num_cells(), 24);
        assert!((mesh.total_volume() - 24.0).abs() < 1e-10);
        for (centroid, volume) in mesh.cell_centroids.iter().zip(&mesh.cell_volumes) {
            assert!((volume - 1.0).abs() < 1e-10);
            assert!(centroid[0] > 0.0 && centroid[0] < 2.0);
            assert!(centroid[1] > 0.0 && centroid[1] < 3.0);
            assert!(centroid[2] > 0.0 && centroid[2] < 4.0);
        }
    }

    #[test]
    fn hex_prism_mesh_has_expected_volume_and_conforms() {
        let flat_to_flat = 1.88_f64;
        let height = 79.3_f64;
        let mesh =
            hex_prism_hex_mesh(flat_to_flat, height, 2, 4, 0.0).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(mesh.num_cells(), 3 * 2 * 2 * 4);
        let hex_area = 3.0_f64.sqrt() / 2.0 * flat_to_flat * flat_to_flat;
        let expected = hex_area * height;
        let rel_err = (mesh.total_volume() - expected).abs() / expected;
        assert!(rel_err < 1e-10, "volume rel err {rel_err}");
        // All nodes must lie inside (or on) the CSG hex prism.
        let apothem = flat_to_flat * 0.5;
        let s3 = 3.0_f64.sqrt() / 2.0;
        for node in &mesh.nodes {
            let x = node[0].abs();
            let y1 = (0.5 * node[0] + s3 * node[1]).abs();
            let y2 = (0.5 * node[0] - s3 * node[1]).abs();
            assert!(x <= apothem + 1e-9 && y1 <= apothem + 1e-9 && y2 <= apothem + 1e-9);
        }
    }

    #[test]
    fn gmsh_reader_is_an_explicit_stub() {
        let result = read_gmsh_v4_ascii(Path::new("does_not_exist.msh"));
        assert!(matches!(result, Err(GeomError::Unsupported(_))));
    }
}
