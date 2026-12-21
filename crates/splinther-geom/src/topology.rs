//! Cell-face topology extraction for cell-centred Finite Volume Method solvers.

use std::collections::HashMap;

use glam::DVec3;

use crate::error::{GeomError, Result};
use crate::mesh::{CELL_HEX8, Mesh};

/// A shared or boundary face between one or two unstructured mesh cells.
#[derive(Debug, Clone, PartialEq)]
pub struct Face {
    /// Owning cell index.
    pub owner: usize,
    /// Neighbour cell index, or `None` for a domain boundary face.
    pub neighbor: Option<usize>,
    /// Face area in square centimetres.
    pub area: f64,
    /// Outward face unit normal (pointing from owner to neighbour).
    pub normal: DVec3,
    /// Face centroid in centimetres.
    pub centroid: DVec3,
    /// Node indices defining the face polygon.
    pub nodes: Vec<u32>,
}

/// Face connectivity and geometry for a `Mesh`.
#[derive(Debug, Clone)]
pub struct MeshTopology {
    /// All unique faces.
    pub faces: Vec<Face>,
    /// Face indices incident to each cell.
    pub cell_faces: Vec<Vec<usize>>,
    /// Cell centroids copied from mesh geometry.
    pub cell_centroids: Vec<DVec3>,
    /// Cell volumes copied from mesh geometry.
    pub cell_volumes: Vec<f64>,
}

impl MeshTopology {
    /// Build face topology from an unstructured `Hex8`/`Tet4` mesh.
    ///
    /// # Errors
    ///
    /// Returns [`GeomError::InvalidParameter`] for unsupported cell counts or
    /// degenerate faces.
    pub fn from_mesh(mesh: &Mesh) -> Result<Self> {
        if mesh.cell_volumes.len() != mesh.num_cells() {
            return Err(GeomError::InvalidParameter(
                "mesh geometry has not been computed before topology extraction".to_string(),
            ));
        }
        let mut faces: Vec<Face> = Vec::new();
        let mut lookup: HashMap<[u32; 4], usize> = HashMap::new();
        let mut cell_faces = vec![Vec::new(); mesh.num_cells()];
        let cell_centroids: Vec<DVec3> = mesh
            .cell_centroids
            .iter()
            .map(|c| DVec3::from_array(*c))
            .collect();

        for cell in 0..mesh.num_cells() {
            let start = cell * mesh.cells_per_element;
            let ids = &mesh.connectivity[start..start + mesh.cells_per_element];
            let local_faces: &[&[usize]] = if mesh.cells_per_element == 8 {
                &[
                    &[0, 3, 2, 1],
                    &[4, 5, 6, 7],
                    &[0, 1, 5, 4],
                    &[1, 2, 6, 5],
                    &[2, 3, 7, 6],
                    &[3, 0, 4, 7],
                ]
            } else {
                &[&[0, 2, 1], &[0, 1, 3], &[1, 2, 3], &[2, 0, 3]]
            };
            for local in local_faces {
                let node_list: Vec<u32> = local.iter().map(|&i| ids[i]).collect();
                let mut key_vec = node_list.clone();
                key_vec.sort_unstable();
                let mut key = [u32::MAX; 4];
                for (slot, &node) in key_vec.iter().enumerate() {
                    key[slot] = node;
                }
                let vertices: Vec<DVec3> = node_list
                    .iter()
                    .map(|&id| DVec3::from_array(mesh.nodes[id as usize]))
                    .collect();
                let (area, mut normal, centroid) = face_geometry(&vertices)?;
                if normal.dot(centroid - cell_centroids[cell]) < 0.0 {
                    normal = -normal;
                }
                if let Some(&face_idx) = lookup.get(&key) {
                    let face = &mut faces[face_idx];
                    if face.neighbor.is_some() {
                        return Err(GeomError::InvalidParameter(
                            "non-manifold face shared by more than two cells".to_string(),
                        ));
                    }
                    face.neighbor = Some(cell);
                    cell_faces[cell].push(face_idx);
                } else {
                    let idx = faces.len();
                    lookup.insert(key, idx);
                    let face = Face {
                        owner: cell,
                        neighbor: None,
                        area,
                        normal,
                        centroid,
                        nodes: node_list,
                    };
                    cell_faces[cell].push(idx);
                    faces.push(face);
                }
            }
        }
        Ok(Self {
            faces,
            cell_faces,
            cell_centroids,
            cell_volumes: mesh.cell_volumes.clone(),
        })
    }

    /// Number of cells represented by this topology.
    #[must_use]
    pub fn num_cells(&self) -> usize {
        self.cell_faces.len()
    }

    /// Return boundary faces.
    pub fn boundary_faces(&self) -> impl Iterator<Item = (usize, &Face)> {
        self.faces
            .iter()
            .enumerate()
            .filter(|(_, face)| face.neighbor.is_none())
    }

    /// Cell index by grid ordering (convenience for structured meshes).
    #[must_use]
    pub fn cell_type_tag(&self, cell: usize, mesh: &Mesh) -> u8 {
        mesh.cell_types.get(cell).copied().unwrap_or(CELL_HEX8)
    }
}

fn face_geometry(vertices: &[DVec3]) -> Result<(f64, DVec3, DVec3)> {
    if vertices.len() < 3 {
        return Err(GeomError::InvalidParameter(
            "face requires at least three vertices".to_string(),
        ));
    }
    let v0 = vertices[0];
    let mut area_vector = DVec3::ZERO;
    for i in 1..vertices.len() - 1 {
        area_vector += (vertices[i] - v0).cross(vertices[i + 1] - v0);
    }
    let norm = area_vector.length();
    if !(norm.is_finite() && norm > 1e-20) {
        return Err(GeomError::InvalidParameter(
            "degenerate zero-area face".to_string(),
        ));
    }
    let area = 0.5 * norm;
    let normal = area_vector / norm;
    let centroid = vertices.iter().copied().sum::<DVec3>() / vertices.len() as f64;
    Ok((area, normal, centroid))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::structured_hex_mesh;

    #[test]
    fn structured_cube_faces_and_areas() {
        let mesh = structured_hex_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2, 2, 2])
            .unwrap_or_else(|e| panic!("{e}"));
        let topo = MeshTopology::from_mesh(&mesh).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(topo.num_cells(), 8);
        let boundary: Vec<&Face> = topo.faces.iter().filter(|f| f.neighbor.is_none()).collect();
        assert_eq!(boundary.len(), 6 * 4);
        let total_boundary_area: f64 = boundary.iter().map(|f| f.area).sum();
        assert!((total_boundary_area - 6.0).abs() < 1e-12);
        let total_flux_area: f64 = topo
            .cell_faces
            .iter()
            .flat_map(|faces| faces.iter())
            .map(|&idx| topo.faces[idx].area)
            .sum();
        // Each interior face counted twice, boundary once.
        assert!((total_flux_area - 6.0 - 2.0 * 3.0).abs() < 1e-12);
        assert!(topo.faces.iter().all(|f| f.area > 0.0));
    }
}
