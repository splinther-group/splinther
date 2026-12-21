//! Mesh coordinate deformation with Jacobian positivity verification.

use glam::DVec3;

use crate::error::{GeomError, Result};
use crate::mesh::Mesh;

/// Apply nodal displacement vectors (in centimetres) to `mesh`, returning a
/// new mesh with recomputed geometry and checking every element Jacobian.
///
/// # Errors
///
/// Returns [`GeomError::InvertedElement`] if any element has non-positive
/// determinant, or [`GeomError::InvalidParameter`] for dimension mismatch.
pub fn apply_displacements(mesh: &Mesh, displacements: &[[f64; 3]]) -> Result<Mesh> {
    if displacements.len() != mesh.nodes.len() {
        return Err(GeomError::InvalidParameter(format!(
            "displacement count {} does not match node count {}",
            displacements.len(),
            mesh.nodes.len()
        )));
    }
    let nodes: Vec<[f64; 3]> = mesh
        .nodes
        .iter()
        .zip(displacements)
        .map(|(p, u)| [p[0] + u[0], p[1] + u[1], p[2] + u[2]])
        .collect();
    let deformed = Mesh::new(
        nodes,
        mesh.connectivity.clone(),
        mesh.cells_per_element,
        mesh.cell_types.clone(),
    )?;
    verify_positive_jacobians(&deformed)?;
    Ok(deformed)
}

/// Compute minimum element Jacobian determinant over a mesh.
///
/// # Errors
///
/// Returns [`GeomError::InvalidParameter`] for unsupported element layout.
pub fn minimum_jacobian_determinant(mesh: &Mesh) -> Result<(usize, f64)> {
    let mut min_det = f64::INFINITY;
    let mut min_cell = 0usize;
    for cell in 0..mesh.num_cells() {
        let start = cell * mesh.cells_per_element;
        let ids = &mesh.connectivity[start..start + mesh.cells_per_element];
        if mesh.cells_per_element == 8 {
            let pts: Vec<DVec3> = ids
                .iter()
                .map(|&id| DVec3::from_array(mesh.nodes[id as usize]))
                .collect();
            let corners = [
                (-1.0, -1.0, -1.0),
                (1.0, -1.0, -1.0),
                (1.0, 1.0, -1.0),
                (-1.0, 1.0, -1.0),
                (-1.0, -1.0, 1.0),
                (1.0, -1.0, 1.0),
                (1.0, 1.0, 1.0),
                (-1.0, 1.0, 1.0),
            ];
            for (xi, eta, zeta) in corners {
                let det = hex_jacobian_det(&pts, xi, eta, zeta);
                if det < min_det {
                    min_det = det;
                    min_cell = cell;
                }
            }
        } else if mesh.cells_per_element == 4 {
            let p: Vec<DVec3> = ids
                .iter()
                .map(|&id| DVec3::from_array(mesh.nodes[id as usize]))
                .collect();
            let det = (p[1] - p[0]).dot((p[2] - p[0]).cross(p[3] - p[0])) / 6.0;
            if det < min_det {
                min_det = det;
                min_cell = cell;
            }
        } else {
            return Err(GeomError::InvalidParameter(
                "unsupported element type for Jacobian check".to_string(),
            ));
        }
    }
    Ok((min_cell, min_det))
}

/// Verify every element has strictly positive Jacobian determinant.
///
/// # Errors
///
/// Returns [`GeomError::InvertedElement`] naming the first inverted cell.
pub fn verify_positive_jacobians(mesh: &Mesh) -> Result<()> {
    let (cell, det) = minimum_jacobian_determinant(mesh)?;
    if det <= 0.0 || !det.is_finite() {
        return Err(GeomError::InvertedElement(cell));
    }
    Ok(())
}

fn hex_jacobian_det(pts: &[DVec3], xi: f64, eta: f64, zeta: f64) -> f64 {
    let signs = [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ];
    let mut dx_dxi = DVec3::ZERO;
    let mut dx_deta = DVec3::ZERO;
    let mut dx_dzeta = DVec3::ZERO;
    for (i, (sx, sy, sz)) in signs.iter().enumerate() {
        let dxi = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta);
        let deta = 0.125 * (1.0 + sx * xi) * sy * (1.0 + sz * zeta);
        let dzeta = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * sz;
        dx_dxi += pts[i] * dxi;
        dx_deta += pts[i] * deta;
        dx_dzeta += pts[i] * dzeta;
    }
    dx_dxi.dot(dx_deta.cross(dx_dzeta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::structured_hex_mesh;

    #[test]
    fn translation_rotation_preserves_positive_jacobian() {
        let mesh =
            structured_hex_mesh([0.0; 3], [1.0; 3], [2, 2, 2]).unwrap_or_else(|e| panic!("{e}"));
        let disp: Vec<[f64; 3]> = mesh
            .nodes
            .iter()
            .map(|p| [-0.2 * p[1] + 0.1, 0.2 * p[0] - 0.3, 0.05])
            .collect();
        let mutated = apply_displacements(&mesh, &disp).unwrap_or_else(|e| panic!("{e}"));
        assert!(
            minimum_jacobian_determinant(&mutated)
                .unwrap_or_else(|e| panic!("{e}"))
                .1
                > 0.0
        );
    }

    #[test]
    fn inverted_element_is_rejected() {
        let mesh =
            structured_hex_mesh([0.0; 3], [1.0; 3], [1, 1, 1]).unwrap_or_else(|e| panic!("{e}"));
        let mut disp = vec![[0.0; 3]; mesh.nodes.len()];
        for (i, u) in disp.iter_mut().enumerate() {
            u[2] = if i >= 4 { -1.5 } else { 0.0 };
        }
        let err = apply_displacements(&mesh, &disp);
        assert!(matches!(err, Err(crate::GeomError::InvertedElement(_))));
    }
}
