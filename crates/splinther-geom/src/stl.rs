//! Voxel iso-surface extraction and watertight binary STL / OBJ export for
//! additive-manufacturing CAD hand-off.
//!
//! The extractor emits the quad boundary of voxels whose scalar field is below
//! the iso-value and welds shared corners into a manifold triangle mesh. It is
//! a robust axis-aligned surface extractor (not a smooth marching-cubes
//! interpolation) intended for topology-optimized density/SDF fields.

#![allow(clippy::too_many_lines, clippy::cast_possible_wrap)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::{GeomError, Result};

/// Triangle surface mesh with welded vertices.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SurfaceMesh {
    /// Vertex coordinates in centimetres.
    pub vertices: Vec<[f64; 3]>,
    /// Triangle vertex index triples.
    pub triangles: Vec<[u32; 3]>,
}

impl SurfaceMesh {
    /// Check that every undirected edge is shared by exactly two triangles and
    /// that all triangle indices are valid.
    #[must_use]
    pub fn is_watertight(&self) -> bool {
        if self.vertices.is_empty() || self.triangles.is_empty() {
            return false;
        }
        let mut edges: HashMap<(u32, u32), usize> = HashMap::new();
        for &[a, b, c] in &self.triangles {
            let n = self.vertices.len() as u32;
            if a >= n || b >= n || c >= n || a == b || b == c || c == a {
                return false;
            }
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edges.entry(key).or_insert(0) += 1;
            }
        }
        !edges.is_empty() && edges.values().all(|&count| count == 2)
    }

    /// Signed enclosed volume in cubic centimetres (positive for outward CCW
    /// orientation).
    #[must_use]
    pub fn signed_volume(&self) -> f64 {
        let mut volume = 0.0;
        for &[a, b, c] in &self.triangles {
            let va = self.vertices[a as usize];
            let vb = self.vertices[b as usize];
            let vc = self.vertices[c as usize];
            volume += (va[0] * (vb[1] * vc[2] - vb[2] * vc[1])
                - va[1] * (vb[0] * vc[2] - vb[2] * vc[0])
                + va[2] * (vb[0] * vc[1] - vb[1] * vc[0]))
                / 6.0;
        }
        volume
    }
}

/// Extract the iso-surface of a scalar field (negative = solid) on a regular
/// voxel grid.
///
/// # Errors
///
/// Returns [`GeomError::InvalidParameter`] for dimension/value mismatches or
/// non-positive spacing.
pub fn extract_voxel_isosurface(
    phi: &[f64],
    dims: [usize; 3],
    origin: [f64; 3],
    spacing_cm: f64,
    iso: f64,
) -> Result<SurfaceMesh> {
    let [nx, ny, nz] = dims;
    if dims.contains(&0) || phi.len() != nx * ny * nz || spacing_cm <= 0.0 {
        return Err(GeomError::InvalidParameter(
            "iso-surface extraction requires positive dims/spacing and matching field".to_string(),
        ));
    }
    let cell_idx = |i: usize, j: usize, k: usize| k * ny * nx + j * nx + i;
    let corner_idx = |i: usize, j: usize, k: usize| k * (ny + 1) * (nx + 1) + j * (nx + 1) + i;
    let mut vertex_map: HashMap<usize, u32> = HashMap::new();
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut get_vertex = |i: usize, j: usize, k: usize| -> u32 {
        let key = corner_idx(i, j, k);
        if let Some(&idx) = vertex_map.get(&key) {
            return idx;
        }
        let idx = vertices.len() as u32;
        vertices.push([
            origin[0] + i as f64 * spacing_cm,
            origin[1] + j as f64 * spacing_cm,
            origin[2] + k as f64 * spacing_cm,
        ]);
        vertex_map.insert(key, idx);
        idx
    };
    let mut add_quad =
        |p0: [usize; 3], p1: [usize; 3], p2: [usize; 3], p3: [usize; 3], outward: [f64; 3]| {
            let mut a = get_vertex(p0[0], p0[1], p0[2]);
            let b = get_vertex(p1[0], p1[1], p1[2]);
            let mut c = get_vertex(p2[0], p2[1], p2[2]);
            let d = get_vertex(p3[0], p3[1], p3[2]);
            // Ensure winding matches outward normal.
            let va = [
                origin[0] + p0[0] as f64 * spacing_cm,
                origin[1] + p0[1] as f64 * spacing_cm,
                origin[2] + p0[2] as f64 * spacing_cm,
            ];
            let vb = [
                origin[0] + p1[0] as f64 * spacing_cm,
                origin[1] + p1[1] as f64 * spacing_cm,
                origin[2] + p1[2] as f64 * spacing_cm,
            ];
            let vc = [
                origin[0] + p2[0] as f64 * spacing_cm,
                origin[1] + p2[1] as f64 * spacing_cm,
                origin[2] + p2[2] as f64 * spacing_cm,
            ];
            let ab = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]];
            let ac = [vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]];
            let normal = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            if normal[0] * outward[0] + normal[1] * outward[1] + normal[2] * outward[2] < 0.0 {
                std::mem::swap(&mut a, &mut c);
            }
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        };
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let active = phi[cell_idx(i, j, k)] < iso;
                if !active {
                    continue;
                }
                let neighbor_active = |ii: isize, jj: isize, kk: isize| -> bool {
                    if ii < 0
                        || jj < 0
                        || kk < 0
                        || ii >= nx as isize
                        || jj >= ny as isize
                        || kk >= nz as isize
                    {
                        return false;
                    }
                    phi[cell_idx(ii as usize, jj as usize, kk as usize)] < iso
                };
                if !neighbor_active(i as isize - 1, j as isize, k as isize) {
                    add_quad(
                        [i, j, k],
                        [i, j + 1, k],
                        [i, j + 1, k + 1],
                        [i, j, k + 1],
                        [-1.0, 0.0, 0.0],
                    );
                }
                if !neighbor_active(i as isize + 1, j as isize, k as isize) {
                    add_quad(
                        [i + 1, j, k],
                        [i + 1, j, k + 1],
                        [i + 1, j + 1, k + 1],
                        [i + 1, j + 1, k],
                        [1.0, 0.0, 0.0],
                    );
                }
                if !neighbor_active(i as isize, j as isize - 1, k as isize) {
                    add_quad(
                        [i, j, k],
                        [i, j, k + 1],
                        [i + 1, j, k + 1],
                        [i + 1, j, k],
                        [0.0, -1.0, 0.0],
                    );
                }
                if !neighbor_active(i as isize, j as isize + 1, k as isize) {
                    add_quad(
                        [i, j + 1, k],
                        [i + 1, j + 1, k],
                        [i + 1, j + 1, k + 1],
                        [i, j + 1, k + 1],
                        [0.0, 1.0, 0.0],
                    );
                }
                if !neighbor_active(i as isize, j as isize, k as isize - 1) {
                    add_quad(
                        [i, j, k],
                        [i + 1, j, k],
                        [i + 1, j + 1, k],
                        [i, j + 1, k],
                        [0.0, 0.0, -1.0],
                    );
                }
                if !neighbor_active(i as isize, j as isize, k as isize + 1) {
                    add_quad(
                        [i, j, k + 1],
                        [i, j + 1, k + 1],
                        [i + 1, j + 1, k + 1],
                        [i + 1, j, k + 1],
                        [0.0, 0.0, 1.0],
                    );
                }
            }
        }
    }
    Ok(SurfaceMesh {
        vertices,
        triangles,
    })
}

/// Write a triangle mesh to binary STL (all coordinates cast to `f32`).
///
/// # Errors
///
/// Returns [`GeomError`] for I/O failures.
pub fn write_binary_stl(path: &Path, mesh: &SurfaceMesh, header: &str) -> Result<()> {
    let mut bytes = Vec::with_capacity(84 + 50 * mesh.triangles.len());
    let mut header_bytes = [0_u8; 80];
    let hb = header.as_bytes();
    let n = hb.len().min(80);
    header_bytes[..n].copy_from_slice(&hb[..n]);
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(&(mesh.triangles.len() as u32).to_le_bytes());
    for &[a, b, c] in &mesh.triangles {
        let va = mesh.vertices[a as usize];
        let vb = mesh.vertices[b as usize];
        let vc = mesh.vertices[c as usize];
        let ab = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]];
        let ac = [vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]];
        let mut normal = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        if len > 0.0 {
            normal = [normal[0] / len, normal[1] / len, normal[2] / len];
        }
        for v in [normal, va, vb, vc] {
            for comp in v {
                bytes.extend_from_slice(&(comp as f32).to_le_bytes());
            }
        }
        bytes.extend_from_slice(&0_u16.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|e| GeomError::Io(e.to_string()))
}

/// Write a simple OBJ mesh with vertex and face records.
///
/// # Errors
///
/// Returns [`GeomError`] for I/O failures.
pub fn write_obj(path: &Path, mesh: &SurfaceMesh, object_name: &str) -> Result<()> {
    let mut text = String::new();
    let _ = writeln!(text, "# SPLINTHER exported surface\no {object_name}");
    for v in &mesh.vertices {
        let _ = writeln!(text, "v {:.8} {:.8} {:.8}", v[0], v[1], v[2]);
    }
    for &[a, b, c] in &mesh.triangles {
        let _ = writeln!(text, "f {} {} {}", a + 1, b + 1, c + 1);
    }
    fs::write(path, text).map_err(|e| GeomError::Io(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voxel_isosurface_is_watertight_and_stl_roundtrips() {
        let dims = [5, 4, 3];
        let mut phi = vec![0.0; 5 * 4 * 3];
        for k in 1..3 {
            for j in 1..3 {
                for i in 1..4 {
                    phi[k * 4 * 5 + j * 5 + i] = -1.0;
                }
            }
        }
        let mesh = extract_voxel_isosurface(&phi, dims, [0.0, 0.0, 0.0], 1.0, 0.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(mesh.is_watertight());
        // 3x2x2 block volume = 12; outward winding gives positive volume.
        let vol = mesh.signed_volume();
        assert!((vol - 12.0).abs() < 1e-9, "volume {vol}");
        let path =
            std::env::temp_dir().join(format!("splinther_test_surface_{}.stl", std::process::id()));
        write_binary_stl(&path, &mesh, "splinther test").unwrap_or_else(|e| panic!("{e}"));
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(bytes.len(), 84 + 50 * mesh.triangles.len());
        let n = mesh.triangles.len() as u32;
        assert_eq!(&bytes[80..84], &n.to_le_bytes());
        let _ = std::fs::remove_file(path);
        let obj =
            std::env::temp_dir().join(format!("splinther_test_surface_{}.obj", std::process::id()));
        write_obj(&obj, &mesh, "block").unwrap_or_else(|e| panic!("{e}"));
        let obj_text = std::fs::read_to_string(&obj).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            obj_text.lines().filter(|l| l.starts_with("f ")).count(),
            mesh.triangles.len()
        );
        let _ = std::fs::remove_file(obj);
    }
}
