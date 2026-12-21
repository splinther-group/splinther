//! 3D `Hex8` linear thermo-elasticity finite element solver.
//!
//! Displacement-based trilinear hexahedral elements with 2x2x2 Gauss
//! integration, sparse global stiffness matrix assembly, Dirichlet boundary
//! elimination, and Jacobi-preconditioned Conjugate Gradient solve.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use splinther_geom::mesh::Mesh;
use splinther_geom::topology::MeshTopology;

use crate::error::{MechanicsError, Result};

/// Isotropic linear thermo-elastic material in SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticMaterial {
    /// Young's modulus in Pa.
    pub youngs_modulus_pa: f64,
    /// Poisson ratio.
    pub poisson_ratio: f64,
    /// Linear thermal expansion coefficient in 1/K.
    pub thermal_expansion_per_k: f64,
}

impl Default for ElasticMaterial {
    fn default() -> Self {
        Self {
            youngs_modulus_pa: 9.0e9,
            poisson_ratio: 0.2,
            thermal_expansion_per_k: 4.5e-6,
        }
    }
}

impl ElasticMaterial {
    fn lame_lambda(&self) -> f64 {
        self.youngs_modulus_pa * self.poisson_ratio
            / ((1.0 + self.poisson_ratio) * (1.0 - 2.0 * self.poisson_ratio))
    }
    fn lame_mu(&self) -> f64 {
        self.youngs_modulus_pa / (2.0 * (1.0 + self.poisson_ratio))
    }
    /// Bulk modulus $K=E/[3(1-2\nu)]$ in Pa.
    #[must_use]
    pub fn bulk_modulus(&self) -> f64 {
        self.youngs_modulus_pa / (3.0 * (1.0 - 2.0 * self.poisson_ratio))
    }
    /// 6x6 Voigt stiffness matrix.
    #[must_use]
    pub fn stiffness_voigt(&self) -> [[f64; 6]; 6] {
        let l = self.lame_lambda();
        let m = self.lame_mu();
        let mut d = [[0.0; 6]; 6];
        for i in 0..3 {
            for j in 0..3 {
                d[i][j] = if i == j { l + 2.0 * m } else { l };
            }
            d[i + 3][i + 3] = m;
        }
        d
    }
}

/// Boundary condition family for the elastic solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ElasticBoundary {
    /// All outer boundary nodes fixed according to the Dirichlet callback.
    #[default]
    AllOuterFixed,
    /// No fixed nodes (requires external load balancing).
    Free,
}

/// Sparse global `Hex8` elasticity system.
#[derive(Debug, Clone)]
pub struct ElasticSystem {
    /// Mesh used for assembly.
    pub mesh: Mesh,
    /// Material.
    pub material: ElasticMaterial,
    /// Number of displacement DOFs (`3 * nodes`).
    pub dofs: usize,
    /// Row-compressed symmetric stiffness entries.
    rows: Vec<Vec<(usize, f64)>>,
    /// Boundary node indices.
    boundary_nodes: Vec<usize>,
    /// Number of elements.
    cells: usize,
}

/// Thermo-elastic solution.
#[derive(Debug, Clone)]
pub struct ElasticSolution {
    /// Nodal displacement vectors in metres.
    pub displacements_m: Vec<[f64; 3]>,
}

impl ElasticSystem {
    /// Assemble global stiffness matrix for a `Hex8` mesh.
    ///
    /// # Errors
    ///
    /// Returns [`MechanicsError`] for unsupported elements or invalid material.
    pub fn from_mesh(mesh: Mesh, material: ElasticMaterial) -> Result<Self> {
        if !(material.youngs_modulus_pa > 0.0
            && material.poisson_ratio > -1.0
            && material.poisson_ratio < 0.5)
        {
            return Err(MechanicsError::InvalidInput(
                "invalid isotropic elastic material".to_string(),
            ));
        }
        if mesh.cells_per_element != 8 {
            return Err(MechanicsError::InvalidInput(
                "ElasticSystem currently supports Hex8 meshes".to_string(),
            ));
        }
        let topology = MeshTopology::from_mesh(&mesh)?;
        let nodes_m: Vec<DVec3> = mesh
            .nodes
            .iter()
            .map(|p| DVec3::from_array(*p) * 0.01)
            .collect();
        let dofs = nodes_m.len() * 3;
        let mut rows: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); dofs];
        let dmat = material.stiffness_voigt();
        let cells = mesh.num_cells();
        let gauss = 1.0 / 3.0_f64.sqrt();
        let gp = [-gauss, gauss];
        for cell in 0..cells {
            let start = cell * 8;
            let ids = &mesh.connectivity[start..start + 8];
            let mut local = [[0.0_f64; 24]; 24];
            for &xi in &gp {
                for &eta in &gp {
                    for &zeta in &gp {
                        let (b, det) = hex_b_matrix(&nodes_m, ids, xi, eta, zeta)?;
                        let weight = det;
                        for i in 0..24 {
                            for j in 0..24 {
                                let mut sum = 0.0;
                                for k in 0..6 {
                                    let kij =
                                        (0..6).map(|l| b[k][i] * dmat[k][l] * b[l][j]).sum::<f64>();
                                    sum += kij;
                                }
                                local[i][j] += sum * weight;
                            }
                        }
                    }
                }
            }
            for i in 0..24 {
                let gi = ids[i / 3] as usize * 3 + (i % 3);
                for j in 0..24 {
                    let gj = ids[j / 3] as usize * 3 + (j % 3);
                    *rows[gi].entry(gj).or_insert(0.0) += local[i][j];
                }
            }
        }
        let mut boundary_set = BTreeSet::new();
        for face in topology.boundary_faces().map(|(_, f)| f) {
            for &node in &face.nodes {
                boundary_set.insert(node as usize);
            }
        }
        let rows = rows
            .into_iter()
            .map(|row| row.into_iter().collect::<Vec<_>>())
            .collect();
        Ok(Self {
            mesh,
            material,
            dofs,
            rows,
            boundary_nodes: boundary_set.into_iter().collect(),
            cells,
        })
    }

    /// Number of elements.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.cells
    }

    /// Apply the global stiffness matrix to a DOF vector.
    #[must_use]
    pub fn apply_stiffness(&self, u: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.dofs];
        for (row_idx, row) in self.rows.iter().enumerate() {
            let mut sum = 0.0;
            for &(col, value) in row {
                sum += value * u[col];
            }
            out[row_idx] = sum;
        }
        out
    }

    /// Assemble external body force and thermal eigenstrain load vector and
    /// Dirichlet boundary values.
    ///
    /// # Errors
    ///
    /// Returns [`MechanicsError`] for malformed element geometry.
    pub fn assemble_loads<B, T, D>(
        &self,
        body_force: B,
        temperature_change: T,
        dirichlet: D,
    ) -> Result<(Vec<f64>, Vec<f64>)>
    where
        B: Fn(DVec3) -> [f64; 3],
        T: Fn(DVec3) -> f64,
        D: Fn(DVec3) -> [f64; 3],
    {
        let nodes_m: Vec<DVec3> = self
            .mesh
            .nodes
            .iter()
            .map(|p| DVec3::from_array(*p) * 0.01)
            .collect();
        let mut load = vec![0.0; self.dofs];
        let dmat = self.material.stiffness_voigt();
        let alpha = self.material.thermal_expansion_per_k;
        let gauss = 1.0 / 3.0_f64.sqrt();
        let gp = [-gauss, gauss];
        for cell in 0..self.cells {
            let start = cell * 8;
            let ids = &self.mesh.connectivity[start..start + 8];
            for &xi in &gp {
                for &eta in &gp {
                    for &zeta in &gp {
                        let (b, det) = hex_b_matrix(&nodes_m, ids, xi, eta, zeta)?;
                        let shape = hex_shape(xi, eta, zeta);
                        let mut x = DVec3::ZERO;
                        for (a, &id) in ids.iter().enumerate() {
                            x += nodes_m[id as usize] * shape[a];
                        }
                        let body = body_force(x);
                        let dt = temperature_change(x);
                        let mut thermal_stress = [0.0; 6];
                        let eps_th = alpha * dt;
                        for i in 0..3 {
                            for j in 0..3 {
                                thermal_stress[i] += dmat[i][j] * eps_th;
                            }
                        }
                        for a in 0..8 {
                            let gi = ids[a] as usize * 3;
                            let n = shape[a];
                            for d in 0..3 {
                                load[gi + d] += n * body[d] * det;
                            }
                            for i in 0..6 {
                                for d in 0..3 {
                                    load[gi + d] += b[i][a * 3 + d] * thermal_stress[i] * det;
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut fixed_values = vec![0.0; self.dofs];
        for &node in &self.boundary_nodes {
            let u = dirichlet(nodes_m[node]);
            fixed_values[node * 3] = u[0];
            fixed_values[node * 3 + 1] = u[1];
            fixed_values[node * 3 + 2] = u[2];
        }
        Ok((load, fixed_values))
    }

    /// Solve `K u = load` with Dirichlet values on outer boundary nodes.
    ///
    /// # Errors
    ///
    /// Returns [`MechanicsError`] for CG failure.
    pub fn solve(
        &self,
        load: &[f64],
        fixed_values: &[f64],
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<ElasticSolution> {
        let u = self.solve_dirichlet(load, fixed_values, tolerance, max_iterations)?;
        Ok(ElasticSolution {
            displacements_m: u.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
        })
    }

    fn solve_dirichlet(
        &self,
        load: &[f64],
        fixed_values: &[f64],
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<Vec<f64>> {
        if load.len() != self.dofs || fixed_values.len() != self.dofs {
            return Err(MechanicsError::InvalidInput(
                "load/fixed DOF length mismatch".to_string(),
            ));
        }
        let fixed: BTreeSet<usize> = self
            .boundary_nodes
            .iter()
            .flat_map(|&n| [n * 3, n * 3 + 1, n * 3 + 2])
            .collect();
        let free_dofs: Vec<usize> = (0..self.dofs).filter(|d| !fixed.contains(d)).collect();
        let mut free_index = vec![usize::MAX; self.dofs];
        for (idx, &dof) in free_dofs.iter().enumerate() {
            free_index[dof] = idx;
        }
        let n = free_dofs.len();
        let mut rhs = vec![0.0; n];
        let mut reduced_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut diag = vec![1.0; n];
        for (ri, &dof) in free_dofs.iter().enumerate() {
            let mut b = load[dof];
            for &(col, value) in &self.rows[dof] {
                if fixed.contains(&col) {
                    b -= value * fixed_values[col];
                } else {
                    let cj = free_index[col];
                    if cj != usize::MAX {
                        reduced_rows[ri].push((cj, value));
                        if cj == ri {
                            diag[ri] = value.max(1e-12);
                        }
                    }
                }
            }
            rhs[ri] = b;
        }
        let x = pcg(n, &reduced_rows, &diag, &rhs, tolerance, max_iterations)?;
        let mut full = fixed_values.to_vec();
        for (idx, &dof) in free_dofs.iter().enumerate() {
            full[dof] = x[idx];
        }
        Ok(full)
    }

    /// Solve homogeneous-Dirichlet adjoint system `K λ = grad_u` and return
    /// the full adjoint vector (zero on boundary).
    ///
    /// # Errors
    ///
    /// Returns [`MechanicsError`] for dimension mismatch or CG failure.
    pub fn solve_adjoint(
        &self,
        grad_u: &[f64],
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<Vec<f64>> {
        if grad_u.len() != self.dofs {
            return Err(MechanicsError::InvalidInput(
                "adjoint gradient DOF mismatch".to_string(),
            ));
        }
        let zero = vec![0.0; self.dofs];
        self.solve_dirichlet(grad_u, &zero, tolerance, max_iterations)
    }
}

fn hex_shape(xi: f64, eta: f64, zeta: f64) -> [f64; 8] {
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
    let mut n = [0.0; 8];
    for (i, (sx, sy, sz)) in signs.iter().enumerate() {
        n[i] = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * (1.0 + sz * zeta);
    }
    n
}

fn hex_b_matrix(
    nodes_m: &[DVec3],
    ids: &[u32],
    xi: f64,
    eta: f64,
    zeta: f64,
) -> Result<([[f64; 24]; 6], f64)> {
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
    let mut dndxi = [[0.0; 3]; 8];
    for (i, (sx, sy, sz)) in signs.iter().enumerate() {
        dndxi[i][0] = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta);
        dndxi[i][1] = 0.125 * (1.0 + sx * xi) * sy * (1.0 + sz * zeta);
        dndxi[i][2] = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * sz;
    }
    let mut jac = [[0.0; 3]; 3];
    for (a, &id) in ids.iter().enumerate() {
        let x = nodes_m[id as usize];
        for r in 0..3 {
            for c in 0..3 {
                jac[r][c] += x[r] * dndxi[a][c];
            }
        }
    }
    let det = jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1])
        - jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0])
        + jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]);
    if !(det > 0.0 && det.is_finite()) {
        return Err(MechanicsError::Solver(
            "non-positive element Jacobian during FEM assembly".to_string(),
        ));
    }
    let inv_det = 1.0 / det;
    let inv = [
        [
            (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1]) * inv_det,
            (jac[0][2] * jac[2][1] - jac[0][1] * jac[2][2]) * inv_det,
            (jac[0][1] * jac[1][2] - jac[0][2] * jac[1][1]) * inv_det,
        ],
        [
            (jac[1][2] * jac[2][0] - jac[1][0] * jac[2][2]) * inv_det,
            (jac[0][0] * jac[2][2] - jac[0][2] * jac[2][0]) * inv_det,
            (jac[0][2] * jac[1][0] - jac[0][0] * jac[1][2]) * inv_det,
        ],
        [
            (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]) * inv_det,
            (jac[0][1] * jac[2][0] - jac[0][0] * jac[2][1]) * inv_det,
            (jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0]) * inv_det,
        ],
    ];
    let mut dndx = [[0.0; 3]; 8];
    for a in 0..8 {
        for i in 0..3 {
            dndx[a][i] =
                dndxi[a][0] * inv[0][i] + dndxi[a][1] * inv[1][i] + dndxi[a][2] * inv[2][i];
        }
    }
    let mut b = [[0.0; 24]; 6];
    for a in 0..8 {
        let base = a * 3;
        let dx = dndx[a][0];
        let dy = dndx[a][1];
        let dz = dndx[a][2];
        b[0][base] = dx;
        b[1][base + 1] = dy;
        b[2][base + 2] = dz;
        b[3][base] = dy;
        b[3][base + 1] = dx;
        b[4][base + 1] = dz;
        b[4][base + 2] = dy;
        b[5][base] = dz;
        b[5][base + 2] = dx;
    }
    Ok((b, det))
}

fn pcg(
    n: usize,
    rows: &[Vec<(usize, f64)>],
    diag: &[f64],
    rhs: &[f64],
    tolerance: f64,
    max_iterations: usize,
) -> Result<Vec<f64>> {
    let apply = |x: &[f64]| -> Vec<f64> {
        let mut y = vec![0.0; n];
        for (i, row) in rows.iter().enumerate() {
            let mut sum = 0.0;
            for &(j, v) in row {
                sum += v * x[j];
            }
            y[i] = sum;
        }
        y
    };
    let mut x = vec![0.0; n];
    let mut r = rhs.to_vec();
    let bnorm = dot(&r, &r).sqrt().max(1e-30);
    if dot(&r, &r).sqrt() / bnorm < tolerance {
        return Ok(x);
    }
    let inv_diag: Vec<f64> = diag
        .iter()
        .map(|&d| if d.abs() > 1e-30 { 1.0 / d } else { 0.0 })
        .collect();
    let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(a, d)| a * d).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    for _ in 0..max_iterations {
        let ap = apply(&p);
        let pap = dot(&p, &ap);
        if pap.abs() < 1e-300 {
            break;
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
        }
        for i in 0..n {
            r[i] -= alpha * ap[i];
        }
        if dot(&r, &r).sqrt() / bnorm < tolerance {
            return Ok(x);
        }
        for i in 0..n {
            z[i] = r[i] * inv_diag[i];
        }
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    Err(MechanicsError::Solver(format!(
        "elastic PCG did not converge in {max_iterations} iterations"
    )))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinther_geom::mesh::structured_hex_mesh;
    use std::f64::consts::PI;

    fn exact_u(x: DVec3) -> [f64; 3] {
        let a = 1.0e-3;
        let phi = (PI * x.x).sin() * (PI * x.y).sin() * (PI * x.z).sin();
        [a * phi, a * phi, a * phi]
    }

    fn exact_phi_grad(x: DVec3) -> DVec3 {
        let sx = (PI * x.x).sin();
        let sy = (PI * x.y).sin();
        let sz = (PI * x.z).sin();
        let cx = (PI * x.x).cos();
        let cy = (PI * x.y).cos();
        let cz = (PI * x.z).cos();
        DVec3::new(cx * sy * sz, sx * cy * sz, sx * sy * cz) * PI
    }

    fn body_force(x: DVec3, material: ElasticMaterial) -> [f64; 3] {
        let lambda = material.lame_lambda();
        let mu = material.lame_mu();
        let bulk = material.bulk_modulus();
        let a = 1.0e-3;
        let phi = (PI * x.x).sin() * (PI * x.y).sin() * (PI * x.z).sin();
        let t0 = 100.0;
        let t = t0 * phi;
        let _ = t;
        let grad_t = exact_phi_grad(x) * t0;
        let sx = (PI * x.x).sin();
        let sy = (PI * x.y).sin();
        let sz = (PI * x.z).sin();
        let cx = (PI * x.x).cos();
        let cy = (PI * x.y).cos();
        let cz = (PI * x.z).cos();
        let h = DVec3::new(
            cx * cy * sz + cx * sy * cz - sx * sy * sz,
            cx * cy * sz + sx * cy * cz - sx * sy * sz,
            cx * sy * cz + sx * cy * cz - sx * sy * sz,
        ) * PI
            * PI
            * a;
        let laplacian_u = -3.0 * PI * PI * a * phi;
        let grad_div_u = h;
        let mut f = [0.0; 3];
        for i in 0..3 {
            let ui = laplacian_u;
            let f_i = -mu * ui - (lambda + mu) * grad_div_u[i]
                + 3.0 * bulk * material.thermal_expansion_per_k * grad_t[i];
            f[i] = f_i;
        }
        f
    }

    #[test]
    fn hex8_thermoelastic_mms_second_order_convergence() {
        let material = ElasticMaterial {
            youngs_modulus_pa: 9.0e9,
            poisson_ratio: 0.2,
            thermal_expansion_per_k: 1.0e-5,
        };
        let mut errors = Vec::new();
        for n in [3usize, 5, 7] {
            let mesh = structured_hex_mesh([0.0; 3], [100.0; 3], [n, n, n])
                .unwrap_or_else(|e| panic!("{e}"));
            let system = ElasticSystem::from_mesh(mesh, material).unwrap_or_else(|e| panic!("{e}"));
            let body = |x: DVec3| body_force(x, material);
            let temp = |x: DVec3| {
                let phi = (PI * x.x).sin() * (PI * x.y).sin() * (PI * x.z).sin();
                100.0 * phi
            };
            let dirichlet = |x: DVec3| exact_u(x);
            let (load, fixed_values) = system
                .assemble_loads(body, temp, dirichlet)
                .unwrap_or_else(|e| panic!("{e}"));
            let sol = system
                .solve(&load, &fixed_values, 1e-10, 5000)
                .unwrap_or_else(|e| panic!("{e}"));
            let mut err_sq = 0.0;
            let mut exact_sq = 0.0;
            for (node_idx, pos_cm) in system.mesh.nodes.iter().enumerate() {
                let pos_m = DVec3::from_array(*pos_cm) * 0.01;
                let exact = DVec3::from_array(exact_u(pos_m));
                let got = DVec3::from_array(sol.displacements_m[node_idx]);
                err_sq += (got - exact).length_squared();
                exact_sq += exact.length_squared();
            }
            errors.push((err_sq / exact_sq).sqrt());
        }
        let rate1 = (errors[0] / errors[1]).ln() / (5.0_f64 / 3.0_f64).ln();
        let rate2 = (errors[1] / errors[2]).ln() / (7.0_f64 / 5.0_f64).ln();
        assert!(
            rate1 > 1.8 && rate1 < 2.4 && rate2 > 1.8 && rate2 < 2.4,
            "errors {errors:?}, rates {rate1} {rate2}"
        );
    }

    #[test]
    fn structural_adjoint_matches_finite_difference_load_gradient() {
        let mesh =
            structured_hex_mesh([0.0; 3], [100.0; 3], [3, 3, 3]).unwrap_or_else(|e| panic!("{e}"));
        let material = ElasticMaterial::default();
        let system = ElasticSystem::from_mesh(mesh, material).unwrap_or_else(|e| panic!("{e}"));
        let dirichlet = |_x: DVec3| [0.0; 3];
        let thermal = |_x: DVec3| 0.0;
        let (_, fixed) = system
            .assemble_loads(|_| [0.0; 3], thermal, dirichlet)
            .unwrap_or_else(|e| panic!("{e}"));
        let mut constrained = vec![false; system.dofs];
        for &node in &system.boundary_nodes {
            constrained[node * 3] = true;
            constrained[node * 3 + 1] = true;
            constrained[node * 3 + 2] = true;
        }
        let free_dofs: Vec<usize> = (0..system.dofs).filter(|&d| !constrained[d]).collect();
        assert!(
            free_dofs.len() >= 20,
            "need >=20 free DOFs, got {}",
            free_dofs.len()
        );
        let mut load = vec![0.0; system.dofs];
        for (idx, &dof) in free_dofs.iter().enumerate() {
            load[dof] = 0.4 + 0.35 * ((idx as f64) * 1.17 + (dof as f64) * 0.31).sin();
        }
        let base = system
            .solve(&load, &fixed, 1e-13, 20_000)
            .unwrap_or_else(|e| panic!("{e}"));
        let p = 4.0;
        let objective = |u: &[f64]| -> f64 {
            let sum: f64 = u
                .chunks_exact(3)
                .map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).powf(p / 2.0))
                .sum();
            sum.powf(1.0 / p)
        };
        let u_flat: Vec<f64> = base.displacements_m.iter().flat_map(|u| *u).collect();
        let j0 = objective(&u_flat);
        let mut grad = vec![0.0; system.dofs];
        for node in 0..system.dofs / 3 {
            let ux = u_flat[node * 3];
            let uy = u_flat[node * 3 + 1];
            let uz = u_flat[node * 3 + 2];
            let norm = (ux * ux + uy * uy + uz * uz).sqrt();
            if norm > 0.0 {
                let factor = j0.powf(1.0 - p) * norm.powf(p - 2.0);
                grad[node * 3] = factor * ux;
                grad[node * 3 + 1] = factor * uy;
                grad[node * 3 + 2] = factor * uz;
            }
        }
        let lambda = system
            .solve_adjoint(&grad, 1e-13, 20_000)
            .unwrap_or_else(|e| panic!("{e}"));
        // Deterministic Fisher-Yates shuffle of free DOFs to sample 20 design
        // variables without replacement.
        let mut sample = free_dofs.clone();
        let mut state = 0xD1B5_4A32_D192_ED03_u64;
        for i in (1..sample.len()).rev() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = (state as usize) % (i + 1);
            sample.swap(i, j);
        }
        let delta = 1e-6;
        let mut max_rel = 0.0_f64;
        for &dof in sample.iter().take(20) {
            let mut plus = load.clone();
            let mut minus = load.clone();
            plus[dof] += delta;
            minus[dof] -= delta;
            let up = system
                .solve(&plus, &fixed, 1e-13, 20_000)
                .unwrap_or_else(|e| panic!("{e}"));
            let um = system
                .solve(&minus, &fixed, 1e-13, 20_000)
                .unwrap_or_else(|e| panic!("{e}"));
            let jp = objective(
                &up.displacements_m
                    .iter()
                    .flat_map(|u| *u)
                    .collect::<Vec<_>>(),
            );
            let jm = objective(
                &um.displacements_m
                    .iter()
                    .flat_map(|u| *u)
                    .collect::<Vec<_>>(),
            );
            let fd = (jp - jm) / (2.0 * delta);
            let adjoint = lambda[dof];
            let rel = (fd - adjoint).abs() / fd.abs().max(1e-12);
            max_rel = max_rel.max(rel);
            assert!(rel < 1e-6, "dof {dof}: fd {fd} adjoint {adjoint} rel {rel}");
        }
        assert!(max_rel < 1e-6);
    }
}
