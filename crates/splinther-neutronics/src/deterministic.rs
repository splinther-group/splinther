//! Deterministic multi-group neutron diffusion solver with adjoint and
//! Generalized Perturbation Theory (GPT) sensitivity maps.
//!
//! Cell-centred FVM discretization of
//! $$-\nabla\cdot(D_g\nabla\phi_g) + \Sigma_{t,g}\phi_g
//! - \sum_{g'}\Sigma_{s,g'\to g}\phi_{g'} = q_g$$
//!   with optional eigenvalue fission source
//!   $F_g = \chi_g \sum_{g'}\nu\Sigma_{f,g'}\phi_{g'}$.

use std::sync::Arc;

use glam::DVec3;
use splinther_core::config::DiffusionBoundaryKind;
use splinther_geom::mesh::Mesh;
use splinther_geom::topology::MeshTopology;

use crate::error::{NeutronicsError, Result};
use crate::mgxs::{GroupXs, MgxsLibrary};

/// Boundary condition applied to a single face family.
#[derive(Debug, Clone, PartialEq)]
pub enum FaceBoundary {
    /// Vacuum / zero-flux boundary ($\phi_g = 0$ at the face).
    Vacuum,
    /// Reflective zero-normal-flux boundary.
    Reflective,
    /// Prescribed per-group Dirichlet value at boundary faces.
    Dirichlet(Vec<f64>),
}

/// Per-axis boundary conditions for a diffusion mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffusionBoundary {
    /// Faces normal to x.
    pub x: FaceBoundary,
    /// Faces normal to y.
    pub y: FaceBoundary,
    /// Faces normal to z.
    pub z: FaceBoundary,
}

impl DiffusionBoundary {
    /// Vacuum (zero-flux) on all outer faces.
    #[must_use]
    pub fn vacuum(groups: usize) -> Self {
        let zero = FaceBoundary::Dirichlet(vec![0.0; groups]);
        Self {
            x: zero.clone(),
            y: zero.clone(),
            z: zero,
        }
    }

    /// Reflective on all outer faces.
    #[must_use]
    pub fn reflective() -> Self {
        Self {
            x: FaceBoundary::Reflective,
            y: FaceBoundary::Reflective,
            z: FaceBoundary::Reflective,
        }
    }

    /// Reflective y/z and vacuum x (1D slab along x).
    #[must_use]
    pub fn slab_x(groups: usize) -> Self {
        Self {
            x: FaceBoundary::Dirichlet(vec![0.0; groups]),
            y: FaceBoundary::Reflective,
            z: FaceBoundary::Reflective,
        }
    }

    /// Map to schema-facing enum (for CLI/config integration).
    #[must_use]
    pub fn kind(&self) -> DiffusionBoundaryKind {
        if matches!(self.x, FaceBoundary::Reflective)
            && matches!(self.y, FaceBoundary::Reflective)
            && matches!(self.z, FaceBoundary::Reflective)
        {
            DiffusionBoundaryKind::Reflective
        } else if matches!(self.x, FaceBoundary::Dirichlet(_))
            && matches!(self.y, FaceBoundary::Reflective)
            && matches!(self.z, FaceBoundary::Reflective)
        {
            DiffusionBoundaryKind::SlabX
        } else {
            DiffusionBoundaryKind::Vacuum
        }
    }

    fn for_axis(&self, normal: DVec3) -> &FaceBoundary {
        let abs = normal.abs();
        if abs.x >= abs.y && abs.x >= abs.z {
            &self.x
        } else if abs.y >= abs.z {
            &self.y
        } else {
            &self.z
        }
    }
}

impl Default for DiffusionBoundary {
    fn default() -> Self {
        Self::vacuum(1)
    }
}

#[derive(Debug, Clone, Copy)]
struct DiffusionLink {
    owner: usize,
    neighbor: Option<usize>,
    group: usize,
    conductance: f64,
    boundary_value: f64,
}

/// Cell-wise flux solution for fixed-source or eigenvalue problems.
#[derive(Debug, Clone, PartialEq)]
pub struct DeterministicFlux {
    /// Flattened `[cell * groups + group]` scalar flux.
    pub values: Vec<f64>,
    /// Number of groups.
    pub groups: usize,
    /// Number of cells.
    pub cells: usize,
}

impl DeterministicFlux {
    /// Group-major view: `groups[g][cell]`.
    #[must_use]
    pub fn by_group(&self) -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; self.cells]; self.groups];
        for cell in 0..self.cells {
            for group in 0..self.groups {
                out[group][cell] = self.values[cell * self.groups + group];
            }
        }
        out
    }
}

/// Deterministic multi-group eigenvalue result.
#[derive(Debug, Clone, PartialEq)]
pub struct DeterministicEigenResult {
    /// Effective multiplication factor.
    pub k_eff: f64,
    /// Normalized scalar flux vector `[cell * groups + group]`.
    pub flux: Vec<f64>,
    /// Flattened `[cell * groups + group]` flux grouped by group.
    pub groups: usize,
    /// Cells in the mesh.
    pub cells: usize,
    /// Power iterations performed.
    pub iterations: usize,
    /// Final relative k change.
    pub residual: f64,
    /// Whether convergence tolerance was met.
    pub converged: bool,
}

impl DeterministicEigenResult {
    /// Group-major flux view.
    #[must_use]
    pub fn flux_by_group(&self) -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; self.cells]; self.groups];
        for cell in 0..self.cells {
            for group in 0..self.groups {
                out[group][cell] = self.flux[cell * self.groups + group];
            }
        }
        out
    }
}

/// Deterministic adjoint eigenvector result.
#[derive(Debug, Clone, PartialEq)]
pub struct DeterministicAdjointResult {
    /// Adjoint k-effective (should equal forward k).
    pub k_eff: f64,
    /// Adjoint flux `[cell * groups + group]`.
    pub adjoint_flux: Vec<f64>,
    /// Adjoint power iterations.
    pub iterations: usize,
    /// Final residual.
    pub residual: f64,
    /// Convergence flag.
    pub converged: bool,
}

/// Generalized Perturbation Theory sensitivity fields.
#[derive(Debug, Clone, PartialEq)]
pub struct SensitivityMaps {
    /// $\partial k/\partial \Sigma_{a,g,i}$ indexed `[group][cell]`.
    pub absorption: Vec<Vec<f64>>,
    /// $\partial k/\partial (\nu\Sigma_f)_{g,i}$ indexed `[group][cell]`.
    pub nu_fission: Vec<Vec<f64>>,
    /// $\partial k/\partial \Sigma_{a,g,i}$ multiplied by local $\Sigma_{a,g,i}$.
    pub fractional_absorption: Vec<Vec<f64>>,
    /// $\partial k/\partial (\nu\Sigma_f)_{g,i}$ multiplied by local production.
    pub fractional_nu_fission: Vec<Vec<f64>>,
}

/// Deterministic multi-group diffusion / SP3 solver on an unstructured mesh.
#[derive(Debug, Clone)]
pub struct DeterministicSolver {
    mesh: Arc<Mesh>,
    topology: Arc<MeshTopology>,
    xs: MgxsLibrary,
    boundary: DiffusionBoundary,
    links: Vec<DiffusionLink>,
    groups: usize,
    cells: usize,
}

impl DeterministicSolver {
    /// Construct a deterministic solver on `mesh` with cell-wise MGXS.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] for dimension mismatches or invalid
    /// boundary values.
    pub fn new(mesh: Mesh, xs: MgxsLibrary, boundary: DiffusionBoundary) -> Result<Self> {
        let topology = MeshTopology::from_mesh(&mesh)?;
        let cells = topology.num_cells();
        if xs.cell_xs.len() != cells {
            return Err(NeutronicsError::Config(format!(
                "MGXS has {} cells but mesh topology has {cells}",
                xs.cell_xs.len()
            )));
        }
        let groups = xs.groups;
        let boundary_values = |bc: &FaceBoundary| -> Result<Option<Vec<f64>>> {
            match bc {
                FaceBoundary::Vacuum => Ok(Some(vec![0.0; groups])),
                FaceBoundary::Reflective => Ok(None),
                FaceBoundary::Dirichlet(vals) => {
                    if vals.len() == groups {
                        Ok(Some(vals.clone()))
                    } else {
                        Err(NeutronicsError::Config(
                            "Dirichlet boundary values length must equal groups".to_string(),
                        ))
                    }
                }
            }
        };
        let _ = (
            boundary_values(&boundary.x)?,
            boundary_values(&boundary.y)?,
            boundary_values(&boundary.z)?,
        );
        let mut links = Vec::new();
        for face in &topology.faces {
            let axis_bc = boundary.for_axis(face.normal);
            let dirichlet = boundary_values(axis_bc)?;
            if let FaceBoundary::Reflective = axis_bc {
                continue;
            }
            if let Some(neighbor) = face.neighbor {
                let ci = topology.cell_centroids[face.owner];
                let cj = topology.cell_centroids[neighbor];
                let distance = (cj - ci).dot(face.normal).abs().max(1e-12);
                for group in 0..groups {
                    let d_i = xs.cell_xs[face.owner][group].diffusion;
                    let d_j = xs.cell_xs[neighbor][group].diffusion;
                    let d_face = 2.0 * d_i * d_j / (d_i + d_j).max(1e-30);
                    links.push(DiffusionLink {
                        owner: face.owner,
                        neighbor: Some(neighbor),
                        group,
                        conductance: d_face * face.area / distance,
                        boundary_value: 0.0,
                    });
                }
            } else if let Some(vals) = dirichlet {
                let ci = topology.cell_centroids[face.owner];
                let distance = (face.centroid - ci).dot(face.normal).abs().max(1e-12);
                for group in 0..groups {
                    let d_i = xs.cell_xs[face.owner][group].diffusion;
                    links.push(DiffusionLink {
                        owner: face.owner,
                        neighbor: None,
                        group,
                        conductance: d_i * face.area / distance,
                        boundary_value: vals[group],
                    });
                }
            }
        }
        Ok(Self {
            mesh: Arc::new(mesh),
            topology: Arc::new(topology),
            xs,
            boundary,
            links,
            groups,
            cells,
        })
    }

    /// Borrow the spatial mesh.
    #[must_use]
    pub fn mesh(&self) -> &Arc<Mesh> {
        &self.mesh
    }

    /// Borrow the MGXS library.
    #[must_use]
    pub fn xs(&self) -> &MgxsLibrary {
        &self.xs
    }

    /// Borrow the boundary configuration.
    #[must_use]
    pub fn boundary(&self) -> &DiffusionBoundary {
        &self.boundary
    }

    /// Number of energy groups.
    #[must_use]
    pub fn groups(&self) -> usize {
        self.groups
    }

    /// Number of spatial cells.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.cells
    }

    /// Apply loss/removal + diffusion operator $L$ to a flat flux vector.
    #[must_use]
    pub fn apply_l(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.cells * self.groups];
        for link in &self.links {
            let i = link.owner * self.groups + link.group;
            if let Some(neighbor) = link.neighbor {
                let j = neighbor * self.groups + link.group;
                let flux = link.conductance * (x[i] - x[j]);
                y[i] += flux;
                y[j] -= flux;
            } else {
                y[i] += link.conductance * x[i];
            }
        }
        for cell in 0..self.cells {
            let volume = self.topology.cell_volumes[cell];
            let base = cell * self.groups;
            for group in 0..self.groups {
                let xs = &self.xs.cell_xs[cell][group];
                y[base + group] += xs.total * volume * x[base + group];
                let mut scatter_in = 0.0;
                for gp in 0..self.groups {
                    scatter_in += xs.scatter[gp] * x[base + gp];
                }
                y[base + group] -= scatter_in * volume;
            }
        }
        y
    }

    /// Apply transposed operator $L^T$.
    #[must_use]
    pub fn apply_l_transpose(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.cells * self.groups];
        for link in &self.links {
            let i = link.owner * self.groups + link.group;
            if let Some(neighbor) = link.neighbor {
                let j = neighbor * self.groups + link.group;
                let flux = link.conductance * (x[i] - x[j]);
                y[i] += flux;
                y[j] -= flux;
            } else {
                y[i] += link.conductance * x[i];
            }
        }
        for cell in 0..self.cells {
            let volume = self.topology.cell_volumes[cell];
            let base = cell * self.groups;
            for group in 0..self.groups {
                let xs = &self.xs.cell_xs[cell][group];
                y[base + group] += xs.total * volume * x[base + group];
                for gp in 0..self.groups {
                    y[base + gp] -= xs.scatter[gp] * volume * x[base + group];
                }
            }
        }
        y
    }

    /// Apply fission production operator $F$.
    #[must_use]
    pub fn apply_f(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.cells * self.groups];
        for cell in 0..self.cells {
            let volume = self.topology.cell_volumes[cell];
            let base = cell * self.groups;
            let mut fission_source = 0.0;
            for gp in 0..self.groups {
                fission_source += self.xs.cell_xs[cell][gp].nu_fission * x[base + gp];
            }
            for group in 0..self.groups {
                y[base + group] = self.xs.cell_xs[cell][group].chi * fission_source * volume;
            }
        }
        y
    }

    /// Apply transposed fission operator $F^T$.
    #[must_use]
    pub fn apply_f_transpose(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.cells * self.groups];
        for cell in 0..self.cells {
            let volume = self.topology.cell_volumes[cell];
            let base = cell * self.groups;
            let mut weighted = 0.0;
            for group in 0..self.groups {
                weighted += self.xs.cell_xs[cell][group].chi * x[base + group];
            }
            for gp in 0..self.groups {
                y[base + gp] = self.xs.cell_xs[cell][gp].nu_fission * volume * weighted;
            }
        }
        y
    }

    fn diagonal_l(&self) -> Vec<f64> {
        let n = self.cells * self.groups;
        let mut diag = vec![0.0; n];
        for link in &self.links {
            diag[link.owner * self.groups + link.group] += link.conductance;
            if let Some(neighbor) = link.neighbor {
                diag[neighbor * self.groups + link.group] += link.conductance;
            }
        }
        for cell in 0..self.cells {
            let volume = self.topology.cell_volumes[cell];
            for group in 0..self.groups {
                let xs = &self.xs.cell_xs[cell][group];
                let removal = (xs.total - xs.scatter[group]).max(1e-12);
                diag[cell * self.groups + group] += removal * volume;
            }
        }
        diag
    }

    fn build_rhs(&self, source_per_volume: &[Vec<f64>]) -> Result<Vec<f64>> {
        if source_per_volume.len() != self.cells
            || source_per_volume.iter().any(|row| row.len() != self.groups)
        {
            return Err(NeutronicsError::Config(
                "fixed source dimensions do not match mesh/groups".to_string(),
            ));
        }
        let mut rhs = vec![0.0; self.cells * self.groups];
        for cell in 0..self.cells {
            let volume = self.topology.cell_volumes[cell];
            for group in 0..self.groups {
                rhs[cell * self.groups + group] = source_per_volume[cell][group] * volume;
            }
        }
        for link in &self.links {
            if link.neighbor.is_none() && link.boundary_value != 0.0 {
                rhs[link.owner * self.groups + link.group] +=
                    link.conductance * link.boundary_value;
            }
        }
        Ok(rhs)
    }

    #[allow(clippy::unused_self)]
    fn solve_with<F>(
        &self,
        rhs: &[f64],
        apply: F,
        diagonal: &[f64],
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<(Vec<f64>, usize)>
    where
        F: Fn(&[f64]) -> Vec<f64>,
    {
        let n = rhs.len();
        if n == 0 {
            return Ok((Vec::new(), 0));
        }
        let mut x = vec![0.0; n];
        let mut r = rhs.to_vec();
        let r_hat = r.clone();
        let norm_r0 = dot(&r, &r).sqrt();
        let norm_b = norm_r0.max(1e-30);
        if norm_r0 / norm_b < tolerance {
            return Ok((x, 0));
        }
        let inv_diag: Vec<f64> = diagonal
            .iter()
            .map(|&d| if d.abs() > 1e-30 { 1.0 / d } else { 0.0 })
            .collect();
        let mut p = vec![0.0; n];
        let mut v = vec![0.0; n];
        let mut rho_old = 1.0;
        let mut alpha = 1.0;
        let mut omega = 1.0;
        for iteration in 1..=max_iterations {
            let rho = dot(&r_hat, &r);
            if rho.abs() < 1e-300 {
                return Err(NeutronicsError::Transport(
                    "BiCGSTAB rho breakdown in diffusion solve".to_string(),
                ));
            }
            if iteration == 1 {
                p.copy_from_slice(&r);
            } else {
                let beta = (rho / rho_old) * (alpha / omega);
                for i in 0..n {
                    p[i] = r[i] + beta * (p[i] - omega * v[i]);
                }
            }
            let p_hat: Vec<f64> = p.iter().zip(&inv_diag).map(|(a, d)| a * d).collect();
            v = apply(&p_hat);
            let denom = dot(&r_hat, &v);
            if denom.abs() < 1e-300 {
                return Err(NeutronicsError::Transport(
                    "BiCGSTAB alpha breakdown in diffusion solve".to_string(),
                ));
            }
            alpha = rho / denom;
            let s: Vec<f64> = r.iter().zip(&v).map(|(ri, vi)| ri - alpha * vi).collect();
            if dot(&s, &s).sqrt() / norm_b < tolerance {
                for i in 0..n {
                    x[i] += alpha * p_hat[i];
                }
                return Ok((x, iteration));
            }
            let s_hat: Vec<f64> = s.iter().zip(&inv_diag).map(|(a, d)| a * d).collect();
            let t = apply(&s_hat);
            let tt = dot(&t, &t);
            if tt.abs() < 1e-300 {
                return Err(NeutronicsError::Transport(
                    "BiCGSTAB omega breakdown in diffusion solve".to_string(),
                ));
            }
            omega = dot(&t, &s) / tt;
            for i in 0..n {
                x[i] += alpha * p_hat[i] + omega * s_hat[i];
            }
            for i in 0..n {
                r[i] = s[i] - omega * t[i];
            }
            if dot(&r, &r).sqrt() / norm_b < tolerance {
                return Ok((x, iteration));
            }
            if omega.abs() < 1e-300 {
                return Err(NeutronicsError::Transport(
                    "BiCGSTAB omega underflow in diffusion solve".to_string(),
                ));
            }
            rho_old = rho;
        }
        Err(NeutronicsError::Convergence(format!(
            "diffusion linear solve did not converge in {max_iterations} iterations"
        )))
    }

    /// Solve a fixed-source multi-group diffusion problem.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] for dimension mismatch or solver failure.
    pub fn solve_fixed_source(
        &self,
        source_per_volume: &[Vec<f64>],
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<DeterministicFlux> {
        let rhs = self.build_rhs(source_per_volume)?;
        let diag = self.diagonal_l();
        let (values, _) =
            self.solve_with(&rhs, |x| self.apply_l(x), &diag, tolerance, max_iterations)?;
        Ok(DeterministicFlux {
            values,
            groups: self.groups,
            cells: self.cells,
        })
    }

    /// Solve the multi-group eigenvalue problem by power iteration on
    /// $L^{-1}F$.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] if any linear solve fails or the initial
    /// flux is non-positive.
    pub fn solve_eigenvalue(
        &self,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<DeterministicEigenResult> {
        let n = self.cells * self.groups;
        let diag = self.diagonal_l();
        let mut flux = vec![1.0_f64; n];
        normalize(&mut flux);
        let mut k_old = 1.0;
        let mut residual = f64::INFINITY;
        let mut iterations = 0usize;
        let mut converged = false;
        for iteration in 1..=max_iterations {
            iterations = iteration;
            let source = self.apply_f(&flux);
            let (mut flux_new, _) = self.solve_with(
                &source,
                |x| self.apply_l(x),
                &diag,
                tolerance.min(1e-12),
                20_000,
            )?;
            normalize(&mut flux_new);
            let f_new = self.apply_f(&flux_new);
            let l_new = self.apply_l(&flux_new);
            let numerator = dot(&f_new, &flux_new);
            let denominator = dot(&l_new, &flux_new);
            if denominator.abs() < 1e-300 {
                return Err(NeutronicsError::Transport(
                    "zero L inner product in eigenvalue solver".to_string(),
                ));
            }
            let k_new = numerator / denominator;
            residual = (k_new - k_old).abs() / k_old.abs().max(1e-30);
            let flux_res = l2_diff(&flux_new, &flux);
            flux = flux_new;
            k_old = k_new;
            if residual < tolerance && flux_res < tolerance.max(1e-12) {
                converged = true;
                break;
            }
        }
        Ok(DeterministicEigenResult {
            k_eff: k_old,
            flux,
            groups: self.groups,
            cells: self.cells,
            iterations,
            residual,
            converged,
        })
    }

    /// Solve the adjoint eigenvalue problem $L^T\phi^\dagger = (1/k)F^T\phi^\dagger$.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] for solver failure.
    pub fn solve_adjoint(
        &self,
        forward: &DeterministicEigenResult,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<DeterministicAdjointResult> {
        if forward.groups != self.groups || forward.cells != self.cells {
            return Err(NeutronicsError::Config(
                "forward eigenvector dimensions do not match deterministic solver".to_string(),
            ));
        }
        let n = self.cells * self.groups;
        let diag_t = self.diagonal_l();
        let mut adjoint = forward.flux.clone();
        normalize(&mut adjoint);
        let mut k_old = forward.k_eff;
        let mut residual = f64::INFINITY;
        let mut iterations = 0usize;
        let mut converged = false;
        for iteration in 1..=max_iterations {
            iterations = iteration;
            let source = self.apply_f_transpose(&adjoint);
            let (mut adj_new, _) = self.solve_with(
                &source,
                |x| self.apply_l_transpose(x),
                &diag_t,
                tolerance.min(1e-12),
                20_000,
            )?;
            normalize(&mut adj_new);
            let f_new = self.apply_f(&adj_new);
            let l_new = self.apply_l(&adj_new);
            let numerator = dot(&f_new, &adj_new);
            let denominator = dot(&l_new, &adj_new);
            if denominator.abs() < 1e-300 {
                return Err(NeutronicsError::Transport(
                    "zero L inner product in adjoint solver".to_string(),
                ));
            }
            let k_new = numerator / denominator;
            residual = (k_new - k_old).abs() / k_old.abs().max(1e-30);
            let flux_res = l2_diff(&adj_new, &adjoint);
            adjoint = adj_new;
            k_old = k_new;
            if residual < tolerance && flux_res < tolerance.max(1e-12) {
                converged = true;
                break;
            }
            let _ = n;
        }
        Ok(DeterministicAdjointResult {
            k_eff: k_old,
            adjoint_flux: adjoint,
            iterations,
            residual,
            converged,
        })
    }

    /// Compute first-order GPT sensitivity maps using forward and adjoint flux.
    ///
    /// Diffusion coefficients are held fixed with respect to cross-section
    /// perturbations (standard frozen-D GPT convention).
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] for dimension mismatch or vanishing
    /// denominator.
    pub fn gpt_sensitivities(
        &self,
        forward: &DeterministicEigenResult,
        adjoint: &DeterministicAdjointResult,
    ) -> Result<SensitivityMaps> {
        let n = self.cells * self.groups;
        if forward.flux.len() != n || adjoint.adjoint_flux.len() != n {
            return Err(NeutronicsError::Config(
                "forward/adjoint flux length mismatch in GPT".to_string(),
            ));
        }
        let f_phi = self.apply_f(&forward.flux);
        let denominator = dot(&adjoint.adjoint_flux, &f_phi);
        if denominator.abs() < 1e-300 {
            return Err(NeutronicsError::Transport(
                "zero GPT normalization denominator".to_string(),
            ));
        }
        let k = forward.k_eff;
        let mut absorptions = vec![vec![0.0; self.cells]; self.groups];
        let mut nu_fissions = vec![vec![0.0; self.cells]; self.groups];
        let mut fractional_abs = vec![vec![0.0; self.cells]; self.groups];
        let mut fractional_nuf = vec![vec![0.0; self.cells]; self.groups];
        for cell in 0..self.cells {
            let volume = self.topology.cell_volumes[cell];
            let base = cell * self.groups;
            let mut chi_adjoint = 0.0;
            for group in 0..self.groups {
                chi_adjoint +=
                    self.xs.cell_xs[cell][group].chi * adjoint.adjoint_flux[base + group];
            }
            for group in 0..self.groups {
                let psi = adjoint.adjoint_flux[base + group];
                let phi = forward.flux[base + group];
                let d_abs = -(k * k) * psi * phi * volume / denominator;
                absorptions[group][cell] = d_abs;
                fractional_abs[group][cell] = d_abs * self.xs.cell_xs[cell][group].absorption;
                let d_nuf = k * volume * chi_adjoint * forward.flux[base + group] / denominator;
                nu_fissions[group][cell] = d_nuf;
                fractional_nuf[group][cell] = d_nuf * self.xs.cell_xs[cell][group].nu_fission;
            }
        }
        Ok(SensitivityMaps {
            absorption: absorptions,
            nu_fission: nu_fissions,
            fractional_absorption: fractional_abs,
            fractional_nu_fission: fractional_nuf,
        })
    }

    /// Export flux and optional adjoint flux fields into a `FieldRegistry`.
    ///
    /// Inserts `<prefix>_flux_g{g}` for every group and, if provided,
    /// `adjoint_flux_g{g}`; also a combined `neutron_flux` (sum over groups).
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] for dimension mismatch.
    pub fn export_fields(
        &self,
        forward: &DeterministicEigenResult,
        adjoint: Option<&DeterministicAdjointResult>,
        domain: &str,
        registry: &mut splinther_core::field::FieldRegistry,
    ) -> Result<()> {
        let groups = forward.flux_by_group();
        let mut total = vec![0.0; self.cells];
        for (g, values) in groups.iter().enumerate() {
            registry.insert(
                splinther_core::field::FieldKey::new(format!("flux_g{g}"), domain),
                splinther_core::field::FieldData::scalar("n/(cm^2 s)", values.clone()),
            );
            for cell in 0..self.cells {
                total[cell] += values[cell];
            }
        }
        registry.insert(
            splinther_core::field::FieldKey::new("neutron_flux", domain),
            splinther_core::field::FieldData::scalar("n/(cm^2 s)", total),
        );
        if let Some(adj) = adjoint {
            let mut total_adj = vec![0.0; self.cells];
            for group in 0..self.groups {
                let mut values = vec![0.0; self.cells];
                for cell in 0..self.cells {
                    values[cell] = adj.adjoint_flux[cell * self.groups + group];
                    total_adj[cell] += values[cell];
                }
                registry.insert(
                    splinther_core::field::FieldKey::new(format!("adjoint_flux_g{group}"), domain),
                    splinther_core::field::FieldData::scalar("adjoint", values),
                );
            }
            registry.insert(
                splinther_core::field::FieldKey::new("adjoint_flux", domain),
                splinther_core::field::FieldData::scalar("adjoint", total_adj),
            );
        }
        Ok(())
    }

    /// Convenience import helper matching schema boundary kinds.
    #[must_use]
    pub fn boundary_for_kind(kind: DiffusionBoundaryKind, groups: usize) -> DiffusionBoundary {
        match kind {
            DiffusionBoundaryKind::Vacuum => DiffusionBoundary::vacuum(groups),
            DiffusionBoundaryKind::Reflective => DiffusionBoundary::reflective(),
            DiffusionBoundaryKind::SlabX => DiffusionBoundary::slab_x(groups),
        }
    }

    /// Analytic two-group bare slab k-effective for a homogeneous slab with
    /// zero-flux boundaries and buckling $B^2 = (\pi/a)^2$ (continuum limit).
    ///
    /// Given group constants for thermal group 0 and fast group 1 with
    /// downscatter $\Sigma_{s,1\to 0}$, this evaluates the 2x2 generalized
    /// rank-one eigenproblem `k = f^T A^{-1} chi`.
    #[must_use]
    pub fn analytic_two_group_slab_k(xs: &[GroupXs], slab_thickness_cm: f64) -> f64 {
        if xs.len() != 2 || slab_thickness_cm <= 0.0 {
            return 0.0;
        }
        let buckling_sq = (std::f64::consts::PI / slab_thickness_cm).powi(2);
        // A[g][g'] = D_g B^2 delta + total_g delta - scatter_g[g'].
        let a00 = xs[0].diffusion * buckling_sq + xs[0].total - xs[0].scatter[0];
        let a01 = -xs[0].scatter[1];
        let a11 = xs[1].diffusion * buckling_sq + xs[1].total - xs[1].scatter[1];
        let a10 = -xs[1].scatter[0];
        let det = a00 * a11 - a01 * a10;
        if det.abs() < 1e-300 {
            return 0.0;
        }
        // A^{-1} chi for chi = [xs0.chi, xs1.chi].
        let inv_chi0 = (a11 * xs[0].chi - a01 * xs[1].chi) / det;
        let inv_chi1 = (-a10 * xs[0].chi + a00 * xs[1].chi) / det;
        xs[0].nu_fission * inv_chi0 + xs[1].nu_fission * inv_chi1
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn l2_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

fn normalize(values: &mut [f64]) {
    let sum: f64 = values.iter().map(|v| v.abs()).sum();
    if sum > 0.0 {
        for v in values {
            *v /= sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinther_geom::mesh::structured_hex_mesh;

    fn manufactured_group_xs(groups: usize, cell: usize, group: usize) -> GroupXs {
        let _ = cell;
        let absorption = 0.05 + 0.01 * group as f64;
        let nu_fission = if group == 1 { 0.12 } else { 0.0 };
        let mut xs = GroupXs::new(
            1.0,
            absorption,
            nu_fission,
            if group == 1 { 1.0 } else { 0.0 },
            vec![0.0; groups],
        )
        .unwrap_or_else(|e| panic!("{e}"));
        xs.diffusion = 1.0 + 0.2 * group as f64;
        xs
    }

    fn manufactured_flux(point: DVec3, group: usize) -> f64 {
        let pi = std::f64::consts::PI;
        let xm = point.x * 0.01;
        let ym = point.y * 0.01;
        let zm = point.z * 0.01;
        let amplitude = if group == 0 { 1.0 } else { 0.6 };
        amplitude * (pi * xm).sin() * (pi * ym).sin() * (pi * zm).sin()
    }

    fn manufactured_source(point: DVec3, group: usize, groups: usize) -> f64 {
        let pi = std::f64::consts::PI;
        let t = manufactured_flux(point, group);
        let xs = manufactured_group_xs(groups, 0, group);
        let lap_factor = 3.0 * pi * pi * t / 10_000.0;
        xs.diffusion * lap_factor + xs.total * t
    }

    #[test]
    fn two_group_3d_mms_second_order_convergence() {
        let groups = 2;
        let tolerance = 1e-12;
        let mut errors = Vec::new();
        for n in [4usize, 8, 16] {
            let mesh = structured_hex_mesh([0.0; 3], [100.0; 3], [n, n, n])
                .unwrap_or_else(|e| panic!("{e}"));
            let cells = n * n * n;
            let mut rows = Vec::with_capacity(cells);
            for cell in 0..cells {
                let mut row = Vec::with_capacity(groups);
                for g in 0..groups {
                    row.push(manufactured_group_xs(groups, cell, g));
                }
                rows.push(row);
            }
            let xs = MgxsLibrary::new(groups, rows).unwrap_or_else(|e| panic!("{e}"));
            let solver = DeterministicSolver::new(mesh, xs, DiffusionBoundary::vacuum(groups))
                .unwrap_or_else(|e| panic!("{e}"));
            let source: Vec<Vec<f64>> = solver
                .mesh()
                .cell_centroids
                .iter()
                .map(|c| {
                    let p = DVec3::from_array(*c);
                    (0..groups)
                        .map(|g| manufactured_source(p, g, groups))
                        .collect()
                })
                .collect();
            let flux = solver
                .solve_fixed_source(&source, tolerance, 20_000)
                .unwrap_or_else(|e| panic!("{e}"));
            let mut l2 = 0.0;
            for cell in 0..cells {
                let c = DVec3::from_array(solver.mesh().cell_centroids[cell]);
                let volume = solver.mesh().cell_volumes[cell];
                for g in 0..groups {
                    let exact = manufactured_flux(c, g);
                    let numeric = flux.values[cell * groups + g];
                    l2 += (numeric - exact).powi(2) * volume;
                }
            }
            errors.push(l2.sqrt());
        }
        let rate1 = (errors[0] / errors[1]).log2();
        let rate2 = (errors[1] / errors[2]).log2();
        assert!(
            rate1 > 1.85 && rate1 < 2.3 && rate2 > 1.85 && rate2 < 2.3,
            "errors {errors:?}, rates {rate1} {rate2}"
        );
    }

    fn two_group_slab_xs() -> Vec<GroupXs> {
        // Thermal group 0, fast group 1 with downscatter 1 -> 0.
        let mut thermal =
            GroupXs::new(1.0, 0.25, 0.18, 1.0, vec![0.0, 0.8]).unwrap_or_else(|e| panic!("{e}"));
        thermal.diffusion = 0.5;
        let mut fast =
            GroupXs::new(1.2, 0.08, 0.22, 0.0, vec![0.0, 0.0]).unwrap_or_else(|e| panic!("{e}"));
        fast.diffusion = 0.8;
        vec![thermal, fast]
    }

    fn slab_k_with_n(n: usize) -> f64 {
        let length = 10.0;
        let mesh = structured_hex_mesh([0.0, 0.0, 0.0], [length, 1.0, 1.0], [n, 1, 1])
            .unwrap_or_else(|e| panic!("{e}"));
        let xs_groups = two_group_slab_xs();
        let rows = (0..n).map(|_| xs_groups.clone()).collect();
        let lib = MgxsLibrary::new(2, rows).unwrap_or_else(|e| panic!("{e}"));
        let solver = DeterministicSolver::new(mesh, lib, DiffusionBoundary::slab_x(2))
            .unwrap_or_else(|e| panic!("{e}"));
        solver
            .solve_eigenvalue(1e-11, 200)
            .unwrap_or_else(|e| panic!("{e}"))
            .k_eff
    }

    #[test]
    fn two_group_bare_slab_matches_analytic() {
        let analytic = DeterministicSolver::analytic_two_group_slab_k(&two_group_slab_xs(), 10.0);
        let k100 = slab_k_with_n(100);
        let k200 = slab_k_with_n(200);
        // Richardson extrapolation removes leading O(h^2) discretization error.
        let extrapolated = (4.0 * k200 - k100) / 3.0;
        let relative = (extrapolated - analytic).abs() / analytic.abs();
        assert!(
            relative < 1e-6,
            "analytic {analytic}, k100 {k100}, k200 {k200}, extrapolated {extrapolated}, rel {relative}"
        );
    }

    fn small_problem() -> (DeterministicSolver, DeterministicEigenResult) {
        let mesh =
            structured_hex_mesh([0.0; 3], [10.0; 3], [2, 2, 2]).unwrap_or_else(|e| panic!("{e}"));
        let cells = 8;
        let mut rows = Vec::new();
        for _ in 0..cells {
            let mut thermal = GroupXs::new(1.0, 0.25, 0.18, 1.0, vec![0.0, 0.5])
                .unwrap_or_else(|e| panic!("{e}"));
            thermal.diffusion = 1.0;
            let mut fast = GroupXs::new(1.2, 0.08, 0.22, 0.0, vec![0.0, 0.0])
                .unwrap_or_else(|e| panic!("{e}"));
            fast.diffusion = 1.2;
            rows.push(vec![thermal, fast]);
        }
        let lib = MgxsLibrary::new(2, rows).unwrap_or_else(|e| panic!("{e}"));
        let solver = DeterministicSolver::new(mesh, lib, DiffusionBoundary::vacuum(2))
            .unwrap_or_else(|e| panic!("{e}"));
        let forward = solver
            .solve_eigenvalue(1e-12, 300)
            .unwrap_or_else(|e| panic!("{e}"));
        (solver, forward)
    }

    #[test]
    fn adjoint_identity_matches_forward_and_gpt_matches_finite_differences() {
        let (solver, forward) = small_problem();
        let adjoint = solver
            .solve_adjoint(&forward, 1e-13, 400)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(
            (forward.k_eff - adjoint.k_eff).abs() < 1e-8,
            "forward {} adjoint {}",
            forward.k_eff,
            adjoint.k_eff
        );
        let maps = solver
            .gpt_sensitivities(&forward, &adjoint)
            .unwrap_or_else(|e| panic!("{e}"));
        let base_xs = solver.xs().clone();
        // Build the pool of non-zero design variables (all cell/group
        // absorption and thermal nu-fission entries), shuffle deterministically,
        // and verify 20 central finite differences.
        let mut variables: Vec<(usize, usize, bool)> = Vec::new();
        for cell in 0..solver.cells() {
            for group in 0..solver.groups() {
                if base_xs.cell_xs[cell][group].absorption.abs() > 1e-10 {
                    variables.push((cell, group, false));
                }
                if base_xs.cell_xs[cell][group].nu_fission.abs() > 1e-10
                    && base_xs.cell_xs[cell][group].chi.abs() > 1e-12
                {
                    variables.push((cell, group, true));
                }
            }
        }
        let mut rng_state = 0x9E37_79B9_7F4A_7C15_u64;
        for i in (1..variables.len()).rev() {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = (rng_state as usize) % (i + 1);
            variables.swap(i, j);
        }
        let chosen: Vec<_> = variables.into_iter().take(20).collect();
        assert_eq!(chosen.len(), 20);
        let solve_k = |cell: usize, group: usize, is_nuf: bool, delta: f64| -> f64 {
            let mut rows = base_xs.cell_xs.clone();
            let mut xs0 = rows[cell][group].clone();
            if is_nuf {
                xs0.nu_fission += delta;
            } else {
                xs0.absorption += delta;
                xs0.total += delta;
            }
            rows[cell][group] = xs0;
            let lib = MgxsLibrary::new(solver.groups(), rows).unwrap_or_else(|e| panic!("{e}"));
            let s = DeterministicSolver::new(
                solver.mesh().as_ref().clone(),
                lib,
                solver.boundary().clone(),
            )
            .unwrap_or_else(|e| panic!("{e}"));
            let result = s
                .solve_eigenvalue(1e-13, 600)
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(result.converged, "eigenvalue solve did not converge");
            result.k_eff
        };
        let mut max_rel = 0.0_f64;
        for (cell, group, is_nuf) in chosen {
            let base = if is_nuf {
                base_xs.cell_xs[cell][group].nu_fission
            } else {
                base_xs.cell_xs[cell][group].absorption
            };
            let delta = 1.0e-4 * base.abs();
            let kp = solve_k(cell, group, is_nuf, delta);
            let km = solve_k(cell, group, is_nuf, -delta);
            let fd = (kp - km) / (2.0 * delta);
            let gpt = if is_nuf {
                maps.nu_fission[group][cell]
            } else {
                maps.absorption[group][cell]
            };
            let rel = (fd - gpt).abs() / fd.abs().max(1e-10);
            max_rel = max_rel.max(rel);
            assert!(
                rel < 1e-5,
                "cell {cell} group {group} nuf={is_nuf}: fd {fd:.12e} gpt {gpt:.12e} rel {rel:.3e}"
            );
        }
        assert!(max_rel < 1e-5);
    }

    #[test]
    fn exports_flux_and_adjoint_fields() {
        let (solver, forward) = small_problem();
        let adjoint = solver
            .solve_adjoint(&forward, 1e-12, 300)
            .unwrap_or_else(|e| panic!("{e}"));
        let mut registry = splinther_core::field::FieldRegistry::new();
        solver
            .export_fields(&forward, Some(&adjoint), "core_mesh", &mut registry)
            .unwrap_or_else(|e| panic!("{e}"));
        for name in [
            "flux_g0",
            "flux_g1",
            "neutron_flux",
            "adjoint_flux_g0",
            "adjoint_flux_g1",
        ] {
            assert!(
                registry
                    .get(&splinther_core::field::FieldKey::new(name, "core_mesh"))
                    .is_some(),
                "missing field {name}"
            );
        }
    }
}
