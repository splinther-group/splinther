//! 3D nonlinear solid heat conduction on unstructured meshes via cell-centred
//! Finite Volume Method (FVM):
//!
//! $$-\nabla \cdot (k_{\text{eff}}(T)\nabla T) = q'''(\mathbf{x}).$$
//!
//! The spatial operator uses harmonic-mean face conductivities and a
//! two-point flux with distance measured along the face normal (over-relaxed
//! orthogonal correction). Nonlinear $k(T)$ is resolved by Picard iteration
//! around a matrix-free preconditioned Conjugate Gradient linear solve.

use std::sync::Arc;

use glam::DVec3;
use splinther_data::GraphiteProperties;
use splinther_geom::mesh::Mesh;
use splinther_geom::topology::MeshTopology;

use crate::error::{Result, ThermoError};

/// Temperature-dependent conductivity model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConductivityModel {
    /// Constant `k` in W/(m K).
    Constant(f64),
    /// Nuclear graphite $k(T)$.
    Graphite(GraphiteProperties),
    /// Manufactured linear model $k(T) = k_0 (1 + \alpha T)$.
    Linear {
        /// Reference conductivity at `T = 0` in W/(m K).
        k0_w_m_k: f64,
        /// Linear temperature coefficient in 1/K.
        alpha_per_k: f64,
    },
}

impl ConductivityModel {
    /// Evaluate conductivity at temperature `temperature_k`.
    #[must_use]
    pub fn evaluate(&self, temperature_k: f64) -> f64 {
        match *self {
            Self::Constant(k) => k,
            Self::Graphite(props) => props.conductivity(temperature_k),
            Self::Linear {
                k0_w_m_k,
                alpha_per_k,
            } => (k0_w_m_k * (1.0 + alpha_per_k * temperature_k)).max(1e-6),
        }
    }

    /// Derivative $dk/dT$ for adjoint/linearization diagnostics.
    #[must_use]
    pub fn derivative(&self, _temperature_k: f64) -> f64 {
        match *self {
            Self::Constant(_) | Self::Graphite(_) => 0.0,
            Self::Linear {
                k0_w_m_k,
                alpha_per_k,
            } => k0_w_m_k * alpha_per_k,
        }
    }

    /// Whether the conductivity depends on temperature.
    #[must_use]
    pub fn is_nonlinear(&self) -> bool {
        !matches!(self, Self::Constant(_))
    }
}

/// Boundary condition applied to all outer boundary faces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThermalBoundary {
    /// Fixed boundary temperature in kelvin.
    Dirichlet(f64),
    /// Convective/Robin exchange with ambient temperature and heat transfer
    /// coefficient in W/(m^2 K).
    Convective {
        /// Ambient / coolant bulk temperature in kelvin.
        ambient_k: f64,
        /// Heat transfer coefficient in W/(m^2 K).
        h_w_m2_k: f64,
    },
    /// Zero outward heat flux (adiabatic).
    Adiabatic,
}

/// Linear solver and Picard controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalSolveOptions {
    /// Relative residual tolerance for CG.
    pub linear_tolerance: f64,
    /// Maximum CG iterations.
    pub max_linear_iterations: usize,
    /// Temperature update tolerance for Picard nonlinear iteration.
    pub nonlinear_tolerance: f64,
    /// Maximum Picard iterations.
    pub max_nonlinear_iterations: usize,
    /// Initial uniform temperature guess in kelvin.
    pub initial_temperature_k: f64,
}

impl Default for ThermalSolveOptions {
    fn default() -> Self {
        Self {
            linear_tolerance: 1e-12,
            max_linear_iterations: 4000,
            nonlinear_tolerance: 1e-10,
            max_nonlinear_iterations: 60,
            initial_temperature_k: 293.15,
        }
    }
}

/// Converged nonlinear conduction solution.
#[derive(Debug, Clone)]
pub struct ThermalSolution {
    /// Cell-centre temperatures in kelvin.
    pub temperatures_k: Vec<f64>,
    /// Cell conductivities evaluated at the converged temperatures.
    pub conductivities_w_m_k: Vec<f64>,
    /// Number of Picard iterations performed.
    pub picard_iterations: usize,
    /// Final maximum temperature update in kelvin.
    pub picard_residual: f64,
    /// Total integrated source power in watts.
    pub total_source_w: f64,
    /// Number of CG linear iterations accumulated.
    pub linear_iterations: usize,
}

/// Face conductance between two cells or cell and boundary.
#[derive(Debug, Clone, Copy)]
pub struct FaceLink {
    /// Owner cell index.
    pub owner: usize,
    /// Neighbour cell index, or `None` for boundary.
    pub neighbor: Option<usize>,
    /// Conductance `T_f` (W/K) for internal/Dirichlet faces or Robin
    /// coefficient `h A` for convective boundary faces.
    pub conductance: f64,
    /// Boundary RHS contribution (W) or ambient temperature term.
    pub rhs_term: f64,
}

/// Linearized conduction operator at frozen face conductivities.
#[derive(Debug, Clone)]
pub struct LinearThermalOperator {
    /// Number of cells.
    pub num_cells: usize,
    /// Internal and boundary face links.
    pub links: Vec<FaceLink>,
    /// Symmetric diagonal entries.
    pub diagonal: Vec<f64>,
    /// Cell volumes in cm^3.
    pub volumes: Vec<f64>,
}

impl LinearThermalOperator {
    /// Apply the symmetric stiffness matrix to a vector.
    #[must_use]
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.num_cells];
        for link in &self.links {
            if let Some(j) = link.neighbor {
                let flux = link.conductance * (x[link.owner] - x[j]);
                y[link.owner] += flux;
                y[j] -= flux;
            } else {
                let term = link.conductance * x[link.owner];
                y[link.owner] += term;
            }
        }
        y
    }

    /// Apply the transpose; identical to [`Self::apply`] for symmetric FVM
    /// diffusion.
    #[must_use]
    pub fn apply_transpose(&self, x: &[f64]) -> Vec<f64> {
        self.apply(x)
    }

    /// Solve $K x = b$ using Jacobi-preconditioned Conjugate Gradient.
    ///
    /// # Errors
    ///
    /// Returns an error if the matrix is singular or iteration budget is exhausted.
    pub fn solve_cg(
        &self,
        rhs: &[f64],
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<(Vec<f64>, usize)> {
        let n = self.num_cells;
        if rhs.len() != n {
            return Err(ThermoError::InvalidInput(
                "linear thermal RHS length does not match mesh".to_string(),
            ));
        }
        let inv_diag: Vec<f64> = self
            .diagonal
            .iter()
            .map(|&d| if d.abs() > 1e-30 { 1.0 / d } else { 0.0 })
            .collect();
        if inv_diag.iter().all(|&d| d == 0.0) {
            return Err(ThermoError::SingularSystem(
                "thermal operator has no constrained degrees of freedom; add Dirichlet or convective boundary"
                    .to_string(),
            ));
        }
        let mut x = vec![0.0; n];
        let mut r = rhs.to_vec();
        let norm_b = l2_norm(rhs).max(1e-30);
        if l2_norm(&r) / norm_b < tolerance {
            return Ok((x, 0));
        }
        let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(ri, di)| ri * di).collect();
        let mut p = z.clone();
        let mut rz = dot(&r, &z);
        for iteration in 1..=max_iterations {
            let ap = self.apply(&p);
            let pap = dot(&p, &ap);
            if pap.abs() < 1e-300 || !pap.is_finite() {
                return Err(ThermoError::SingularSystem(
                    "CG breakdown on thermal operator".to_string(),
                ));
            }
            let alpha = rz / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
            }
            let mut r_new = r.clone();
            for i in 0..n {
                r_new[i] -= alpha * ap[i];
            }
            let residual = l2_norm(&r_new) / norm_b;
            if residual < tolerance {
                return Ok((x, iteration));
            }
            r = r_new;
            for i in 0..n {
                z[i] = r[i] * inv_diag[i];
            }
            let rz_new = dot(&r, &z);
            let beta = rz_new / rz;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_new;
            if !rz.is_finite() {
                return Err(ThermoError::SingularSystem(
                    "CG preconditioned residual became non-finite".to_string(),
                ));
            }
            if iteration == max_iterations {
                return Err(ThermoError::Convergence(format!(
                    "CG did not converge in {max_iterations} iterations (residual {residual:.3e})"
                )));
            }
        }
        Ok((x, max_iterations))
    }
}

/// 3D cell-centred nonlinear solid heat conduction solver.
#[derive(Debug, Clone)]
pub struct SolidThermalSolver {
    mesh: Arc<Mesh>,
    topology: Arc<MeshTopology>,
    material: ConductivityModel,
    boundary: ThermalBoundary,
}

impl SolidThermalSolver {
    /// Construct a solver from a mesh, material model, and boundary condition.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoError`] if mesh topology extraction fails.
    pub fn new(mesh: Mesh, material: ConductivityModel, boundary: ThermalBoundary) -> Result<Self> {
        let topology = MeshTopology::from_mesh(&mesh)?;
        Ok(Self {
            mesh: Arc::new(mesh),
            topology: Arc::new(topology),
            material,
            boundary,
        })
    }

    /// Construct from already shared mesh/topology handles.
    #[must_use]
    pub fn from_shared(
        mesh: Arc<Mesh>,
        topology: Arc<MeshTopology>,
        material: ConductivityModel,
        boundary: ThermalBoundary,
    ) -> Self {
        Self {
            mesh,
            topology,
            material,
            boundary,
        }
    }

    /// Borrow the mesh.
    #[must_use]
    pub fn mesh(&self) -> &Arc<Mesh> {
        &self.mesh
    }

    /// Borrow the topology.
    #[must_use]
    pub fn topology(&self) -> &Arc<MeshTopology> {
        &self.topology
    }

    /// Material model.
    #[must_use]
    pub fn material(&self) -> ConductivityModel {
        self.material
    }

    /// Boundary condition.
    #[must_use]
    pub fn boundary(&self) -> ThermalBoundary {
        self.boundary
    }

    /// Build the linearized thermal operator for given cell conductivities.
    #[must_use]
    pub fn linear_operator(&self, conductivities: &[f64]) -> LinearThermalOperator {
        let n = self.topology.num_cells();
        let k = |cell: usize| conductivities.get(cell).copied().unwrap_or(1.0).max(1e-9);
        let mut links = Vec::new();
        let mut diagonal = vec![0.0; n];
        for face in &self.topology.faces {
            let owner = face.owner;
            if let Some(neighbor) = face.neighbor {
                let ci = self.topology.cell_centroids[owner];
                let cj = self.topology.cell_centroids[neighbor];
                let normal_dist = (cj - ci).dot(face.normal).abs().max(1e-12);
                let k_face = harmonic_mean(k(owner), k(neighbor));
                let conductance = k_face * face.area / normal_dist * 1.0e-2;
                links.push(FaceLink {
                    owner,
                    neighbor: Some(neighbor),
                    conductance,
                    rhs_term: 0.0,
                });
                diagonal[owner] += conductance;
                diagonal[neighbor] += conductance;
            } else {
                let ci = self.topology.cell_centroids[owner];
                let distance = (face.centroid - ci).dot(face.normal).abs().max(1e-12);
                match self.boundary {
                    ThermalBoundary::Dirichlet(value) => {
                        let conductance = k(owner) * face.area / distance * 1.0e-2;
                        links.push(FaceLink {
                            owner,
                            neighbor: None,
                            conductance,
                            rhs_term: conductance * value,
                        });
                        diagonal[owner] += conductance;
                    }
                    ThermalBoundary::Convective {
                        ambient_k,
                        h_w_m2_k,
                    } => {
                        let conductance = h_w_m2_k.max(0.0) * face.area * 1.0e-4;
                        if conductance > 0.0 {
                            links.push(FaceLink {
                                owner,
                                neighbor: None,
                                conductance,
                                rhs_term: conductance * ambient_k,
                            });
                            diagonal[owner] += conductance;
                        }
                    }
                    ThermalBoundary::Adiabatic => {}
                }
            }
        }
        LinearThermalOperator {
            num_cells: n,
            links,
            diagonal,
            volumes: self.topology.cell_volumes.clone(),
        }
    }

    /// Assemble the RHS from a volumetric heat source in W/m^3.
    ///
    /// Mesh volumes are stored in cm^3, so the source is multiplied by
    /// `1e-6` to convert to W per cell.
    #[must_use]
    pub fn assemble_rhs(&self, source_w_m3: &[f64], operator: &LinearThermalOperator) -> Vec<f64> {
        let mut rhs = vec![0.0; operator.num_cells];
        for (i, rhs_slot) in rhs.iter_mut().enumerate() {
            let volume_m3 = operator.volumes[i] * 1.0e-6;
            let q = source_w_m3.get(i).copied().unwrap_or(0.0);
            *rhs_slot += q * volume_m3;
        }
        for link in &operator.links {
            if link.neighbor.is_none() {
                rhs[link.owner] += link.rhs_term;
            }
        }
        rhs
    }

    /// Solve nonlinear steady conduction with Picard linearization.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoError`] for dimension mismatch, singular system, or
    /// non-convergence.
    pub fn solve(
        &self,
        source_w_m3: &[f64],
        initial_temperature: Option<&[f64]>,
        options: &ThermalSolveOptions,
    ) -> Result<ThermalSolution> {
        let n = self.topology.num_cells();
        if source_w_m3.len() != n {
            return Err(ThermoError::InvalidInput(format!(
                "source length {} does not match mesh cell count {n}",
                source_w_m3.len()
            )));
        }
        let mut temperature: Vec<f64> = match initial_temperature {
            Some(values) if values.len() == n => values.to_vec(),
            Some(_) => {
                return Err(ThermoError::InvalidInput(
                    "initial temperature length does not match mesh cells".to_string(),
                ));
            }
            None => vec![options.initial_temperature_k; n],
        };
        let mut total_linear_iterations = 0usize;
        let mut picard_residual = f64::INFINITY;
        let mut picard_iterations = 0usize;
        let max_iters = if self.material.is_nonlinear() {
            options.max_nonlinear_iterations
        } else {
            1
        };
        let mut conductivities = vec![0.0; n];
        for iteration in 0..max_iters {
            picard_iterations = iteration + 1;
            for i in 0..n {
                conductivities[i] = self.material.evaluate(temperature[i]);
            }
            let operator = self.linear_operator(&conductivities);
            let rhs = self.assemble_rhs(source_w_m3, &operator);
            let (new_temperature, linear_iters) = operator.solve_cg(
                &rhs,
                options.linear_tolerance,
                options.max_linear_iterations,
            )?;
            total_linear_iterations += linear_iters;
            let max_change = temperature
                .iter()
                .zip(&new_temperature)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let scale = new_temperature
                .iter()
                .map(|v| v.abs())
                .fold(1.0_f64, f64::max);
            temperature = new_temperature;
            picard_residual = max_change;
            if max_change <= options.nonlinear_tolerance * scale.max(1.0) {
                break;
            }
        }
        for i in 0..n {
            conductivities[i] = self.material.evaluate(temperature[i]);
        }
        let total_source_w: f64 = source_w_m3
            .iter()
            .zip(&self.topology.cell_volumes)
            .map(|(q, v)| q * v * 1.0e-6)
            .sum();
        Ok(ThermalSolution {
            temperatures_k: temperature,
            conductivities_w_m_k: conductivities,
            picard_iterations,
            picard_residual,
            total_source_w,
            linear_iterations: total_linear_iterations,
        })
    }

    /// Validate a solution by returning the max absolute conservation residual
    /// `|K(k(T)) T - b|` in watts.
    #[must_use]
    pub fn residual_norm(&self, solution: &ThermalSolution, source_w_m3: &[f64]) -> f64 {
        let operator = self.linear_operator(&solution.conductivities_w_m_k);
        let rhs = self.assemble_rhs(source_w_m3, &operator);
        let kt = operator.apply(&solution.temperatures_k);
        rhs.iter()
            .zip(&kt)
            .map(|(b, a)| (b - a).abs())
            .fold(0.0_f64, f64::max)
    }
}

fn harmonic_mean(a: f64, b: f64) -> f64 {
    if a <= 0.0 || b <= 0.0 {
        0.0
    } else {
        2.0 * a * b / (a + b)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn l2_norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Manufactured exact temperature for convergence verification on a
/// 100 cm (1 m) cube: $T = \sin(\pi x_m)\sin(\pi y_m)\sin(\pi z_m)$
/// where mesh coordinates are in centimetres and $x_m = x/100$.
#[must_use]
pub fn manufactured_temperature(point: DVec3) -> f64 {
    let pi = std::f64::consts::PI;
    let xm = point.x * 0.01;
    let ym = point.y * 0.01;
    let zm = point.z * 0.01;
    (pi * xm).sin() * (pi * ym).sin() * (pi * zm).sin()
}

/// Manufactured volumetric source in W/m^3 for
/// $-\nabla\cdot(k(T)\nabla T) = q$ with the above exact solution and
/// $k(T) = k_0(1 + \alpha T)$.
#[must_use]
pub fn manufactured_source(point: DVec3, k0: f64, alpha: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let xm = point.x * 0.01;
    let ym = point.y * 0.01;
    let zm = point.z * 0.01;
    let sx = (pi * xm).sin();
    let sy = (pi * ym).sin();
    let sz = (pi * zm).sin();
    let cx = (pi * xm).cos();
    let cy = (pi * ym).cos();
    let cz = (pi * zm).cos();
    let t = sx * sy * sz;
    let grad_sq = pi
        * pi
        * (cx * cx * sy * sy * sz * sz + sx * sx * cy * cy * sz * sz + sx * sx * sy * sy * cz * cz);
    let k = k0 * (1.0 + alpha * t);
    // Negative divergence of k grad T equals -k laplacian(T) - dk/dT * |grad T|^2.
    k * 3.0 * pi * pi * t - k0 * alpha * grad_sq
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinther_geom::mesh::structured_hex_mesh;

    fn l2_error_component(solver: &SolidThermalSolver, t: &[f64]) -> f64 {
        let topo = solver.topology();
        let mut sum = 0.0;
        for (i, c) in topo.cell_centroids.iter().enumerate() {
            let exact = manufactured_temperature(*c);
            sum += (t[i] - exact).powi(2) * topo.cell_volumes[i];
        }
        sum.sqrt()
    }

    #[test]
    fn nonlinear_mms_second_order_convergence() {
        let k0 = 2.0;
        let alpha = 0.05;
        let material = ConductivityModel::Linear {
            k0_w_m_k: k0,
            alpha_per_k: alpha,
        };
        let options = ThermalSolveOptions {
            linear_tolerance: 1e-13,
            max_linear_iterations: 5000,
            nonlinear_tolerance: 1e-11,
            max_nonlinear_iterations: 30,
            initial_temperature_k: 0.1,
        };
        let mut errors = Vec::new();
        for n in [4usize, 8, 16] {
            let mesh = structured_hex_mesh([0.0; 3], [100.0; 3], [n, n, n])
                .unwrap_or_else(|e| panic!("{e}"));
            let solver = SolidThermalSolver::new(mesh, material, ThermalBoundary::Dirichlet(0.0))
                .unwrap_or_else(|e| panic!("{e}"));
            let source: Vec<f64> = solver
                .topology()
                .cell_centroids
                .iter()
                .map(|c| manufactured_source(*c, k0, alpha))
                .collect();
            let solution = solver
                .solve(&source, None, &options)
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(
                solution.picard_residual < 1e-8,
                "picard {}",
                solution.picard_residual
            );
            errors.push(l2_error_component(&solver, &solution.temperatures_k));
        }
        let rate_1 = (errors[0] / errors[1]).log2();
        let rate_2 = (errors[1] / errors[2]).log2();
        assert!(
            rate_1 > 1.85 && rate_1 < 2.3,
            "errors {errors:?}, rates {rate_1} {rate_2}"
        );
        assert!(
            rate_2 > 1.85 && rate_2 < 2.3,
            "errors {errors:?}, rates {rate_1} {rate_2}"
        );
    }

    #[test]
    fn constant_conductivity_box_matches_analytical_sine_series() {
        // Constant-k 3D box with uniform volumetric source q and Dirichlet
        // boundary T = t_boundary on all six faces. The exact solution is the
        // odd sine series of the Poisson problem on [0,Lx]x[0,Ly]x[0,Lz].
        let lx = 0.1_f64;
        let ly = 1.0_f64;
        let lz = 1.0_f64;
        let k = 20.0_f64;
        let t_boundary = 300.0_f64;
        let q = 1.5e6_f64;
        let mesh = structured_hex_mesh(
            [0.0, 0.0, 0.0],
            [lx * 100.0, ly * 100.0, lz * 100.0],
            [40, 1, 1],
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let solver = SolidThermalSolver::new(
            mesh,
            ConductivityModel::Constant(k),
            ThermalBoundary::Dirichlet(t_boundary),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let source = vec![q; solver.topology().num_cells()];
        let solution = solver
            .solve(&source, None, &ThermalSolveOptions::default())
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(solution.picard_iterations, 1);
        assert!(solver.residual_norm(&solution, &source) < 1e-6);
        let pi = std::f64::consts::PI;
        let exact = |x: f64, y: f64, z: f64| -> f64 {
            let mut theta = 0.0;
            for m in (1_i32..200).step_by(2) {
                let mf = f64::from(m);
                for n in (1_i32..64).step_by(2) {
                    let nf = f64::from(n);
                    for p in (1_i32..64).step_by(2) {
                        let pf = f64::from(p);
                        let eigen = (mf / lx).powi(2) + (nf / ly).powi(2) + (pf / lz).powi(2);
                        theta += (mf * pi * x / lx).sin()
                            * (nf * pi * y / ly).sin()
                            * (pf * pi * z / lz).sin()
                            * 64.0
                            / (pi.powi(5) * mf * nf * pf * eigen);
                    }
                }
            }
            t_boundary + q / k * theta
        };
        let topo = solver.topology();
        let mut max_err = 0.0_f64;
        let mut max_temp = 0.0_f64;
        for (i, centroid) in topo.cell_centroids.iter().enumerate() {
            let exact_t = exact(centroid.x * 0.01, centroid.y * 0.01, centroid.z * 0.01);
            let err = (solution.temperatures_k[i] - exact_t).abs();
            max_err = max_err.max(err);
            max_temp = max_temp.max(exact_t - t_boundary);
        }
        assert!(
            max_temp > 0.2 && max_err / max_temp < 1.0e-2,
            "max_err {max_err} max_temp {max_temp}"
        );
    }

    #[test]
    fn high_aspect_ratio_mesh_solves_stably() {
        let mesh = structured_hex_mesh([0.0, 0.0, 0.0], [0.02, 0.02, 1.0], [1, 1, 50])
            .unwrap_or_else(|e| panic!("{e}"));
        let solver = SolidThermalSolver::new(
            mesh,
            ConductivityModel::Graphite(GraphiteProperties::default()),
            ThermalBoundary::Convective {
                ambient_k: 600.0,
                h_w_m2_k: 2000.0,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let source = vec![1.0e6; solver.topology().num_cells()];
        let solution = solver
            .solve(&source, None, &ThermalSolveOptions::default())
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(
            solution
                .temperatures_k
                .iter()
                .all(|t| t.is_finite() && *t > 500.0)
        );
        assert!(solution.temperatures_k.iter().all(|t| *t < 1200.0));
    }
}
