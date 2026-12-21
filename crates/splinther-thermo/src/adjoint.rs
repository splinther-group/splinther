//! Discrete thermal adjoint solver for first-order gradient-based design.

use std::sync::Arc;

use splinther_data::GraphiteProperties;
use splinther_geom::mesh::Mesh;
use splinther_geom::topology::MeshTopology;

use crate::error::{Result, ThermoError};
use crate::solid_fvm::{
    ConductivityModel, LinearThermalOperator, SolidThermalSolver, ThermalBoundary, ThermalSolution,
    ThermalSolveOptions,
};

/// Objective functional for thermal design: smooth p-norm approximation to
/// peak temperature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmoothPeakTemperatureObjective {
    /// P-norm exponent (> 1; larger values approximate max more closely).
    pub p: f64,
}

impl SmoothPeakTemperatureObjective {
    /// Evaluate objective and its gradient with respect to cell temperatures.
    ///
    /// $$J(T) = \left(\sum_i T_i^p V_i\right)^{1/p}, \qquad
    /// \frac{\partial J}{\partial T_i} = J^{1-p} T_i^{p-1} V_i.$$
    #[must_use]
    pub fn value_and_gradient(&self, temperatures: &[f64], volumes_cm3: &[f64]) -> (f64, Vec<f64>) {
        let p = self.p.max(1.01);
        let mut sum = 0.0;
        for (t, v) in temperatures.iter().zip(volumes_cm3) {
            sum += t.max(0.0).powf(p) * v;
        }
        let value = sum.powf(1.0 / p);
        let mut gradient = Vec::with_capacity(temperatures.len());
        for (t, v) in temperatures.iter().zip(volumes_cm3) {
            let term = if value > 0.0 {
                value.powf(1.0 - p) * t.max(0.0).powf(p - 1.0) * v
            } else {
                0.0
            };
            gradient.push(term);
        }
        (value, gradient)
    }
}

/// Result of a discrete thermal adjoint solve.
#[derive(Debug, Clone)]
pub struct ThermalAdjointSolution {
    /// Adjoint variable at cell centres.
    pub adjoint: Vec<f64>,
    /// Objective value.
    pub objective: f64,
    /// Objective gradient with respect to cell temperature.
    pub temperature_gradient: Vec<f64>,
    /// Sensitivity $\partial J / \partial q'''_i$ in W/(m^3) inverse scaled
    /// to SI source units (per W/m^3).
    pub source_sensitivity: Vec<f64>,
    /// Linearized operator at the forward solution.
    pub operator_diagonal: Vec<f64>,
}

/// Solve the discrete thermal adjoint for a converged forward solution.
///
/// For the linearized equation $K \delta T = V_{m^3} \delta q'''$ and objective
/// $J(T)$, the adjoint equation $K^T \lambda = -\partial J/\partial T$ gives
/// $\partial J/\partial q'''_i = -\lambda_i V_{m^3,i}$ (since
/// $K^T$ is symmetric for FVM diffusion).
///
/// # Errors
///
/// Returns [`ThermoError`] if the forward solution/mesh dimensions mismatch or
/// the adjoint linear solve fails.
#[allow(clippy::too_many_arguments)]
pub fn solve_thermal_adjoint(
    mesh: Arc<Mesh>,
    topology: Arc<MeshTopology>,
    material: ConductivityModel,
    boundary: ThermalBoundary,
    forward: &ThermalSolution,
    source_w_m3: &[f64],
    objective: SmoothPeakTemperatureObjective,
    options: &ThermalSolveOptions,
) -> Result<ThermalAdjointSolution> {
    let solver = SolidThermalSolver::from_shared(mesh, topology, material, boundary);
    let n = solver.topology().num_cells();
    if forward.temperatures_k.len() != n || source_w_m3.len() != n {
        return Err(ThermoError::InvalidInput(
            "forward thermal solution dimensions do not match mesh".to_string(),
        ));
    }
    let operator: LinearThermalOperator = solver.linear_operator(&forward.conductivities_w_m_k);
    let (objective_value, grad_t) =
        objective.value_and_gradient(&forward.temperatures_k, &solver.topology().cell_volumes);
    // K^T lambda = -grad J; for symmetric K this is K lambda = -grad J.
    let rhs: Vec<f64> = grad_t.iter().map(|g| -g).collect();
    let (adjoint, _) = operator.solve_cg(
        &rhs,
        options.linear_tolerance,
        options.max_linear_iterations,
    )?;
    let mut source_sensitivity = vec![0.0; n];
    for i in 0..n {
        let volume_m3 = solver.topology().cell_volumes[i] * 1.0e-6;
        source_sensitivity[i] = -adjoint[i] * volume_m3;
    }
    Ok(ThermalAdjointSolution {
        adjoint,
        objective: objective_value,
        temperature_gradient: grad_t,
        source_sensitivity,
        operator_diagonal: operator.diagonal,
    })
}

/// Convenience helper using default graphite properties and a steady result.
///
/// # Errors
///
/// Returns [`ThermoError`] for solver failures.
pub fn thermal_adjoint_for_solution(
    solver: &SolidThermalSolver,
    forward: &ThermalSolution,
    source_w_m3: &[f64],
    p_norm: f64,
    options: &ThermalSolveOptions,
) -> Result<ThermalAdjointSolution> {
    solve_thermal_adjoint(
        Arc::clone(solver.mesh()),
        Arc::clone(solver.topology()),
        solver.material(),
        solver.boundary(),
        forward,
        source_w_m3,
        SmoothPeakTemperatureObjective { p: p_norm },
        options,
    )
}

/// Helper constructing default graphite material model (for CLI/GUI defaults).
#[must_use]
pub fn default_graphite_conductivity() -> ConductivityModel {
    ConductivityModel::Graphite(GraphiteProperties::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinther_geom::mesh::structured_hex_mesh;

    #[test]
    fn thermal_adjoint_gradient_matches_finite_differences_20_cells() {
        let mesh =
            structured_hex_mesh([0.0; 3], [100.0; 3], [3, 3, 3]).unwrap_or_else(|e| panic!("{e}"));
        let solver = SolidThermalSolver::new(
            mesh,
            ConductivityModel::Constant(20.0),
            ThermalBoundary::Dirichlet(300.0),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let n = solver.topology().num_cells();
        let base_source: Vec<f64> = (0..n).map(|i| 2.0e5 + 1.0e4 * (i as f64)).collect();
        let options = ThermalSolveOptions {
            linear_tolerance: 1e-13,
            max_linear_iterations: 4000,
            ..ThermalSolveOptions::default()
        };
        let forward = solver
            .solve(&base_source, None, &options)
            .unwrap_or_else(|e| panic!("{e}"));
        let objective = SmoothPeakTemperatureObjective { p: 6.0 };
        let adjoint = solve_thermal_adjoint(
            Arc::clone(solver.mesh()),
            Arc::clone(solver.topology()),
            solver.material(),
            solver.boundary(),
            &forward,
            &base_source,
            objective,
            &options,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let base_j = objective
            .value_and_gradient(&forward.temperatures_k, &solver.topology().cell_volumes)
            .0;
        let delta = 10.0; // W/m^3 perturbation
        let mut checked = 0usize;
        for cell in (0..n).step_by((n / 20).max(1)).take(20) {
            let mut plus = base_source.clone();
            let mut minus = base_source.clone();
            plus[cell] += delta;
            minus[cell] -= delta;
            let tp = solver
                .solve(&plus, Some(&forward.temperatures_k), &options)
                .unwrap_or_else(|e| panic!("{e}"));
            let tm = solver
                .solve(&minus, Some(&forward.temperatures_k), &options)
                .unwrap_or_else(|e| panic!("{e}"));
            let jp = objective
                .value_and_gradient(&tp.temperatures_k, &solver.topology().cell_volumes)
                .0;
            let jm = objective
                .value_and_gradient(&tm.temperatures_k, &solver.topology().cell_volumes)
                .0;
            let fd = (jp - jm) / (2.0 * delta);
            let analytic = adjoint.source_sensitivity[cell];
            let relative = (analytic - fd).abs() / fd.abs().max(1e-12);
            assert!(
                relative < 1e-6,
                "cell {cell}: analytic {analytic} fd {fd} rel {relative}"
            );
            checked += 1;
        }
        assert!(checked >= 20);
        assert!((base_j - adjoint.objective).abs() < 1e-12);
    }
}
