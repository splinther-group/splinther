//! `PhysicsModule` adapter for standalone or coupled thermal-hydraulics solves.

use std::sync::Arc;

use splinther_core::backend::ComputeBackend;
use splinther_core::error::CoreError;
use splinther_core::field::{FieldData, FieldKey, FieldRegistry};
use splinther_core::module::{PhysicsModule, StepMetrics};
use splinther_data::GraphiteProperties;

use crate::error::Result;
use crate::solid_fvm::{
    ConductivityModel, SolidThermalSolver, ThermalBoundary, ThermalSolution, ThermalSolveOptions,
};

/// Configuration for [`ThermoModule`].
#[derive(Debug, Clone)]
pub struct ThermoModuleConfig {
    /// Solid material conductivity model.
    pub conductivity: ConductivityModel,
    /// Convective boundary condition (coolant interface).
    pub boundary: ThermalBoundary,
    /// Solver tolerances.
    pub options: ThermalSolveOptions,
    /// Optional coolant-channel outlet temperature field value.
    pub coolant_outlet_k: Option<f64>,
}

impl Default for ThermoModuleConfig {
    fn default() -> Self {
        Self {
            conductivity: ConductivityModel::Graphite(GraphiteProperties::default()),
            boundary: ThermalBoundary::Convective {
                ambient_k: 700.0,
                h_w_m2_k: 2000.0,
            },
            options: ThermalSolveOptions::default(),
            coolant_outlet_k: None,
        }
    }
}

/// Physics module solving 3D solid conduction from `power_density`.
#[derive(Debug, Clone)]
pub struct ThermoModule {
    config: ThermoModuleConfig,
    solver: SolidThermalSolver,
    last_solution: Option<ThermalSolution>,
}

impl ThermoModule {
    /// Construct a thermal module from an unstructured mesh.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ThermoError`] for mesh topology or solver setup errors.
    pub fn new(mesh: splinther_geom::mesh::Mesh, config: ThermoModuleConfig) -> Result<Self> {
        let solver = SolidThermalSolver::new(mesh, config.conductivity, config.boundary)?;
        Ok(Self {
            config,
            solver,
            last_solution: None,
        })
    }

    /// Borrow the underlying solid solver.
    #[must_use]
    pub fn solver(&self) -> &SolidThermalSolver {
        &self.solver
    }

    /// Latest converged thermal solution.
    #[must_use]
    pub fn last_solution(&self) -> Option<&ThermalSolution> {
        self.last_solution.as_ref()
    }
}

impl PhysicsModule for ThermoModule {
    fn name(&self) -> &'static str {
        "thermo-solid-fvm"
    }

    fn required_inputs(&self) -> Vec<FieldKey> {
        vec![FieldKey::new("power_density", "core_mesh")]
    }

    fn provided_outputs(&self) -> Vec<FieldKey> {
        vec![
            FieldKey::new("solid_temp", "core_mesh"),
            FieldKey::new("coolant_temp", "core_mesh"),
        ]
    }

    fn initialize(&mut self, _registry: &mut FieldRegistry) -> std::result::Result<(), CoreError> {
        Ok(())
    }

    fn step(
        &mut self,
        _dt_sec: Option<f64>,
        registry: &mut FieldRegistry,
        _backend: &dyn ComputeBackend,
    ) -> std::result::Result<StepMetrics, CoreError> {
        let source_key = registry
            .iter()
            .find(|(key, _)| key.name == "power_density")
            .map(|(key, _)| key.clone())
            .ok_or_else(|| {
                CoreError::FieldNotFound("power_density (required by thermo)".to_string())
            })?;
        let source = registry
            .get(&source_key)
            .ok_or_else(|| CoreError::FieldNotFound("power_density".to_string()))?
            .values
            .clone();
        let solution = self
            .solver
            .solve(&source, None, &self.config.options)
            .map_err(|err| CoreError::Unsupported(format!("thermal solve failed: {err}")))?;
        let n = solution.temperatures_k.len();
        let domain = source_key.domain.clone();
        // Average solid temperature approximation for coolant bulk temperature
        // (standalone module mode before detailed channel coupling).
        let coolant_temp = self.config.coolant_outlet_k.unwrap_or_else(|| {
            if n == 0 {
                0.0
            } else {
                solution.temperatures_k.iter().sum::<f64>() / n as f64 - 40.0
            }
        });
        registry.insert(
            FieldKey::new("solid_temp", domain.clone()),
            FieldData::scalar("K", solution.temperatures_k.clone()),
        );
        registry.insert(
            FieldKey::new("coolant_temp", domain),
            FieldData::scalar("K", vec![coolant_temp; n]),
        );
        let metrics = StepMetrics::new(
            solution.picard_iterations as u32,
            solution.picard_residual,
            solution.picard_residual < 1e-6,
            0.0,
        );
        self.last_solution = Some(solution);
        Ok(metrics)
    }
}

/// Convenience constructor for a default graphite thermo module.
///
/// # Errors
///
/// Returns an error if the mesh topology cannot be built.
pub fn default_thermo_module(mesh: splinther_geom::mesh::Mesh) -> Result<ThermoModule> {
    ThermoModule::new(mesh, ThermoModuleConfig::default())
}

/// Shared mesh helper used by tests and GUI previews.
#[must_use]
pub fn graphitize_conductivity(packing_fraction: f64) -> ConductivityModel {
    let k_m = GraphiteProperties::default().conductivity(900.0);
    let k_p = 15.0;
    let k_eff = splinther_data::compact_effective_conductivity(k_m, k_p, packing_fraction);
    ConductivityModel::Constant(k_eff)
}

#[allow(dead_code)]
fn _shared_mesh_type_hint(_: &Arc<splinther_geom::mesh::Mesh>) {}
