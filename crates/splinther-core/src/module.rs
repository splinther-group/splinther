//! Physics module lifecycle trait implemented by all future solver crates.

use crate::backend::ComputeBackend;
use crate::error::CoreError;
use crate::field::{FieldKey, FieldRegistry};

/// Metrics returned by a single [`PhysicsModule::step`] invocation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepMetrics {
    /// Number of inner iterations performed (e.g. Picard or eigenvalue iterations).
    pub iterations: u32,
    /// Final residual norm or convergence metric.
    pub residual: f64,
    /// Whether the module reached its internal convergence criterion.
    pub converged: bool,
    /// Wall-clock time spent in this step, in seconds.
    pub wall_time_sec: f64,
}

impl StepMetrics {
    /// Construct step metrics.
    #[must_use]
    pub const fn new(iterations: u32, residual: f64, converged: bool, wall_time_sec: f64) -> Self {
        Self {
            iterations,
            residual,
            converged,
            wall_time_sec,
        }
    }
}

/// Lifecycle contract implemented by every physics module (neutronics,
/// thermal-hydraulics, fuel, mechanics, ...).
///
/// Modules must not depend on each other; all coupling happens through the
/// [`FieldRegistry`] and orchestrators built on this trait.
pub trait PhysicsModule: Send + Sync {
    /// Module name (e.g. `"neutronics-mc"`, `"thermo-porous"`).
    fn name(&self) -> &str;

    /// Fields consumed by this solver.
    fn required_inputs(&self) -> Vec<FieldKey>;

    /// Fields produced by this solver.
    fn provided_outputs(&self) -> Vec<FieldKey>;

    /// Initialize internal data structures before the first solve.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] when required inputs are missing or initialization fails.
    fn initialize(&mut self, registry: &mut FieldRegistry) -> Result<(), CoreError>;

    /// Advance a steady-state (`dt = None`) or transient (`dt = Some(seconds)`)
    /// solve by one coupling step.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] when the solve cannot proceed.
    fn step(
        &mut self,
        dt_sec: Option<f64>,
        registry: &mut FieldRegistry,
        backend: &dyn ComputeBackend,
    ) -> Result<StepMetrics, CoreError>;
}

/// HDF5 checkpoint/restart contract implemented by physics modules and
/// transient state containers.
pub trait Checkpointable {
    /// Serialize internal state into an HDF5 group.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] on HDF5 or shape failures.
    fn save_state(&self, group: &hdf5_metno::Group) -> Result<(), CoreError>;

    /// Restore internal state from an HDF5 group.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] on HDF5 or shape failures.
    fn load_state(&mut self, group: &hdf5_metno::Group) -> Result<(), CoreError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::FieldData;

    struct DummyModule {
        initialized: bool,
    }

    impl PhysicsModule for DummyModule {
        fn name(&self) -> &'static str {
            "dummy"
        }

        fn required_inputs(&self) -> Vec<FieldKey> {
            Vec::new()
        }

        fn provided_outputs(&self) -> Vec<FieldKey> {
            vec![FieldKey::new("answer", "dummy")]
        }

        fn initialize(&mut self, _registry: &mut FieldRegistry) -> Result<(), CoreError> {
            self.initialized = true;
            Ok(())
        }

        fn step(
            &mut self,
            _dt_sec: Option<f64>,
            registry: &mut FieldRegistry,
            _backend: &dyn ComputeBackend,
        ) -> Result<StepMetrics, CoreError> {
            let key = FieldKey::new("answer", "dummy");
            registry.insert(key, FieldData::scalar("1", vec![42.0]));
            Ok(StepMetrics::new(1, 0.0, true, 0.0))
        }
    }

    #[test]
    fn dummy_module_lifecycle() {
        let mut module = DummyModule { initialized: false };
        let mut registry = FieldRegistry::new();
        let backend = crate::backend::CpuBackend::new();
        module.initialize(&mut registry).ok();
        assert!(module.initialized);
        let metrics = module.step(None, &mut registry, &backend);
        assert!(matches!(metrics, Ok(m) if m.converged));
        assert_eq!(module.provided_outputs().len(), 1);
    }
}
