//! Live run telemetry panel fed by `crossbeam-channel`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use crossbeam_channel::{Receiver, Sender, unbounded};
use splinther_core::backend::CpuBackend;
use splinther_neutronics::{BatchTelemetry, Simulation, SimulationOverrides};

/// GUI-side telemetry history drained from a solver thread.
#[derive(Debug)]
pub struct TelemetryPanel {
    receiver: Receiver<BatchTelemetry>,
    history: Vec<BatchTelemetry>,
}

impl TelemetryPanel {
    /// Create a panel reading from `receiver`.
    #[must_use]
    pub fn new(receiver: Receiver<BatchTelemetry>) -> Self {
        Self {
            receiver,
            history: Vec::new(),
        }
    }

    /// Drain all available telemetry messages into history.
    pub fn drain(&mut self) -> usize {
        let mut received = 0;
        while let Ok(message) = self.receiver.try_recv() {
            self.history.push(message);
            received += 1;
        }
        received
    }

    /// Recorded history.
    #[must_use]
    pub fn history(&self) -> &[BatchTelemetry] {
        &self.history
    }

    /// Latest telemetry message, if any.
    #[must_use]
    pub fn latest(&self) -> Option<&BatchTelemetry> {
        self.history.last()
    }

    /// Per-batch `k_eff` plot points `(batch, k_eff)`.
    #[must_use]
    pub fn keff_points(&self) -> Vec<[f64; 2]> {
        self.history
            .iter()
            .map(|t| [f64::from(t.batch), t.k_eff])
            .collect()
    }

    /// Per-batch Shannon entropy plot points `(batch, entropy)`.
    #[must_use]
    pub fn entropy_points(&self) -> Vec<[f64; 2]> {
        self.history
            .iter()
            .map(|t| [f64::from(t.batch), t.shannon_entropy])
            .collect()
    }
}

/// Handle to a background solver thread streaming live telemetry.
#[derive(Debug)]
pub struct SolverHandle {
    /// Receiver for per-batch telemetry.
    pub receiver: Receiver<BatchTelemetry>,
    /// Cooperative cancellation flag.
    pub cancel: Arc<AtomicBool>,
    /// Whether the background solve has completed.
    pub finished: Arc<AtomicBool>,
    /// Last error message, if the solve failed.
    pub error: Arc<std::sync::Mutex<Option<String>>>,
    /// Join handle for clean shutdown.
    pub join: Option<JoinHandle<()>>,
}

impl SolverHandle {
    /// Request cancellation of the background solve.
    pub fn request_cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// Join the background thread if it has not been joined yet.
    pub fn join(&mut self) {
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

/// Spawn an eigenvalue solve on a background thread and stream telemetry.
#[must_use]
pub fn spawn_solver(simulation: Arc<Simulation>, overrides: SimulationOverrides) -> SolverHandle {
    let (sender, receiver): (Sender<BatchTelemetry>, Receiver<BatchTelemetry>) = unbounded();
    let cancel = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));
    let error = Arc::new(std::sync::Mutex::new(None));
    let cancel_thread = Arc::clone(&cancel);
    let finished_thread = Arc::clone(&finished);
    let error_thread = Arc::clone(&error);
    let join = std::thread::spawn(move || {
        let backend = CpuBackend::new();
        let observer = |telemetry: &BatchTelemetry| {
            if cancel_thread.load(Ordering::Relaxed) {
                return;
            }
            let _ = sender.send(telemetry.clone());
        };
        let result = simulation.run_eigenvalue_with_observer(overrides, &backend, Some(&observer));
        if let Err(err) = result
            && let Ok(mut slot) = error_thread.lock()
        {
            *slot = Some(err.to_string());
        }
        finished_thread.store(true, Ordering::Relaxed);
    });
    SolverHandle {
        receiver,
        cancel,
        finished,
        error,
        join: Some(join),
    }
}

/// Coupled Picard/Anderson convergence telemetry for Phase 2 residual plots.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualTelemetry {
    /// Coupling iteration index.
    pub iteration: usize,
    /// Relative L2 power-density residual.
    pub power_residual: f64,
    /// Absolute temperature residual in kelvin.
    pub temperature_residual: f64,
    /// k-effective if available from a deterministic/adjoint solve.
    pub k_eff: Option<f64>,
}

/// GUI panel accumulating coupled residual telemetry.
#[derive(Debug)]
pub struct ResidualPanel {
    receiver: Receiver<ResidualTelemetry>,
    history: Vec<ResidualTelemetry>,
}

impl ResidualPanel {
    /// Create a residual panel from a channel receiver.
    #[must_use]
    pub fn new(receiver: Receiver<ResidualTelemetry>) -> Self {
        Self {
            receiver,
            history: Vec::new(),
        }
    }

    /// Drain available residual messages.
    pub fn drain(&mut self) -> usize {
        let mut count = 0;
        while let Ok(message) = self.receiver.try_recv() {
            self.history.push(message);
            count += 1;
        }
        count
    }

    /// Residual history.
    #[must_use]
    pub fn history(&self) -> &[ResidualTelemetry] {
        &self.history
    }

    /// Log-scale plot points for power residual `(iteration, log10(residual))`.
    #[must_use]
    pub fn power_plot_points(&self) -> Vec<[f64; 2]> {
        self.history
            .iter()
            .map(|t| [t.iteration as f64, t.power_residual.max(1e-30).log10()])
            .collect()
    }

    /// Log-scale plot points for temperature residual `(iteration, log10(residual))`.
    #[must_use]
    pub fn temperature_plot_points(&self) -> Vec<[f64; 2]> {
        self.history
            .iter()
            .map(|t| {
                [
                    t.iteration as f64,
                    t.temperature_residual.max(1e-30).log10(),
                ]
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn telemetry(batch: u32, k: f64, entropy: f64) -> BatchTelemetry {
        BatchTelemetry {
            batch,
            k_eff: k,
            k_std: 0.001,
            shannon_entropy: entropy,
            particles_per_sec: 100.0,
            active: true,
        }
    }

    #[test]
    fn drains_live_channel_and_builds_plot_series() {
        let (tx, rx) = unbounded();
        let mut panel = TelemetryPanel::new(rx);
        assert!(panel.latest().is_none());
        tx.send(telemetry(0, 1.01, 2.0)).unwrap_or_default();
        tx.send(telemetry(1, 1.005, 1.8)).unwrap_or_default();
        tx.send(telemetry(2, 1.002, 1.5)).unwrap_or_default();
        assert_eq!(panel.drain(), 3);
        assert_eq!(panel.drain(), 0);
        assert_eq!(panel.history().len(), 3);
        let latest = panel.latest().unwrap_or_else(|| panic!("no latest"));
        assert_eq!(latest.batch, 2);
        assert!((latest.k_eff - 1.002).abs() < 1e-12);
        assert_eq!(
            panel.keff_points(),
            vec![[0.0, 1.01], [1.0, 1.005], [2.0, 1.002]]
        );
        assert_eq!(
            panel.entropy_points(),
            vec![[0.0, 2.0], [1.0, 1.8], [2.0, 1.5]]
        );
    }
    #[test]
    fn residual_channel_updates_log_plots() {
        let (tx, rx) = unbounded();
        let mut panel = ResidualPanel::new(rx);
        tx.send(ResidualTelemetry {
            iteration: 0,
            power_residual: 1e-1,
            temperature_residual: 5.0,
            k_eff: Some(1.01),
        })
        .unwrap_or_default();
        tx.send(ResidualTelemetry {
            iteration: 1,
            power_residual: 1e-4,
            temperature_residual: 0.02,
            k_eff: Some(1.001),
        })
        .unwrap_or_default();
        assert_eq!(panel.drain(), 2);
        let power = panel.power_plot_points();
        assert_eq!(power.len(), 2);
        assert!((power[1][1] - (-4.0)).abs() < 1e-12);
        let temp = panel.temperature_plot_points();
        assert!(temp[1][1] < temp[0][1]);
    }
}
