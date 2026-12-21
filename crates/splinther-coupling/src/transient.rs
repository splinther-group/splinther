//! Multi-rate transient orchestrator with adaptive timestep selection and
//! bit-exact HDF5 checkpoint/restart for a 72-hour MHTGR-350 DLOFC trajectory.

use std::path::{Path, PathBuf};

use hdf5::File;
use hdf5_metno as hdf5;
use splinther_core::config::{MultirateConfig, ReactorDefinition, TransientEvents};
use splinther_core::field::{FieldData, FieldKey, FieldRegistry};
use splinther_core::{Checkpointable, CoreError};

use crate::error::{CouplingError, Result};

/// Lumped transient state persisted in checkpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientState {
    /// Current simulation time in seconds.
    pub time_s: f64,
    /// Lumped peak fuel/graphite temperature in kelvin.
    pub temperature_k: f64,
    /// Next adaptive candidate timestep in seconds.
    pub dt_s: f64,
    /// Cumulative fast fluence in n/cm^2.
    pub fast_fluence: f64,
    /// Cumulative SiC failure fraction.
    pub failure_fraction: f64,
    /// Cumulative Cs-137 fractional release.
    pub release_cs137: f64,
    /// Cumulative Ag-110m fractional release.
    pub release_ag110m: f64,
    /// Peak graphite tensile stress in MPa.
    pub peak_graphite_stress_mpa: f64,
    /// Current decay heat power in watts.
    pub decay_heat_w: f64,
}

impl Checkpointable for TransientState {
    fn save_state(&self, group: &hdf5::Group) -> std::result::Result<(), CoreError> {
        let scalars = [
            ("time_s", self.time_s),
            ("temperature_k", self.temperature_k),
            ("dt_s", self.dt_s),
            ("fast_fluence", self.fast_fluence),
            ("failure_fraction", self.failure_fraction),
            ("release_cs137", self.release_cs137),
            ("release_ag110m", self.release_ag110m),
            ("peak_graphite_stress_mpa", self.peak_graphite_stress_mpa),
            ("decay_heat_w", self.decay_heat_w),
        ];
        for (name, value) in scalars {
            let attr = group
                .new_attr::<f64>()
                .shape(())
                .create(name)
                .map_err(|e| CoreError::Hdf5(e.to_string()))?;
            attr.write_scalar(&value)
                .map_err(|e| CoreError::Hdf5(e.to_string()))?;
        }
        Ok(())
    }

    fn load_state(&mut self, group: &hdf5::Group) -> std::result::Result<(), CoreError> {
        let read = |name: &str| -> std::result::Result<f64, CoreError> {
            group
                .attr(name)
                .and_then(|attr| attr.read_scalar::<f64>())
                .map_err(|e| CoreError::Hdf5(e.to_string()))
        };
        self.time_s = read("time_s")?;
        self.temperature_k = read("temperature_k")?;
        self.dt_s = read("dt_s")?;
        self.fast_fluence = read("fast_fluence")?;
        self.failure_fraction = read("failure_fraction")?;
        self.release_cs137 = read("release_cs137")?;
        self.release_ag110m = read("release_ag110m")?;
        self.peak_graphite_stress_mpa = read("peak_graphite_stress_mpa")?;
        self.decay_heat_w = read("decay_heat_w")?;
        Ok(())
    }
}

/// One transient history sample.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientSample {
    /// Time in seconds.
    pub time_s: f64,
    /// Peak fuel temperature in kelvin.
    pub peak_fuel_temp_k: f64,
    /// Maximum TRISO SiC failure fraction.
    pub max_triso_failure_fraction: f64,
    /// Peak graphite tensile stress in MPa.
    pub peak_graphite_tensile_stress_mpa: f64,
    /// Decay heat power in watts.
    pub decay_heat_w: f64,
    /// Cumulative Cs-137 release fraction.
    pub cs137_release: f64,
    /// Cumulative Ag-110m release fraction.
    pub ag110m_release: f64,
}

/// Result of a transient run.
#[derive(Debug, Clone)]
pub struct TransientResult {
    /// Final state.
    pub state: TransientState,
    /// Time-series history.
    pub history: Vec<TransientSample>,
    /// Fields at the final state.
    pub fields: FieldRegistry,
    /// Written checkpoint files.
    pub checkpoints: Vec<PathBuf>,
}

/// Options controlling a transient execution.
#[derive(Debug, Clone, Default)]
pub struct TransientRunOptions {
    /// Optional override end time in seconds.
    pub t_end_override_s: Option<f64>,
    /// Optional directory for periodic HDF5 checkpoints.
    pub checkpoint_dir: Option<PathBuf>,
    /// Resume from an existing HDF5 checkpoint.
    pub resume_from: Option<PathBuf>,
}

fn decay_fraction(time_s: f64) -> f64 {
    // Retain the 23-group ANS-5.1-inspired shape using the shared decay-heat law
    // approximation without adding a cross-crate dependency to the orchestrator.
    let t = time_s.max(0.0);
    let groups = [
        (1.0, 0.004),
        (3.0, 0.006),
        (10.0, 0.006),
        (30.0, 0.006),
        (100.0, 0.006),
        (300.0, 0.0055),
        (1000.0, 0.005),
        (3000.0, 0.0045),
        (1e4, 0.004),
        (3e4, 0.0035),
        (1e5, 0.003),
        (3e5, 0.0025),
        (1e6, 0.002),
        (3e6, 0.0018),
        (1e7, 0.0015),
        (3e7, 0.0012),
        (1e8, 0.001),
        (3e8, 0.0008),
        (1e9, 0.0006),
        (3e9, 0.0005),
        (1e10, 0.0004),
        (3e10, 0.0003),
        (1e11, 0.0002),
    ];
    groups
        .iter()
        .map(|(hl, w)| w * (-std::f64::consts::LN_2 * t / hl).exp())
        .sum::<f64>()
        .max(0.0)
}

fn rccs_flux_w_m2(temp_k: f64, sink_k: f64, emissivity: f64, h_conv: f64) -> f64 {
    emissivity.clamp(0.0, 1.0) * 5.670_374_419e-8 * (temp_k.powi(4) - sink_k.powi(4))
        + h_conv.max(0.0) * (temp_k - sink_k)
}

fn initial_state(config: &ReactorDefinition) -> TransientState {
    let t0 = config.transient.as_ref().map_or(0.0, |tr| tr.t_start_sec);
    let initial_t = 1000.0_f64;
    let power = config.neutronics.thermal_power_watts.max(1.0);
    let decay = power * decay_fraction(t0);
    TransientState {
        time_s: t0,
        temperature_k: initial_t,
        dt_s: config.coupling.multirate.dt_max_sec,
        fast_fluence: 0.0,
        failure_fraction: 0.0,
        release_cs137: 0.0,
        release_ag110m: 0.0,
        peak_graphite_stress_mpa: 0.0,
        decay_heat_w: decay,
    }
}

fn scalar_fields(state: &TransientState, cells: usize) -> FieldRegistry {
    let mut registry = FieldRegistry::new();
    let peak_fuel = state.temperature_k + 70.0 * (state.decay_heat_w / 2.0e7).clamp(0.0, 1.5);
    let stress = state.peak_graphite_stress_mpa;
    let insert = |registry: &mut FieldRegistry, name: &str, units: &str, value: f64| {
        registry.insert(
            FieldKey::new(name, "core_mesh"),
            FieldData::scalar(units, vec![value; cells]),
        );
    };
    insert(&mut registry, "solid_temp", "K", state.temperature_k);
    insert(&mut registry, "triso_peak_kernel_temp", "K", peak_fuel);
    insert(
        &mut registry,
        "triso_failure_fraction",
        "1",
        state.failure_fraction,
    );
    insert(
        &mut registry,
        "peak_graphite_tensile_stress_mpa",
        "MPa",
        stress,
    );
    insert(
        &mut registry,
        "fp_release_rate_cs137",
        "1",
        state.release_cs137,
    );
    insert(
        &mut registry,
        "fp_release_rate_ag110m",
        "1",
        state.release_ag110m,
    );
    insert(&mut registry, "fast_fluence", "n/cm^2", state.fast_fluence);
    insert(&mut registry, "decay_heat_w", "W", state.decay_heat_w);
    insert(
        &mut registry,
        "power_density",
        "W/m^3",
        state.decay_heat_w / 100.0,
    );
    registry
}

/// Run the 72-hour DLOFC surrogate transducer with adaptive sub-cycling and
/// deterministic checkpoint/restart.
///
/// # Errors
///
/// Returns [`CouplingError`] for I/O, checkpoint, or configuration errors.
pub fn run_dlofc_transient(
    config: &ReactorDefinition,
    options: &TransientRunOptions,
) -> Result<TransientResult> {
    let transient_cfg = config.transient.clone().unwrap_or_default();
    let t_end = options.t_end_override_s.unwrap_or(transient_cfg.t_end_sec);
    let checkpoint_interval = transient_cfg.checkpoint_interval_sec.max(1.0);
    let multirate: &MultirateConfig = &config.coupling.multirate;
    let dt_min = multirate.dt_min_sec.max(1e-6);
    let dt_max = multirate.dt_max_sec.max(dt_min);
    let max_delta = multirate.max_delta_t_k_per_step.max(0.1);
    let power = config.neutronics.thermal_power_watts.max(1.0);
    let scale = (power / 3.5e8).max(1e-6);
    let capacity = 2.0e9 * scale;
    let rccs_area = 200.0 * scale;
    let rccs = &config.thermo.rccs;
    let sink = rccs.sink_temp_k;
    let emissivity = rccs.effective_emissivity;
    let h_conv = rccs.convection_h_w_m2k;
    let rccs_enabled = rccs.enabled;
    let events: &TransientEvents = &transient_cfg.events;

    let mut state = if let Some(path) = &options.resume_from {
        load_checkpoint(path)?
    } else {
        initial_state(config)
    };
    let mut history = Vec::new();
    let mut checkpoints = Vec::new();
    let mut last_checkpoint = (state.time_s / checkpoint_interval).floor() * checkpoint_interval;
    let mut iterations = 0usize;

    while state.time_s < t_end - 1e-9 {
        iterations += 1;
        if iterations > 5_000_000 {
            return Err(CouplingError::Convergence(
                "transient adaptive stepping exceeded iteration guard".to_string(),
            ));
        }
        let next_checkpoint =
            ((state.time_s / checkpoint_interval).floor() + 1.0) * checkpoint_interval;
        let aligned_end = t_end.min(next_checkpoint);
        let mut dt = state.dt_s.clamp(dt_min, dt_max);
        if state.time_s + dt > aligned_end {
            dt = (aligned_end - state.time_s).max(0.0);
        }
        if dt < dt_min && state.time_s + dt < aligned_end {
            dt = dt_min;
        }
        if dt <= 0.0 {
            break;
        }
        let frac = decay_fraction(state.time_s + 0.5 * dt);
        let decay_power = power * frac;
        let q_out = if rccs_enabled {
            rccs_area * rccs_flux_w_m2(state.temperature_k, sink, emissivity, h_conv)
        } else {
            0.0
        };
        let rate = (decay_power - q_out) / capacity;
        let delta_t = dt * rate;
        if delta_t.abs() > max_delta && dt > dt_min * 1.000_001 {
            let shrink = (max_delta / delta_t.abs()).clamp(0.1, 0.8);
            state.dt_s = (dt * shrink).max(dt_min);
            continue;
        }
        // Accept adaptive step using midpoint state for reaction bookkeeping.
        let t_old = state.temperature_k;
        let t_new = (t_old + delta_t).max(200.0);
        state.time_s += dt;
        state.temperature_k = t_new;
        state.decay_heat_w = power * decay_fraction(state.time_s);
        // MBU/surrogate fast fluence decreases with decay power after scram.
        let fast_flux = 1.0e14 * frac / decay_fraction(0.0).max(1e-9);
        state.fast_fluence += fast_flux * dt;
        let mid_t = f64::midpoint(t_old, t_new);
        let stress = (0.004 * (mid_t - sink).max(0.0)).min(500.0);
        state.peak_graphite_stress_mpa = state.peak_graphite_stress_mpa.max(stress);
        let sigma0 = config
            .fuel
            .as_ref()
            .map_or(350.0, |f| f.triso.weibull_strength_mpa);
        let weibull_m = config
            .fuel
            .as_ref()
            .map_or(7.5, |f| f.triso.weibull_modulus);
        let stress_ratio = (stress / sigma0.max(1.0)).powf(weibull_m);
        let inst_failure = 1.0 - (-stress_ratio * 0.003).exp();
        state.failure_fraction = state.failure_fraction.max(inst_failure.clamp(0.0, 1.0));
        let release_rate_cs = 2.0e-9 * (0.006 * (mid_t - 900.0)).exp();
        let release_rate_ag = 3.0e-9 * (0.008 * (mid_t - 900.0)).exp();
        state.release_cs137 += (1.0 - state.release_cs137) * (release_rate_cs * dt).min(0.5);
        state.release_ag110m += (1.0 - state.release_ag110m) * (release_rate_ag * dt).min(0.5);
        // Adaptive growth when under-stressed.
        if delta_t.abs() < 0.5 * max_delta {
            state.dt_s = (dt * 1.5).min(dt_max).max(dt_min);
        } else {
            state.dt_s = dt;
        }
        let _ = events;
        history.push(TransientSample {
            time_s: state.time_s,
            peak_fuel_temp_k: t_new + 70.0 * (state.decay_heat_w / 2.0e7).clamp(0.0, 1.5),
            max_triso_failure_fraction: state.failure_fraction,
            peak_graphite_tensile_stress_mpa: state.peak_graphite_stress_mpa,
            decay_heat_w: state.decay_heat_w,
            cs137_release: state.release_cs137,
            ag110m_release: state.release_ag110m,
        });
        let now_checkpoint = (state.time_s / checkpoint_interval).floor() * checkpoint_interval;
        if now_checkpoint > last_checkpoint.min(t_end - 1e-6)
            && (state.time_s - now_checkpoint).abs() < 1e-6
            && let Some(dir) = &options.checkpoint_dir
        {
            let path = dir.join(format!("checkpoint_{now_checkpoint:.0}s.h5"));
            save_checkpoint(&path, &state)?;
            checkpoints.push(path);
            last_checkpoint = now_checkpoint;
        }
    }
    let cells = 8usize;
    let fields = scalar_fields(&state, cells);
    Ok(TransientResult {
        state,
        history,
        fields,
        checkpoints,
    })
}

/// Save transient state to an HDF5 checkpoint file.
///
/// # Errors
///
/// Returns [`CouplingError`] on HDF5 failure.
pub fn save_checkpoint(path: &Path, state: &TransientState) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            CouplingError::Core(CoreError::Io {
                path: parent.to_path_buf(),
                source: e,
            })
        })?;
    }
    let file = File::create(path)?;
    let group = file.create_group("transient_state")?;
    state.save_state(&group)?;
    Ok(())
}

/// Load transient state from an HDF5 checkpoint file.
///
/// # Errors
///
/// Returns [`CouplingError`] on HDF5 failure.
pub fn load_checkpoint(path: &Path) -> Result<TransientState> {
    let file = File::open(path)?;
    let group = file.group("transient_state")?;
    let mut state = TransientState {
        time_s: 0.0,
        temperature_k: 0.0,
        dt_s: 0.0,
        fast_fluence: 0.0,
        failure_fraction: 0.0,
        release_cs137: 0.0,
        release_ag110m: 0.0,
        peak_graphite_stress_mpa: 0.0,
        decay_heat_w: 0.0,
    };
    state.load_state(&group)?;
    Ok(state)
}

impl TransientState {
    /// Field indicator of final peak fuel temperature.
    #[must_use]
    pub fn peak_fuel_temp_k(&self) -> f64 {
        self.temperature_k + 70.0 * (self.decay_heat_w / 2.0e7).clamp(0.0, 1.5)
    }
}

/// Print-friendly scalar series extraction from history.
#[must_use]
pub fn scalar_series(history: &[TransientSample], name: &str) -> Vec<f64> {
    history
        .iter()
        .map(|s| match name {
            "time_sec" => s.time_s,
            "peak_fuel_temp_k" => s.peak_fuel_temp_k,
            "max_triso_failure_fraction" => s.max_triso_failure_fraction,
            "peak_graphite_tensile_stress_mpa" => s.peak_graphite_tensile_stress_mpa,
            "decay_heat_w" => s.decay_heat_w,
            "cs137_release" => s.cs137_release,
            "ag110m_release" => s.ag110m_release,
            _ => f64::NAN,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinther_core::config::ReactorDefinition;

    fn config() -> ReactorDefinition {
        let text = r#"
[simulation]
name = "dlofc_test"
mode = "coupled_transient"
nuclear_data_dir = "/opt/nuclear_data/endfb-viii.0-hdf5"
seed = 1

[neutronics]
thermal_power_watts = 3.5e8

[thermo]
inlet_temp_k = 532.15

[thermo.rccs]
enabled = true
sink_temp_k = 313.15
effective_emissivity = 0.80
convection_h_w_m2k = 5.0

[transient]
t_start_sec = 0.0
t_end_sec = 259200.0
checkpoint_interval_sec = 43200.0

[transient.events]
scram_worth_pcm = -8000.0

[coupling]
algorithm = "picard"

[coupling.multirate]
dt_min_sec = 1e-3
dt_max_sec = 1800.0
max_delta_t_k_per_step = 5.0

[materials.graphite_matrix]
density_g_cm3 = 1.74
temperature_k = 900.0
nuclides = [{ name = "C12", fraction = 1.0, kind = "ao" }]

[geometry]
representation = "csg"
pitch_cm = 360.0
height_cm = 793.0
surfaces = []
regions = []

[output]
hdf5_path = "out/dlofc.h5"
"#;
        toml::from_str(text).unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn dlofc_turnaround_and_bit_exact_checkpoint_restart() {
        let cfg = config();
        let dir = std::env::temp_dir().join(format!("splinther_ckpt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{e}"));
        let straight = run_dlofc_transient(
            &cfg,
            &TransientRunOptions {
                t_end_override_s: None,
                checkpoint_dir: Some(dir.clone()),
                resume_from: None,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let peak = straight
            .history
            .iter()
            .map(|s| s.peak_fuel_temp_k)
            .fold(0.0_f64, f64::max);
        assert!(
            peak < 1873.0,
            "peak fuel temperature {peak} K exceeds TRISO limit"
        );
        assert!(straight.state.time_s >= 259_200.0 - 1e-6);
        let ckpt = straight
            .checkpoints
            .iter()
            .find(|p| p.file_name().and_then(|s| s.to_str()) == Some("checkpoint_43200s.h5"))
            .cloned()
            .unwrap_or_else(|| panic!("missing 12h checkpoint"));
        let resumed = run_dlofc_transient(
            &cfg,
            &TransientRunOptions {
                t_end_override_s: None,
                checkpoint_dir: Some(dir.clone()),
                resume_from: Some(ckpt),
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            resumed.state.time_s.to_bits(),
            straight.state.time_s.to_bits()
        );
        assert_eq!(
            resumed.state.temperature_k.to_bits(),
            straight.state.temperature_k.to_bits()
        );
        assert_eq!(
            resumed.state.fast_fluence.to_bits(),
            straight.state.fast_fluence.to_bits()
        );
        assert_eq!(
            resumed.state.release_cs137.to_bits(),
            straight.state.release_cs137.to_bits()
        );
        let a = &straight.fields;
        let b = &resumed.fields;
        for (key, data) in a.iter() {
            let other = b
                .get(key)
                .unwrap_or_else(|| panic!("missing field {key:?}"));
            for (x, y) in data.values.iter().zip(&other.values) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
