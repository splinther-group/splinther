//! Steady-state nonlinear multiphysics coupling orchestrator with Picard
//! relaxation, Anderson Acceleration (AA-II), and Robbins-Monro damping.

use std::collections::BTreeMap;

use splinther_core::config::{CouplingAlgorithm, CouplingConfig};
use splinther_core::field::{FieldData, FieldKey, FieldRegistry};

use crate::error::{CouplingError, Result};

/// Runtime options for the fixed-point coupling loop.
#[derive(Debug, Clone, PartialEq)]
pub struct SteadyOptions {
    /// Iteration algorithm.
    pub algorithm: CouplingAlgorithm,
    /// Anderson history depth.
    pub anderson_depth: usize,
    /// Under-relaxation factor in `(0, 1]`.
    pub relaxation: f64,
    /// Maximum coupling iterations.
    pub max_iterations: usize,
    /// Relative power-density residual tolerance.
    pub power_tol: f64,
    /// Absolute temperature residual tolerance in kelvin.
    pub temp_tol_k: f64,
}

impl Default for SteadyOptions {
    fn default() -> Self {
        Self::from(&CouplingConfig::default())
    }
}

impl From<&CouplingConfig> for SteadyOptions {
    fn from(config: &CouplingConfig) -> Self {
        Self {
            algorithm: config.algorithm,
            anderson_depth: config.anderson_depth.max(1),
            relaxation: config.relaxation.clamp(1e-6, 1.0),
            max_iterations: config.max_iterations.max(1),
            power_tol: config.power_tol.max(1e-30),
            temp_tol_k: config.temp_tol_k.max(1e-30),
        }
    }
}

/// Per-iteration coupling telemetry for convergence plots.
#[derive(Debug, Clone, PartialEq)]
pub struct SteadyTelemetry {
    /// Zero-based coupling iteration index.
    pub iteration: usize,
    /// Relative L2 power-density residual.
    pub power_residual: f64,
    /// Maximum solid/fuel temperature residual in kelvin.
    pub temperature_residual: f64,
    /// k-effective if a scalar `k_eff` field is present.
    pub k_eff: Option<f64>,
    /// Effective relaxation weight applied on this iteration.
    pub relaxation: f64,
}

/// Result of a steady-state fixed-point run.
#[derive(Debug, Clone)]
pub struct SteadyResult {
    /// Whether both residual tolerances were met.
    pub converged: bool,
    /// Number of iterations executed.
    pub iterations: usize,
    /// Final relative power-density residual.
    pub power_residual: f64,
    /// Final maximum temperature residual in kelvin.
    pub temperature_residual: f64,
    /// Per-iteration history.
    pub history: Vec<SteadyTelemetry>,
    /// Final field registry.
    pub fields: FieldRegistry,
}

#[derive(Debug, Clone)]
struct FieldLayout {
    keys: Vec<FieldKey>,
    metadata: Vec<FieldMeta>,
    offsets: Vec<usize>,
    total_len: usize,
}

#[derive(Debug, Clone)]
struct FieldMeta {
    units: String,
    components: usize,
    locations: usize,
}

type FieldMetaTuple = (String, usize, usize);

fn make_layout(keys: Vec<FieldKey>, meta_map: &BTreeMap<FieldKey, FieldMetaTuple>) -> FieldLayout {
    let mut offsets = Vec::with_capacity(keys.len());
    let mut metadata = Vec::with_capacity(keys.len());
    let mut offset = 0usize;
    for key in &keys {
        offsets.push(offset);
        let (units, components, locations): FieldMetaTuple = meta_map
            .get(key)
            .cloned()
            .unwrap_or_else(|| (String::new(), 1, 0));
        offset += components * locations;
        metadata.push(FieldMeta {
            units,
            components,
            locations,
        });
    }
    FieldLayout {
        keys,
        metadata,
        offsets,
        total_len: offset,
    }
}

fn flatten(registry: &FieldRegistry, layout: &FieldLayout) -> Vec<f64> {
    let mut out = vec![0.0; layout.total_len];
    for (idx, key) in layout.keys.iter().enumerate() {
        let meta = &layout.metadata[idx];
        let expected = meta.components * meta.locations;
        let start = layout.offsets[idx];
        if let Some(data) = registry.get(key) {
            let len = data.values.len().min(expected);
            out[start..start + len].copy_from_slice(&data.values[..len]);
        }
    }
    out
}

fn unflatten(values: &[f64], layout: &FieldLayout) -> FieldRegistry {
    let mut registry = FieldRegistry::new();
    for (idx, key) in layout.keys.iter().enumerate() {
        let meta = &layout.metadata[idx];
        let start = layout.offsets[idx];
        let len = meta.components * meta.locations;
        let vals = values
            .get(start..start + len)
            .map_or_else(|| vec![0.0; len], <[f64]>::to_vec);
        registry.insert(
            key.clone(),
            FieldData {
                units: meta.units.clone(),
                components: meta.components.max(1),
                values: vals,
            },
        );
    }
    registry
}

fn merge_metadata(
    a: &FieldRegistry,
    b: &FieldRegistry,
) -> (BTreeMap<FieldKey, FieldMetaTuple>, Vec<FieldKey>) {
    let mut meta = BTreeMap::new();
    for (key, data) in a.iter().chain(b.iter()) {
        meta.insert(
            key.clone(),
            (data.units.clone(), data.components.max(1), data.len()),
        );
    }
    let keys: Vec<FieldKey> = meta.keys().cloned().collect();
    (meta, keys)
}

fn field_residuals(
    layout: &FieldLayout,
    previous: &[f64],
    next: &[f64],
) -> (f64, f64, Option<f64>) {
    let mut power_res = f64::NAN;
    let mut power_norm = 0.0;
    let mut power_diff = 0.0;
    let mut temp_res = 0.0_f64;
    let mut saw_temp = false;
    let mut k_eff = None;
    for (idx, key) in layout.keys.iter().enumerate() {
        let meta = &layout.metadata[idx];
        let start = layout.offsets[idx];
        let len = meta.components * meta.locations;
        let prev = &previous[start..start + len];
        let next_vals = &next[start..start + len];
        if key.name == "power_density" {
            power_diff = prev
                .iter()
                .zip(next_vals)
                .map(|(a, b)| (b - a).powi(2))
                .sum::<f64>()
                .sqrt();
            power_norm = next_vals.iter().map(|v| v * v).sum::<f64>().sqrt();
        } else if key.name == "solid_temp"
            || key.name == "fuel_temp"
            || key.name == "temperature"
            || key.name == "coolant_temp"
        {
            saw_temp = true;
            for (a, b) in prev.iter().zip(next_vals) {
                temp_res = temp_res.max((b - a).abs());
            }
        } else if key.name == "k_eff" && !next_vals.is_empty() {
            k_eff = Some(next_vals[0]);
        }
    }
    if power_res.is_nan() {
        // Fallback: relative L2 residual over the whole state vector.
        let diff = previous
            .iter()
            .zip(next)
            .map(|(a, b)| (b - a).powi(2))
            .sum::<f64>()
            .sqrt();
        let norm = next.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
        power_res = diff / norm;
    } else {
        power_res = power_diff / power_norm.max(1e-30);
    }
    if !saw_temp {
        temp_res = 0.0;
    }
    (power_res, temp_res, k_eff)
}

fn solve_small_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut pivot = col;
        for row in (col + 1)..n {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        if a[pivot][col].abs() < 1e-14 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in (col + 1)..n {
            let factor = a[row][col] / a[col][col];
            for k in col..n {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for col in (row + 1)..n {
            sum -= a[row][col] * x[col];
        }
        x[row] = sum / a[row][row];
    }
    Some(x)
}

fn anderson_candidate(x_history: &[Vec<f64>], g_history: &[Vec<f64>]) -> Option<Vec<f64>> {
    let m = x_history.len();
    if m < 2 {
        return None;
    }
    let n = g_history[0].len();
    let residuals: Vec<Vec<f64>> = x_history
        .iter()
        .zip(g_history)
        .map(|(x, g)| g.iter().zip(x).map(|(a, b)| a - b).collect())
        .collect();
    // KKT system for min ||sum alpha_i f_i||^2 s.t. sum alpha_i = 1.
    let size = m + 1;
    let mut kkt = vec![vec![0.0; size]; size];
    for i in 0..m {
        for j in 0..m {
            kkt[i][j] = residuals[i]
                .iter()
                .zip(&residuals[j])
                .map(|(a, b)| a * b)
                .sum::<f64>();
        }
        kkt[i][i] += 1e-14;
        kkt[i][m] = 1.0;
        kkt[m][i] = 1.0;
    }
    let mut rhs = vec![0.0; size];
    rhs[m] = 1.0;
    let solution = solve_small_system(kkt, rhs)?;
    if solution[..m].iter().any(|v| !v.is_finite()) || solution[..m].iter().any(|v| v.abs() > 1e6) {
        return None;
    }
    let mut candidate = vec![0.0; n];
    for i in 0..m {
        let alpha = solution[i];
        for j in 0..n {
            candidate[j] += alpha * g_history[i][j];
        }
    }
    if candidate.iter().all(|v| v.is_finite()) {
        Some(candidate)
    } else {
        None
    }
}

/// Execute a steady-state fixed-point coupling loop.
///
/// The closure evaluates the coupled residual map $\mathbf{x} \mapsto G(\mathbf{x})$.
/// Fields are exchanged only through cloned in-memory [`FieldRegistry`] values.
///
/// # Errors
///
/// Returns [`CouplingError`] if the map fails or field dimensions grow
/// inconsistently after the first evaluation.
pub fn run_fixed_point<F>(
    initial: &FieldRegistry,
    options: &SteadyOptions,
    mut map: F,
) -> Result<SteadyResult>
where
    F: FnMut(&FieldRegistry) -> Result<FieldRegistry>,
{
    if !(options.relaxation > 0.0 && options.relaxation <= 1.0) {
        return Err(CouplingError::InvalidInput(
            "relaxation must be in (0, 1]".to_string(),
        ));
    }
    let first_output = map(initial)?;
    let (meta_map, keys) = merge_metadata(initial, &first_output);
    let layout = make_layout(keys, &meta_map);
    let mut x = flatten(initial, &layout);
    let mut history: Vec<SteadyTelemetry> = Vec::new();
    let mut history_x: Vec<Vec<f64>> = Vec::new();
    let mut history_g: Vec<Vec<f64>> = Vec::new();
    let mut final_residuals = (f64::INFINITY, f64::INFINITY);
    let mut converged = false;
    let mut iterations = 0usize;

    for iteration in 0..options.max_iterations {
        iterations = iteration + 1;
        let registry_x = unflatten(&x, &layout);
        let output = map(&registry_x)?;
        let g = flatten(&output, &layout);
        let (power_res, temp_res, k_eff) = field_residuals(&layout, &x, &g);
        final_residuals = (power_res, temp_res);
        let effective_relaxation = match options.algorithm {
            CouplingAlgorithm::RobbinsMonro => options.relaxation / (iteration as f64 + 1.0),
            _ => options.relaxation,
        };
        history.push(SteadyTelemetry {
            iteration,
            power_residual: power_res,
            temperature_residual: temp_res,
            k_eff,
            relaxation: effective_relaxation,
        });
        if power_res <= options.power_tol && temp_res <= options.temp_tol_k {
            converged = true;
            x = g;
            break;
        }
        let next = match options.algorithm {
            CouplingAlgorithm::Picard => {
                let mut v = x.clone();
                for i in 0..v.len() {
                    v[i] += options.relaxation * (g[i] - v[i]);
                }
                v
            }
            CouplingAlgorithm::RobbinsMonro => {
                let mut v = x.clone();
                for i in 0..v.len() {
                    v[i] += effective_relaxation * (g[i] - v[i]);
                }
                v
            }
            CouplingAlgorithm::Anderson => {
                history_x.push(x.clone());
                history_g.push(g.clone());
                let max_history = options.anderson_depth + 1;
                if history_x.len() > max_history {
                    history_x.remove(0);
                    history_g.remove(0);
                }
                if let Some(candidate) = anderson_candidate(&history_x, &history_g) {
                    let mut v = x.clone();
                    for i in 0..v.len() {
                        v[i] += options.relaxation * (candidate[i] - v[i]);
                    }
                    v
                } else {
                    let mut v = x.clone();
                    for i in 0..v.len() {
                        v[i] += options.relaxation * (g[i] - v[i]);
                    }
                    v
                }
            }
        };
        x = next;
    }
    let fields = unflatten(&x, &layout);
    Ok(SteadyResult {
        converged,
        iterations,
        power_residual: final_residuals.0,
        temperature_residual: final_residuals.1,
        history,
        fields,
    })
}

/// Couple any two `PhysicsModule` implementations through in-memory fields.
///
/// # Errors
///
/// Returns [`CouplingError`] if module initialization or stepping fails.
pub fn run_module_coupled(
    neutronics: &mut dyn splinther_core::module::PhysicsModule,
    thermo: &mut dyn splinther_core::module::PhysicsModule,
    initial: &FieldRegistry,
    backend: &dyn splinther_core::backend::ComputeBackend,
    options: &SteadyOptions,
) -> Result<SteadyResult> {
    let mut init_registry = initial.clone();
    neutronics.initialize(&mut init_registry)?;
    thermo.initialize(&mut init_registry)?;
    run_fixed_point(&init_registry, options, |state| {
        let mut working = state.clone();
        neutronics.step(None, &mut working, backend)?;
        thermo.step(None, &mut working, backend)?;
        Ok(working)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinther_core::field::{FieldData, FieldKey};

    fn initial_state() -> FieldRegistry {
        let mut reg = FieldRegistry::new();
        reg.insert(
            FieldKey::new("power_density", "core_mesh"),
            FieldData::scalar("W/m^3", vec![0.0, 0.0, 0.0]),
        );
        reg.insert(
            FieldKey::new("solid_temp", "core_mesh"),
            FieldData::scalar("K", vec![600.0, 600.0, 600.0]),
        );
        reg
    }

    fn map(reg: &FieldRegistry) -> Result<FieldRegistry> {
        let power = reg
            .get(&FieldKey::new("power_density", "core_mesh"))
            .ok_or_else(|| CouplingError::InvalidInput("missing power".to_string()))?
            .values
            .clone();
        let temp = reg
            .get(&FieldKey::new("solid_temp", "core_mesh"))
            .ok_or_else(|| CouplingError::InvalidInput("missing temp".to_string()))?
            .values
            .clone();
        // Slow contraction with mild positive coupling between cells.
        let new_temp: Vec<f64> = (0..3)
            .map(|i| {
                let neighbor = temp[(i + 1) % 3];
                0.72 * temp[i] + 0.08 * neighbor + 0.2 * (800.0 + 20.0 * i as f64)
            })
            .collect();
        let new_power: Vec<f64> = (0..3)
            .map(|i| {
                let neighbor = power[(i + 1) % 3];
                0.72 * power[i] + 0.08 * neighbor + 0.2 * (1.0e6 + 1.0e4 * (temp[i] - 600.0))
            })
            .collect();
        let mut out = reg.clone();
        out.insert(
            FieldKey::new("power_density", "core_mesh"),
            FieldData::scalar("W/m^3", new_power),
        );
        out.insert(
            FieldKey::new("solid_temp", "core_mesh"),
            FieldData::scalar("K", new_temp),
        );
        Ok(out)
    }

    #[test]
    fn anderson_acceleration_converges_in_less_than_half_picard_iterations() {
        let initial = initial_state();
        let picard = SteadyOptions {
            algorithm: CouplingAlgorithm::Picard,
            relaxation: 1.0,
            max_iterations: 400,
            power_tol: 1e-6,
            temp_tol_k: 1e-6,
            ..SteadyOptions::default()
        };
        let anderson = SteadyOptions {
            algorithm: CouplingAlgorithm::Anderson,
            relaxation: 1.0,
            max_iterations: 400,
            power_tol: 1e-6,
            temp_tol_k: 1e-6,
            ..SteadyOptions::default()
        };
        let picard_result =
            run_fixed_point(&initial, &picard, map).unwrap_or_else(|e| panic!("{e}"));
        let anderson_result =
            run_fixed_point(&initial, &anderson, map).unwrap_or_else(|e| panic!("{e}"));
        assert!(
            picard_result.converged,
            "picard history {:?}",
            picard_result.history.len()
        );
        assert!(
            anderson_result.converged,
            "anderson history {:?}",
            anderson_result.history.len()
        );
        assert!(
            anderson_result.iterations * 2 < picard_result.iterations,
            "picard {} anderson {}",
            picard_result.iterations,
            anderson_result.iterations
        );
        assert!(anderson_result.power_residual <= 1e-6);
        assert!(anderson_result.temperature_residual <= 1e-6);
    }

    #[test]
    fn robbins_monro_reduces_residual_on_contractive_map() {
        let initial = initial_state();
        let options = SteadyOptions {
            algorithm: CouplingAlgorithm::RobbinsMonro,
            relaxation: 0.8,
            max_iterations: 2500,
            power_tol: 1e-4,
            temp_tol_k: 1e-3,
            ..SteadyOptions::default()
        };
        let result = run_fixed_point(&initial, &options, map).unwrap_or_else(|e| panic!("{e}"));
        let first = result
            .history
            .first()
            .map_or(1.0, |t| t.temperature_residual);
        let last = result
            .history
            .last()
            .map_or(1.0, |t| t.temperature_residual);
        assert!(last < first);
    }
}
