//! Criticality eigenvalue power-iteration solver.

use std::sync::Arc;
use std::time::Instant;

use glam::DVec3;
use serde::{Deserialize, Serialize};
use splinther_core::backend::ComputeBackend;
use splinther_core::config::{EntropyMeshConfig, TallyConfig, TrackingMode};
use splinther_geom::mesh::Mesh;
use splinther_geom::traits::{RegionId, SpatialWorld};

use crate::error::{NeutronicsError, Result};
use crate::particle::BankedNeutron;
use crate::physics::PhysicsModel;
use crate::rng::ParticleRng;
use crate::tally::TallyEngine;
use crate::transport::{BatchOutcome, TransportSettings, run_batch};

/// Eigenvalue iteration configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct EigenvalueConfig {
    /// Source particles per batch.
    pub particles_per_batch: usize,
    /// Inactive batches for source convergence.
    pub inactive_batches: u32,
    /// Active batches for tallies.
    pub active_batches: u32,
    /// Global deterministic seed.
    pub seed: u64,
    /// Surface or delta tracking.
    pub tracking: TrackingMode,
    /// Entropy mesh (also supplies default source bounds).
    pub entropy_mesh: Option<EntropyMeshConfig>,
}

/// Per-batch convergence telemetry streamed to CLI/GUI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchTelemetry {
    /// Batch index (0-based).
    pub batch: u32,
    /// Combined k-effective estimate at this batch.
    pub k_eff: f64,
    /// Running standard error over active batches.
    pub k_std: f64,
    /// Shannon entropy of the fission source (bits).
    pub shannon_entropy: f64,
    /// Transport throughput in particles per second.
    pub particles_per_sec: f64,
    /// Whether this batch was active.
    pub active: bool,
}

/// Complete eigenvalue solver result.
#[derive(Debug, Clone)]
pub struct EigenvalueResult {
    /// Combined k-effective estimate.
    pub k_eff: f64,
    /// Standard error of `k_eff`.
    pub k_eff_std: f64,
    /// Collision estimator mean.
    pub k_collision: f64,
    /// Track-length estimator mean.
    pub k_track_length: f64,
    /// Absorption estimator mean.
    pub k_absorption: f64,
    /// Shannon entropy per batch.
    pub shannon_entropy: Vec<f64>,
    /// Live telemetry per batch.
    pub telemetry: Vec<BatchTelemetry>,
    /// Final source bank (normalized weights summing to N).
    pub source: Vec<BankedNeutron>,
    /// Accumulated tallies (if any were configured).
    pub tallies: Option<TallyEngine>,
}

fn entropy_bounds(config: &EigenvalueConfig) -> (DVec3, DVec3) {
    if let Some(mesh) = &config.entropy_mesh {
        (DVec3::from_array(mesh.lower), DVec3::from_array(mesh.upper))
    } else {
        (DVec3::splat(-10.0), DVec3::splat(10.0))
    }
}

fn shannon_entropy(source: &[BankedNeutron], config: &EigenvalueConfig) -> f64 {
    if source.is_empty() {
        return 0.0;
    }
    let (lower, upper) = entropy_bounds(config);
    let dims = config.entropy_mesh.as_ref().map_or([5, 5, 5], |m| m.dims);
    let total_bins = dims[0].max(1) * dims[1].max(1) * dims[2].max(1);
    if total_bins == 0 {
        return 0.0;
    }
    let mut counts = vec![0u64; total_bins];
    let mut in_mesh = 0u64;
    let span = (upper - lower).max(DVec3::splat(1e-12));
    for neutron in source {
        let mut coords = [0usize; 3];
        let mut inside = true;
        for axis in 0..3 {
            let dim = dims[axis].max(1);
            let frac = (neutron.position[axis] - lower[axis]) / span[axis];
            if !(-1e-9..=1.0 + 1e-9).contains(&frac) {
                inside = false;
                break;
            }
            coords[axis] = ((frac.clamp(0.0, 1.0 - 1e-12) * dim as f64) as usize).min(dim - 1);
        }
        if inside {
            let idx = (coords[2] * dims[1] + coords[1]) * dims[0] + coords[0];
            if let Some(slot) = counts.get_mut(idx) {
                *slot += 1;
                in_mesh += 1;
            }
        }
    }
    if in_mesh == 0 {
        return 0.0;
    }
    let mut entropy = 0.0;
    for count in counts {
        if count > 0 {
            let p = count as f64 / in_mesh as f64;
            entropy -= p * p.log2();
        }
    }
    entropy
}

fn generate_initial_source<S: SpatialWorld + ?Sized>(
    world: &S,
    physics: &dyn PhysicsModel,
    count: usize,
    seed: u64,
    config: &EigenvalueConfig,
) -> Result<Vec<BankedNeutron>> {
    let (lower, upper) = entropy_bounds(config);
    let span = upper - lower;
    let mut source = Vec::with_capacity(count);
    for particle_id in 0..count {
        let mut rng = ParticleRng::new(seed, u32::MAX, particle_id as u64);
        let mut chosen = None;
        for _ in 0..200_000 {
            let pos = DVec3::new(
                lower.x + rng.uniform() * span.x,
                lower.y + rng.uniform() * span.y,
                lower.z + rng.uniform() * span.z,
            );
            if let Some(region) = world.locate(pos) {
                chosen = Some((pos, region));
                break;
            }
        }
        let Some((position, region)) = chosen else {
            return Err(NeutronicsError::Transport(format!(
                "unable to sample initial source particle {particle_id} inside geometry bounds"
            )));
        };
        let direction = rng.direction();
        let energy_ev = physics.initial_energy(region, &mut rng).max(1.0e-11);
        source.push(BankedNeutron::new(position, direction, energy_ev, 1.0));
    }
    Ok(source)
}

fn resample_source(
    bank: &[BankedNeutron],
    count: usize,
    seed: u64,
    batch_index: u32,
) -> Result<Vec<BankedNeutron>> {
    if bank.is_empty() {
        return Err(NeutronicsError::Transport(
            "fission bank is empty; cannot continue power iteration".to_string(),
        ));
    }
    let total_weight: f64 = bank.iter().map(|n| n.weight.max(0.0)).sum();
    if !(total_weight.is_finite() && total_weight > 0.0) {
        return Err(NeutronicsError::Transport(
            "fission bank has non-positive total weight".to_string(),
        ));
    }
    let mut rng = ParticleRng::new(seed ^ 0x5A5A_5A5A_5A5A_5A5A, batch_index, u64::MAX);
    let step = total_weight / count as f64;
    let mut u = rng.uniform() * step;
    let mut idx = 0usize;
    let mut cumulative = bank[0].weight.max(0.0);
    let mut next = Vec::with_capacity(count);
    for _ in 0..count {
        while u > cumulative && idx + 1 < bank.len() {
            idx += 1;
            cumulative += bank[idx].weight.max(0.0);
        }
        let mut neutron = bank[idx];
        neutron.weight = 1.0;
        next.push(neutron);
        u += step;
    }
    Ok(next)
}

/// Solve the k-eigenvalue problem with power iteration.
///
/// # Errors
///
/// Returns [`NeutronicsError`] for invalid configuration, source generation
/// failure, or a zero fission bank.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn solve_eigenvalue<S: SpatialWorld + ?Sized>(
    world: &S,
    physics: &dyn PhysicsModel,
    config: &EigenvalueConfig,
    backend: &dyn ComputeBackend,
    tally_specs: &[TallyConfig],
    tally_mesh: Option<Arc<Mesh>>,
    initial_source: Option<&[BankedNeutron]>,
) -> Result<EigenvalueResult> {
    solve_eigenvalue_observed(
        world,
        physics,
        config,
        backend,
        tally_specs,
        tally_mesh,
        initial_source,
        None,
    )
}

/// Solve the k-eigenvalue problem while streaming per-batch telemetry to a
/// callback (used by the GUI live convergence panel).
///
/// # Errors
///
/// Returns [`NeutronicsError`] for invalid configuration, source generation
/// failure, or a zero fission bank.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn solve_eigenvalue_observed<S: SpatialWorld + ?Sized>(
    world: &S,
    physics: &dyn PhysicsModel,
    config: &EigenvalueConfig,
    backend: &dyn ComputeBackend,
    tally_specs: &[TallyConfig],
    tally_mesh: Option<Arc<Mesh>>,
    initial_source: Option<&[BankedNeutron]>,
    observer: Option<&(dyn Fn(&BatchTelemetry) + Send + Sync)>,
) -> Result<EigenvalueResult> {
    if config.particles_per_batch == 0 {
        return Err(NeutronicsError::Config(
            "particles_per_batch must be > 0".to_string(),
        ));
    }
    if config.active_batches == 0 {
        return Err(NeutronicsError::Config(
            "active_batches must be > 0".to_string(),
        ));
    }
    let settings = TransportSettings {
        tracking: config.tracking,
        ..TransportSettings::default()
    };
    let mut tallies = if tally_specs.is_empty() {
        None
    } else {
        let mesh = tally_mesh
            .ok_or_else(|| NeutronicsError::Config("tallies require a tally mesh".to_string()))?;
        Some(TallyEngine::new(tally_specs, &mesh)?)
    };

    let mut source = match initial_source {
        Some(provided) => provided.to_vec(),
        None => generate_initial_source(
            world,
            physics,
            config.particles_per_batch,
            config.seed,
            config,
        )?,
    };
    if source.is_empty() {
        return Err(NeutronicsError::Config(
            "initial source must contain at least one particle".to_string(),
        ));
    }
    let count = source.len();
    let total_batches = config.inactive_batches + config.active_batches;
    let mut active_combined = Vec::with_capacity(config.active_batches as usize);
    let mut active_collision = Vec::new();
    let mut active_track = Vec::new();
    let mut active_absorption = Vec::new();
    let mut entropy_history = Vec::with_capacity(total_batches as usize);
    let mut telemetry = Vec::with_capacity(total_batches as usize);

    for batch in 0..total_batches {
        let started = Instant::now();
        let outcome: BatchOutcome = run_batch(
            world,
            physics,
            &source,
            batch,
            config.seed,
            &settings,
            tallies.as_ref(),
            backend,
        )?;
        let elapsed = started.elapsed().as_secs_f64().max(1e-9);
        let sum_weights: f64 = source.iter().map(|n| n.weight).sum();
        let norm = if sum_weights > 0.0 {
            sum_weights
        } else {
            count as f64
        };
        let k_c = outcome.k_collision / norm;
        let k_tl = outcome.k_track_length / norm;
        let k_a = outcome.k_absorption / norm;
        let combined = (k_c + k_tl + k_a) / 3.0;

        let next_source = resample_source(&outcome.bank, count, config.seed, batch)?;
        let entropy = shannon_entropy(&next_source, config);
        let active = batch >= config.inactive_batches;
        if active {
            active_combined.push(combined);
            active_collision.push(k_c);
            active_track.push(k_tl);
            active_absorption.push(k_a);
            if let Some(engine) = tallies.as_mut() {
                engine.add_buffers(&outcome.tally_buffers);
            }
        }
        let k_std = if active_combined.len() > 1 {
            let mean = active_combined.iter().sum::<f64>() / active_combined.len() as f64;
            let variance = active_combined
                .iter()
                .map(|v| (v - mean).powi(2))
                .sum::<f64>()
                / (active_combined.len() - 1) as f64;
            (variance.max(0.0) / active_combined.len() as f64).sqrt()
        } else {
            0.0
        };
        entropy_history.push(entropy);
        let batch_telemetry = BatchTelemetry {
            batch,
            k_eff: combined,
            k_std,
            shannon_entropy: entropy,
            particles_per_sec: count as f64 / elapsed,
            active,
        };
        if let Some(callback) = observer {
            callback(&batch_telemetry);
        }
        telemetry.push(batch_telemetry);
        source = next_source;
    }

    let mean = |values: &[f64]| -> f64 {
        if values.is_empty() {
            0.0
        } else {
            values.iter().sum::<f64>() / values.len() as f64
        }
    };
    let k_eff = mean(&active_combined);
    let k_eff_std = if active_combined.len() > 1 {
        let variance = active_combined
            .iter()
            .map(|v| (v - k_eff).powi(2))
            .sum::<f64>()
            / (active_combined.len() - 1) as f64;
        (variance.max(0.0) / active_combined.len() as f64).sqrt()
    } else {
        0.0
    };
    Ok(EigenvalueResult {
        k_eff,
        k_eff_std,
        k_collision: mean(&active_collision),
        k_track_length: mean(&active_track),
        k_absorption: mean(&active_absorption),
        shannon_entropy: entropy_history,
        telemetry,
        source,
        tallies,
    })
}

/// Helper to build an entropy mesh config.
#[must_use]
pub fn default_entropy_mesh(lower: [f64; 3], upper: [f64; 3]) -> EntropyMeshConfig {
    EntropyMeshConfig {
        lower,
        upper,
        dims: [5, 5, 10],
    }
}

/// Helper returning the region id used in simple single-region benchmarks.
#[must_use]
pub const fn single_region() -> RegionId {
    RegionId(1)
}
