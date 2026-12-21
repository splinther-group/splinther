//! Continuous-energy Monte Carlo transport kernel.
//!
//! Supports surface-tracking (default) and Woodcock delta-tracking, implicit
//! capture with Russian roulette, collision/track-length/absorption estimators,
//! fission bank generation, and deterministic chunked parallel execution.

use std::sync::Mutex;

use glam::DVec3;
use splinther_core::backend::ComputeBackend;
use splinther_core::config::TrackingMode;
use splinther_geom::BUMP_EPSILON_CM;
use splinther_geom::traits::{BoundaryCondition, Ray, RegionId, SpatialWorld};

use crate::error::Result;
use crate::particle::BankedNeutron;
use crate::physics::PhysicsModel;
use crate::rng::ParticleRng;
use crate::tally::{TallyBuffers, TallyEngine};

/// Runtime settings for the transport kernel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransportSettings {
    /// Surface or delta tracking.
    pub tracking: TrackingMode,
    /// Weight cutoff for Russian roulette.
    pub weight_cutoff: f64,
    /// Survival weight after roulette.
    pub survival_weight: f64,
    /// Maximum collision/flight iterations per history.
    pub max_events: usize,
}

impl Default for TransportSettings {
    fn default() -> Self {
        Self {
            tracking: TrackingMode::Surface,
            weight_cutoff: 0.25,
            survival_weight: 0.5,
            max_events: 100_000,
        }
    }
}

/// Outcome for one tracked particle (internal chunk building uses shared buffers).
#[derive(Debug, Clone, Default)]
pub struct ParticleOutcome {
    /// Fission bank created by this particle.
    pub bank: Vec<BankedNeutron>,
    /// Track-length estimator contribution.
    pub k_track_length: f64,
    /// Collision estimator contribution.
    pub k_collision: f64,
    /// Absorption estimator contribution.
    pub k_absorption: f64,
    /// Number of real collisions.
    pub collisions: u64,
    /// Whether the particle leaked out of the geometry.
    pub leaked: bool,
}

/// Accumulated outcome for a fixed-size particle chunk.
#[derive(Debug, Clone, Default)]
pub struct ChunkOutcome {
    /// Fission bank in deterministic particle/collision order.
    pub bank: Vec<BankedNeutron>,
    /// Sum of track-length estimator scores.
    pub k_track_length: f64,
    /// Sum of collision estimator scores.
    pub k_collision: f64,
    /// Sum of absorption estimator scores.
    pub k_absorption: f64,
    /// Total collision count.
    pub collisions: u64,
    /// Total number of leaked histories.
    pub leaked: u64,
    /// Local tally buffers.
    pub tally_buffers: TallyBuffers,
}

/// Merged outcome for one full batch.
#[derive(Debug, Clone, Default)]
pub struct BatchOutcome {
    /// Fission bank for the next generation.
    pub bank: Vec<BankedNeutron>,
    /// Sum of track-length estimator scores.
    pub k_track_length: f64,
    /// Sum of collision estimator scores.
    pub k_collision: f64,
    /// Sum of absorption estimator scores.
    pub k_absorption: f64,
    /// Total collision count.
    pub collisions: u64,
    /// Total leaked histories.
    pub leaked: u64,
    /// Merged tally buffers.
    pub tally_buffers: TallyBuffers,
}

/// Number of particles per deterministic chunk (independent of thread count).
pub const CHUNK_SIZE: usize = 128;

fn cross_boundary<S: SpatialWorld + ?Sized>(
    world: &S,
    ray: Ray,
    hit_distance: f64,
    current_region: RegionId,
) -> Option<(DVec3, RegionId)> {
    let base = hit_distance + BUMP_EPSILON_CM;
    for attempt in 0..12 {
        let t = base + f64::from(attempt) * 1.0e-7;
        let point = ray.at(t);
        match world.locate(point) {
            None => return None,
            Some(region) if region != current_region => return Some((point, region)),
            Some(_) => {}
        }
    }
    None
}

fn reflect_direction(direction: DVec3, normal: DVec3) -> DVec3 {
    let n = normal.normalize_or_zero();
    if n.length_squared() < 0.5 {
        return -direction;
    }
    (direction - n * (2.0 * direction.dot(n))).normalize_or_zero()
}

/// Handle a boundary hit: returns `Some((position, region))` when the
/// particle continues inside the geometry (transmissive or reflective), or
/// `None` when it leaks.
fn handle_boundary<S: SpatialWorld + ?Sized>(
    world: &S,
    ray: Ray,
    hit_distance: f64,
    hit_normal: DVec3,
    hit_boundary_id: u32,
    current_region: RegionId,
    direction: &mut DVec3,
) -> Option<(DVec3, RegionId)> {
    match world.boundary_condition(hit_boundary_id) {
        BoundaryCondition::Reflective => {
            let surface_point = ray.at(hit_distance);
            let new_dir = reflect_direction(ray.direction, hit_normal);
            *direction = new_dir;
            let back = BUMP_EPSILON_CM.max(1e-8);
            let pos = surface_point + new_dir * back;
            Some((pos, current_region))
        }
        BoundaryCondition::Vacuum => None,
        BoundaryCondition::Transmissive | BoundaryCondition::Periodic => {
            cross_boundary(world, ray, hit_distance, current_region)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn score_segment(
    ray: Ray,
    distance: f64,
    region: RegionId,
    xs: &crate::physics::MacroscopicXs,
    weight: f64,
    energy_ev: f64,
    tallies: Option<&TallyEngine>,
    buffers: Option<&mut TallyBuffers>,
    outcome: &mut ParticleOutcome,
) {
    if distance <= 0.0 || !distance.is_finite() {
        return;
    }
    outcome.k_track_length += weight * xs.nu_bar * xs.fission * distance;
    if let (Some(engine), Some(buf)) = (tallies, buffers) {
        let midpoint = ray.at(0.5 * distance);
        engine.score_segment(buf, midpoint, energy_ev, weight * distance, xs);
        let _ = region;
    }
}

/// Track a single neutron history.
///
/// `tallies` and `buffers` are optional so transport can be used for pure
/// eigenvalue calculations without tally overhead.
#[allow(clippy::too_many_lines)]
pub fn track_particle<S: SpatialWorld + ?Sized>(
    world: &S,
    physics: &dyn PhysicsModel,
    source: &BankedNeutron,
    rng: &mut ParticleRng,
    settings: &TransportSettings,
    tallies: Option<&TallyEngine>,
    mut buffers: Option<&mut TallyBuffers>,
) -> ParticleOutcome {
    let mut outcome = ParticleOutcome::default();
    let mut position = source.position;
    let mut direction = source.direction.normalize_or_zero();
    if direction.length_squared() < 0.5 {
        direction = DVec3::Z;
    }
    let mut energy = source.energy_ev.max(1.0e-11);
    let mut weight = source.weight;
    if !(weight.is_finite() && weight > 0.0) {
        return outcome;
    }
    let Some(mut region) = world.locate(position) else {
        outcome.leaked = true;
        return outcome;
    };

    'history: for _ in 0..settings.max_events {
        let Some(xs) = physics.macroscopic(region, energy) else {
            outcome.leaked = true;
            break;
        };
        if xs.total <= 0.0 || !xs.total.is_finite() {
            outcome.leaked = true;
            break;
        }
        let ray = Ray::from_unit(position, direction);

        let mut collision = false;
        if settings.tracking == TrackingMode::Delta
            && let Some(sigma_maj) = physics.majorant_total(region)
            && sigma_maj >= xs.total
            && sigma_maj > 0.0
        {
            // Woodcock delta-tracking inner flight loop.
            loop {
                let d_fake = -rng.uniform_open().ln() / sigma_maj;
                let boundary = world.distance_to_boundary(ray, region);
                let d_boundary = boundary.map_or(f64::INFINITY, |h| h.distance);
                if d_fake >= d_boundary {
                    let Some(hit) = boundary else {
                        outcome.leaked = true;
                        break 'history;
                    };
                    score_segment(
                        ray,
                        hit.distance,
                        region,
                        &xs,
                        weight,
                        energy,
                        tallies,
                        buffers.as_deref_mut(),
                        &mut outcome,
                    );
                    match handle_boundary(
                        world,
                        ray,
                        hit.distance,
                        hit.normal,
                        hit.boundary_id,
                        region,
                        &mut direction,
                    ) {
                        None => {
                            outcome.leaked = true;
                            break 'history;
                        }
                        Some((new_pos, new_region)) => {
                            position = new_pos;
                            region = new_region;
                            break;
                        }
                    }
                } else {
                    score_segment(
                        ray,
                        d_fake,
                        region,
                        &xs,
                        weight,
                        energy,
                        tallies,
                        buffers.as_deref_mut(),
                        &mut outcome,
                    );
                    position = ray.at(d_fake);
                    if rng.uniform() * sigma_maj <= xs.total {
                        collision = true;
                        break;
                    }
                }
            }
            if !collision {
                continue 'history;
            }
        } else {
            let d_collision = -rng.uniform_open().ln() / xs.total;
            let boundary = world.distance_to_boundary(ray, region);
            let d_boundary = boundary.map_or(f64::INFINITY, |h| h.distance);
            if d_collision < d_boundary {
                score_segment(
                    ray,
                    d_collision,
                    region,
                    &xs,
                    weight,
                    energy,
                    tallies,
                    buffers.as_deref_mut(),
                    &mut outcome,
                );
                position = ray.at(d_collision);
                collision = true;
            } else {
                let Some(hit) = boundary else {
                    outcome.leaked = true;
                    break;
                };
                score_segment(
                    ray,
                    hit.distance,
                    region,
                    &xs,
                    weight,
                    energy,
                    tallies,
                    buffers.as_deref_mut(),
                    &mut outcome,
                );
                match handle_boundary(
                    world,
                    ray,
                    hit.distance,
                    hit.normal,
                    hit.boundary_id,
                    region,
                    &mut direction,
                ) {
                    None => {
                        outcome.leaked = true;
                        break;
                    }
                    Some((new_pos, new_region)) => {
                        position = new_pos;
                        region = new_region;
                        continue 'history;
                    }
                }
            }
        }
        if !collision {
            continue;
        }
        outcome.collisions += 1;
        let absorption_xs = xs.absorption();
        let fission_prob = if xs.total > 0.0 {
            (xs.fission / xs.total).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let absorption_frac = if xs.total > 0.0 {
            (absorption_xs / xs.total).clamp(0.0, 1.0)
        } else {
            0.0
        };
        outcome.k_collision += weight * xs.nu_bar * fission_prob;
        if absorption_xs > 0.0 {
            outcome.k_absorption +=
                weight * absorption_frac * xs.nu_bar * xs.fission / absorption_xs;
        }
        // Bank fission neutrons with continuous weight.
        let fission_weight = weight * xs.nu_bar * fission_prob;
        if fission_weight > 0.0 {
            let out_energy = physics
                .sample_fission_energy(region, energy, rng)
                .max(1.0e-11);
            let out_dir = rng.direction();
            outcome.bank.push(BankedNeutron::new(
                position,
                out_dir,
                out_energy,
                fission_weight,
            ));
        }
        let scatter_prob = (1.0 - absorption_frac).clamp(0.0, 1.0);
        let mut next_weight = weight * scatter_prob;
        if next_weight <= 0.0 {
            break;
        }
        if settings.weight_cutoff > 0.0 && next_weight < settings.weight_cutoff {
            let survival = settings.survival_weight.max(settings.weight_cutoff);
            let probability = (next_weight / survival).clamp(0.0, 1.0);
            if rng.uniform() < probability {
                next_weight = survival;
            } else {
                break;
            }
        }
        weight = next_weight;
        if let Some(new_energy) = physics.sample_scatter(region, energy, rng) {
            energy = new_energy.clamp(1.0e-11, 2.0e7);
        }
        direction = rng.direction();
    }
    outcome
}

/// Run one batch of particles in deterministic chunks across `backend`.
///
/// # Errors
///
/// Returns an error if an internal chunk slot is missing.
pub fn run_batch<S: SpatialWorld + ?Sized>(
    world: &S,
    physics: &dyn PhysicsModel,
    source: &[BankedNeutron],
    batch_index: u32,
    seed: u64,
    settings: &TransportSettings,
    tallies: Option<&TallyEngine>,
    backend: &dyn ComputeBackend,
) -> Result<BatchOutcome> {
    let chunk_count = source.len().div_ceil(CHUNK_SIZE).max(1);
    let slots: Vec<Mutex<Option<ChunkOutcome>>> =
        (0..chunk_count).map(|_| Mutex::new(None)).collect();

    backend.parallel_for(chunk_count, &|chunk_idx| {
        let start = chunk_idx * CHUNK_SIZE;
        let end = (start + CHUNK_SIZE).min(source.len());
        let mut local = ChunkOutcome::default();
        if let Some(engine) = tallies {
            local.tally_buffers = engine.new_buffers();
        }
        for (local_idx, particle) in source[start..end].iter().enumerate() {
            let particle_id = (start + local_idx) as u64;
            let mut rng = ParticleRng::new(seed, batch_index, particle_id);
            let outcome = track_particle(
                world,
                physics,
                particle,
                &mut rng,
                settings,
                tallies,
                if tallies.is_some() {
                    Some(&mut local.tally_buffers)
                } else {
                    None
                },
            );
            local.bank.extend(outcome.bank);
            local.k_track_length += outcome.k_track_length;
            local.k_collision += outcome.k_collision;
            local.k_absorption += outcome.k_absorption;
            local.collisions += outcome.collisions;
            local.leaked += u64::from(outcome.leaked);
        }
        if let Ok(mut slot) = slots[chunk_idx].lock() {
            *slot = Some(local);
        }
    });

    let mut merged = BatchOutcome {
        tally_buffers: tallies.map_or_else(TallyBuffers::default, |engine| TallyBuffers {
            per_tally: engine
                .tallies
                .iter()
                .map(|tally| vec![0.0; tally.values_len()])
                .collect(),
        }),
        ..BatchOutcome::default()
    };
    for slot in slots {
        let Some(chunk) = slot.into_inner().ok().flatten() else {
            return Err(crate::error::NeutronicsError::Transport(
                "worker chunk did not produce an outcome".to_string(),
            ));
        };
        merged.bank.extend(chunk.bank);
        merged.k_track_length += chunk.k_track_length;
        merged.k_collision += chunk.k_collision;
        merged.k_absorption += chunk.k_absorption;
        merged.collisions += chunk.collisions;
        merged.leaked += chunk.leaked;
        if tallies.is_some() {
            for (dst, src) in merged
                .tally_buffers
                .per_tally
                .iter_mut()
                .zip(&chunk.tally_buffers.per_tally)
            {
                for (a, b) in dst.iter_mut().zip(src) {
                    *a += *b;
                }
            }
        }
    }
    Ok(merged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::{AnalyticPhysics, MacroscopicXs};
    use crate::rng::ParticleRng;
    use splinther_geom::sdf::{SdfNode, SdfWorld};

    fn infinite_sphere_world() -> SdfWorld {
        SdfWorld::new(
            SdfNode::Sphere {
                center: DVec3::ZERO,
                radius: 1.0e6,
            },
            RegionId(1),
        )
    }

    fn xs() -> MacroscopicXs {
        MacroscopicXs {
            total: 1.0,
            elastic: 0.6,
            capture: 0.1,
            fission: 0.3,
            nu_bar: 2.5,
        }
    }

    #[test]
    fn single_particle_scores_analytical_estimators() {
        let world = infinite_sphere_world();
        let physics =
            AnalyticPhysics::one_group(RegionId(1), xs()).unwrap_or_else(|e| panic!("{e}"));
        let mut rng = ParticleRng::new(1, 0, 0);
        let source = BankedNeutron::new(DVec3::ZERO, DVec3::X, 1.0, 1.0);
        let outcome = track_particle(
            &world,
            &physics,
            &source,
            &mut rng,
            &TransportSettings::default(),
            None,
            None,
        );
        assert!(outcome.k_collision > 0.0);
        assert!(outcome.k_track_length > 0.0);
        assert_ne!(outcome.bank.len(), 0);
        assert!(!outcome.leaked);
    }

    #[test]
    fn delta_tracking_deterministic_for_seed() {
        let world = infinite_sphere_world();
        let physics =
            AnalyticPhysics::one_group(RegionId(1), xs()).unwrap_or_else(|e| panic!("{e}"));
        let settings = TransportSettings {
            tracking: TrackingMode::Delta,
            ..TransportSettings::default()
        };
        let source = BankedNeutron::new(DVec3::ZERO, DVec3::X, 1.0, 1.0);
        let mut rng1 = ParticleRng::new(9, 0, 0);
        let mut rng2 = ParticleRng::new(9, 0, 0);
        let a = track_particle(&world, &physics, &source, &mut rng1, &settings, None, None);
        let b = track_particle(&world, &physics, &source, &mut rng2, &settings, None, None);
        assert_eq!(a.k_collision.to_bits(), b.k_collision.to_bits());
        assert_eq!(a.bank.len(), b.bank.len());
    }
}
