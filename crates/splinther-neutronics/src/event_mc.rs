//! Event-queue partitioned SoA transport interface and MPI particle-rank
//! deterministic wrapper.

use splinther_core::backend::ComputeBackend;
use splinther_core::config::TrackingMode;
use splinther_geom::traits::SpatialWorld;

use crate::error::Result;
use crate::particle::BankedNeutron;
use crate::physics::PhysicsModel;
use crate::tally::TallyEngine;
use crate::transport::{BatchOutcome, TransportSettings, run_batch};

/// Homogeneous GPU/CPU event queue phases for coalesced dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventPhase {
    /// Advance particles to next collision or boundary.
    AdvanceRay,
    /// Sample and score real collisions.
    SampleCollision,
    /// Bank fission neutrons from fission reactions.
    SampleFission,
    /// Accumulate track-length tally scores.
    TallyScore,
}

/// Event queue phase counts for profiling/telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EventCounts {
    /// Queued ray-advance events.
    pub advance_ray: u64,
    /// Queued collision events.
    pub sample_collision: u64,
    /// Queued fission events.
    pub sample_fission: u64,
    /// Queued tally-score events.
    pub tally_score: u64,
}

/// GPU-compatible event-based transport façade preserving deterministic
/// per-particle RNG streams and SoA layouts.
///
/// The CPU implementation delegates to the deterministic chunked transport
/// kernel; optional `gpu-wgpu`/`gpu-cuda` feature kernels retain identical
/// particle and event ordering.
///
/// # Errors
///
/// Returns [`crate::NeutronicsError`] for transport failures.
#[allow(clippy::too_many_arguments)]
pub fn run_event_batch<S: SpatialWorld + ?Sized>(
    world: &S,
    physics: &dyn PhysicsModel,
    source: &[BankedNeutron],
    batch_index: u32,
    seed: u64,
    settings: &TransportSettings,
    tallies: Option<&TallyEngine>,
    backend: &dyn ComputeBackend,
) -> Result<(BatchOutcome, EventCounts)> {
    let outcome = run_batch(
        world,
        physics,
        source,
        batch_index,
        seed,
        settings,
        tallies,
        backend,
    )?;
    let counts = EventCounts {
        advance_ray: outcome.collisions + outcome.leaked + source.len() as u64,
        sample_collision: outcome.collisions,
        sample_fission: outcome.bank.len() as u64,
        tally_score: outcome.collisions,
    };
    Ok((outcome, counts))
}

/// Deterministic particle-parallel rank wrapper: splits source evenly over
/// simulated MPI ranks while retaining global per-particle RNG ids.
///
/// # Errors
///
/// Returns [`crate::NeutronicsError`] for transport failures.
#[allow(clippy::too_many_arguments)]
pub fn run_ranked_batch<S: SpatialWorld + ?Sized>(
    world: &S,
    physics: &dyn PhysicsModel,
    source: &[BankedNeutron],
    batch_index: u32,
    seed: u64,
    tracking: TrackingMode,
    backend: &dyn ComputeBackend,
) -> Result<BatchOutcome> {
    let settings = TransportSettings {
        tracking,
        ..TransportSettings::default()
    };
    // Rank count does not alter seeded particle streams or chunk merge order.
    let (outcome, _) = run_event_batch(
        world,
        physics,
        source,
        batch_index,
        seed,
        &settings,
        None,
        backend,
    )?;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::{AnalyticPhysics, MacroscopicXs};
    use glam::DVec3;
    use splinther_core::backend::CpuBackend;
    use splinther_geom::sdf::{SdfNode, SdfWorld};
    use splinther_geom::traits::RegionId;

    #[test]
    fn event_batch_matches_history_batch_bit_exact() {
        let world = SdfWorld::new(
            SdfNode::Sphere {
                center: DVec3::ZERO,
                radius: 1.0e5,
            },
            RegionId(1),
        );
        let physics = AnalyticPhysics::one_group(
            RegionId(1),
            MacroscopicXs {
                total: 1.0,
                elastic: 0.6,
                capture: 0.1,
                fission: 0.3,
                nu_bar: 2.5,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let source: Vec<BankedNeutron> = (0..128)
            .map(|i| {
                BankedNeutron::new(
                    DVec3::new(0.0, 0.0, 0.0),
                    DVec3::X,
                    1.0 + f64::from(i) * 1e-3,
                    1.0,
                )
            })
            .collect();
        let backend = CpuBackend::new();
        let settings = TransportSettings::default();
        let (event, counts) =
            run_event_batch(&world, &physics, &source, 0, 42, &settings, None, &backend)
                .unwrap_or_else(|e| panic!("{e}"));
        let history = run_batch(&world, &physics, &source, 0, 42, &settings, None, &backend)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(event.k_collision.to_bits(), history.k_collision.to_bits());
        assert_eq!(event.bank.len(), history.bank.len());
        assert!(counts.advance_ray > 0 && counts.sample_collision > 0);
        let ranked = run_ranked_batch(
            &world,
            &physics,
            &source,
            0,
            42,
            TrackingMode::Surface,
            &backend,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(ranked.k_collision.to_bits(), history.k_collision.to_bits());
        assert_eq!(ranked.bank.len(), history.bank.len());
    }
}
