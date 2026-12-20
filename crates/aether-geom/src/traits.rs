//! Unified spatial query contract shared by CSG, mesh, and SDF worlds.

use glam::DVec3;

/// Unique identifier for a geometric region / material zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RegionId(pub u32);

/// Boundary condition applied when a particle crosses a surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BoundaryCondition {
    /// Particle passes through the boundary.
    #[default]
    Transmissive,
    /// Particle is absorbed / killed at the boundary.
    Vacuum,
    /// Particle is specularly reflected.
    Reflective,
    /// Particle wraps around to the opposite periodic face.
    Periodic,
}

/// A ray with a unit-normalized direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    /// Ray origin in centimetres.
    pub origin: DVec3,
    /// Unit-normalized direction vector.
    pub direction: DVec3,
}

impl Ray {
    /// Construct a ray, normalizing `direction` if needed.
    ///
    /// # Panics
    ///
    /// Panics if `direction` has zero length.
    #[must_use]
    pub fn new(origin: DVec3, direction: DVec3) -> Self {
        Self {
            origin,
            direction: direction.normalize(),
        }
    }

    /// Construct a ray from an already unit-normalized direction.
    #[must_use]
    pub const fn from_unit(origin: DVec3, direction: DVec3) -> Self {
        Self { origin, direction }
    }

    /// Point at distance `t` along the ray.
    #[must_use]
    pub fn at(&self, t: f64) -> DVec3 {
        self.origin + self.direction * t
    }
}

/// Result of an exact boundary query along a ray.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// Positive distance to the boundary in centimetres.
    pub distance: f64,
    /// Outward unit normal at the hit point.
    pub normal: DVec3,
    /// Surface / boundary tag used for boundary conditions.
    pub boundary_id: u32,
}

/// Core geometry interface implemented by CSG, unstructured mesh, and SDF worlds.
pub trait SpatialWorld: Send + Sync {
    /// Returns the [`RegionId`] containing `point`, or `None` if outside the universe.
    fn locate(&self, point: DVec3) -> Option<RegionId>;

    /// Computes exact distance to the nearest boundary leaving `current_region`
    /// along `ray`.
    fn distance_to_boundary(&self, ray: Ray, current_region: RegionId) -> Option<RayHit>;

    /// Differentiable query: returns `(signed_distance, gradient)` to the nearest
    /// boundary of `region`. Negative inside, positive outside.
    fn signed_distance(&self, point: DVec3, region: RegionId) -> (f64, DVec3);

    /// Boundary condition applied to a ray hit with `boundary_id`.
    /// Defaults to vacuum leakage when the world does not expose surface BCs.
    fn boundary_condition(&self, _boundary_id: u32) -> BoundaryCondition {
        BoundaryCondition::Vacuum
    }
}
