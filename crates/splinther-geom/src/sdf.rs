//! Differentiable implicit signed distance fields (SDFs) and sphere-tracing.
//!
//! Negative values are inside a solid region, positive values are outside.
//! Analytical gradients are provided for every node so topology optimizers and
//! boundary-projection routines can use them directly.
//!
//! # Example
//!
//! ```
//! use splinther_geom::sdf::{SdfNode, SdfWorld};
//! use splinther_geom::traits::{Ray, RegionId, SpatialWorld};
//! use glam::DVec3;
//!
//! let sphere = SdfNode::Sphere { center: DVec3::ZERO, radius: 1.0 };
//! let world = SdfWorld::new(sphere, RegionId(1));
//! let hit = world
//!     .distance_to_boundary(Ray::new(DVec3::ZERO, DVec3::X), RegionId(1))
//!     .unwrap();
//! assert!((hit.distance - 1.0).abs() < 1e-6);
//! ```

use glam::DVec3;

use crate::error::{GeomError, Result};
use crate::traits::{Ray, RayHit, RegionId, SpatialWorld};

/// Signed distance query interface with analytical gradient.
pub trait Sdf {
    /// Signed distance: negative inside, positive outside.
    fn distance(&self, point: DVec3) -> f64;

    /// Analytical gradient of [`Sdf::distance`] (unit-length away from medial axes).
    fn gradient(&self, point: DVec3) -> DVec3;
}

/// Differentiable SDF expression tree.
#[derive(Debug, Clone, PartialEq)]
pub enum SdfNode {
    /// Sphere primitive.
    Sphere {
        /// Sphere centre.
        center: DVec3,
        /// Sphere radius.
        radius: f64,
    },
    /// Finite capped cylinder aligned with the z axis.
    ZCylinder {
        /// Cylinder centre (mid-height).
        center: DVec3,
        /// Cylinder radius.
        radius: f64,
        /// Half-height along z.
        half_height: f64,
    },
    /// Infinite-in-z regular hexagonal prism (flats perpendicular to x).
    HexPrismZ {
        /// Centre x coordinate.
        center_x: f64,
        /// Centre y coordinate.
        center_y: f64,
        /// Flat-to-flat distance.
        flat_to_flat: f64,
    },
    /// Hard union (minimum distance) of two children.
    Union {
        /// First child.
        a: Box<SdfNode>,
        /// Second child.
        b: Box<SdfNode>,
    },
    /// Hard intersection (maximum distance) of two children.
    Intersection {
        /// First child.
        a: Box<SdfNode>,
        /// Second child.
        b: Box<SdfNode>,
    },
    /// Smooth union with blend radius `k > 0`.
    SmoothUnion {
        /// First child.
        a: Box<SdfNode>,
        /// Second child.
        b: Box<SdfNode>,
        /// Blend radius in centimetres.
        k: f64,
    },
    /// Smooth subtraction `a \ b` with blend radius `k > 0`.
    SmoothSubtract {
        /// Base solid.
        base: Box<SdfNode>,
        /// Solid being removed.
        sub: Box<SdfNode>,
        /// Blend radius in centimetres.
        k: f64,
    },
}

impl SdfNode {
    /// Validate primitives and smoothing parameters recursively.
    ///
    /// # Errors
    ///
    /// Returns [`GeomError::InvalidParameter`] for non-positive radii/sizes.
    pub fn validate(&self) -> Result<()> {
        let positive = |value: f64, name: &str| -> Result<()> {
            if value.is_finite() && value > 0.0 {
                Ok(())
            } else {
                Err(GeomError::InvalidParameter(format!(
                    "{name} must be finite and positive, got {value}"
                )))
            }
        };
        match self {
            SdfNode::Sphere { radius, .. } => positive(*radius, "SDF sphere radius"),
            SdfNode::ZCylinder {
                radius,
                half_height,
                ..
            } => {
                positive(*radius, "SDF cylinder radius")?;
                positive(*half_height, "SDF cylinder half_height")
            }
            SdfNode::HexPrismZ { flat_to_flat, .. } => {
                positive(*flat_to_flat, "SDF hex prism flat_to_flat")
            }
            SdfNode::Union { a, b } | SdfNode::Intersection { a, b } => {
                a.validate()?;
                b.validate()
            }
            SdfNode::SmoothUnion { a, b, k } => {
                positive(*k, "smooth union k")?;
                a.validate()?;
                b.validate()
            }
            SdfNode::SmoothSubtract { base, sub, k } => {
                positive(*k, "smooth subtract k")?;
                base.validate()?;
                sub.validate()
            }
        }
    }

    /// Evaluate `(distance, gradient)` together to share computation.
    #[must_use]
    pub fn value_and_gradient(&self, point: DVec3) -> (f64, DVec3) {
        match self {
            SdfNode::Sphere { center, radius } => {
                let delta = point - *center;
                let len = delta.length();
                let grad = if len > 1e-30 { delta / len } else { DVec3::Z };
                (len - radius, grad)
            }
            SdfNode::ZCylinder {
                center,
                radius,
                half_height,
            } => {
                let dx = point.x - center.x;
                let dy = point.y - center.y;
                let dz = point.z - center.z;
                let rho = (dx * dx + dy * dy).sqrt();
                let radial = if rho > 1e-30 {
                    DVec3::new(dx / rho, dy / rho, 0.0)
                } else {
                    DVec3::X
                };
                let dr = rho - radius;
                let dz_abs = dz.abs() - half_height;
                let sign_z = if dz >= 0.0 { 1.0 } else { -1.0 };
                if dr > 0.0 || dz_abs > 0.0 {
                    let dr_pos = dr.max(0.0);
                    let dz_pos = dz_abs.max(0.0);
                    let d = (dr_pos * dr_pos + dz_pos * dz_pos).sqrt();
                    if d > 1e-30 {
                        let grad = radial * (dr_pos / d) + DVec3::Z * (sign_z * dz_pos / d);
                        (d, grad)
                    } else {
                        (0.0, radial)
                    }
                } else if dr > dz_abs {
                    (dr, radial)
                } else {
                    (dz_abs, DVec3::Z * sign_z)
                }
            }
            SdfNode::HexPrismZ {
                center_x,
                center_y,
                flat_to_flat,
            } => {
                let (d, grad) =
                    hex_prism_sdf(point.x - center_x, point.y - center_y, *flat_to_flat);
                (d, grad)
            }
            SdfNode::Union { a, b } => {
                let (da, ga) = a.value_and_gradient(point);
                let (db, gb) = b.value_and_gradient(point);
                if da <= db { (da, ga) } else { (db, gb) }
            }
            SdfNode::Intersection { a, b } => {
                let (da, ga) = a.value_and_gradient(point);
                let (db, gb) = b.value_and_gradient(point);
                if da >= db { (da, ga) } else { (db, gb) }
            }
            SdfNode::SmoothUnion { a, b, k } => {
                let (da, ga) = a.value_and_gradient(point);
                let (db, gb) = b.value_and_gradient(point);
                smooth_min(da, ga, db, gb, *k)
            }
            SdfNode::SmoothSubtract { base, sub, k } => {
                let (dbase, gbase) = base.value_and_gradient(point);
                let (dsub, gsub) = sub.value_and_gradient(point);
                let (d, grad) = smooth_min(-dbase, -gbase, dsub, gsub, *k);
                (-d, -grad)
            }
        }
    }
}

impl Sdf for SdfNode {
    fn distance(&self, point: DVec3) -> f64 {
        self.value_and_gradient(point).0
    }

    fn gradient(&self, point: DVec3) -> DVec3 {
        self.value_and_gradient(point).1
    }
}

fn smooth_min(d1: f64, g1: DVec3, d2: f64, g2: DVec3, k: f64) -> (f64, DVec3) {
    if k <= 0.0 {
        return if d1 <= d2 { (d1, g1) } else { (d2, g2) };
    }
    let raw_h = 0.5 + 0.5 * (d2 - d1) / k;
    if raw_h <= 0.0 {
        return (d2, g2);
    }
    if raw_h >= 1.0 {
        return (d1, g1);
    }
    let h = raw_h;
    let value = d1 * h + d2 * (1.0 - h) - k * h * (1.0 - h);
    let dh_dd1 = -0.5 / k;
    let dh_dd2 = 0.5 / k;
    let common = d1 - d2 - k * (1.0 - 2.0 * h);
    let df_dd1 = h + common * dh_dd1;
    let df_dd2 = (1.0 - h) + common * dh_dd2;
    let grad = g1 * df_dd1 + g2 * df_dd2;
    (value, grad)
}

fn hex_prism_sdf(dx: f64, dy: f64, flat_to_flat: f64) -> (f64, DVec3) {
    let a = flat_to_flat * 0.5;
    let s3 = 3.0_f64.sqrt() / 2.0;
    let v0 = dx;
    let v1 = 0.5 * dx + s3 * dy;
    let v2 = 0.5 * dx - s3 * dy;
    let candidates = [
        (v0.abs(), if v0 >= 0.0 { 1.0 } else { -1.0 }, 0.0),
        (
            v1.abs(),
            if v1 >= 0.0 { 0.5 } else { -0.5 },
            if v1 >= 0.0 { s3 } else { -s3 },
        ),
        (
            v2.abs(),
            if v2 >= 0.0 { 0.5 } else { -0.5 },
            if v2 >= 0.0 { -s3 } else { s3 },
        ),
    ];
    let mut best = candidates[0];
    for candidate in &candidates[1..] {
        if candidate.0 > best.0 {
            best = *candidate;
        }
    }
    (best.0 - a, DVec3::new(best.1, best.2, 0.0))
}

/// Sphere-tracing SDF world implementing [`SpatialWorld`].
#[derive(Debug, Clone)]
pub struct SdfWorld {
    root: SdfNode,
    region: RegionId,
    tolerance: f64,
    max_steps: u32,
}

impl SdfWorld {
    /// Construct an SDF world with default tolerance `1e-9 cm` and 4096 steps.
    #[must_use]
    pub fn new(root: SdfNode, region: RegionId) -> Self {
        Self {
            root,
            region,
            tolerance: 1e-9,
            max_steps: 4096,
        }
    }

    /// Override the surface hit tolerance in centimetres.
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Borrow the root SDF node.
    #[must_use]
    pub fn root(&self) -> &SdfNode {
        &self.root
    }

    /// Sphere-trace the root SDF along `ray` from `t = 0`.
    ///
    /// # Errors
    ///
    /// Returns [`GeomError::Unsupported`] if no surface is reached within the
    /// step limit.
    pub fn sphere_trace(&self, ray: Ray) -> Result<RayHit> {
        let mut t = 0.0;
        for _ in 0..self.max_steps {
            let point = ray.at(t);
            let (d, grad) = self.root.value_and_gradient(point);
            if t > 1e-12 && d.abs() < self.tolerance {
                let mut normal = grad.normalize_or_zero();
                if normal.length_squared() < 0.5 {
                    normal = -ray.direction;
                }
                if normal.dot(ray.direction) < 0.0 {
                    normal = -normal;
                }
                return Ok(RayHit {
                    distance: t,
                    normal,
                    boundary_id: 0,
                });
            }
            let step = d.abs().max(self.tolerance * 0.5);
            t += step;
            if !t.is_finite() || t > 1e12 {
                break;
            }
        }
        Err(GeomError::Unsupported(format!(
            "sphere trace did not converge within {} steps",
            self.max_steps
        )))
    }
}

impl SpatialWorld for SdfWorld {
    fn locate(&self, point: DVec3) -> Option<RegionId> {
        if self.root.distance(point) <= 0.0 {
            Some(self.region)
        } else {
            None
        }
    }

    fn distance_to_boundary(&self, ray: Ray, current_region: RegionId) -> Option<RayHit> {
        if current_region != self.region {
            return None;
        }
        self.sphere_trace(ray).ok()
    }

    fn signed_distance(&self, point: DVec3, region: RegionId) -> (f64, DVec3) {
        if region != self.region {
            return (f64::INFINITY, DVec3::NEG_Y);
        }
        self.root.value_and_gradient(point)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)
        }
    }

    fn check_gradient(node: &SdfNode, points: &[DVec3]) {
        let h = 1e-6;
        for &p in points {
            let (_, grad) = node.value_and_gradient(p);
            let numeric = DVec3::new(
                (node.distance(p + DVec3::X * h) - node.distance(p - DVec3::X * h)) / (2.0 * h),
                (node.distance(p + DVec3::Y * h) - node.distance(p - DVec3::Y * h)) / (2.0 * h),
                (node.distance(p + DVec3::Z * h) - node.distance(p - DVec3::Z * h)) / (2.0 * h),
            );
            let err = (grad - numeric).length();
            assert!(
                err < 1e-6,
                "gradient mismatch at {p:?}: analytical {grad:?}, numeric {numeric:?}, err {err}"
            );
        }
    }

    fn sample_points(seed: u64, count: usize) -> Vec<DVec3> {
        let mut rng = Lcg(seed);
        (0..count)
            .map(|_| {
                DVec3::new(
                    (rng.next() * 2.0 - 1.0) * 2.5,
                    (rng.next() * 2.0 - 1.0) * 2.5,
                    (rng.next() * 2.0 - 1.0) * 2.5,
                )
            })
            .collect()
    }

    #[test]
    fn analytical_gradients_match_finite_differences() {
        let points = sample_points(0xA11CE, 200);

        let sphere = SdfNode::Sphere {
            center: DVec3::new(0.2, -0.1, 0.3),
            radius: 0.9,
        };
        check_gradient(&sphere, &points);

        let cylinder = SdfNode::ZCylinder {
            center: DVec3::new(0.0, 0.0, 0.0),
            radius: 0.8,
            half_height: 1.1,
        };
        check_gradient(&cylinder, &points);

        let hex = SdfNode::HexPrismZ {
            center_x: 0.0,
            center_y: 0.0,
            flat_to_flat: 1.88,
        };
        // Keep away from px/py hex medial axes.
        let hex_points: Vec<DVec3> = points
            .iter()
            .copied()
            .filter(|p| p.x.abs() > 0.05 && p.y.abs() > 0.05)
            .collect();
        check_gradient(&hex, &hex_points);

        let union = SdfNode::SmoothUnion {
            a: Box::new(sphere.clone()),
            b: Box::new(cylinder.clone()),
            k: 0.3,
        };
        check_gradient(&union, &points);

        let subtract = SdfNode::SmoothSubtract {
            base: Box::new(hex.clone()),
            sub: Box::new(sphere.clone()),
            k: 0.25,
        };
        check_gradient(&subtract, &hex_points);
    }

    #[test]
    fn sphere_trace_matches_analytic_sphere_and_cylinder() {
        let sphere = SdfNode::Sphere {
            center: DVec3::ZERO,
            radius: 1.0,
        };
        let world = SdfWorld::new(sphere, RegionId(1));
        let ray = Ray::new(DVec3::new(0.1, 0.2, 0.3), DVec3::new(1.0, 1.0, 1.0));
        let hit = world.sphere_trace(ray).unwrap_or_else(|e| panic!("{e}"));
        let hit_point = ray.at(hit.distance);
        assert!(
            (hit_point.length() - 1.0).abs() < 1e-7,
            "hit point {hit_point:?}"
        );

        let cyl = SdfNode::ZCylinder {
            center: DVec3::ZERO,
            radius: 0.6225,
            half_height: 39.65,
        };
        let cyl_world = SdfWorld::new(cyl, RegionId(2));
        let hit = cyl_world
            .sphere_trace(Ray::new(DVec3::new(0.0, 0.0, 0.0), DVec3::X))
            .unwrap_or_else(|e| panic!("{e}"));
        assert!((hit.distance - 0.6225).abs() < 1e-7);
    }

    #[test]
    fn smooth_union_blends_channel_junction() {
        let a = SdfNode::Sphere {
            center: DVec3::new(-0.4, 0.0, 0.0),
            radius: 0.5,
        };
        let b = SdfNode::Sphere {
            center: DVec3::new(0.4, 0.0, 0.0),
            radius: 0.5,
        };
        let hard = SdfNode::Union {
            a: Box::new(a.clone()),
            b: Box::new(b.clone()),
        };
        let smooth = SdfNode::SmoothUnion {
            a: Box::new(a),
            b: Box::new(b),
            k: 0.2,
        };
        let p = DVec3::new(0.0, 0.45, 0.0);
        assert!(smooth.distance(p) < hard.distance(p));
    }
}
