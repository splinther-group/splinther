//! Analytical constructive solid geometry (CSG).
//!
//! Surfaces evaluate a signed function `f(p)` that is negative inside the
//! primitive and positive outside. A region boolean expression uses
//! half-space tokens `-id` (inside primitive `f <= 0`) and `+id` (outside
//! primitive `f >= 0`), combined with `&` (intersection), `|` (union), `~`
//! (complement), and parentheses.
//!
//! # Example
//!
//! ```
//! use splinther_geom::csg::{parse_expression, CsgWorld, Surface, SurfaceKind};
//! use splinther_geom::traits::{BoundaryCondition, Ray, RegionId, SpatialWorld};
//! use glam::DVec3;
//!
//! let mut world = CsgWorld::new();
//! world.add_surface(Surface::new(1, SurfaceKind::ZCylinder { center_x: 0.0, center_y: 0.0, radius: 0.5 }, BoundaryCondition::Transmissive));
//! world.add_surface(Surface::new(2, SurfaceKind::HexPrismZ { center_x: 0.0, center_y: 0.0, flat_to_flat: 2.0 }, BoundaryCondition::Reflective));
//! let fuel = parse_expression("-1 & -2", &world).unwrap();
//! let moderator = parse_expression("+1 & -2", &world).unwrap();
//! world.add_region(splinther_geom::csg::CsgRegion::new(RegionId(1), "fuel", fuel));
//! world.add_region(splinther_geom::csg::CsgRegion::new(RegionId(2), "moderator", moderator));
//! assert_eq!(world.locate(DVec3::new(0.1, 0.0, 0.0)), Some(RegionId(1)));
//! let hit = world.distance_to_boundary(Ray::new(DVec3::new(0.0, 0.0, 0.0), DVec3::X), RegionId(1));
//! assert!((hit.unwrap().distance - 0.5).abs() < 1e-12);
//! ```

use std::collections::BTreeMap;

use glam::DVec3;

use crate::BUMP_EPSILON_CM;
use crate::error::{GeomError, Result};
use crate::traits::{BoundaryCondition, Ray, RayHit, RegionId, SpatialWorld};

/// Tolerance used for surface membership and intersection checks.
const SURFACE_TOL: f64 = 1e-11;

/// Half-space sense relative to a primitive surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sense {
    /// Outside the primitive (`f >= 0`), written `+id`.
    Positive,
    /// Inside the primitive (`f <= 0`), written `-id`.
    Negative,
}

/// Analytical surface primitives supported in Phase 0.
#[derive(Debug, Clone, PartialEq)]
pub enum SurfaceKind {
    /// Infinite plane defined by a point and unit normal.
    Plane {
        /// A point on the plane in centimetres.
        point: DVec3,
        /// Unit normal vector.
        normal: DVec3,
    },
    /// Sphere.
    Sphere {
        /// Centre in centimetres.
        center: DVec3,
        /// Radius in centimetres.
        radius: f64,
    },
    /// Infinite cylinder aligned with the z axis.
    ZCylinder {
        /// Centre x coordinate in centimetres.
        center_x: f64,
        /// Centre y coordinate in centimetres.
        center_y: f64,
        /// Radius in centimetres.
        radius: f64,
    },
    /// Infinite cylinder aligned with the x axis.
    XCylinder {
        /// Centre y coordinate in centimetres.
        center_y: f64,
        /// Centre z coordinate in centimetres.
        center_z: f64,
        /// Radius in centimetres.
        radius: f64,
    },
    /// Infinite cylinder aligned with the y axis.
    YCylinder {
        /// Centre x coordinate in centimetres.
        center_x: f64,
        /// Centre z coordinate in centimetres.
        center_z: f64,
        /// Radius in centimetres.
        radius: f64,
    },
    /// Infinite-in-z regular hexagonal prism with flats perpendicular to x.
    HexPrismZ {
        /// Centre x coordinate in centimetres.
        center_x: f64,
        /// Centre y coordinate in centimetres.
        center_y: f64,
        /// Flat-to-flat distance in centimetres.
        flat_to_flat: f64,
    },
}

/// A tagged surface with an associated boundary condition.
#[derive(Debug, Clone, PartialEq)]
pub struct Surface {
    /// Surface identifier used in boolean expressions.
    pub id: u32,
    /// Primitive geometry.
    pub kind: SurfaceKind,
    /// Boundary condition when a particle crosses this surface.
    pub boundary: BoundaryCondition,
}

impl Surface {
    /// Construct a surface with validation.
    ///
    /// # Errors
    ///
    /// Returns [`GeomError::InvalidParameter`] for non-positive radii or sizes.
    pub fn try_new(id: u32, kind: SurfaceKind, boundary: BoundaryCondition) -> Result<Self> {
        Self::validate_kind(&kind)?;
        Ok(Self { id, kind, boundary })
    }

    /// Construct a surface, panicking on invalid parameters.
    ///
    /// # Panics
    ///
    /// Panics if radii or flat-to-flat size are non-positive.
    #[must_use]
    pub fn new(id: u32, kind: SurfaceKind, boundary: BoundaryCondition) -> Self {
        Self::try_new(id, kind, boundary)
            .unwrap_or_else(|err| panic!("invalid surface {id}: {err}"))
    }

    fn validate_kind(kind: &SurfaceKind) -> Result<()> {
        let positive = |value: f64, name: &str| -> Result<()> {
            if value.is_finite() && value > 0.0 {
                Ok(())
            } else {
                Err(GeomError::InvalidParameter(format!(
                    "{name} must be finite and positive, got {value}"
                )))
            }
        };
        match kind {
            SurfaceKind::Plane { normal, .. } => {
                if normal.length_squared() < 1e-24 || !normal.is_finite() {
                    return Err(GeomError::InvalidParameter(
                        "plane normal must be finite and non-zero".to_string(),
                    ));
                }
                Ok(())
            }
            SurfaceKind::Sphere { radius, .. } => positive(*radius, "sphere radius"),
            SurfaceKind::ZCylinder { radius, .. }
            | SurfaceKind::XCylinder { radius, .. }
            | SurfaceKind::YCylinder { radius, .. } => positive(*radius, "cylinder radius"),
            SurfaceKind::HexPrismZ { flat_to_flat, .. } => {
                positive(*flat_to_flat, "hex prism flat_to_flat")
            }
        }
    }

    /// Signed function: negative inside the primitive, positive outside.
    #[must_use]
    pub fn signed_function(&self, point: DVec3) -> f64 {
        match &self.kind {
            SurfaceKind::Plane { point: p0, normal } => (point - *p0).dot(*normal),
            SurfaceKind::Sphere { center, radius } => (point - *center).length() - *radius,
            SurfaceKind::ZCylinder {
                center_x,
                center_y,
                radius,
            } => {
                let dx = point.x - center_x;
                let dy = point.y - center_y;
                (dx * dx + dy * dy).sqrt() - radius
            }
            SurfaceKind::XCylinder {
                center_y,
                center_z,
                radius,
            } => {
                let dy = point.y - center_y;
                let dz = point.z - center_z;
                (dy * dy + dz * dz).sqrt() - radius
            }
            SurfaceKind::YCylinder {
                center_x,
                center_z,
                radius,
            } => {
                let dx = point.x - center_x;
                let dz = point.z - center_z;
                (dx * dx + dz * dz).sqrt() - radius
            }
            SurfaceKind::HexPrismZ {
                center_x,
                center_y,
                flat_to_flat,
            } => hex_signed_2d(point.x - center_x, point.y - center_y, *flat_to_flat),
        }
    }

    /// Gradient of [`Surface::signed_function`].
    #[must_use]
    pub fn gradient(&self, point: DVec3) -> DVec3 {
        match &self.kind {
            SurfaceKind::Plane { normal, .. } => *normal,
            SurfaceKind::Sphere { center, radius: _ } => {
                let delta = point - *center;
                let len = delta.length();
                if len > 1e-30 { delta / len } else { DVec3::Z }
            }
            SurfaceKind::ZCylinder {
                center_x, center_y, ..
            } => {
                let delta = DVec3::new(point.x - center_x, point.y - center_y, 0.0);
                let len = delta.length();
                if len > 1e-30 { delta / len } else { DVec3::X }
            }
            SurfaceKind::XCylinder {
                center_y, center_z, ..
            } => {
                let delta = DVec3::new(0.0, point.y - center_y, point.z - center_z);
                let len = delta.length();
                if len > 1e-30 { delta / len } else { DVec3::Y }
            }
            SurfaceKind::YCylinder {
                center_x, center_z, ..
            } => {
                let delta = DVec3::new(point.x - center_x, 0.0, point.z - center_z);
                let len = delta.length();
                if len > 1e-30 { delta / len } else { DVec3::X }
            }
            SurfaceKind::HexPrismZ {
                center_x,
                center_y,
                flat_to_flat,
            } => {
                let (f, grad) =
                    hex_signed_grad_2d(point.x - center_x, point.y - center_y, *flat_to_flat);
                let _ = f;
                grad
            }
        }
    }

    /// Positive ray parameters `t > 0` where the ray intersects this surface.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn ray_intersections(&self, ray: Ray) -> Vec<f64> {
        let o = ray.origin;
        let d = ray.direction;
        let mut hits = Vec::new();
        match &self.kind {
            SurfaceKind::Plane { point, normal } => {
                let denom = d.dot(*normal);
                if denom.abs() > 1e-15 {
                    let t = (*point - o).dot(*normal) / denom;
                    if t > SURFACE_TOL {
                        hits.push(t);
                    }
                }
            }
            SurfaceKind::Sphere { center, radius } => {
                let oc = o - *center;
                let b = oc.dot(d);
                let c = oc.dot(oc) - radius * radius;
                let disc = b * b - c;
                if disc >= 0.0 {
                    let sqrt = disc.sqrt();
                    for t in [-b - sqrt, -b + sqrt] {
                        if t > SURFACE_TOL {
                            hits.push(t);
                        }
                    }
                }
            }
            SurfaceKind::ZCylinder {
                center_x,
                center_y,
                radius,
            } => {
                let ox = o.x - center_x;
                let oy = o.y - center_y;
                let a = d.x * d.x + d.y * d.y;
                if a > 1e-15 {
                    let b = ox * d.x + oy * d.y;
                    let c = ox * ox + oy * oy - radius * radius;
                    let disc = b * b - a * c;
                    if disc >= 0.0 {
                        let sqrt = disc.sqrt();
                        for t in [(-b - sqrt) / a, (-b + sqrt) / a] {
                            if t > SURFACE_TOL {
                                hits.push(t);
                            }
                        }
                    }
                }
            }
            SurfaceKind::XCylinder {
                center_y,
                center_z,
                radius,
            } => {
                let oy = o.y - center_y;
                let oz = o.z - center_z;
                let a = d.y * d.y + d.z * d.z;
                if a > 1e-15 {
                    let b = oy * d.y + oz * d.z;
                    let c = oy * oy + oz * oz - radius * radius;
                    let disc = b * b - a * c;
                    if disc >= 0.0 {
                        let sqrt = disc.sqrt();
                        for t in [(-b - sqrt) / a, (-b + sqrt) / a] {
                            if t > SURFACE_TOL {
                                hits.push(t);
                            }
                        }
                    }
                }
            }
            SurfaceKind::YCylinder {
                center_x,
                center_z,
                radius,
            } => {
                let ox = o.x - center_x;
                let oz = o.z - center_z;
                let a = d.x * d.x + d.z * d.z;
                if a > 1e-15 {
                    let b = ox * d.x + oz * d.z;
                    let c = ox * ox + oz * oz - radius * radius;
                    let disc = b * b - a * c;
                    if disc >= 0.0 {
                        let sqrt = disc.sqrt();
                        for t in [(-b - sqrt) / a, (-b + sqrt) / a] {
                            if t > SURFACE_TOL {
                                hits.push(t);
                            }
                        }
                    }
                }
            }
            SurfaceKind::HexPrismZ {
                center_x,
                center_y,
                flat_to_flat,
            } => {
                let a = flat_to_flat * 0.5;
                let dx = o.x - center_x;
                let dy = o.y - center_y;
                let normals = hex_normals();
                for normal in normals {
                    let n = DVec3::new(normal[0], normal[1], 0.0);
                    let denom = d.dot(n);
                    if denom.abs() < 1e-15 {
                        continue;
                    }
                    for sign in [-1.0_f64, 1.0_f64] {
                        let rhs = sign * a;
                        let t = (rhs - (dx * n.x + dy * n.y)) / denom;
                        if t <= SURFACE_TOL {
                            continue;
                        }
                        let px = dx + d.x * t;
                        let py = dy + d.y * t;
                        if hex_point_inside(px, py, a) {
                            hits.push(t);
                        }
                    }
                }
                hits.sort_by(f64::total_cmp);
                hits.dedup_by(|a, b| (*a - *b).abs() < 1e-10);
            }
        }
        hits.sort_by(f64::total_cmp);
        hits
    }
}

/// Normal vectors of the three slab pairs defining the hex prism.
fn hex_normals() -> [[f64; 2]; 3] {
    let s3 = 3.0_f64.sqrt() / 2.0;
    [[1.0, 0.0], [0.5, s3], [0.5, -s3]]
}

fn hex_signed_2d(dx: f64, dy: f64, flat_to_flat: f64) -> f64 {
    let a = flat_to_flat * 0.5;
    let s3 = 3.0_f64.sqrt() / 2.0;
    let d1 = dx.abs();
    let d2 = (0.5 * dx + s3 * dy).abs();
    let d3 = (0.5 * dx - s3 * dy).abs();
    d1.max(d2).max(d3) - a
}

fn hex_signed_grad_2d(dx: f64, dy: f64, flat_to_flat: f64) -> (f64, DVec3) {
    let a = flat_to_flat * 0.5;
    let s3 = 3.0_f64.sqrt() / 2.0;
    let candidates = [
        (dx.abs(), if dx >= 0.0 { 1.0 } else { -1.0 }, 0.0),
        (
            (0.5 * dx + s3 * dy).abs(),
            if 0.5 * dx + s3 * dy >= 0.0 { 0.5 } else { -0.5 },
            if 0.5 * dx + s3 * dy >= 0.0 { s3 } else { -s3 },
        ),
        (
            (0.5 * dx - s3 * dy).abs(),
            if 0.5 * dx - s3 * dy >= 0.0 { 0.5 } else { -0.5 },
            if 0.5 * dx - s3 * dy >= 0.0 { -s3 } else { s3 },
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

fn hex_point_inside(x: f64, y: f64, apothem: f64) -> bool {
    hex_signed_2d(x, y, apothem * 2.0) <= 1e-9
}

/// Boolean CSG expression tree.
#[derive(Debug, Clone, PartialEq)]
pub enum CsgNode {
    /// Half-space membership test on a surface id.
    HalfSpace {
        /// Surface identifier.
        surface: u32,
        /// Inside (`-`) or outside (`+`) sense.
        sense: Sense,
    },
    /// Intersection of all children (`&`).
    Intersection(Vec<CsgNode>),
    /// Union of all children (`|`).
    Union(Vec<CsgNode>),
    /// Complement of a child (`~`).
    Complement(Box<CsgNode>),
}

impl CsgNode {
    /// Test whether `point` lies inside this boolean expression, allowing a
    /// small surface tolerance so points exactly on a boundary are located.
    #[must_use]
    pub fn contains(&self, point: DVec3, surfaces: &BTreeMap<u32, Surface>) -> bool {
        self.contains_with_tolerance(point, surfaces, SURFACE_TOL)
    }

    /// Test strict membership with an explicit surface tolerance.
    #[must_use]
    pub fn contains_with_tolerance(
        &self,
        point: DVec3,
        surfaces: &BTreeMap<u32, Surface>,
        tolerance: f64,
    ) -> bool {
        match self {
            CsgNode::HalfSpace { surface, sense } => {
                let Some(surf) = surfaces.get(surface) else {
                    return false;
                };
                let value = surf.signed_function(point);
                match sense {
                    Sense::Negative => value <= tolerance,
                    Sense::Positive => value >= -tolerance,
                }
            }
            CsgNode::Intersection(children) => children
                .iter()
                .all(|child| child.contains_with_tolerance(point, surfaces, tolerance)),
            CsgNode::Union(children) => children
                .iter()
                .any(|child| child.contains_with_tolerance(point, surfaces, tolerance)),
            CsgNode::Complement(child) => {
                !child.contains_with_tolerance(point, surfaces, tolerance)
            }
        }
    }

    /// Collect all surface identifiers referenced by this tree.
    pub fn collect_surfaces(&self, out: &mut Vec<u32>) {
        match self {
            CsgNode::HalfSpace { surface, .. } => out.push(*surface),
            CsgNode::Intersection(children) | CsgNode::Union(children) => {
                for child in children {
                    child.collect_surfaces(out);
                }
            }
            CsgNode::Complement(child) => child.collect_surfaces(out),
        }
    }
}

/// A named CSG region combining a material tag and boolean expression.
#[derive(Debug, Clone)]
pub struct CsgRegion {
    /// Region identifier returned by [`SpatialWorld::locate`].
    pub id: RegionId,
    /// Human-readable region name.
    pub name: String,
    /// Optional material identifier.
    pub material: Option<String>,
    /// Boolean membership expression.
    pub node: CsgNode,
}

impl CsgRegion {
    /// Construct a region.
    #[must_use]
    pub fn new(id: RegionId, name: impl Into<String>, node: CsgNode) -> Self {
        Self {
            id,
            name: name.into(),
            material: None,
            node,
        }
    }

    /// Attach a material name.
    #[must_use]
    pub fn with_material(mut self, material: impl Into<String>) -> Self {
        self.material = Some(material.into());
        self
    }
}

/// A CSG spatial world holding tagged surfaces and regions.
#[derive(Debug, Clone, Default)]
pub struct CsgWorld {
    surfaces: BTreeMap<u32, Surface>,
    regions: Vec<CsgRegion>,
}

impl CsgWorld {
    /// Create an empty CSG world.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a surface. Returns any previous surface with the same id.
    pub fn add_surface(&mut self, surface: Surface) -> Option<Surface> {
        self.surfaces.insert(surface.id, surface)
    }

    /// Borrow the surface map.
    #[must_use]
    pub fn surfaces(&self) -> &BTreeMap<u32, Surface> {
        &self.surfaces
    }

    /// Add a region.
    pub fn add_region(&mut self, region: CsgRegion) -> &mut Self {
        self.regions.push(region);
        self
    }

    /// Borrow all regions.
    #[must_use]
    pub fn regions(&self) -> &[CsgRegion] {
        &self.regions
    }

    /// Validate that every region expression only references defined surfaces.
    ///
    /// # Errors
    ///
    /// Returns [`GeomError::UnknownSurface`] if an expression references an
    /// undefined surface identifier.
    pub fn validate(&self) -> Result<()> {
        for region in &self.regions {
            let mut referenced = Vec::new();
            region.node.collect_surfaces(&mut referenced);
            for id in referenced {
                if !self.surfaces.contains_key(&id) {
                    return Err(GeomError::UnknownSurface(id));
                }
            }
        }
        Ok(())
    }

    fn region_node(&self, region: RegionId) -> Option<&CsgRegion> {
        self.regions.iter().find(|r| r.id == region)
    }
}

impl SpatialWorld for CsgWorld {
    fn locate(&self, point: DVec3) -> Option<RegionId> {
        self.regions
            .iter()
            .find(|region| region.node.contains(point, &self.surfaces))
            .map(|region| region.id)
    }

    fn distance_to_boundary(&self, ray: Ray, current_region: RegionId) -> Option<RayHit> {
        let region = self.region_node(current_region)?;
        if !region.node.contains(ray.origin, &self.surfaces) {
            return None;
        }

        let mut all_hits: Vec<(f64, u32)> = Vec::new();
        for surface in self.surfaces.values() {
            for t in surface.ray_intersections(ray) {
                all_hits.push((t, surface.id));
            }
        }
        all_hits.sort_by(|a, b| a.0.total_cmp(&b.0));

        for (t, surface_id) in all_hits {
            let beyond = ray.at(t + BUMP_EPSILON_CM);
            if !region
                .node
                .contains_with_tolerance(beyond, &self.surfaces, 0.0)
            {
                let point = ray.at(t);
                let surface = self.surfaces.get(&surface_id)?;
                let mut normal = surface.gradient(point).normalize_or_zero();
                if normal.length_squared() < 0.5 {
                    normal = -ray.direction;
                }
                // Orient the normal outward from the region being exited.
                if normal.dot(ray.direction) < 0.0 {
                    normal = -normal;
                }
                return Some(RayHit {
                    distance: t,
                    normal,
                    boundary_id: surface_id,
                });
            }
        }
        None
    }

    fn boundary_condition(&self, boundary_id: u32) -> BoundaryCondition {
        self.surfaces
            .get(&boundary_id)
            .map_or(BoundaryCondition::Vacuum, |surface| surface.boundary)
    }

    fn signed_distance(&self, point: DVec3, region: RegionId) -> (f64, DVec3) {
        let Some(csg_region) = self.region_node(region) else {
            return (f64::INFINITY, DVec3::NEG_Y);
        };
        let inside = csg_region.node.contains(point, &self.surfaces);
        let mut best_distance = f64::INFINITY;
        let mut best_gradient = DVec3::NEG_Y;
        let mut best_surface: Option<&Surface> = None;
        let mut referenced = Vec::new();
        csg_region.node.collect_surfaces(&mut referenced);
        referenced.sort_unstable();
        referenced.dedup();
        for id in referenced {
            if let Some(surface) = self.surfaces.get(&id) {
                let value = surface.signed_function(point);
                let distance = value.abs();
                if distance < best_distance {
                    best_distance = distance;
                    best_gradient = surface.gradient(point).normalize_or_zero();
                    best_surface = Some(surface);
                }
            }
        }
        if let Some(surface) = best_surface {
            let probe = point + best_gradient * 1e-7;
            let still_inside = csg_region.node.contains(probe, &self.surfaces);
            // If stepping along +gradient remains inside, +gradient points
            // inward, so flip it to make the gradient point outward.
            if still_inside {
                best_gradient = -best_gradient;
            }
            let _ = surface;
        }
        let signed = if inside {
            -best_distance
        } else {
            best_distance
        };
        (signed, best_gradient)
    }
}

/// Parse a CSG boolean expression such as `"-1 & -2"` or `"+1 & (-2 | -3)"`.
///
/// # Errors
///
/// Returns [`GeomError::ExpressionParse`] for malformed expressions or
/// [`GeomError::UnknownSurface`] for undeclared surface identifiers.
pub fn parse_expression(expression: &str, world: &CsgWorld) -> Result<CsgNode> {
    let mut parser = Parser {
        chars: expression.chars().collect(),
        pos: 0,
        world,
    };
    let node = parser.parse_or()?;
    parser.skip_whitespace();
    if parser.pos != parser.chars.len() {
        return Err(GeomError::ExpressionParse {
            position: parser.pos,
            message: format!(
                "unexpected trailing character `{}`",
                parser.chars[parser.pos]
            ),
        });
    }
    Ok(node)
}

struct Parser<'a> {
    chars: Vec<char>,
    pos: usize,
    world: &'a CsgWorld,
}

impl Parser<'_> {
    fn skip_whitespace(&mut self) {
        while self.pos < self.chars.len() && self.chars[self.pos].is_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn parse_or(&mut self) -> Result<CsgNode> {
        let mut children = vec![self.parse_and()?];
        loop {
            self.skip_whitespace();
            if self.peek() == Some('|') {
                self.pos += 1;
                children.push(self.parse_and()?);
            } else {
                break;
            }
        }
        if children.len() == 1 {
            Ok(children.remove(0))
        } else {
            Ok(CsgNode::Union(children))
        }
    }

    fn parse_and(&mut self) -> Result<CsgNode> {
        let mut children = vec![self.parse_unary()?];
        loop {
            self.skip_whitespace();
            if self.peek() == Some('&') {
                self.pos += 1;
                children.push(self.parse_unary()?);
            } else {
                break;
            }
        }
        if children.len() == 1 {
            Ok(children.remove(0))
        } else {
            Ok(CsgNode::Intersection(children))
        }
    }

    fn parse_unary(&mut self) -> Result<CsgNode> {
        self.skip_whitespace();
        match self.peek() {
            Some('~') => {
                self.pos += 1;
                let child = self.parse_unary()?;
                Ok(CsgNode::Complement(Box::new(child)))
            }
            Some('(') => {
                self.pos += 1;
                let node = self.parse_or()?;
                self.skip_whitespace();
                if self.peek() != Some(')') {
                    return Err(GeomError::ExpressionParse {
                        position: self.pos,
                        message: "expected closing `)`".to_string(),
                    });
                }
                self.pos += 1;
                Ok(node)
            }
            Some('+' | '-') => {
                let sense = if self.chars[self.pos] == '+' {
                    Sense::Positive
                } else {
                    Sense::Negative
                };
                self.pos += 1;
                let id = self.parse_u32()?;
                if !self.world.surfaces.contains_key(&id) {
                    return Err(GeomError::UnknownSurface(id));
                }
                Ok(CsgNode::HalfSpace { surface: id, sense })
            }
            _ => Err(GeomError::ExpressionParse {
                position: self.pos,
                message: "expected `+id`, `-id`, `~`, or `(`".to_string(),
            }),
        }
    }

    fn parse_u32(&mut self) -> Result<u32> {
        let start = self.pos;
        while self.peek().is_some_and(|ch| ch.is_ascii_digit()) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(GeomError::ExpressionParse {
                position: self.pos,
                message: "expected surface id digits".to_string(),
            });
        }
        let text: String = self.chars[start..self.pos].iter().collect();
        text.parse::<u32>().map_err(|_| GeomError::ExpressionParse {
            position: start,
            message: format!("invalid surface id `{text}`"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pin_world() -> CsgWorld {
        let mut world = CsgWorld::new();
        world.add_surface(Surface::new(
            1,
            SurfaceKind::ZCylinder {
                center_x: 0.0,
                center_y: 0.0,
                radius: 0.6225,
            },
            BoundaryCondition::Transmissive,
        ));
        world.add_surface(Surface::new(
            2,
            SurfaceKind::HexPrismZ {
                center_x: 0.0,
                center_y: 0.0,
                flat_to_flat: 1.88,
            },
            BoundaryCondition::Reflective,
        ));
        let fuel = parse_expression("-1 & -2", &world).unwrap_or_else(|e| panic!("{e}"));
        let moderator = parse_expression("+1 & -2", &world).unwrap_or_else(|e| panic!("{e}"));
        world.add_region(CsgRegion::new(RegionId(1), "fuel_compact", fuel));
        world.add_region(CsgRegion::new(RegionId(2), "moderator_block", moderator));
        world
    }

    #[test]
    fn expression_parser_handles_precedence_and_parentheses() {
        let world = pin_world();
        let node = parse_expression("+1 & (-2 | -3)", &CsgWorld::new());
        assert!(node.is_err());
        let node = parse_expression("-1 | +1 & -2", &world).unwrap_or_else(|e| panic!("{e}"));
        assert!(matches!(node, CsgNode::Union(_)));
        let bad = parse_expression("-1 &", &world);
        assert!(bad.is_err());
        let unknown = parse_expression("-99", &world);
        assert!(matches!(unknown, Err(GeomError::UnknownSurface(99))));
    }

    #[test]
    fn locate_and_analytical_boundaries() {
        let world = pin_world();
        assert_eq!(world.locate(DVec3::new(0.1, 0.0, 5.0)), Some(RegionId(1)));
        assert_eq!(world.locate(DVec3::new(0.8, 0.0, 5.0)), Some(RegionId(2)));
        assert_eq!(world.locate(DVec3::new(1.5, 0.0, 0.0)), None);

        let hit = world
            .distance_to_boundary(Ray::new(DVec3::new(0.0, 0.0, 0.0), DVec3::X), RegionId(1))
            .unwrap_or_else(|| panic!("no hit"));
        assert!((hit.distance - 0.6225).abs() < 1e-12);
        assert_eq!(hit.boundary_id, 1);

        // Ray from moderator at x=0.8 travelling +x reaches hex flat at 0.94.
        let hit = world
            .distance_to_boundary(Ray::new(DVec3::new(0.8, 0.0, 0.0), DVec3::X), RegionId(2))
            .unwrap_or_else(|| panic!("no hit"));
        assert!((hit.distance - 0.14).abs() < 1e-12);
        assert_eq!(hit.boundary_id, 2);
    }

    #[test]
    fn grazing_ray_stress() {
        let world = pin_world();
        // Ray tangent to the cylinder surface inside the moderator: must pass
        // the tangent point and hit the outer hex flat without sticking.
        let origin = DVec3::new(-0.7, 0.6225, 0.0);
        let ray = Ray::new(origin, DVec3::X);
        let region = world
            .locate(origin)
            .unwrap_or_else(|| panic!("origin should be in moderator"));
        assert_eq!(region, RegionId(2));
        let hit = world
            .distance_to_boundary(ray, region)
            .unwrap_or_else(|| panic!("grazing ray was lost"));
        assert_eq!(hit.boundary_id, 2);
        // The ray exits through the slanted hex face where 0.5*x + sqrt(3)/2*y = 0.94.
        let s3 = 3.0_f64.sqrt() / 2.0;
        let expected = (0.94 - (0.5 * origin.x + s3 * origin.y)) / 0.5;
        assert!(
            (hit.distance - expected).abs() < 1e-9,
            "distance {}",
            hit.distance
        );
    }

    /// Deterministic 31-bit LCG for reproducible ray generation.
    struct Lcg(u64);

    impl Lcg {
        fn next_unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)
        }
    }

    #[test]
    fn one_million_rays_exact_distance_zero_lost() {
        let world = pin_world();
        let mut rng = Lcg(0x5EED_1234_ABCD_0001);
        let apothem = 0.94;
        let s3 = 3.0_f64.sqrt() / 2.0;
        let radius = 0.6225;
        let mut tested = 0usize;

        while tested < 1_000_000 {
            let x = (rng.next_unit() * 2.0 - 1.0) * apothem;
            let y = (rng.next_unit() * 2.0 - 1.0) * apothem;
            if x.abs() > apothem
                || (0.5 * x + s3 * y).abs() > apothem
                || (0.5 * x - s3 * y).abs() > apothem
            {
                continue;
            }
            let z = (rng.next_unit() * 2.0 - 1.0) * 40.0;
            let theta = rng.next_unit() * std::f64::consts::TAU;
            let cos_phi = rng.next_unit() * 2.0 - 1.0;
            let sin_phi = (1.0 - cos_phi * cos_phi).max(0.0).sqrt();
            let dir = DVec3::new(sin_phi * theta.cos(), sin_phi * theta.sin(), cos_phi);
            let origin = DVec3::new(x, y, z);
            let ray = Ray::from_unit(origin, dir);

            let region = world
                .locate(origin)
                .unwrap_or_else(|| panic!("lost ray origin at {origin:?}"));
            let inside_fuel = (x * x + y * y).sqrt() < radius;
            if inside_fuel {
                assert_eq!(region, RegionId(1));
            } else {
                assert_eq!(region, RegionId(2));
            }

            let hit = world
                .distance_to_boundary(ray, region)
                .unwrap_or_else(|| panic!("lost ray at {origin:?} dir {dir:?}"));
            assert!(hit.distance > 0.0 && hit.distance.is_finite());

            // Analytical nearest positive intersection among all surfaces.
            let surface1 = world.surfaces().get(&1).unwrap_or_else(|| panic!());
            let surface2 = world.surfaces().get(&2).unwrap_or_else(|| panic!());
            let expected = surface1
                .ray_intersections(ray)
                .into_iter()
                .chain(surface2.ray_intersections(ray))
                .fold(f64::INFINITY, f64::min);
            assert!(
                (hit.distance - expected).abs() < 1e-9,
                "hit {} vs expected {} at {origin:?} dir {dir:?}",
                hit.distance,
                expected
            );

            // Point-location consistency across the boundary.
            let beyond = ray.at(hit.distance + 1e-7);
            if let Some(after) = world.locate(beyond) {
                assert_ne!(
                    after, region,
                    "did not cross a region boundary at {origin:?} dir {dir:?}"
                );
            }
            tested += 1;
        }
    }
}
