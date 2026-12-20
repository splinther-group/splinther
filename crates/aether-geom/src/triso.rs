//! TRISO double-heterogeneity geometry: reusable nested-sphere universe,
//! uniform-grid `TrisoLattice`, and deterministic RSA sphere packing.
//!
//! Memory guardrail: the five-layer TRISO particle [`TrisoTemplate`] is stored
//! once and shared by every particle; the lattice stores only `DVec3` sphere
//! centres (24 bytes each) plus a uniform-cell index for spatial queries.

use std::collections::HashMap;
use std::sync::Arc;

use glam::DVec3;

use crate::csg::CsgWorld;
use crate::error::{GeomError, Result};
use crate::sdf::SdfWorld;
use crate::traits::{BoundaryCondition, Ray, RayHit, RegionId, SpatialWorld};

/// One concentric layer of a reusable nested TRISO sphere universe.
#[derive(Debug, Clone, PartialEq)]
pub struct TrisoLayer {
    /// Layer name (`kernel`, `buffer`, `ipyc`, `sic`, `opyc`).
    pub name: String,
    /// Outer radius of this layer in centimetres (strictly increasing).
    pub radius_cm: f64,
    /// Region identifier returned when a point is inside this layer.
    pub region: RegionId,
}

/// Reusable definition of a nested TRISO particle universe.
#[derive(Debug, Clone, PartialEq)]
pub struct TrisoTemplate {
    /// Layers ordered from innermost to outermost.
    pub layers: Vec<TrisoLayer>,
    /// Outermost particle radius in centimetres.
    pub outer_radius_cm: f64,
}

impl TrisoTemplate {
    /// Construct and validate a nested TRISO template.
    ///
    /// # Errors
    ///
    /// Returns [`GeomError::InvalidParameter`] for empty layers, non-positive
    /// or non-increasing radii.
    pub fn new(layers: Vec<TrisoLayer>) -> Result<Self> {
        if layers.is_empty() {
            return Err(GeomError::InvalidParameter(
                "TRISO template requires at least one layer".to_string(),
            ));
        }
        let mut previous = 0.0;
        for layer in &layers {
            if !(layer.radius_cm.is_finite() && layer.radius_cm > previous) {
                return Err(GeomError::InvalidParameter(format!(
                    "TRISO layer `{}` radius {} must exceed previous radius {previous}",
                    layer.name, layer.radius_cm
                )));
            }
            previous = layer.radius_cm;
        }
        Ok(Self {
            outer_radius_cm: previous,
            layers,
        })
    }

    /// Layer index and region containing a radial distance from a particle centre.
    #[must_use]
    pub fn layer_at_distance(&self, distance_cm: f64) -> Option<(usize, RegionId)> {
        if distance_cm > self.outer_radius_cm {
            return None;
        }
        let idx = self
            .layers
            .iter()
            .position(|layer| distance_cm <= layer.radius_cm)?;
        Some((idx, self.layers[idx].region))
    }

    /// Find the layer index for a given region id.
    #[must_use]
    pub fn layer_index_for_region(&self, region: RegionId) -> Option<usize> {
        self.layers.iter().position(|layer| layer.region == region)
    }
}

/// A generic named universe wrapping any [`SpatialWorld`] for nested universe
/// composition (e.g. a reusable TRISO particle or pin cell).
pub struct Universe {
    /// Universe identifier.
    pub id: RegionId,
    /// Human-readable universe name.
    pub name: String,
    /// Backing spatial world.
    pub world: Arc<dyn SpatialWorld>,
}

impl std::fmt::Debug for Universe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Universe")
            .field("id", &self.id)
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl Universe {
    /// Wrap a spatial world as a named universe.
    #[must_use]
    pub fn new(id: RegionId, name: impl Into<String>, world: Arc<dyn SpatialWorld>) -> Self {
        Self {
            id,
            name: name.into(),
            world,
        }
    }

    /// Wrap a CSG world.
    #[must_use]
    pub fn from_csg(id: RegionId, name: impl Into<String>, world: CsgWorld) -> Self {
        Self::new(id, name, Arc::new(world))
    }

    /// Wrap an SDF world.
    #[must_use]
    pub fn from_sdf(id: RegionId, name: impl Into<String>, world: SdfWorld) -> Self {
        Self::new(id, name, Arc::new(world))
    }
}

impl SpatialWorld for Universe {
    fn locate(&self, point: DVec3) -> Option<RegionId> {
        self.world.locate(point)
    }

    fn distance_to_boundary(&self, ray: Ray, current_region: RegionId) -> Option<RayHit> {
        self.world.distance_to_boundary(ray, current_region)
    }

    fn signed_distance(&self, point: DVec3, region: RegionId) -> (f64, DVec3) {
        self.world.signed_distance(point, region)
    }
}

/// Outer boundary of a compact containing TRISO particles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrisoDomain {
    /// Z-aligned cylinder spanning `[z_min, z_max]`; centre on the z axis.
    CylinderZ {
        /// Compact radius in centimetres.
        radius_cm: f64,
        /// Bottom elevation in centimetres.
        z_min_cm: f64,
        /// Top elevation in centimetres.
        z_max_cm: f64,
    },
    /// Axis-aligned box.
    Box {
        /// Minimum corner.
        min: DVec3,
        /// Maximum corner.
        max: DVec3,
    },
}

impl TrisoDomain {
    /// Test whether `point` is inside the domain (inclusive boundary).
    #[must_use]
    pub fn contains(&self, point: DVec3) -> bool {
        match self {
            Self::CylinderZ {
                radius_cm,
                z_min_cm,
                z_max_cm,
            } => {
                point.x * point.x + point.y * point.y <= radius_cm * radius_cm + 1e-12
                    && point.z >= *z_min_cm - 1e-12
                    && point.z <= *z_max_cm + 1e-12
            }
            Self::Box { min, max } => {
                point.x >= min.x - 1e-12
                    && point.x <= max.x + 1e-12
                    && point.y >= min.y - 1e-12
                    && point.y <= max.y + 1e-12
                    && point.z >= min.z - 1e-12
                    && point.z <= max.z + 1e-12
            }
        }
    }

    /// Positive distance along `ray` from an interior origin to the domain exit.
    #[must_use]
    pub fn exit_distance(&self, ray: Ray) -> Option<(f64, DVec3)> {
        match self {
            Self::CylinderZ {
                radius_cm,
                z_min_cm,
                z_max_cm,
            } => {
                let mut best = f64::INFINITY;
                let mut normal = DVec3::Z;
                let a = ray.direction.x * ray.direction.x + ray.direction.y * ray.direction.y;
                if a > 1e-30 {
                    let b = ray.origin.x * ray.direction.x + ray.origin.y * ray.direction.y;
                    let c = ray.origin.x * ray.origin.x + ray.origin.y * ray.origin.y
                        - radius_cm * radius_cm;
                    let disc = b * b - a * c;
                    if disc >= 0.0 {
                        let t = (-b + disc.sqrt()) / a;
                        if t > 1e-12 && t < best {
                            let p = ray.at(t);
                            best = t;
                            normal = DVec3::new(p.x, p.y, 0.0).normalize_or_zero();
                        }
                    }
                }
                for (plane_z, sign) in [(*z_min_cm, -1.0), (*z_max_cm, 1.0)] {
                    if ray.direction.z.abs() > 1e-15 {
                        let t = (plane_z - ray.origin.z) / ray.direction.z;
                        if t > 1e-12 && t < best {
                            best = t;
                            normal = DVec3::Z * sign;
                        }
                    }
                }
                if best.is_finite() {
                    Some((best, normal))
                } else {
                    None
                }
            }
            Self::Box { min, max } => {
                let mut t_exit = f64::INFINITY;
                let mut normal = DVec3::Z;
                for axis in 0..3 {
                    let d = ray.direction[axis];
                    if d.abs() < 1e-15 {
                        if ray.origin[axis] < min[axis] || ray.origin[axis] > max[axis] {
                            return None;
                        }
                        continue;
                    }
                    let t_max = (max[axis] - ray.origin[axis]) / d;
                    let t_min = (min[axis] - ray.origin[axis]) / d;
                    let (t, sign) = if d > 0.0 { (t_max, 1.0) } else { (t_min, -1.0) };
                    if t > 1e-12 && t < t_exit {
                        t_exit = t;
                        normal = DVec3::ZERO;
                        normal[axis] = sign;
                    }
                }
                if t_exit.is_finite() {
                    Some((t_exit, normal))
                } else {
                    None
                }
            }
        }
    }
}

/// Uniform-grid accelerated lattice of identical nested TRISO particles.
pub struct TrisoLattice {
    template: Arc<TrisoTemplate>,
    centers: Vec<DVec3>,
    matrix_region: RegionId,
    domain: TrisoDomain,
    grid_origin: DVec3,
    cell_size: f64,
    dims: [usize; 3],
    buckets: Vec<Vec<u32>>,
}

impl std::fmt::Debug for TrisoLattice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrisoLattice")
            .field("particles", &self.centers.len())
            .field("matrix_region", &self.matrix_region)
            .field("domain", &self.domain)
            .finish_non_exhaustive()
    }
}

impl TrisoLattice {
    /// Build a lattice from a shared template and particle centres.
    ///
    /// # Errors
    ///
    /// Returns [`GeomError::InvalidParameter`] for empty template/invalid domain
    /// or if a centre lies outside the domain.
    pub fn new(
        template: Arc<TrisoTemplate>,
        centers: Vec<DVec3>,
        matrix_region: RegionId,
        domain: TrisoDomain,
    ) -> Result<Self> {
        let cell_size = (2.0 * template.outer_radius_cm).max(1e-6);
        let (min, max) = match domain {
            TrisoDomain::CylinderZ {
                radius_cm,
                z_min_cm,
                z_max_cm,
            } => {
                if !(radius_cm.is_finite() && radius_cm > 0.0 && z_max_cm > z_min_cm) {
                    return Err(GeomError::InvalidParameter(
                        "invalid triso cylinder domain".to_string(),
                    ));
                }
                (
                    DVec3::new(-radius_cm, -radius_cm, z_min_cm),
                    DVec3::new(radius_cm, radius_cm, z_max_cm),
                )
            }
            TrisoDomain::Box {
                min: bmin,
                max: bmax,
            } => {
                if bmax.x <= bmin.x || bmax.y <= bmin.y || bmax.z <= bmin.z {
                    return Err(GeomError::InvalidParameter(
                        "invalid triso box domain".to_string(),
                    ));
                }
                (bmin, bmax)
            }
        };
        let margin = cell_size;
        let grid_origin = min - DVec3::splat(margin);
        let extent = (max + DVec3::splat(margin)) - grid_origin;
        let mut dims = [0usize; 3];
        for axis in 0..3 {
            dims[axis] = ((extent[axis] / cell_size).ceil() as usize).max(1);
        }
        let total_cells = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
        if total_cells > 50_000_000 {
            return Err(GeomError::InvalidParameter(format!(
                "triso uniform grid too large: {total_cells} cells"
            )));
        }
        let mut lattice = Self {
            template,
            centers,
            matrix_region,
            domain,
            grid_origin,
            cell_size,
            dims,
            buckets: vec![Vec::new(); total_cells],
        };
        for (idx, &center) in lattice.centers.iter().enumerate() {
            if !lattice.domain.contains(center) {
                return Err(GeomError::InvalidParameter(format!(
                    "TRISO particle centre {center:?} lies outside compact domain"
                )));
            }
            let cell = lattice.cell_coords(center);
            let flat = lattice.flat_index(cell);
            lattice.buckets[flat].push(idx as u32);
        }
        Ok(lattice)
    }

    /// Shared TRISO template.
    #[must_use]
    pub fn template(&self) -> &Arc<TrisoTemplate> {
        &self.template
    }

    /// Particle centres borrowed from storage.
    #[must_use]
    pub fn centers(&self) -> &[DVec3] {
        &self.centers
    }

    /// Number of TRISO particles.
    #[must_use]
    pub fn len(&self) -> usize {
        self.centers.len()
    }

    /// Returns `true` when no particles are loaded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.centers.is_empty()
    }

    fn cell_coords(&self, point: DVec3) -> [isize; 3] {
        let rel = (point - self.grid_origin) / self.cell_size;
        [
            rel.x.floor() as isize,
            rel.y.floor() as isize,
            rel.z.floor() as isize,
        ]
    }

    fn flat_index(&self, cell: [isize; 3]) -> usize {
        let [i, j, k] = cell;
        (k as usize * self.dims[1] + j as usize) * self.dims[0] + i as usize
    }

    fn inside_grid(&self, cell: [isize; 3]) -> bool {
        cell.iter()
            .zip(self.dims)
            .all(|(&c, d)| c >= 0 && (c as usize) < d)
    }

    fn candidate_particles<F: FnMut(usize)>(&self, center_cell: [isize; 3], mut visit: F) {
        let [cx, cy, cz] = center_cell;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let cell = [cx + dx, cy + dy, cz + dz];
                    if !self.inside_grid(cell) {
                        continue;
                    }
                    for &idx in &self.buckets[self.flat_index(cell)] {
                        visit(idx as usize);
                    }
                }
            }
        }
    }

    fn particle_locate(&self, center: DVec3, point: DVec3) -> Option<RegionId> {
        let distance = (point - center).length();
        self.template
            .layer_at_distance(distance)
            .map(|(_, region)| region)
    }

    /// Find the particle index containing `point` and its region.
    fn find_containing(&self, point: DVec3) -> Option<(usize, RegionId)> {
        let cell = self.cell_coords(point);
        let mut found = None;
        self.candidate_particles(cell, |idx| {
            if found.is_some() {
                return;
            }
            let center = self.centers[idx];
            if (point - center).length_squared() <= self.template.outer_radius_cm.powi(2) {
                if let Some(region) = self.particle_locate(center, point) {
                    found = Some((idx, region));
                }
            }
        });
        found
    }

    fn sphere_intersections(ray: Ray, center: DVec3, radius: f64) -> Vec<f64> {
        let oc = ray.origin - center;
        let b = oc.dot(ray.direction);
        let c = oc.dot(oc) - radius * radius;
        let disc = b * b - c;
        if disc <= 1e-18 {
            return Vec::new();
        }
        let sqrt = disc.sqrt();
        let mut out = Vec::with_capacity(2);
        for t in [-b - sqrt, -b + sqrt] {
            if t > 1e-10 {
                out.push(t);
            }
        }
        out
    }

    fn nearest_event(&self, ray: Ray, current_region: RegionId) -> Option<(f64, DVec3, u32)> {
        if let Some((particle_idx, _)) = self.find_containing(ray.origin) {
            let center = self.centers[particle_idx];
            let mut intersections: Vec<(f64, u32)> =
                Vec::with_capacity(self.template.layers.len() * 2);
            for (layer_idx, layer) in self.template.layers.iter().enumerate() {
                for t in Self::sphere_intersections(ray, center, layer.radius_cm) {
                    intersections.push((t, 10_000 + layer_idx as u32));
                }
            }
            intersections.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (t, layer_idx) in intersections {
                let beyond = ray.at(t + 1e-8);
                if self.locate(beyond) != Some(current_region) {
                    let point = ray.at(t);
                    return Some((t, (point - center).normalize_or_zero(), 10_000 + layer_idx));
                }
            }
            return None;
        }

        let domain_exit = self.domain.exit_distance(ray);
        let domain_id =
            domain_exit.map_or(
                30_001,
                |(_, normal)| {
                    if normal.z.abs() > 0.5 { 30_001 } else { 30_000 }
                },
            );
        let max_t = domain_exit.map_or(f64::INFINITY, |(t, _)| t);
        let particle_hit = self.first_particle_entry(ray, max_t);
        let _ = current_region;
        match (particle_hit, domain_exit) {
            (Some((pt, pn, id)), Some((dt, dn))) => {
                if pt <= dt {
                    Some((pt, pn, id))
                } else {
                    Some((dt, dn, domain_id))
                }
            }
            (Some(hit), None) => Some(hit),
            (None, Some((dt, dn))) => Some((dt, dn, domain_id)),
            (None, None) => None,
        }
    }

    /// Compute the first entry point into any particle sphere for a ray
    /// starting in the matrix, traversing the uniform grid with 3D DDA.
    #[allow(clippy::too_many_lines)]
    fn first_particle_entry(&self, ray: Ray, max_t: f64) -> Option<(f64, DVec3, u32)> {
        if self.centers.is_empty() {
            return None;
        }
        let dir = ray.direction;
        let radius = self.template.outer_radius_cm;
        let origin_cell = self.cell_coords(ray.origin);
        let mut cell = if self.inside_grid(origin_cell) {
            origin_cell
        } else {
            let grid_min = self.grid_origin;
            let grid_max = self.grid_origin
                + DVec3::new(
                    self.dims[0] as f64 * self.cell_size,
                    self.dims[1] as f64 * self.cell_size,
                    self.dims[2] as f64 * self.cell_size,
                );
            let mut t_enter = 0.0_f64;
            let mut t_exit = f64::INFINITY;
            for axis in 0..3 {
                let d = dir[axis];
                if d.abs() < 1e-15 {
                    if ray.origin[axis] < grid_min[axis] || ray.origin[axis] > grid_max[axis] {
                        return None;
                    }
                    continue;
                }
                let t0 = (grid_min[axis] - ray.origin[axis]) / d;
                let t1 = (grid_max[axis] - ray.origin[axis]) / d;
                t_enter = t_enter.max(t0.min(t1));
                t_exit = t_exit.min(t0.max(t1));
            }
            if t_enter > t_exit || t_enter > max_t {
                return None;
            }
            let enter_t = t_enter.max(0.0);
            let entry_cell = self.cell_coords(ray.at(enter_t + 1e-9));
            if !self.inside_grid(entry_cell) {
                return None;
            }
            entry_cell
        };

        let mut t_max = [f64::INFINITY; 3];
        let mut t_delta = [f64::INFINITY; 3];
        let mut step = [0isize; 3];
        for axis in 0..3 {
            let d = dir[axis];
            if d.abs() > 1e-15 {
                let cell_origin = self.grid_origin[axis] + cell[axis] as f64 * self.cell_size;
                if d > 0.0 {
                    step[axis] = 1;
                    t_max[axis] = (cell_origin + self.cell_size - ray.origin[axis]) / d;
                } else {
                    step[axis] = -1;
                    t_max[axis] = (cell_origin - ray.origin[axis]) / d;
                }
                t_delta[axis] = (self.cell_size / d).abs();
            }
        }
        let mut best: Option<(f64, DVec3)> = None;
        let max_steps = (self.dims[0] + self.dims[1] + self.dims[2]) * 3 + 16;
        for _ in 0..max_steps {
            let [cx, cy, cz] = cell;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let c = [cx + dx, cy + dy, cz + dz];
                        if !self.inside_grid(c) {
                            continue;
                        }
                        for &idx in &self.buckets[self.flat_index(c)] {
                            let center = self.centers[idx as usize];
                            let oc = ray.origin - center;
                            let b = oc.dot(dir);
                            let c_term = oc.dot(oc) - radius * radius;
                            let disc = b * b - c_term;
                            if disc <= 1e-18 {
                                continue;
                            }
                            let t = -b - disc.sqrt();
                            if t > 1e-10 && t <= max_t && best.is_none_or(|(bt, _)| t < bt) {
                                let point = ray.at(t);
                                best = Some((t, (point - center).normalize_or_zero()));
                            }
                        }
                    }
                }
            }
            let (axis, next_t) = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
                (0, t_max[0])
            } else if t_max[1] <= t_max[2] {
                (1, t_max[1])
            } else {
                (2, t_max[2])
            };
            if best.is_some_and(|(bt, _)| bt <= next_t + 1e-12) {
                break;
            }
            if next_t >= max_t || !next_t.is_finite() {
                break;
            }
            cell[axis] += step[axis];
            if !self.inside_grid(cell) {
                break;
            }
            t_max[axis] += t_delta[axis];
        }
        best.map(|(t, normal)| (t, normal, 20_000))
    }
}

impl SpatialWorld for TrisoLattice {
    fn locate(&self, point: DVec3) -> Option<RegionId> {
        if !self.domain.contains(point) {
            return None;
        }
        if let Some((_, region)) = self.find_containing(point) {
            Some(region)
        } else {
            Some(self.matrix_region)
        }
    }

    fn distance_to_boundary(&self, ray: Ray, current_region: RegionId) -> Option<RayHit> {
        if self.locate(ray.origin) != Some(current_region) {
            return None;
        }
        let (distance, normal, boundary_id) = self.nearest_event(ray, current_region)?;
        Some(RayHit {
            distance,
            normal,
            boundary_id,
        })
    }

    fn boundary_condition(&self, boundary_id: u32) -> BoundaryCondition {
        if boundary_id >= 10_000 && boundary_id != 30_000 && boundary_id != 30_001 {
            BoundaryCondition::Transmissive
        } else {
            BoundaryCondition::Vacuum
        }
    }

    fn signed_distance(&self, point: DVec3, region: RegionId) -> (f64, DVec3) {
        if let Some((particle_idx, found_region)) = self.find_containing(point) {
            let center = self.centers[particle_idx];
            let delta = point - center;
            let distance = delta.length();
            let radial = delta.normalize_or_zero();
            if found_region == region {
                let Some(layer_idx) = self.template.layer_index_for_region(region) else {
                    return (f64::INFINITY, DVec3::NEG_Y);
                };
                let outer_dist = self.template.layers[layer_idx].radius_cm - distance;
                let inner_radius = if layer_idx == 0 {
                    0.0
                } else {
                    self.template.layers[layer_idx - 1].radius_cm
                };
                let inner_dist = distance - inner_radius;
                if outer_dist <= inner_dist {
                    (-outer_dist.max(0.0), radial)
                } else {
                    (-inner_dist.max(0.0), -radial)
                }
            } else {
                let Some(layer_idx) = self.template.layer_index_for_region(region) else {
                    return (f64::INFINITY, DVec3::NEG_Y);
                };
                let boundary = self.template.layers[layer_idx].radius_cm;
                let d = (distance - boundary).abs();
                let grad = if distance > boundary { radial } else { -radial };
                (d, grad)
            }
        } else {
            let domain_inside = self.domain.contains(point);
            let mut best_dist = f64::INFINITY;
            let mut best_grad = DVec3::X;
            if let TrisoDomain::CylinderZ {
                radius_cm,
                z_min_cm,
                z_max_cm,
            } = self.domain
            {
                let radial_distance = radius_cm - (point.x * point.x + point.y * point.y).sqrt();
                let z_dist = (point.z - z_min_cm).min(z_max_cm - point.z);
                let radial_grad = DVec3::new(point.x, point.y, 0.0).normalize_or_zero();
                if radial_distance < z_dist {
                    best_dist = radial_distance;
                    best_grad = radial_grad;
                } else {
                    best_dist = z_dist;
                    best_grad = if point.z - z_min_cm < z_max_cm - point.z {
                        DVec3::NEG_Z
                    } else {
                        DVec3::Z
                    };
                }
            }
            let cell = self.cell_coords(point);
            let mut nearest_particle = f64::INFINITY;
            self.candidate_particles(cell, |idx| {
                let d = (point - self.centers[idx]).length() - self.template.outer_radius_cm;
                if d.abs() < nearest_particle {
                    nearest_particle = d.abs();
                }
            });
            if nearest_particle < best_dist {
                // Nearest particle surface (approximate outward normal).
                let mut nearest_center = point;
                self.candidate_particles(cell, |idx| {
                    let center = self.centers[idx];
                    let d = ((point - center).length() - self.template.outer_radius_cm).abs();
                    if (d - nearest_particle).abs() < 1e-12 {
                        nearest_center = center;
                    }
                });
                let grad = (point - nearest_center).normalize_or_zero();
                best_dist = nearest_particle;
                best_grad = if point.distance(nearest_center) > self.template.outer_radius_cm {
                    grad
                } else {
                    -grad
                };
            }
            if domain_inside && region == self.matrix_region {
                (-best_dist, best_grad)
            } else if !domain_inside {
                (best_dist, -best_grad)
            } else {
                (best_dist, best_grad)
            }
        }
    }
}

/// Container used for deterministic random sequential sphere packing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PackingContainer {
    /// Sphere of given radius.
    Sphere {
        /// Container radius in centimetres.
        radius_cm: f64,
    },
    /// Z-aligned cylinder.
    CylinderZ {
        /// Cylinder radius in centimetres.
        radius_cm: f64,
        /// Cylinder height in centimetres.
        height_cm: f64,
        /// Bottom z coordinate in centimetres.
        z_min_cm: f64,
    },
}

impl PackingContainer {
    /// Container volume in cubic centimetres.
    #[must_use]
    pub fn volume(&self) -> f64 {
        match self {
            Self::Sphere { radius_cm } => 4.0 / 3.0 * std::f64::consts::PI * radius_cm.powi(3),
            Self::CylinderZ {
                radius_cm,
                height_cm,
                ..
            } => std::f64::consts::PI * radius_cm * radius_cm * height_cm,
        }
    }

    /// Number of spheres of radius `radius` that fit at `packing_fraction`.
    #[must_use]
    pub fn particle_count_for_packing(&self, radius_cm: f64, packing_fraction: f64) -> usize {
        let sphere_volume = 4.0 / 3.0 * std::f64::consts::PI * radius_cm.powi(3);
        (self.volume() * packing_fraction / sphere_volume)
            .floor()
            .max(0.0) as usize
    }

    fn contains_center(&self, p: DVec3, radius_cm: f64) -> bool {
        match self {
            Self::Sphere { radius_cm: r } => {
                let limit = (r - radius_cm).max(0.0);
                p.length_squared() <= limit * limit
            }
            Self::CylinderZ {
                radius_cm: r,
                height_cm,
                z_min_cm,
            } => {
                let limit = (r - radius_cm).max(0.0);
                p.x * p.x + p.y * p.y <= limit * limit
                    && p.z >= z_min_cm + radius_cm
                    && p.z <= z_min_cm + height_cm - radius_cm
            }
        }
    }

    fn sample_center(&self, radius_cm: f64, rng: &mut SplitMix64) -> DVec3 {
        match self {
            Self::Sphere { radius_cm: r } => {
                let limit = (r - radius_cm).max(0.0);
                loop {
                    let p = DVec3::new(
                        (rng.next_f64() * 2.0 - 1.0) * limit,
                        (rng.next_f64() * 2.0 - 1.0) * limit,
                        (rng.next_f64() * 2.0 - 1.0) * limit,
                    );
                    if p.length_squared() <= limit * limit {
                        return p;
                    }
                }
            }
            Self::CylinderZ {
                radius_cm: r,
                height_cm,
                z_min_cm,
            } => {
                let limit = (r - radius_cm).max(0.0);
                let (x, y) = loop {
                    let x = (rng.next_f64() * 2.0 - 1.0) * limit;
                    let y = (rng.next_f64() * 2.0 - 1.0) * limit;
                    if x * x + y * y <= limit * limit {
                        break (x, y);
                    }
                };
                let z =
                    z_min_cm + radius_cm + rng.next_f64() * (height_cm - 2.0 * radius_cm).max(0.0);
                DVec3::new(x, y, z)
            }
        }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
    }
}

fn overlaps(
    grid: &HashMap<(i64, i64, i64), Vec<usize>>,
    bucket_key: (i64, i64, i64),
    candidate: DVec3,
    centers: &[DVec3],
    min_dist2: f64,
) -> bool {
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let key = (bucket_key.0 + dx, bucket_key.1 + dy, bucket_key.2 + dz);
                if let Some(indices) = grid.get(&key) {
                    for &idx in indices {
                        if (centers[idx] - candidate).length_squared() < min_dist2 {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

/// Deterministic Random Sequential Addition (RSA) sphere packing inside a
/// container.
///
/// Generates exactly the number of spheres needed for `target_packing_fraction`
/// (subject to integer rounding), checks overlap using a spatial hash grid, and
/// guarantees centre-to-centre distances of at least `2 * particle_radius_cm`.
///
/// # Errors
///
/// Returns [`GeomError::InvalidParameter`] for invalid radii/fractions or if
/// the target packing cannot be reached within the attempt budget.
#[allow(clippy::too_many_lines)]
pub fn pack_spheres(
    container: PackingContainer,
    particle_radius_cm: f64,
    target_packing_fraction: f64,
    seed: u64,
    max_attempts_per_sphere: usize,
) -> Result<Vec<DVec3>> {
    if !(particle_radius_cm.is_finite() && particle_radius_cm > 0.0) {
        return Err(GeomError::InvalidParameter(format!(
            "particle radius must be positive, got {particle_radius_cm}"
        )));
    }
    if !(target_packing_fraction > 0.0 && target_packing_fraction <= 0.74) {
        return Err(GeomError::InvalidParameter(format!(
            "target packing fraction must be in (0, 0.74], got {target_packing_fraction}"
        )));
    }
    match container {
        PackingContainer::Sphere { radius_cm } => {
            if !(radius_cm.is_finite() && radius_cm > particle_radius_cm) {
                return Err(GeomError::InvalidParameter(
                    "sphere container radius must exceed particle radius".to_string(),
                ));
            }
        }
        PackingContainer::CylinderZ {
            radius_cm,
            height_cm,
            ..
        } => {
            if !(radius_cm.is_finite()
                && height_cm.is_finite()
                && radius_cm > particle_radius_cm
                && height_cm > 2.0 * particle_radius_cm)
            {
                return Err(GeomError::InvalidParameter(
                    "cylinder container too small for particle radius".to_string(),
                ));
            }
        }
    }
    let target_count =
        container.particle_count_for_packing(particle_radius_cm, target_packing_fraction);
    if target_count == 0 {
        return Ok(Vec::new());
    }
    let min_dist2 = (2.0 * particle_radius_cm).powi(2);
    let cell_size = 2.0 * particle_radius_cm;
    let mut rng = SplitMix64(seed);
    let mut centers: Vec<DVec3> = Vec::with_capacity(target_count);
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    let bucket = |p: DVec3| -> (i64, i64, i64) {
        (
            (p.x / cell_size).floor() as i64,
            (p.y / cell_size).floor() as i64,
            (p.z / cell_size).floor() as i64,
        )
    };
    // Phase A: deterministic Random Sequential Addition attempt.
    let rsa_budget = max_attempts_per_sphere.min(200_000).max(target_count);
    let mut attempts = 0usize;
    while centers.len() < target_count && attempts < rsa_budget {
        attempts += 1;
        let candidate = container.sample_center(particle_radius_cm, &mut rng);
        if !container.contains_center(candidate, particle_radius_cm) {
            continue;
        }
        let key = bucket(candidate);
        if overlaps(&grid, key, candidate, &centers, min_dist2) {
            continue;
        }
        let idx = centers.len();
        centers.push(candidate);
        grid.entry(key).or_default().push(idx);
    }
    if centers.len() == target_count {
        return Ok(centers);
    }
    // Phase B: deterministic close-packed (FCC) fallback for high packing
    // fractions where pure RSA jams below the requested target. Keep the
    // best-populated lattice shift and select a deterministic subset.
    let mut best_candidates: Vec<DVec3> = Vec::new();
    let a = 2.0 * std::f64::consts::SQRT_2 * particle_radius_cm;
    let (bbox_min, bbox_max) = match container {
        PackingContainer::Sphere { radius_cm } => {
            (DVec3::splat(-radius_cm), DVec3::splat(radius_cm))
        }
        PackingContainer::CylinderZ {
            radius_cm,
            height_cm,
            z_min_cm,
        } => (
            DVec3::new(-radius_cm, -radius_cm, z_min_cm),
            DVec3::new(radius_cm, radius_cm, z_min_cm + height_cm),
        ),
    };
    let basis = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ];
    for shift in [0.0_f64, 0.25, 0.5, 0.75] {
        let origin = bbox_min + DVec3::splat(shift * a);
        let n = [0usize; 3];
        let mut nc = [0usize; 3];
        for axis in 0..3 {
            nc[axis] = (((bbox_max[axis] - origin[axis]) / a).ceil() as usize + 2).max(1);
        }
        let _ = n;
        let mut candidates = Vec::new();
        for k in 0..nc[2] {
            for j in 0..nc[1] {
                for i in 0..nc[0] {
                    for b in basis {
                        let point = origin
                            + DVec3::new(
                                (i as f64 + b[0]) * a,
                                (j as f64 + b[1]) * a,
                                (k as f64 + b[2]) * a,
                            );
                        if container.contains_center(point, particle_radius_cm) {
                            candidates.push(point);
                        }
                    }
                }
            }
        }
        if candidates.len() > best_candidates.len() {
            best_candidates = candidates;
        }
    }
    if best_candidates.len() < target_count {
        return Err(GeomError::InvalidParameter(format!(
            "close-packed fallback produced {} candidates for {target_count} requested spheres",
            best_candidates.len()
        )));
    }
    // Deterministic Fisher-Yates shuffle and subset selection.
    let mut shuffle_rng = SplitMix64(seed ^ 0xFCC0_FFEE_1234_5678);
    for i in (1..best_candidates.len()).rev() {
        let j = (shuffle_rng.next_u64() as usize) % (i + 1);
        best_candidates.swap(i, j);
    }
    best_candidates.truncate(target_count);
    Ok(best_candidates)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn template() -> Arc<TrisoTemplate> {
        Arc::new(
            TrisoTemplate::new(vec![
                TrisoLayer {
                    name: "kernel".to_string(),
                    radius_cm: 0.02125,
                    region: RegionId(10),
                },
                TrisoLayer {
                    name: "buffer".to_string(),
                    radius_cm: 0.03125,
                    region: RegionId(11),
                },
                TrisoLayer {
                    name: "ipyc".to_string(),
                    radius_cm: 0.03525,
                    region: RegionId(12),
                },
                TrisoLayer {
                    name: "sic".to_string(),
                    radius_cm: 0.03875,
                    region: RegionId(13),
                },
                TrisoLayer {
                    name: "opyc".to_string(),
                    radius_cm: 0.04275,
                    region: RegionId(14),
                },
            ])
            .unwrap_or_else(|e| panic!("{e}")),
        )
    }

    #[test]
    fn rsa_packing_reaches_35_percent_without_overlap() {
        let particle_radius = 0.0455;
        let container = PackingContainer::CylinderZ {
            radius_cm: 0.6,
            height_cm: 0.6,
            z_min_cm: 0.0,
        };
        // Choose container size so the target count is manageable but the
        // packing fraction is 35%.
        let target_fraction = 0.35;
        let count = container.particle_count_for_packing(particle_radius, target_fraction);
        assert!(count >= 100, "count {count}");
        let centers = pack_spheres(container, particle_radius, target_fraction, 12345, 50_000)
            .unwrap_or_else(|e| panic!("pack: {e}"));
        assert_eq!(centers.len(), count);
        let min_dist = 2.0 * particle_radius;
        for i in 0..centers.len() {
            assert!(container.contains_center(centers[i], particle_radius));
            for j in (i + 1)..centers.len() {
                assert!(
                    (centers[i] - centers[j]).length() >= min_dist - 1e-12,
                    "overlap at {i},{j}"
                );
            }
        }
    }

    #[test]
    fn locates_all_five_nested_layers() {
        let center = DVec3::new(0.0, 0.0, 0.5);
        let domain = TrisoDomain::CylinderZ {
            radius_cm: 0.5,
            z_min_cm: 0.0,
            z_max_cm: 1.0,
        };
        let lattice = TrisoLattice::new(template(), vec![center], RegionId(1), domain)
            .unwrap_or_else(|e| panic!("{e}"));
        for (offset, expected) in [
            (0.01, 10),
            (0.025, 11),
            (0.033, 12),
            (0.037, 13),
            (0.041, 14),
            (0.045, 1),
        ] {
            let p = center + DVec3::new(offset, 0.0, 0.0);
            assert_eq!(lattice.locate(p), Some(RegionId(expected)));
        }
        let hit = lattice
            .distance_to_boundary(Ray::new(center, DVec3::X), RegionId(10))
            .unwrap_or_else(|| panic!("no hit from kernel"));
        assert!((hit.distance - 0.02125).abs() < 1e-12);
    }

    #[test]
    fn nested_universe_delegates_spatial_queries() {
        use crate::sdf::SdfNode;
        let sdf = SdfWorld::new(
            SdfNode::Sphere {
                center: DVec3::ZERO,
                radius: 1.0,
            },
            RegionId(5),
        );
        let universe = Universe::from_sdf(RegionId(5), "sphere_universe", sdf);
        assert_eq!(universe.locate(DVec3::ZERO), Some(RegionId(5)));
        assert!(universe.locate(DVec3::new(2.0, 0.0, 0.0)).is_none());
    }

    #[test]
    fn one_million_rays_through_5000_triso_particles_zero_lost() {
        use rayon::prelude::*;
        let template = template();
        let radius = template.outer_radius_cm;
        // Simple cubic lattice spacing just over 2r inside a box; 17^3 = 4913
        // plus 87 extra centres = 5000 particles.
        let spacing = 2.05 * radius;
        let n_side = 17usize;
        let half = (n_side as f64 - 1.0) * spacing * 0.5;
        let extra_layer_z = half + 2.0 * radius + 0.01;
        let min = DVec3::new(
            -half - 2.0 * radius - 0.01,
            -half - 2.0 * radius - 0.01,
            -half - 2.0 * radius - 0.01,
        );
        let max = DVec3::new(
            half + 2.0 * radius + 0.01,
            half + 2.0 * radius + 0.01,
            extra_layer_z + 2.0 * radius + 0.01,
        );
        let mut centers = Vec::with_capacity(5000);
        for k in 0..n_side {
            for j in 0..n_side {
                for i in 0..n_side {
                    centers.push(DVec3::new(
                        -half + i as f64 * spacing,
                        -half + j as f64 * spacing,
                        -half + k as f64 * spacing,
                    ));
                }
            }
        }
        let mut extra = 0usize;
        while centers.len() < 5000 {
            let i = extra % n_side;
            let j = (extra / n_side) % n_side;
            centers.push(DVec3::new(
                -half + i as f64 * spacing,
                -half + j as f64 * spacing,
                extra_layer_z,
            ));
            extra += 1;
        }
        assert_eq!(centers.len(), 5000);
        let domain = TrisoDomain::Box { min, max };
        let lattice = TrisoLattice::new(template, centers, RegionId(1), domain)
            .unwrap_or_else(|e| panic!("{e}"));

        let checks = 1_000_000usize;
        let lost = (0..checks)
            .into_par_iter()
            .filter(|&i| {
                let mut state = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5EED;
                let mut next = || {
                    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^ (z >> 31)
                };
                let pos = DVec3::new(
                    (next() as f64 / u64::MAX as f64) * (max.x - min.x) + min.x,
                    (next() as f64 / u64::MAX as f64) * (max.y - min.y) + min.y,
                    (next() as f64 / u64::MAX as f64) * (max.z - min.z) + min.z,
                );
                let dir = DVec3::new(
                    next() as f64 / u64::MAX as f64 * 2.0 - 1.0,
                    next() as f64 / u64::MAX as f64 * 2.0 - 1.0,
                    next() as f64 / u64::MAX as f64 * 2.0 - 1.0,
                );
                if dir.length_squared() < 1e-12 {
                    return false;
                }
                let ray = Ray::new(pos, dir);
                let Some(region) = lattice.locate(pos) else {
                    return true;
                };
                let Some(hit) = lattice.distance_to_boundary(ray, region) else {
                    return true;
                };
                if hit.distance <= 0.0 || !hit.distance.is_finite() {
                    return true;
                }
                let beyond = ray.at(hit.distance + 1e-7);
                lattice.locate(beyond) == Some(region)
            })
            .count();
        assert_eq!(lost, 0);
    }
}
