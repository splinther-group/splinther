//! Headless 2D cross-section rasterization using `SpatialWorld::locate`.

use glam::DVec3;
use splinther_geom::traits::{RegionId, SpatialWorld};

/// Plane used for a 2D cross-section slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceAxis {
    /// Slice at constant z, horizontal axis x, vertical axis y.
    XY,
    /// Slice at constant y, horizontal axis x, vertical axis z.
    XZ,
    /// Slice at constant x, horizontal axis y, vertical axis z.
    YZ,
}

/// Parameters for a cross-section rasterization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliceRequest {
    /// Plane orientation.
    pub axis: SliceAxis,
    /// Coordinate of the slicing plane in centimetres.
    pub coordinate: f64,
    /// Horizontal lower/upper bounds in centimetres.
    pub u_range: [f64; 2],
    /// Vertical lower/upper bounds in centimetres.
    pub v_range: [f64; 2],
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
}

impl SliceRequest {
    /// Map pixel coordinates to a 3D point on the slicing plane.
    #[must_use]
    pub fn point_for_pixel(&self, px: usize, py: usize) -> DVec3 {
        let u = self.u_range[0]
            + (px as f64 + 0.5) / self.width as f64 * (self.u_range[1] - self.u_range[0]);
        let v = self.v_range[1]
            - (py as f64 + 0.5) / self.height as f64 * (self.v_range[1] - self.v_range[0]);
        match self.axis {
            SliceAxis::XY => DVec3::new(u, v, self.coordinate),
            SliceAxis::XZ => DVec3::new(u, self.coordinate, v),
            SliceAxis::YZ => DVec3::new(self.coordinate, u, v),
        }
    }
}

/// Deterministic color palette indexed by region id.
#[must_use]
pub fn region_color(region: RegionId) -> [u8; 3] {
    const PALETTE: [[u8; 3]; 10] = [
        [230, 159, 0],
        [86, 180, 233],
        [0, 158, 115],
        [240, 228, 66],
        [0, 114, 178],
        [213, 94, 0],
        [204, 121, 167],
        [180, 180, 180],
        [120, 200, 120],
        [255, 100, 100],
    ];
    PALETTE[(region.0 as usize) % PALETTE.len()]
}

/// Rasterize a 2D slice into an RGB image buffer (`width * height` pixels).
///
/// The background color is `[18, 18, 22]`; known regions are color-coded by
/// their [`RegionId`], automatically exposing explicit TRISO layers when the
/// slice is zoomed into a compact.
#[must_use]
pub fn rasterize_slice(world: &dyn SpatialWorld, request: &SliceRequest) -> Vec<[u8; 3]> {
    let width = request.width.max(1);
    let height = request.height.max(1);
    let mut pixels = vec![[18_u8, 18_u8, 22_u8]; width * height];
    for py in 0..height {
        for px in 0..width {
            let req = SliceRequest {
                width,
                height,
                ..*request
            };
            let point = req.point_for_pixel(px, py);
            if let Some(region) = world.locate(point) {
                pixels[py * width + px] = region_color(region);
            }
        }
    }
    pixels
}

/// Convert RGB pixels to a flat byte buffer suitable for GPU texture upload.
#[must_use]
pub fn pixels_to_rgb_bytes(pixels: &[[u8; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 3);
    for pixel in pixels {
        out.extend_from_slice(pixel);
    }
    out
}

/// Blend two normalized scalar fields into an RGB overlay for side-by-side
/// multi-field visualization (e.g. power density + solid temperature).
#[must_use]
pub fn blend_field_overlay(field_a: &[f64], field_b: &[f64]) -> Vec<[u8; 3]> {
    let n = field_a.len().min(field_b.len());
    let norm = |slice: &[f64]| -> Vec<f64> {
        let min = slice.iter().copied().fold(f64::INFINITY, f64::min);
        let max = slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = (max - min).max(1e-30);
        slice.iter().map(|v| (v - min) / span).collect()
    };
    let na = norm(field_a);
    let nb = norm(field_b);
    (0..n)
        .map(|i| {
            let a = heatmap_color(na[i]);
            let b = heatmap_color(nb[i]);
            [
                u16::midpoint(u16::from(a[0]), u16::from(b[0])) as u8,
                u16::midpoint(u16::from(a[1]), u16::from(b[1])) as u8,
                u16::midpoint(u16::from(a[2]), u16::from(b[2])) as u8,
            ]
        })
        .collect()
}

/// Compute a color for a normalized scalar field value in `[0, 1]` (inferno-like).
#[must_use]
pub fn heatmap_color(t: f64) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let r = (255.0 * (0.15 + 0.85 * t).clamp(0.0, 1.0)) as u8;
    let g = (255.0 * (0.05 + 0.65 * t * t).clamp(0.0, 1.0)) as u8;
    let b = (255.0
        * (0.35 * (1.0 - t) + 0.6 * (1.0 - t).powi(3) + 0.15 * t.powi(2)).clamp(0.0, 1.0))
        as u8;
    [r, g, b]
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinther_geom::sdf::{SdfNode, SdfWorld};

    #[test]
    fn rasterizes_nested_sdf_sphere_with_inside_and_outside() {
        let world = SdfWorld::new(
            SdfNode::Sphere {
                center: DVec3::ZERO,
                radius: 1.0,
            },
            RegionId(1),
        );
        let request = SliceRequest {
            axis: SliceAxis::XY,
            coordinate: 0.0,
            u_range: [-1.5, 1.5],
            v_range: [-1.5, 1.5],
            width: 32,
            height: 32,
        };
        let pixels = rasterize_slice(&world, &request);
        assert_eq!(pixels.len(), 32 * 32);
        let center = pixels[16 * 32 + 16];
        let corner = pixels[0];
        assert_eq!(center, region_color(RegionId(1)));
        assert_eq!(corner, [18, 18, 22]);
        let inside = pixels.iter().filter(|p| **p != [18, 18, 22]).count();
        // Circle of radius 1 in a 3x3 square covers pi/9 ~ 34.9% of pixels.
        let fraction = inside as f64 / pixels.len() as f64;
        assert!((fraction - 0.349).abs() < 0.04, "fraction {fraction}");
    }

    #[test]
    fn orthogonal_slices_map_axes_correctly() {
        let world = SdfWorld::new(
            SdfNode::Sphere {
                center: DVec3::new(0.0, 0.0, 2.0),
                radius: 0.5,
            },
            RegionId(7),
        );
        let xz = SliceRequest {
            axis: SliceAxis::XZ,
            coordinate: 0.0,
            u_range: [-1.0, 1.0],
            v_range: [1.0, 3.0],
            width: 16,
            height: 16,
        };
        let pixels = rasterize_slice(&world, &xz);
        let idx = 8 * 16 + 8;
        assert_eq!(pixels[idx], region_color(RegionId(7)));
        assert!(pixels.contains(&[18, 18, 22]));
    }

    #[test]
    fn heatmap_colors_are_clamped_and_distinct() {
        let a = heatmap_color(-5.0);
        let b = heatmap_color(0.5);
        let c = heatmap_color(5.0);
        assert_ne!(a, b);
        assert_ne!(b, c);
    }
    #[test]
    fn multi_field_overlay_is_deterministic_and_bounded() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [4.0, 3.0, 2.0, 1.0];
        let first = blend_field_overlay(&a, &b);
        let second = blend_field_overlay(&a, &b);
        assert_eq!(first, second);
        assert_eq!(first.len(), 4);
    }
}
