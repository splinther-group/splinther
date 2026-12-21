//! Axial hexagonal lattice indexing for prismatic HTGR core layouts.
//!
//! Axial coordinates `(q, r)` map to physical prism-centre coordinates with the
//! flat-to-flat lattice pitch `p` (which equals centre-to-centre spacing for
//! flat-to-flat tiled hexagons whose flats are perpendicular to x).

use glam::DVec3;
use serde::{Deserialize, Serialize};

/// Axial coordinate on a hexagonal grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct AxialHexCoord {
    /// Axial q coordinate.
    pub q: i32,
    /// Axial r coordinate.
    pub r: i32,
}

impl AxialHexCoord {
    /// Construct an axial coordinate.
    #[must_use]
    pub const fn new(q: i32, r: i32) -> Self {
        Self { q, r }
    }

    /// Lattice origin `(0, 0)`.
    #[must_use]
    pub const fn origin() -> Self {
        Self { q: 0, r: 0 }
    }

    /// Cube `s` coordinate (`s = -q - r`).
    #[must_use]
    pub const fn s(self) -> i32 {
        -self.q - self.r
    }

    /// Hex-grid distance in ring steps from the origin.
    #[must_use]
    pub fn distance_from_origin(self) -> i32 {
        self.q.abs().max(self.r.abs()).max(self.s().abs())
    }

    /// Distance between two axial coordinates.
    #[must_use]
    pub fn distance_to(self, other: Self) -> i32 {
        Self::new(self.q - other.q, self.r - other.r).distance_from_origin()
    }

    /// Six immediate neighbours in axial coordinates.
    #[must_use]
    pub const fn neighbors(self) -> [Self; 6] {
        [
            Self::new(self.q + 1, self.r),
            Self::new(self.q + 1, self.r - 1),
            Self::new(self.q, self.r - 1),
            Self::new(self.q - 1, self.r),
            Self::new(self.q - 1, self.r + 1),
            Self::new(self.q, self.r + 1),
        ]
    }

    /// Physical `(x, y)` centre for a given flat-to-flat lattice pitch (cm).
    #[must_use]
    pub fn to_xy(self, pitch_cm: f64) -> [f64; 2] {
        let sqrt3_over_2 = 3.0_f64.sqrt() / 2.0;
        let qf = f64::from(self.q);
        let rf = f64::from(self.r);
        [pitch_cm * (qf + 0.5 * rf), pitch_cm * sqrt3_over_2 * rf]
    }

    /// Physical 3D centre at a given axial elevation `z_cm`.
    #[must_use]
    pub fn to_xyz(self, pitch_cm: f64, z_cm: f64) -> DVec3 {
        let [x, y] = self.to_xy(pitch_cm);
        DVec3::new(x, y, z_cm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbor_distances_are_one() {
        let center = AxialHexCoord::origin();
        for neighbor in center.neighbors() {
            assert_eq!(center.distance_to(neighbor), 1);
        }
        assert_eq!(center.distance_to(AxialHexCoord::new(2, -1)), 2);
    }

    #[test]
    fn adjacent_columns_are_one_pitch_apart() {
        let pitch = 1.88;
        let a = AxialHexCoord::origin().to_xy(pitch);
        for neighbor in AxialHexCoord::origin().neighbors() {
            let b = neighbor.to_xy(pitch);
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            assert!(((dx * dx + dy * dy).sqrt() - pitch).abs() < 1e-12);
        }
    }
}
