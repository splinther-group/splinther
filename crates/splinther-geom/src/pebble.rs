//! Deterministic random sequential addition (RSA) sphere packer for pebble-bed
//! HTGR geometry mock-ups.

use crate::error::{GeomError, Result};

/// A packed spherical pebble.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pebble {
    /// Centre coordinates in centimetres.
    pub center: [f64; 3],
    /// Pebble radius in centimetres.
    pub radius_cm: f64,
}

/// Result of a pebble packing run.
#[derive(Debug, Clone, PartialEq)]
pub struct PebbleBed {
    /// Non-overlapping pebbles.
    pub pebbles: Vec<Pebble>,
    /// Total placement attempts.
    pub attempts: usize,
    /// Bed volume in cubic centimetres.
    pub volume_cm3: f64,
    /// Achieved solid packing fraction.
    pub packing_fraction: f64,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)
    }
}

/// Pack up to `target_count` non-overlapping spheres into an axis-aligned box
/// using deterministic random sequential addition with a minimum centre gap
/// `gap_cm` (zero for touching spheres).
///
/// # Errors
///
/// Returns [`GeomError::InvalidParameter`] for invalid geometry or radius.
pub fn pack_pebbles(
    dims_cm: [f64; 3],
    radius_cm: f64,
    target_count: usize,
    max_attempts: usize,
    seed: u64,
    gap_cm: f64,
) -> Result<PebbleBed> {
    if dims_cm.iter().any(|&d| d <= 0.0)
        || radius_cm <= 0.0
        || gap_cm < 0.0
        || dims_cm.iter().any(|&d| d < 2.0 * radius_cm)
    {
        return Err(GeomError::InvalidParameter(
            "invalid pebble bed dimensions, radius, or gap".to_string(),
        ));
    }
    let volume_cm3 = dims_cm[0] * dims_cm[1] * dims_cm[2];
    let sphere_volume = 4.0 / 3.0 * std::f64::consts::PI * radius_cm.powi(3);
    let mut rng = Rng(seed.max(1));
    let min_dist = 2.0 * radius_cm + gap_cm;
    let mut pebbles: Vec<Pebble> = Vec::new();
    let mut attempts = 0usize;
    while pebbles.len() < target_count && attempts < max_attempts {
        attempts += 1;
        let center = [
            radius_cm + rng.next() * (dims_cm[0] - 2.0 * radius_cm),
            radius_cm + rng.next() * (dims_cm[1] - 2.0 * radius_cm),
            radius_cm + rng.next() * (dims_cm[2] - 2.0 * radius_cm),
        ];
        let overlaps = pebbles.iter().any(|p| {
            let dx = p.center[0] - center[0];
            let dy = p.center[1] - center[1];
            let dz = p.center[2] - center[2];
            dx * dx + dy * dy + dz * dz < min_dist * min_dist
        });
        if !overlaps {
            pebbles.push(Pebble { center, radius_cm });
        }
    }
    let packing_fraction = pebbles.len() as f64 * sphere_volume / volume_cm3;
    Ok(PebbleBed {
        pebbles,
        attempts,
        volume_cm3,
        packing_fraction,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pebble_packing_is_deterministic_and_overlap_free() {
        let bed = pack_pebbles([10.0, 10.0, 10.0], 0.9, 80, 5000, 7, 0.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_ne!(bed.pebbles.len(), 0);
        assert!(bed.packing_fraction > 0.15 && bed.packing_fraction < 0.74);
        for (idx, p) in bed.pebbles.iter().enumerate() {
            for q in &bed.pebbles[idx + 1..] {
                let d2: f64 = (0..3).map(|a| (p.center[a] - q.center[a]).powi(2)).sum();
                assert!(d2.sqrt() >= 2.0 * p.radius_cm - 1e-12);
            }
        }
        let again = pack_pebbles([10.0, 10.0, 10.0], 0.9, 80, 5000, 7, 0.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(bed.pebbles.len(), again.pebbles.len());
        assert_eq!(bed.pebbles[0].center, again.pebbles[0].center);
    }
}
