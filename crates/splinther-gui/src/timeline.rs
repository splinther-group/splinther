//! Headless transient timeline scrubber, deformed mesh view, and safety-strip
//! chart data for SPLINTHER GUI v0.3.

use std::collections::BTreeMap;

/// Time-indexed transient archive of field snapshots.
#[derive(Debug, Clone, Default)]
pub struct TransientTimeline {
    times_s: Vec<f64>,
    snapshots: Vec<BTreeMap<String, Vec<f64>>>,
}

impl TransientTimeline {
    /// Create an empty timeline.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a snapshot at `time_s`.
    pub fn push(&mut self, time_s: f64, fields: BTreeMap<String, Vec<f64>>) {
        self.times_s.push(time_s);
        self.snapshots.push(fields);
    }

    /// Number of stored snapshots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.times_s.len()
    }

    /// Whether the timeline is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.times_s.is_empty()
    }

    /// All snapshot times in seconds.
    #[must_use]
    pub fn times_s(&self) -> &[f64] {
        &self.times_s
    }

    /// Scrub to the nearest snapshot at or before `time_s` (linearly
    /// interpolated scalar fields between bracketing snapshots when possible).
    #[must_use]
    pub fn scrub(&self, time_s: f64) -> Option<BTreeMap<String, Vec<f64>>> {
        if self.times_s.is_empty() {
            return None;
        }
        if time_s <= self.times_s[0] {
            return Some(self.snapshots[0].clone());
        }
        let last = self.times_s.len() - 1;
        if time_s >= self.times_s[last] {
            return Some(self.snapshots[last].clone());
        }
        let upper = self.times_s.partition_point(|&t| t <= time_s);
        let hi = upper.min(last);
        let lo = hi.saturating_sub(1);
        let t0 = self.times_s[lo];
        let t1 = self.times_s[hi];
        let w = if (t1 - t0).abs() > 1e-30 {
            (time_s - t0) / (t1 - t0)
        } else {
            0.0
        };
        let mut out = BTreeMap::new();
        for (key, a) in &self.snapshots[lo] {
            if let Some(b) = self.snapshots[hi].get(key) {
                let values = a.iter().zip(b).map(|(va, vb)| va + w * (vb - va)).collect();
                out.insert(key.clone(), values);
            }
        }
        Some(out)
    }

    /// Safety strip-chart points `(time_hr, value)` for a named field's
    /// spatial maximum with an optional horizontal safety-limit reference.
    #[must_use]
    pub fn safety_strip(&self, field_name: &str, unit_scale: f64) -> Vec<[f64; 2]> {
        self.times_s
            .iter()
            .zip(&self.snapshots)
            .filter_map(|(t, snap)| {
                snap.get(field_name).map(|values| {
                    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    [t / 3600.0, max * unit_scale]
                })
            })
            .collect()
    }
}

/// Apply exaggerated vertex displacement for deformed 3D mesh visualization.
#[must_use]
pub fn deformed_vertices(
    nodes: &[[f64; 3]],
    displacements: &[[f64; 3]],
    scale: f64,
) -> Vec<[f64; 3]> {
    nodes
        .iter()
        .zip(displacements)
        .map(|(p, u)| {
            [
                p[0] + scale * u[0],
                p[1] + scale * u[1],
                p[2] + scale * u[2],
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeline_scrubs_and_builds_safety_strips() {
        let mut timeline = TransientTimeline::new();
        for step in 0..=4 {
            let t = f64::from(step) * 3600.0;
            let temp = 1000.0 + 20.0 * f64::from(step);
            let mut fields = BTreeMap::new();
            fields.insert("triso_peak_kernel_temp".to_string(), vec![temp; 2]);
            timeline.push(t, fields);
        }
        assert_eq!(timeline.len(), 5);
        let mid = timeline.scrub(5400.0).unwrap_or_else(|| panic!("scrub"));
        assert!((mid["triso_peak_kernel_temp"][0] - 1030.0).abs() < 1e-9);
        let strip = timeline.safety_strip("triso_peak_kernel_temp", 1.0);
        assert_eq!(strip.len(), 5);
        assert!((strip[0][0] - 0.0).abs() < 1e-12);
        assert!((strip[4][0] - 4.0).abs() < 1e-12);
        assert!(strip[4][1] > strip[0][1]);
    }

    #[test]
    fn deformed_vertices_apply_exaggerated_scale() {
        let nodes = [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]];
        let disp = [[0.1, 0.0, 0.0], [0.0, -0.2, 0.0]];
        let out = deformed_vertices(&nodes, &disp, 10.0);
        assert!((out[0][0] - 1.0).abs() < 1e-12);
        assert!((out[1][1] - 0.0).abs() < 1e-12);
    }
}
