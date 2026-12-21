//! Headless Balance-of-Plant P&ID schematic layout and logarithmic dose
//! colormap utilities for GUI v0.4.

/// Positioned P&ID component node.
#[derive(Debug, Clone, PartialEq)]
pub struct PidNode {
    /// Component identifier.
    pub id: String,
    /// Normalized canvas x in `[0, 1]`.
    pub x: f32,
    /// Normalized canvas y in `[0, 1]`.
    pub y: f32,
    /// Display value badge.
    pub badge: f64,
}

/// Lay out plant components evenly on a closed loop P&ID schematic.
#[must_use]
pub fn layout_pid_loop(components: &[(String, f64)]) -> Vec<PidNode> {
    let n = components.len().max(1) as f32;
    components
        .iter()
        .enumerate()
        .map(|(i, (id, badge))| {
            let angle = std::f32::consts::TAU * i as f32 / n;
            PidNode {
                id: id.clone(),
                x: 0.5 + 0.38 * angle.cos(),
                y: 0.5 + 0.38 * angle.sin(),
                badge: *badge,
            }
        })
        .collect()
}

/// Logarithmic dose colormap for deep-penetration biological shielding maps.
#[must_use]
pub fn log_dose_color(value: f64, min_positive: f64, max_value: f64) -> [u8; 3] {
    let lo = min_positive.max(1e-30).ln();
    let hi = max_value.max(min_positive * 1.0001).ln();
    let t = ((value.max(min_positive).ln() - lo) / (hi - lo).max(1e-30)).clamp(0.0, 1.0);
    let r = (255.0 * (1.0 - t).powf(0.6)) as u8;
    let g = (255.0 * (1.0 - (2.0 * t - 1.0).abs()).powf(1.2)) as u8;
    let b = (255.0 * t.powf(0.7)) as u8;
    [r, g, b]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pid_loop_layout_positions_on_circle_and_preserves_ids() {
        let nodes = layout_pid_loop(&[
            ("ihx".to_string(), 100.0),
            ("turbine".to_string(), 50.0),
            ("compressor".to_string(), 20.0),
        ]);
        assert_eq!(nodes.len(), 3);
        for node in &nodes {
            let dx = node.x - 0.5;
            let dy = node.y - 0.5;
            assert!((dx * dx + dy * dy).sqrt() - 0.38 < 1e-5);
        }
        assert_eq!(nodes[0].id, "ihx");
    }

    #[test]
    fn log_dose_colormap_spans_orders_of_magnitude() {
        let high = log_dose_color(100.0, 1e-3, 100.0);
        let mid = log_dose_color(0.1, 1e-3, 100.0);
        let low = log_dose_color(1e-3, 1e-3, 100.0);
        assert_ne!(high, mid);
        assert_ne!(mid, low);
        assert_ne!(high, low);
    }
}
