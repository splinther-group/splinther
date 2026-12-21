//! Headless v1.0 Generative Design Studio state: live topology frame update,
//! Pareto-front exploration, STL export, and baseline-vs-optimized report
//! generation.

use std::path::Path;

use splinther_geom::stl::{extract_voxel_isosurface, write_binary_stl};

/// One live topology-evolution frame.
#[derive(Debug, Clone, PartialEq)]
pub struct TopologyFrame {
    /// Optimization iteration / stream index.
    pub iteration: usize,
    /// Flattened projected density field in `[0, 1]`.
    pub density: Vec<f64>,
    /// Grid dimensions `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Voxel spacing in centimetres.
    pub spacing_cm: f64,
}

/// Studio live-view state holding evolving topology frames.
#[derive(Debug, Clone, Default)]
pub struct TopologyEvolutionView {
    frames: Vec<TopologyFrame>,
    current: Option<usize>,
}

impl TopologyEvolutionView {
    /// Create an empty studio view.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stream a new topology frame; returns its frame index.
    ///
    /// # Errors
    ///
    /// Returns an error string for dimension mismatch.
    pub fn push_frame(&mut self, frame: TopologyFrame) -> Result<usize, String> {
        let expected = frame.dims[0] * frame.dims[1] * frame.dims[2];
        if frame.dims.contains(&0)
            || frame.density.len() != expected
            || frame.spacing_cm <= 0.0
            || frame.density.iter().any(|v| !v.is_finite())
        {
            return Err("invalid topology frame dimensions or density".to_string());
        }
        self.frames.push(frame);
        self.current = Some(self.frames.len() - 1);
        Ok(self.frames.len() - 1)
    }

    /// Number of received frames.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Currently displayed frame.
    #[must_use]
    pub fn current_frame(&self) -> Option<&TopologyFrame> {
        self.current.and_then(|idx| self.frames.get(idx))
    }

    /// Select a frame by index for interactive playback.
    ///
    /// # Errors
    ///
    /// Returns an error string for out-of-range index.
    pub fn select_frame(&mut self, index: usize) -> Result<&TopologyFrame, String> {
        if index >= self.frames.len() {
            return Err(format!("frame index {index} out of range"));
        }
        self.current = Some(index);
        self.frames
            .get(index)
            .ok_or_else(|| "frame vanished".to_string())
    }

    /// Build an iso-surface of the current frame.
    ///
    /// # Errors
    ///
    /// Returns an error string when no frame or extraction fails.
    pub fn current_iso_mesh(&self) -> Result<splinther_geom::stl::SurfaceMesh, String> {
        let frame = self
            .current_frame()
            .ok_or_else(|| "no topology frame available".to_string())?;
        let threshold = 0.5 * frame.density.iter().copied().fold(0.0_f64, f64::max);
        let phi: Vec<f64> = frame.density.iter().map(|&d| threshold - d).collect();
        extract_voxel_isosurface(&phi, frame.dims, [0.0, 0.0, 0.0], frame.spacing_cm, 0.0)
            .map_err(|e| e.to_string())
    }

    /// Export the current topology frame to a watertight binary STL.
    ///
    /// # Errors
    ///
    /// Returns an error string when no frame, extraction, or writing fails.
    pub fn export_stl(&self, path: &Path) -> Result<splinther_geom::stl::SurfaceMesh, String> {
        let mesh = self.current_iso_mesh()?;
        write_binary_stl(path, &mesh, "SPLINTHER generative design studio")
            .map_err(|e| e.to_string())?;
        Ok(mesh)
    }
}

/// A single point on the multi-objective trade-off surface.
#[derive(Debug, Clone, PartialEq)]
pub struct ParetoPoint {
    /// Stable design identifier.
    pub id: String,
    /// Peak fuel temperature in K (minimize).
    pub peak_temp_k: f64,
    /// Pumping power in W (minimize).
    pub pumping_power_w: f64,
    /// Fuel mass in kg (minimize).
    pub fuel_mass_kg: f64,
    /// k-effective constraint value.
    pub k_eff: f64,
}

/// Headless Pareto explorer state.
#[derive(Debug, Clone, Default)]
pub struct ParetoExplorer {
    points: Vec<ParetoPoint>,
    selected: Option<String>,
}

impl ParetoExplorer {
    /// Create an empty Pareto explorer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a candidate point.
    pub fn add(&mut self, point: ParetoPoint) {
        self.points.push(point);
    }

    /// All candidate points.
    #[must_use]
    pub fn points(&self) -> &[ParetoPoint] {
        &self.points
    }

    /// Compute the non-dominated Pareto front for the three minimized
    /// objectives (temperature, pumping power, fuel mass).
    #[must_use]
    pub fn pareto_front(&self) -> Vec<ParetoPoint> {
        let mut front = Vec::new();
        for (i, a) in self.points.iter().enumerate() {
            let dominated = self.points.iter().enumerate().any(|(j, b)| {
                if i == j {
                    return false;
                }
                let no_worse = b.peak_temp_k <= a.peak_temp_k
                    && b.pumping_power_w <= a.pumping_power_w
                    && b.fuel_mass_kg <= a.fuel_mass_kg;
                let strictly_better = b.peak_temp_k < a.peak_temp_k
                    || b.pumping_power_w < a.pumping_power_w
                    || b.fuel_mass_kg < a.fuel_mass_kg;
                no_worse && strictly_better
            });
            if !dominated {
                front.push(a.clone());
            }
        }
        front
    }

    /// Click/select a Pareto point by id.
    ///
    /// # Errors
    ///
    /// Returns an error string when the id is unknown.
    pub fn select(&mut self, id: &str) -> Result<&ParetoPoint, String> {
        if !self.points.iter().any(|p| p.id == id) {
            return Err(format!("unknown Pareto point {id}"));
        }
        self.selected = Some(id.to_string());
        self.points
            .iter()
            .find(|p| p.id == id)
            .ok_or_else(|| "selection vanished".to_string())
    }

    /// Currently selected Pareto point id.
    #[must_use]
    pub fn selected_id(&self) -> Option<&str> {
        self.selected.as_deref()
    }
}

/// Generate a Markdown verification summary comparing baseline and optimized
/// designs.
#[must_use]
pub fn design_report_markdown(
    baseline: &ParetoPoint,
    optimized: &ParetoPoint,
    max_keff_discrepancy_pcm: f64,
    discrepancy_pcm: f64,
) -> String {
    format!(
        "# SPLINTHER Generative Design Verification Summary\n\n\
         | Metric | Baseline | Optimized | Delta |\n\
         | :--- | ---: | ---: | ---: |\n\
         | Peak fuel temperature (K) | {:.2} | {:.2} | {:.2} |\n\
         | Pumping power (W) | {:.1} | {:.1} | {:.1} |\n\
         | Fuel mass (kg) | {:.1} | {:.1} | {:.1} |\n\
         | k-effective | {:.5} | {:.5} | {:.5} |\n\n\
         MC/deterministic k_eff discrepancy: {:.1} pcm (limit {:.1} pcm) — {}\n",
        baseline.peak_temp_k,
        optimized.peak_temp_k,
        baseline.peak_temp_k - optimized.peak_temp_k,
        baseline.pumping_power_w,
        optimized.pumping_power_w,
        baseline.pumping_power_w - optimized.pumping_power_w,
        baseline.fuel_mass_kg,
        optimized.fuel_mass_kg,
        baseline.fuel_mass_kg - optimized.fuel_mass_kg,
        baseline.k_eff,
        optimized.k_eff,
        optimized.k_eff - baseline.k_eff,
        discrepancy_pcm,
        max_keff_discrepancy_pcm,
        if discrepancy_pcm <= max_keff_discrepancy_pcm {
            "PASS"
        } else {
            "FAIL"
        }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(id: &str, temp: f64, pump: f64, mass: f64) -> ParetoPoint {
        ParetoPoint {
            id: id.to_string(),
            peak_temp_k: temp,
            pumping_power_w: pump,
            fuel_mass_kg: mass,
            k_eff: 1.08,
        }
    }

    #[test]
    fn live_topology_view_streams_frames_and_exports_watertight_stl() {
        let mut view = TopologyEvolutionView::new();
        let dims = [4, 1, 3];
        let density = vec![0.9; 12];
        assert!(view.current_frame().is_none());
        let idx = view
            .push_frame(TopologyFrame {
                iteration: 0,
                density: density.clone(),
                dims,
                spacing_cm: 10.0,
            })
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(idx, 0);
        let mut second = density.clone();
        second[0] = 0.1;
        view.push_frame(TopologyFrame {
            iteration: 1,
            density: second,
            dims,
            spacing_cm: 10.0,
        })
        .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(view.frame_count(), 2);
        assert_eq!(view.current_frame().map(|f| f.iteration), Some(1));
        view.select_frame(0).unwrap_or_else(|e| panic!("{e}"));
        let mesh = view.current_iso_mesh().unwrap_or_else(|e| panic!("{e}"));
        assert!(mesh.is_watertight());
        let path =
            std::env::temp_dir().join(format!("splinther_studio_test_{}.stl", std::process::id()));
        let exported = view.export_stl(&path).unwrap_or_else(|e| panic!("{e}"));
        assert!(exported.is_watertight());
        assert!(path.exists());
        let _ = std::fs::remove_file(path);
        assert!(
            view.push_frame(TopologyFrame {
                iteration: 3,
                density: vec![0.5; 5],
                dims,
                spacing_cm: 10.0,
            })
            .is_err()
        );
    }

    #[test]
    fn pareto_front_filters_dominated_and_report_passes_gate() {
        let mut explorer = ParetoExplorer::new();
        explorer.add(point("a", 1000.0, 5000.0, 100.0));
        explorer.add(point("b", 1050.0, 4000.0, 95.0));
        explorer.add(point("dominated", 1100.0, 6000.0, 110.0));
        explorer.add(point("worst", 1200.0, 7000.0, 120.0));
        let front = explorer.pareto_front();
        assert_eq!(front.len(), 2);
        assert!(front.iter().any(|p| p.id == "a"));
        assert!(front.iter().any(|p| p.id == "b"));
        let selected = explorer
            .select("b")
            .unwrap_or_else(|e| panic!("{e}"))
            .clone();
        assert_eq!(explorer.selected_id(), Some("b"));
        let report = design_report_markdown(&front[0], &selected, 300.0, 120.0);
        assert!(report.contains("PASS"));
        assert!(report.contains("Peak fuel temperature"));
        assert!(explorer.select("missing").is_err());
    }
}
