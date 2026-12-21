//! Native eframe/egui + wgpu application for SPLINTHER GUI v0.1.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use eframe::egui;
use egui_plot::{Legend, Line, Plot, PlotPoints};
use splinther_core::field::{FieldData, FieldKey};
use splinther_core::io::read_hdf5;
use splinther_geom::mesh::Mesh;
use splinther_geom::traits::SpatialWorld;
use splinther_neutronics::{Simulation, SimulationOverrides};

use crate::editor::TomlEditorSession;
use crate::slice::{SliceAxis, SliceRequest, heatmap_color, rasterize_slice};
use crate::telemetry::{SolverHandle, TelemetryPanel, spawn_solver};

struct SliceView {
    width: usize,
    height: usize,
    texture: egui::TextureHandle,
}

/// Top-level GUI application state.
pub struct SplintherGuiApp {
    input_path: PathBuf,
    editor: TomlEditorSession,
    raw_text: String,
    status: String,
    simulation: Option<Arc<Simulation>>,
    world: Option<Arc<dyn SpatialWorld>>,
    slice_axis: SliceAxis,
    slice_coordinate: f64,
    slice_half_width: f64,
    slice_view: Option<SliceView>,
    slice_dirty: bool,
    mesh: Option<Arc<Mesh>>,
    fields: Vec<(FieldKey, FieldData)>,
    selected_field: usize,
    telemetry: Option<TelemetryPanel>,
    solver: Option<SolverHandle>,
}

impl SplintherGuiApp {
    /// Create the GUI application, loading `path` if it exists.
    #[must_use]
    pub fn new(cc: &eframe::CreationContext<'_>, path: Option<PathBuf>) -> Self {
        let input_path = path.unwrap_or_else(|| PathBuf::from("examples/htgr_triso_block.toml"));
        let (editor, raw_text) = match TomlEditorSession::from_file(&input_path) {
            Ok(editor) => {
                let text = editor.text().to_string();
                (editor, text)
            }
            Err(err) => {
                let fallback = "[simulation]\nname = \"empty\"\nmode = \"geometry_check\"\nnuclear_data_dir = \"/opt/nuclear_data/endfb-viii.0-hdf5\"\nseed = 42\n\n[materials]\n\n[geometry]\nrepresentation = \"csg\"\npitch_cm = 1.0\nheight_cm = 1.0\nsurfaces = []\nregions = []\n\n[output]\nhdf5_path = \"out/gui.h5\"\n";
                let editor = TomlEditorSession::from_toml_str(fallback)
                    .unwrap_or_else(|_| unreachable!("fallback TOML must parse"));
                (editor, format!("{fallback}\n# load error: {err}"))
            }
        };
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        Self {
            input_path,
            editor,
            raw_text,
            status: "Ready".to_string(),
            simulation: None,
            world: None,
            slice_axis: SliceAxis::XY,
            slice_coordinate: 0.5,
            slice_half_width: 1.2,
            slice_view: None,
            slice_dirty: true,
            mesh: None,
            fields: Vec::new(),
            selected_field: 0,
            telemetry: None,
            solver: None,
        }
    }

    fn rebuild_simulation(&mut self) {
        match Simulation::from_toml_str(&self.raw_text) {
            Ok(simulation) => {
                let simulation = Arc::new(simulation);
                self.world = Some(Arc::clone(&simulation.world));
                self.mesh = Some(Arc::clone(&simulation.mesh));
                self.slice_coordinate = self
                    .simulation
                    .as_ref()
                    .map_or(0.5, |s| s.config.geometry.height_cm * 0.5);
                self.slice_half_width = (self
                    .simulation
                    .as_ref()
                    .map_or(2.4, |s| s.config.geometry.pitch_cm)
                    * 0.65)
                    .max(0.1);
                self.simulation = Some(simulation);
                self.slice_dirty = true;
                self.status = "Simulation geometry rebuilt".to_string();
            }
            Err(err) => {
                self.status = format!("Setup error: {err}");
            }
        }
    }

    fn refresh_slice(&mut self, ctx: &egui::Context) {
        let Some(world) = &self.world else {
            self.slice_view = None;
            return;
        };
        let width = 512usize;
        let height = 512usize;
        let request = SliceRequest {
            axis: self.slice_axis,
            coordinate: self.slice_coordinate,
            u_range: [-self.slice_half_width, self.slice_half_width],
            v_range: [-self.slice_half_width, self.slice_half_width],
            width,
            height,
        };
        let pixels = rasterize_slice(world.as_ref(), &request);
        let mut bytes = Vec::with_capacity(pixels.len() * 3);
        for pixel in pixels {
            bytes.extend_from_slice(&pixel);
        }
        let image = egui::ColorImage::from_rgb([width, height], &bytes);
        let texture = ctx.load_texture("slice", image, egui::TextureOptions::NEAREST);
        self.slice_view = Some(SliceView {
            width,
            height,
            texture,
        });
        self.slice_dirty = false;
    }

    fn start_solver(&mut self) {
        let Some(simulation) = &self.simulation else {
            self.status = "Click 'Refresh Geometry' before running".to_string();
            return;
        };
        if let Some(mut old) = self.solver.take() {
            old.request_cancel();
            old.join();
        }
        let handle = spawn_solver(Arc::clone(simulation), SimulationOverrides::default());
        let receiver = handle.receiver.clone();
        let cancel = Arc::clone(&handle.cancel);
        let finished = Arc::clone(&handle.finished);
        let error = Arc::clone(&handle.error);
        self.solver = Some(SolverHandle {
            receiver: handle.receiver,
            cancel: cancel.clone(),
            finished,
            error,
            join: handle.join,
        });
        self.telemetry = Some(TelemetryPanel::new(receiver));
        self.status = "Eigenvalue solve running on background thread".to_string();
    }

    fn poll_solver(&mut self) {
        if let Some(panel) = &mut self.telemetry {
            let received = panel.drain();
            if received > 0 {
                self.status = format!("Received {received} telemetry batches");
            }
        }
        let done = self
            .solver
            .as_ref()
            .is_some_and(|handle| handle.finished.load(std::sync::atomic::Ordering::Relaxed));
        if done {
            if let Some(handle) = &self.solver {
                if let Ok(err) = handle.error.lock()
                    && let Some(message) = err.as_ref()
                {
                    self.status = format!("Solve error: {message}");
                }
                let _ = &self.telemetry;
            }
            // Final results are written to HDF5 only when the user explicitly
            // runs the CLI; here we read exported fields if the file exists.
            if let Some(simulation) = &self.simulation {
                let path = PathBuf::from(&simulation.config.output.hdf5_path);
                if let Ok(output) = read_hdf5(&path) {
                    self.fields = output
                        .fields
                        .iter()
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    if !self.fields.is_empty() && self.selected_field >= self.fields.len() {
                        self.selected_field = 0;
                    }
                }
            }
            if let Some(mut handle) = self.solver.take() {
                handle.join();
            }
            self.status = "Background solve complete".to_string();
        }
    }

    fn draw_field_heatmap(&self, ui: &mut egui::Ui) {
        let (Some(mesh), Some((key, field))) = (
            &self.mesh,
            self.fields
                .get(self.selected_field.min(self.fields.len().saturating_sub(1))),
        ) else {
            ui.label("Run a solve to populate power_density / neutron_flux.");
            return;
        };
        if field.values.is_empty() {
            ui.label("Selected field is empty.");
            return;
        }
        let size = egui::vec2(520.0, 360.0);
        let (rect, _response) = ui.allocate_exact_size(size, egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(12, 12, 16));
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for &v in &field.values {
            min = min.min(v);
            max = max.max(v);
        }
        let range = (max - min).max(1e-30);
        let half_w = mesh
            .nodes
            .iter()
            .map(|n| n[0].abs())
            .fold(1.0_f64, f64::max)
            .max(0.1);
        let z_max = mesh
            .nodes
            .iter()
            .map(|n| n[2])
            .fold(1.0_f64, f64::max)
            .max(0.1);
        for (idx, centroid) in mesh.cell_centroids.iter().enumerate() {
            let value = *field.values.get(idx).unwrap_or(&0.0);
            let t = (value - min) / range;
            let color = heatmap_color(t);
            // Simple isometric 3D projection of cell centroids.
            let angle = 0.6_f64;
            let px = (centroid[0] * angle.cos() - centroid[1] * angle.sin()) / half_w;
            let py = (centroid[2] / z_max)
                - 0.25 * (centroid[0] * angle.sin() + centroid[1] * angle.cos()) / half_w;
            let screen = egui::pos2(
                rect.center().x + px as f32 * rect.width() * 0.42,
                rect.bottom() - 20.0 - py as f32 * rect.height() * 0.8,
            );
            painter.circle_filled(
                screen,
                4.0,
                egui::Color32::from_rgb(color[0], color[1], color[2]),
            );
        }
        painter.text(
            rect.left_top() + egui::vec2(8.0, 8.0),
            egui::Align2::LEFT_TOP,
            format!(
                "3D mesh heatmap: {} (min {min:.3e}, max {max:.3e})",
                key.name
            ),
            egui::FontId::monospace(12.0),
            egui::Color32::WHITE,
        );
    }

    fn draw_telemetry(&mut self, ui: &mut egui::Ui) {
        let Some(panel) = &self.telemetry else {
            ui.label("No live telemetry yet. Click 'Run Eigenvalue'.");
            return;
        };
        if let Some(latest) = panel.latest() {
            ui.monospace(format!(
                "batch {} | k_eff {:.5} +/- {:.5} | H {:.3} bits | {:.0} p/s",
                latest.batch,
                latest.k_eff,
                latest.k_std,
                latest.shannon_entropy,
                latest.particles_per_sec
            ));
        } else {
            ui.label("Waiting for first batch...");
        }
        let keff = panel.keff_points();
        let entropy = panel.entropy_points();
        let plot_height = 160.0;
        Plot::new("keff_plot")
            .height(plot_height)
            .legend(Legend::default())
            .show(ui, |plot_ui| {
                plot_ui.line(Line::new(PlotPoints::from(keff)).name("k_eff"));
            });
        Plot::new("entropy_plot")
            .height(plot_height)
            .legend(Legend::default())
            .show(ui, |plot_ui| {
                plot_ui.line(Line::new(PlotPoints::from(entropy)).name("Shannon entropy"));
            });
    }
}

impl eframe::App for SplintherGuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_solver();
        if self.slice_dirty {
            self.refresh_slice(ctx);
        }

        egui::SidePanel::left("toml_panel")
            .resizable(true)
            .default_width(430.0)
            .show(ctx, |ui| {
                ui.heading("TOML Editor (comment-preserving)");
                ui.label(format!("File: {}", self.input_path.display()));
                let mut edited = self.raw_text.clone();
                let response = ui.add(
                    egui::TextEdit::multiline(&mut edited)
                        .code_editor()
                        .desired_width(f32::INFINITY)
                        .desired_rows(22),
                );
                if response.changed() {
                    self.raw_text = edited;
                    if let Err(err) = self.editor.set_text(&self.raw_text) {
                        self.status = err;
                    }
                }
                ui.separator();
                ui.heading("Schema-driven Quick Form");
                if let Some(particles) =
                    self.editor.get_integer("neutronics", "particles_per_batch")
                {
                    let mut value = particles;
                    ui.horizontal(|ui| {
                        ui.label("particles_per_batch");
                        if ui
                            .add(egui::DragValue::new(&mut value).range(1..=1_000_000))
                            .changed()
                        {
                            match self.editor.set_integer(
                                "neutronics",
                                "particles_per_batch",
                                value,
                            ) {
                                Ok(()) => {
                                    self.raw_text = self.editor.text().to_string();
                                    self.status = "Updated particles_per_batch".to_string();
                                }
                                Err(err) => self.status = err,
                            }
                        }
                    });
                }
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Reload").clicked() {
                        match TomlEditorSession::from_file(&self.input_path) {
                            Ok(editor) => {
                                self.raw_text = editor.text().to_string();
                                self.editor = editor;
                                self.rebuild_simulation();
                            }
                            Err(err) => self.status = err,
                        }
                    }
                    if ui.button("Save").clicked() {
                        match self.editor.save(&self.input_path) {
                            Ok(()) => self.status = "Saved TOML (comments preserved)".to_string(),
                            Err(err) => self.status = err,
                        }
                    }
                    if ui.button("Refresh Geometry").clicked() {
                        self.rebuild_simulation();
                    }
                    if ui.button("Run Eigenvalue").clicked() {
                        self.start_solver();
                    }
                    if ui.button("Cancel").clicked()
                        && let Some(handle) = &self.solver
                    {
                        handle.request_cancel();
                        self.status = "Cancellation requested".to_string();
                    }
                });
                let validation = match self.editor.parse_config() {
                    Ok(config) => format!(
                        "Valid schema: {} material(s), {} region(s)",
                        config.materials.len(),
                        config.geometry.regions.len()
                    ),
                    Err(err) => err,
                };
                ui.colored_label(egui::Color32::LIGHT_YELLOW, &self.status);
                ui.label(validation);
            });

        egui::TopBottomPanel::bottom("telemetry_panel")
            .resizable(true)
            .default_height(380.0)
            .show(ctx, |ui| {
                ui.heading("Live Run Telemetry");
                self.draw_telemetry(ui);
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("2D Cross-Section Slicer (CSG / SDF / explicit TRISO)");
            ui.horizontal(|ui| {
                ui.label("Slice plane:");
                ui.selectable_value(&mut self.slice_axis, SliceAxis::XY, "XY");
                ui.selectable_value(&mut self.slice_axis, SliceAxis::XZ, "XZ");
                ui.selectable_value(&mut self.slice_axis, SliceAxis::YZ, "YZ");
                if ui
                    .add(
                        egui::Slider::new(&mut self.slice_coordinate, -2.0..=4.0)
                            .text("coordinate [cm]"),
                    )
                    .changed()
                {
                    self.slice_dirty = true;
                }
                if ui
                    .add(
                        egui::Slider::new(&mut self.slice_half_width, 0.05..=3.0)
                            .text("half-width [cm]"),
                    )
                    .changed()
                {
                    self.slice_dirty = true;
                }
            });
            if let Some(view) = &self.slice_view {
                let size = egui::vec2(view.width as f32, view.height as f32)
                    .min(ui.available_size() * egui::vec2(0.55, 0.8));
                ui.add(egui::Image::new((view.texture.id(), size)));
            } else {
                ui.label("Click 'Refresh Geometry' to render a cross-section.");
            }
            ui.separator();
            ui.heading("3D Mesh & Flux Heatmap");
            if !self.fields.is_empty() {
                let mut labels: Vec<String> = self
                    .fields
                    .iter()
                    .map(|(key, _)| key.name.clone())
                    .collect();
                if labels.is_empty() {
                    labels.push("none".to_string());
                }
                let selected = self.selected_field.min(labels.len() - 1);
                egui::ComboBox::from_label("Field")
                    .selected_text(&labels[selected])
                    .show_ui(ui, |ui| {
                        for (idx, label) in labels.iter().enumerate() {
                            ui.selectable_value(&mut self.selected_field, idx, label);
                        }
                    });
            }
            self.draw_field_heatmap(ui);
        });
    }
}

/// Launch the native eframe/wgpu GUI application.
///
/// # Errors
///
/// Returns an `eframe` error if window creation or the event loop fails.
pub fn run_gui(path: Option<PathBuf>) -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 860.0])
            .with_title("SPLINTHER — Nuclear Reactor Multiphysics"),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native(
        "SPLINTHER",
        options,
        Box::new(move |cc| Ok(Box::new(SplintherGuiApp::new(cc, path)))),
    )
}

/// Convenience helper for applications that already have a path reference.
///
/// # Errors
///
/// Returns an `eframe` error if launching fails.
pub fn run_gui_at(path: &Path) -> eframe::Result<()> {
    run_gui(Some(path.to_path_buf()))
}
