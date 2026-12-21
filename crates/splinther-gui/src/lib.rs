#![deny(missing_docs)]
#![allow(
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::needless_pass_by_value
)]
#![doc = r"
# SPLINTHER GUI v0.1

Native Linux `egui` + `wgpu` (eframe) application with:

- [`editor`]: comment-preserving TOML editor and schema validation.
- [`mod@slice`]: headless 2D CSG/SDF/TRISO cross-section rasterization.
- [`telemetry`]: `crossbeam-channel` live convergence telemetry panel.
- [`app`]: full application with TOML editor, 2D slicer, 3D mesh heatmap,
  and live k_eff / Shannon entropy plots.
"]

pub mod app;
pub mod editor;
pub mod pid_view;
pub mod slice;
pub mod studio;
pub mod telemetry;
pub mod timeline;

pub use app::{SplintherGuiApp, run_gui, run_gui_at};
pub use editor::TomlEditorSession;
pub use pid_view::{PidNode, layout_pid_loop, log_dose_color};
pub use slice::{SliceAxis, SliceRequest, rasterize_slice};
pub use studio::{
    ParetoExplorer, ParetoPoint, TopologyEvolutionView, TopologyFrame, design_report_markdown,
};
pub use telemetry::{ResidualPanel, ResidualTelemetry, SolverHandle, TelemetryPanel, spawn_solver};
pub use timeline::{TransientTimeline, deformed_vertices};
