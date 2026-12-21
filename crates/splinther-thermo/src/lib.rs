#![deny(missing_docs)]
#![allow(
    clippy::doc_markdown,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::unreadable_literal
)]
//! # SPLINTHER Thermal-Hydraulics
//!
//! Standalone Tier-1 HTGR thermal-hydraulics crate depending only on
//! `splinther-core`, `splinther-geom`, and `splinther-data`:
//!
//! - [`solid_fvm`]: 3D nonlinear cell-centred FVM solid heat conduction.
//! - [`channel_1d`]: 1D compressible helium channel march, Gnielinski /
//!   Churchill correlations, and parallel flow-split.
//! - [`radiation`]: gray-body surface-to-surface radiation exchange.
//! - [`porous`]: homogenized dual-temperature porous core mode.
//! - [`adjoint`]: discrete thermal adjoint and smooth peak-temperature
//!   sensitivities.
//! - [`module`]: `PhysicsModule` integration writing `solid_temp` and
//!   `coolant_temp` into the shared `FieldRegistry`.

pub mod adjoint;
pub mod advanced;
pub mod channel_1d;
pub mod error;
pub mod module;
pub mod porous;
pub mod radiation;
pub mod solid_fvm;
pub mod transient;

pub use adjoint::{
    SmoothPeakTemperatureObjective, ThermalAdjointSolution, solve_thermal_adjoint,
    thermal_adjoint_for_solution,
};
pub use advanced::{
    LiquidMetalCorrelation, cheng_todreas_friction, kta_pebble_pressure_gradient_pa_m,
    liquid_metal_nusselt, wakao_nusselt, zbs_effective_conductivity_w_m_k,
};
pub use channel_1d::{
    ChannelGeometry, ChannelInlet, ChannelSolution, ChannelThermalBoundary, friction_factor,
    nusselt_number, solve_flow_split,
};
pub use error::{Result, ThermoError};
pub use module::{ThermoModule, ThermoModuleConfig};
pub use porous::{PorousCoreModel, PorousCoreSolution};
pub use radiation::{
    RadiationSurface, STEFAN_BOLTZMANN, linearized_radiative_conductance, net_exchange_flux_w_m2,
    net_exchange_power_w,
};
pub use solid_fvm::{
    ConductivityModel, LinearThermalOperator, SolidThermalSolver, ThermalBoundary, ThermalSolution,
    ThermalSolveOptions, manufactured_source, manufactured_temperature,
};
pub use transient::{
    LumpedThermalNode, TransientSlab1D, rccs_heat_flux_w_m2, slab_fourier_solution,
};
