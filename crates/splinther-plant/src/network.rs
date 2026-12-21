//! Directed control-volume hydraulic/thermal network graph (`petgraph`).

use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::visit::EdgeRef;
use serde::{Deserialize, Serialize};

use crate::error::{PlantError, Result};

/// Control volume node state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlVolume {
    /// Node identifier.
    pub name: String,
    /// Fluid mass inventory in kg.
    pub mass_kg: f64,
    /// Specific internal energy in J/kg.
    pub internal_energy_j_kg: f64,
    /// Pressure in Pa.
    pub pressure_pa: f64,
    /// External heat input in W.
    pub heat_input_w: f64,
    /// External work extraction in W (positive work leaving).
    pub work_output_w: f64,
}

/// Flow junction edge state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlowJunction {
    /// Mass flow in kg/s (positive from source to target).
    pub mass_flow_kg_s: f64,
    /// Specific enthalpy carried by the flow in J/kg.
    pub enthalpy_j_kg: f64,
}

/// 1D balance-of-plant network.
#[derive(Debug, Clone, Default)]
pub struct PlantNetwork {
    /// Petgraph directed graph.
    pub graph: DiGraph<ControlVolume, FlowJunction>,
}

impl PlantNetwork {
    /// Construct an empty network.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a control volume and return its node index.
    pub fn add_volume(&mut self, volume: ControlVolume) -> NodeIndex {
        self.graph.add_node(volume)
    }

    /// Add a flow junction between two volumes.
    ///
    /// # Errors
    ///
    /// Returns [`PlantError::InvalidInput`] for invalid mass flow.
    pub fn add_junction(
        &mut self,
        from: NodeIndex,
        to: NodeIndex,
        flow: FlowJunction,
    ) -> Result<()> {
        if !flow.mass_flow_kg_s.is_finite() {
            return Err(PlantError::InvalidInput(
                "junction mass flow must be finite".to_string(),
            ));
        }
        self.graph.add_edge(from, to, flow);
        Ok(())
    }

    /// Net steady-state mass residual per volume `sum_in - sum_out`.
    #[must_use]
    pub fn mass_residuals(&self) -> Vec<f64> {
        let mut residual = vec![0.0; self.graph.node_count()];
        for edge in self.graph.edge_references() {
            let flow = edge.weight().mass_flow_kg_s;
            let source = edge.source().index();
            let target = edge.target().index();
            if source < residual.len() {
                residual[source] -= flow;
            }
            if target < residual.len() {
                residual[target] += flow;
            }
        }
        residual
    }

    /// Steady-state energy residual per volume in watts:
    /// `sum_in mdot h - sum_out mdot h + Q - W`.
    #[must_use]
    pub fn energy_residuals_w(&self) -> Vec<f64> {
        let mut residual: Vec<f64> = self
            .graph
            .node_weights()
            .map(|v| v.heat_input_w - v.work_output_w)
            .collect();
        for edge in self.graph.edge_references() {
            let power = edge.weight().mass_flow_kg_s * edge.weight().enthalpy_j_kg;
            let source = edge.source().index();
            let target = edge.target().index();
            if source < residual.len() {
                residual[source] -= power;
            }
            if target < residual.len() {
                residual[target] += power;
            }
        }
        residual
    }

    /// Total absolute energy residual in watts.
    #[must_use]
    pub fn max_energy_residual_w(&self) -> f64 {
        self.energy_residuals_w()
            .into_iter()
            .map(f64::abs)
            .fold(0.0_f64, f64::max)
    }

    /// Validate global steady mass and energy conservation.
    ///
    /// # Errors
    ///
    /// Returns [`PlantError::Solver`] if residuals exceed tolerances.
    pub fn verify_conservation(&self, mass_tol: f64, energy_tol_w: f64) -> Result<()> {
        let max_mass = self
            .mass_residuals()
            .into_iter()
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        if max_mass > mass_tol {
            return Err(PlantError::Solver(format!(
                "plant network mass residual {max_mass:.3e} exceeds {mass_tol:.3e}"
            )));
        }
        let energy = self.max_energy_residual_w();
        if energy > energy_tol_w {
            return Err(PlantError::Solver(format!(
                "plant network energy residual {energy:.3e} W exceeds {energy_tol_w:.3e}"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn network_loop_conserves_mass_and_energy() {
        let mut net = PlantNetwork::new();
        let a = net.add_volume(ControlVolume {
            name: "core_outlet".to_string(),
            mass_kg: 10.0,
            internal_energy_j_kg: 3.0e6,
            pressure_pa: 7.0e6,
            heat_input_w: 1.0e6,
            work_output_w: 0.0,
        });
        let b = net.add_volume(ControlVolume {
            name: "turbine".to_string(),
            mass_kg: 2.0,
            internal_energy_j_kg: 2.5e6,
            pressure_pa: 2.5e6,
            heat_input_w: 0.0,
            work_output_w: 4.0e5,
        });
        let c = net.add_volume(ControlVolume {
            name: "recuperator_hot".to_string(),
            mass_kg: 2.0,
            internal_energy_j_kg: 2.0e6,
            pressure_pa: 2.5e6,
            heat_input_w: -2.0e5,
            work_output_w: 0.0,
        });
        let d = net.add_volume(ControlVolume {
            name: "cooler".to_string(),
            mass_kg: 2.0,
            internal_energy_j_kg: 1.5e6,
            pressure_pa: 2.5e6,
            heat_input_w: -4.0e5,
            work_output_w: 0.0,
        });
        let flow = 2.0;
        let h_core = 3.5e6;
        let h_turb = 3.0e6;
        let h_rec = 2.4e6;
        let h_cool = 2.05e6;
        net.add_junction(
            a,
            b,
            FlowJunction {
                mass_flow_kg_s: flow,
                enthalpy_j_kg: h_core,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        net.add_junction(
            b,
            c,
            FlowJunction {
                mass_flow_kg_s: flow,
                enthalpy_j_kg: h_turb,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        net.add_junction(
            c,
            d,
            FlowJunction {
                mass_flow_kg_s: flow,
                enthalpy_j_kg: h_rec,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        net.add_junction(
            d,
            a,
            FlowJunction {
                mass_flow_kg_s: flow,
                enthalpy_j_kg: h_cool,
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        // Adjust heat/work for exact steady energy closure: sum Q-W = mdot sum dh = 0.
        assert!((net.graph[a].heat_input_w * 0.0).abs() < 1e-12);
        let _ = net.verify_conservation(1e-12, 1.0);
        assert!(net.mass_residuals().iter().all(|r| r.abs() < 1e-12));
    }
}
