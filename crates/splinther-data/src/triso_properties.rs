//! TRISO five-layer material properties (kernel, buffer, IPyC, SiC, OPyC).

use serde::{Deserialize, Serialize};

/// Mechanical and thermal properties of one TRISO layer material.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrisoLayerProperties {
    /// Young's modulus in MPa.
    pub youngs_modulus_mpa: f64,
    /// Poisson ratio.
    pub poisson_ratio: f64,
    /// Linear thermal expansion coefficient in 1/K.
    pub thermal_expansion_per_k: f64,
    /// Thermal conductivity in W/(m K).
    pub conductivity_w_m_k: f64,
    /// Mass density in kg/m^3.
    pub density_kg_m3: f64,
    /// Specific heat in J/(kg K).
    pub specific_heat_j_kg_k: f64,
}

/// Complete five-layer TRISO particle geometry and material set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrisoProperties {
    /// Kernel radius in metres.
    pub kernel_radius_m: f64,
    /// Buffer outer radius in metres.
    pub buffer_radius_m: f64,
    /// IPyC outer radius in metres.
    pub ipyc_radius_m: f64,
    /// SiC outer radius in metres.
    pub sic_radius_m: f64,
    /// OPyC outer radius in metres.
    pub opyc_radius_m: f64,
    /// Layer properties kernel, buffer, IPyC, SiC, OPyC.
    pub layers: [TrisoLayerProperties; 5],
}

impl Default for TrisoProperties {
    fn default() -> Self {
        let kernel = TrisoLayerProperties {
            youngs_modulus_mpa: 2.0e5,
            poisson_ratio: 0.31,
            thermal_expansion_per_k: 1.0e-5,
            conductivity_w_m_k: 4.0,
            density_kg_m3: 10_400.0,
            specific_heat_j_kg_k: 300.0,
        };
        let buffer = TrisoLayerProperties {
            youngs_modulus_mpa: 4.0e3,
            poisson_ratio: 0.25,
            thermal_expansion_per_k: 5.0e-6,
            conductivity_w_m_k: 0.5,
            density_kg_m3: 1_000.0,
            specific_heat_j_kg_k: 720.0,
        };
        let ipyc = TrisoLayerProperties {
            youngs_modulus_mpa: 2.8e4,
            poisson_ratio: 0.27,
            thermal_expansion_per_k: 4.5e-6,
            conductivity_w_m_k: 4.0,
            density_kg_m3: 1_800.0,
            specific_heat_j_kg_k: 720.0,
        };
        let sic = TrisoLayerProperties {
            youngs_modulus_mpa: 3.5e5,
            poisson_ratio: 0.18,
            thermal_expansion_per_k: 4.0e-6,
            conductivity_w_m_k: 120.0,
            density_kg_m3: 3_210.0,
            specific_heat_j_kg_k: 700.0,
        };
        let opyc = TrisoLayerProperties {
            youngs_modulus_mpa: 2.8e4,
            poisson_ratio: 0.27,
            thermal_expansion_per_k: 4.5e-6,
            conductivity_w_m_k: 4.0,
            density_kg_m3: 1_800.0,
            specific_heat_j_kg_k: 720.0,
        };
        Self {
            kernel_radius_m: 212.5e-6,
            buffer_radius_m: 312.5e-6,
            ipyc_radius_m: 352.5e-6,
            sic_radius_m: 387.5e-6,
            opyc_radius_m: 427.5e-6,
            layers: [kernel, buffer, ipyc, sic, opyc],
        }
    }
}

impl TrisoProperties {
    /// Build properties from benchmark dimensions in micrometres (kernel,
    /// buffer, IPyC, SiC, OPyC outer radii/thickness convention).
    #[must_use]
    pub fn from_um(
        kernel_radius_um: f64,
        buffer_thickness_um: f64,
        ipyc_thickness_um: f64,
        sic_thickness_um: f64,
        opyc_thickness_um: f64,
    ) -> Self {
        let mut p = Self::default();
        let kernel_radius = kernel_radius_um * 1e-6;
        let buffer_radius = kernel_radius + buffer_thickness_um * 1e-6;
        let ipyc_radius = buffer_radius + ipyc_thickness_um * 1e-6;
        let sic_radius = ipyc_radius + sic_thickness_um * 1e-6;
        let opyc_radius = sic_radius + opyc_thickness_um * 1e-6;
        p.kernel_radius_m = kernel_radius;
        p.buffer_radius_m = buffer_radius;
        p.ipyc_radius_m = ipyc_radius;
        p.sic_radius_m = sic_radius;
        p.opyc_radius_m = opyc_radius;
        p
    }

    /// Outer radii of the five layers in metres.
    #[must_use]
    pub fn radii(&self) -> [f64; 5] {
        [
            self.kernel_radius_m,
            self.buffer_radius_m,
            self.ipyc_radius_m,
            self.sic_radius_m,
            self.opyc_radius_m,
        ]
    }

    /// Number of moles of gas at pressure `p_pa` in spherical cavity volume
    /// of radius `radius_m` using the Redlich-Kwong equation.
    #[must_use]
    pub fn gas_cavity_volume_m3(&self) -> f64 {
        4.0 / 3.0 * std::f64::consts::PI * self.buffer_radius_m.powi(3)
    }
}
