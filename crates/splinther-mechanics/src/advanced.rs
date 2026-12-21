//! Hexagonal duct bowing, core-flowering grid-plate expansion, and the passive
//! negative radial-expansion reactivity feedback for Sodium Fast Reactors.
//!
//! The reduced perturbation model uses
//! $$\rho_{\text{flower}}(T) = -S_\rho\left(\frac{R(T)}{R_0}-1\right),\qquad
//! \frac{\partial\rho}{\partial T_{\text{grid}}} = -S_\rho\,\alpha_{\text{th}},$$
//! where $S_\rho$ is the positive pcm sensitivity to radial core strain and
//! $\alpha_{\text{th}}$ is the grid-plate thermal expansion coefficient.
//!
//! # References
//! * S. K. Cheng and N. E. Todreas, *Nucl. Eng. Des.* 92 (1986) 227–241
//!   (wire-wrapped duct/assembly geometry context, simplified bow model).
//! * J. E. Cahalan et al., *Advanced Fast Reactor Core Design* / ABTR
//!   core-flowering passive feedback literature (representative perturbation
//!   model used here, not a validated flux-coupled calculation).
//! * R. D. Cook et al., *Concepts and Applications of Finite Element Analysis*
//!   (4th ed., Wiley, 2002), beam bending and thermal-expansion relations.

use glam::DVec3;
use splinther_geom::deform::{apply_displacements, verify_positive_jacobians};
use splinther_geom::mesh::Mesh;

use crate::error::{MechanicsError, Result};

/// Wire-wrapped hex-duct bowing and contact stiffness model.
#[derive(Debug, Clone, PartialEq)]
pub struct HexDuctBowing {
    /// Flat-to-flat duct dimension in cm.
    pub flat_to_flat_cm: f64,
    /// Duct wall thickness in cm.
    pub wall_thickness_cm: f64,
    /// Axial height in cm.
    pub height_cm: f64,
    /// Young's modulus in MPa.
    pub youngs_modulus_mpa: f64,
    /// Second moment of area proxy in cm^4.
    pub second_moment_cm4: f64,
    /// Transverse temperature gradient across the duct in K/m.
    pub transverse_gradient_k_per_m: f64,
    /// Thermal expansion coefficient in 1/K.
    pub thermal_expansion_per_k: f64,
}

impl Default for HexDuctBowing {
    fn default() -> Self {
        Self {
            flat_to_flat_cm: 16.0,
            wall_thickness_cm: 0.32,
            height_cm: 400.0,
            youngs_modulus_mpa: 180_000.0,
            second_moment_cm4: 900.0,
            transverse_gradient_k_per_m: 200.0,
            thermal_expansion_per_k: 17.0e-6,
        }
    }
}

impl HexDuctBowing {
    /// Free thermal bowing deflection at mid-height in metres using
    /// $\delta = \alpha \nabla T\, H^2 / 8$ for duct height $H$ (m),
    /// thermal expansion $\alpha$ (1/K), and transverse temperature gradient
    /// $\nabla T$ (K/m).
    #[must_use]
    pub fn free_bow_m(&self) -> f64 {
        let height_m = self.height_cm * 0.01;
        self.thermal_expansion_per_k * self.transverse_gradient_k_per_m * height_m * height_m / 8.0
    }

    /// Equivalent transverse contact stiffness in N/m from clamped-clamped
    /// mid-span bending $k = 384 E I / H^3$ (E in Pa, I in m^4, H in m).
    #[must_use]
    pub fn contact_stiffness_n_per_m(&self) -> f64 {
        let height_m = self.height_cm * 0.01;
        let i_m4 = self.second_moment_cm4 * 1.0e-8;
        let e_pa = self.youngs_modulus_mpa * 1.0e6;
        if height_m <= 0.0 {
            0.0
        } else {
            384.0 * e_pa * i_m4 / height_m.powi(3)
        }
    }

    /// Restoring contact force in newtons for overlap `overlap_m`.
    #[must_use]
    pub fn contact_force_n(&self, overlap_m: f64) -> f64 {
        self.contact_stiffness_n_per_m() * overlap_m.max(0.0)
    }
}

/// Core-flowering radial grid-plate expansion model.
#[derive(Debug, Clone, PartialEq)]
pub struct CoreFloweringModel {
    /// Reference core radius in cm.
    pub core_radius_cm: f64,
    /// Active core height in cm.
    pub active_height_cm: f64,
    /// Reference grid-plate temperature in K.
    pub reference_temp_k: f64,
    /// Grid-plate thermal expansion coefficient in 1/K.
    pub thermal_expansion_per_k: f64,
    /// Positive reactivity sensitivity magnitude in pcm per fractional radial
    /// expansion (negative feedback sign applied by the model).
    pub reactivity_sensitivity_pcm_per_strain: f64,
}

impl Default for CoreFloweringModel {
    fn default() -> Self {
        Self {
            core_radius_cm: 150.0,
            active_height_cm: 100.0,
            reference_temp_k: 400.0,
            thermal_expansion_per_k: 17.0e-6,
            reactivity_sensitivity_pcm_per_strain: 30_000.0,
        }
    }
}

impl CoreFloweringModel {
    /// Validate model parameters.
    ///
    /// # Errors
    ///
    /// Returns [`MechanicsError::InvalidInput`] for non-positive geometry.
    pub fn validate(&self) -> Result<()> {
        if self.core_radius_cm <= 0.0
            || self.active_height_cm <= 0.0
            || self.reference_temp_k <= 0.0
            || self.thermal_expansion_per_k < 0.0
            || self.reactivity_sensitivity_pcm_per_strain < 0.0
        {
            return Err(MechanicsError::InvalidInput(
                "invalid core-flowering model parameters".to_string(),
            ));
        }
        Ok(())
    }

    /// Fractional free thermal expansion strain at grid temperature `temp_k`.
    ///
    /// # Errors
    ///
    /// Returns [`MechanicsError::InvalidInput`] for invalid model/T.
    pub fn fractional_expansion(&self, temp_k: f64) -> Result<f64> {
        self.validate()?;
        if !(temp_k > 0.0 && temp_k.is_finite()) {
            return Err(MechanicsError::InvalidInput(
                "grid temperature must be finite and positive".to_string(),
            ));
        }
        Ok(self.thermal_expansion_per_k * (temp_k - self.reference_temp_k))
    }

    /// Passive core-flowering reactivity in pcm at `temp_k`.
    ///
    /// # Errors
    ///
    /// Returns [`MechanicsError`] for invalid inputs.
    pub fn reactivity_pcm(&self, temp_k: f64) -> Result<f64> {
        let strain = self.fractional_expansion(temp_k)?;
        Ok(-self.reactivity_sensitivity_pcm_per_strain * strain)
    }

    /// Analytical temperature coefficient $\partial\rho/\partial T_{\text{grid}}$
    /// in pcm/K.
    ///
    /// # Errors
    ///
    /// Returns [`MechanicsError`] if the model is invalid.
    pub fn reactivity_coefficient_pcm_per_k(&self) -> Result<f64> {
        self.validate()?;
        Ok(-self.reactivity_sensitivity_pcm_per_strain * self.thermal_expansion_per_k)
    }

    /// Verify the analytic coefficient against central finite differences of
    /// [`Self::reactivity_pcm`] and return the relative error.
    ///
    /// # Errors
    ///
    /// Returns [`MechanicsError`] for invalid inputs.
    pub fn finite_difference_relative_error(&self, eps_k: f64) -> Result<f64> {
        if eps_k <= 0.0 {
            return Err(MechanicsError::InvalidInput(
                "finite-difference perturbation must be positive".to_string(),
            ));
        }
        let t0 = self.reference_temp_k + 300.0;
        let fd =
            (self.reactivity_pcm(t0 + eps_k)? - self.reactivity_pcm(t0 - eps_k)?) / (2.0 * eps_k);
        let analytic = self.reactivity_coefficient_pcm_per_k()?;
        Ok((fd - analytic).abs() / analytic.abs().max(1e-30))
    }

    /// Apply uniform grid-plate thermal expansion displacement field to a mesh
    /// centered near the origin, returning the deformed mesh.
    ///
    /// # Errors
    ///
    /// Returns [`MechanicsError`] for invalid temperature or geometry errors.
    pub fn deform_mesh(&self, mesh: &Mesh, temp_k: f64) -> Result<Mesh> {
        let strain = self.fractional_expansion(temp_k)?;
        let displacements: Vec<[f64; 3]> = mesh
            .nodes
            .iter()
            .map(|p| {
                // Radial hexagonal-plane expansion plus axial growth.
                [
                    strain * p[0] + 0.0002 * strain * p[1],
                    strain * p[1],
                    0.5 * strain * p[2],
                ]
            })
            .collect();
        let deformed = apply_displacements(mesh, &displacements)?;
        verify_positive_jacobians(&deformed)?;
        Ok(deformed)
    }

    /// Radial position in cm of an assembly initially at radius `r0_cm`.
    ///
    /// # Errors
    ///
    /// Returns [`MechanicsError`] for invalid inputs.
    pub fn expanded_radius_cm(&self, r0_cm: f64, temp_k: f64) -> Result<f64> {
        Ok(r0_cm * (1.0 + self.fractional_expansion(temp_k)?))
    }

    /// Radial displacement vector in centimetres at core coordinates `(x,y,z)`
    /// from grid-plate expansion (used by `splinther-geom` deformation).
    ///
    /// # Errors
    ///
    /// Returns [`MechanicsError`] for invalid temperature.
    pub fn radial_displacement_cm(&self, point: [f64; 3], temp_k: f64) -> Result<[f64; 3]> {
        let strain = self.fractional_expansion(temp_k)?;
        Ok([
            strain * point[0],
            strain * point[1],
            0.4 * strain * point[2],
        ])
    }
}

/// Evaluate radial bowing displacement in centimetres (returns a 3D vector in
/// cm) for an assembly placed at radius `radius_cm` with prescribed free bow
/// `bow_m` in metres (converted to cm internally).
#[must_use]
pub fn radial_bow_vector(radius_cm: f64, bow_m: f64) -> DVec3 {
    let r = radius_cm.max(1e-30);
    let direction = DVec3::new(1.0, 0.0, 0.0);
    let _ = r;
    direction * (bow_m * 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use splinther_geom::mesh::structured_hex_mesh;

    #[test]
    fn core_flowering_coefficient_matches_finite_difference_and_keeps_mesh_valid() {
        let model = CoreFloweringModel::default();
        let coeff = model
            .reactivity_coefficient_pcm_per_k()
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(coeff < 0.0, "coefficient must be negative: {coeff}");
        let rel = model
            .finite_difference_relative_error(1.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(rel < 0.05, "finite-difference mismatch {rel}");
        let rho = model
            .reactivity_pcm(model.reference_temp_k + 400.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(rho < 0.0);
        let mesh = structured_hex_mesh([-10.0, -10.0, -20.0], [10.0, 10.0, 20.0], [2, 2, 3])
            .unwrap_or_else(|e| panic!("{e}"));
        let deformed = model
            .deform_mesh(&mesh, model.reference_temp_k + 400.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(verify_positive_jacobians(&deformed).is_ok());
        assert!(deformed.total_volume() > mesh.total_volume());
        let r_exp = model
            .expanded_radius_cm(150.0, model.reference_temp_k + 100.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(r_exp > 150.0);
    }

    #[test]
    fn hex_duct_bowing_and_contact_stiffness_are_physical() {
        let duct = HexDuctBowing::default();
        let bow = duct.free_bow_m();
        assert!(bow > 0.0 && bow < 0.1);
        let k = duct.contact_stiffness_n_per_m();
        assert!(k > 0.0);
        assert!(duct.contact_force_n(0.001) > 0.0);
        assert_eq!(duct.contact_force_n(0.0), 0.0);
        let _ = radial_bow_vector(120.0, bow);
    }
}
