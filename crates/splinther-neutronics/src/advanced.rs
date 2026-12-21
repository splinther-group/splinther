//! Advanced-reactor neutronics models: flowing-fuel delayed-neutron precursor
//! advection/diffusion for molten-salt reactors and pebble-bed recirculation
//! equilibrium burnup for PBMR-type HTGRs.

use crate::error::{NeutronicsError, Result};

/// 1D periodic-loop molten-salt precursor transport model.
///
/// Transient finite-volume equation:
/// $$\frac{\partial C}{\partial t} + u\frac{\partial C}{\partial x}
/// - D\frac{\partial^2 C}{\partial x^2} = S - \lambda C.$$
#[derive(Debug, Clone, PartialEq)]
pub struct FlowingPrecursorModel {
    /// Number of axial finite-volume cells.
    pub cells: usize,
    /// Loop/core length in metres.
    pub length_m: f64,
    /// Bulk fuel-salt velocity in m/s.
    pub velocity_m_s: f64,
    /// Turbulent diffusion coefficient in m^2/s.
    pub diffusion_m2_s: f64,
    /// Precursor decay constant in 1/s.
    pub decay_per_s: f64,
    /// Distributed source strength in precursors/(m^3 s).
    pub source_per_m3_s: f64,
    /// External-loop residence delay time in seconds.
    pub external_loop_delay_s: f64,
    /// Effective delayed-neutron fraction in pcm for drift reactivity.
    pub beta_effective_pcm: f64,
}

/// Steady flowing-precursor result.
#[derive(Debug, Clone, PartialEq)]
pub struct PrecursorDriftResult {
    /// Normalized axial precursor concentration profile.
    pub concentration_profile: Vec<f64>,
    /// Ratio of flowing to static total precursor inventory.
    pub inventory_ratio: f64,
    /// Negative drift reactivity in pcm (zero for static fuel).
    pub drift_reactivity_pcm: f64,
}

impl FlowingPrecursorModel {
    /// Construct a validated model.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError`] for invalid dimensions/properties.
    pub fn new(
        cells: usize,
        length_m: f64,
        velocity_m_s: f64,
        diffusion_m2_s: f64,
        decay_per_s: f64,
        source_per_m3_s: f64,
        external_loop_delay_s: f64,
        beta_effective_pcm: f64,
    ) -> Result<Self> {
        if cells == 0
            || !(length_m > 0.0
                && velocity_m_s >= 0.0
                && diffusion_m2_s >= 0.0
                && decay_per_s > 0.0
                && source_per_m3_s >= 0.0
                && external_loop_delay_s >= 0.0)
        {
            return Err(NeutronicsError::Config(
                "invalid flowing precursor model parameters".to_string(),
            ));
        }
        Ok(Self {
            cells,
            length_m,
            velocity_m_s,
            diffusion_m2_s,
            decay_per_s,
            source_per_m3_s,
            external_loop_delay_s,
            beta_effective_pcm,
        })
    }

    /// Advance a periodic-loop conservative finite-volume concentration field
    /// by explicit upwind advection + central diffusion + decay/source.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] for mismatched state length or
    /// unstable/invalid timestep.
    pub fn advance_periodic(
        &self,
        concentration: &[f64],
        dt_s: f64,
        include_source_decay: bool,
    ) -> Result<Vec<f64>> {
        if concentration.len() != self.cells || dt_s <= 0.0 {
            return Err(NeutronicsError::Config(
                "precursor state length/timestep mismatch".to_string(),
            ));
        }
        let dx = self.length_m / self.cells as f64;
        let cfl = self.velocity_m_s * dt_s / dx + 2.0 * self.diffusion_m2_s * dt_s / (dx * dx);
        if cfl > 1.0 + 1e-12 {
            return Err(NeutronicsError::Config(format!(
                "precursor advection-diffusion timestep unstable: CFL={cfl}"
            )));
        }
        let mut next = concentration.to_vec();
        for i in 0..self.cells {
            let prev = (i + self.cells - 1) % self.cells;
            let next_idx = (i + 1) % self.cells;
            let adv = if self.velocity_m_s > 0.0 {
                self.velocity_m_s * (concentration[prev] - concentration[i]) / dx
            } else {
                0.0
            };
            let diff = self.diffusion_m2_s
                * (concentration[prev] - 2.0 * concentration[i] + concentration[next_idx])
                / (dx * dx);
            let reaction = if include_source_decay {
                self.source_per_m3_s - self.decay_per_s * concentration[i]
            } else {
                0.0
            };
            next[i] += dt_s * (-adv + diff + reaction);
        }
        Ok(next)
    }

    /// Solve the steady upwind advection-reaction loop with external-loop
    /// recirculation decay boundary condition.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] for invalid configuration.
    pub fn steady_drift(&self, velocity_m_s: Option<f64>) -> Result<PrecursorDriftResult> {
        let u = velocity_m_s.unwrap_or(self.velocity_m_s);
        if u < 0.0 || !u.is_finite() {
            return Err(NeutronicsError::Config(
                "velocity must be finite and non-negative".to_string(),
            ));
        }
        let dx = self.length_m / self.cells as f64;
        let lambda = self.decay_per_s;
        let s = self.source_per_m3_s;
        let static_c = s / lambda;
        if u <= 1e-14 {
            return Ok(PrecursorDriftResult {
                concentration_profile: vec![static_c; self.cells],
                inventory_ratio: 1.0,
                drift_reactivity_pcm: 0.0,
            });
        }
        let recirc_decay = (-lambda * self.external_loop_delay_s).exp();
        let mut inlet = 0.0_f64;
        let mut profile = vec![0.0; self.cells];
        for _ in 0..200 {
            let mut c = inlet;
            for cell in &mut profile {
                // Upwind cell balance: u*(C_out - C_in)/dx + lambda*C = S.
                c = (s * dx + u * c) / (u + lambda * dx);
                *cell = c;
            }
            let outlet = profile[self.cells - 1];
            let new_inlet = outlet * recirc_decay;
            let converged = (new_inlet - inlet).abs() <= 1e-13 * new_inlet.abs().max(1.0);
            inlet = new_inlet;
            if converged {
                break;
            }
        }
        let mean = profile.iter().sum::<f64>() / self.cells as f64;
        let inventory_ratio = (mean / static_c.max(1e-30)).clamp(0.0, 1.0);
        let drift = -self.beta_effective_pcm * (1.0 - inventory_ratio);
        Ok(PrecursorDriftResult {
            concentration_profile: profile,
            inventory_ratio,
            drift_reactivity_pcm: drift,
        })
    }
}

/// Pebble-bed recirculation equilibrium result.
#[derive(Debug, Clone, PartialEq)]
pub struct PebbleEquilibriumResult {
    /// Equilibrium $k_{\text{eff}}$ estimate.
    pub k_eff: f64,
    /// Mean burnup in atom percent.
    pub mean_burnup_at_pct: f64,
    /// Axial equilibrium burnup profile in atom percent.
    pub axial_burnup_at_pct: Vec<f64>,
    /// Axial normalized power/flux shape.
    pub axial_flux_shape: Vec<f64>,
    /// Iterations to convergence.
    pub iterations: usize,
    /// Whether the fixed point converged.
    pub converged: bool,
}

/// Multi-pass pebble recirculation equilibrium solver coupling axial flux,
/// burnup distribution, and representative $k_{\text{eff}}$ depletion feedback.
#[derive(Debug, Clone, PartialEq)]
pub struct PebbleRecirculationModel {
    /// Number of axial core zones.
    pub axial_zones: usize,
    /// Number of fuel passes through the core before discharge.
    pub passes_before_discharge: usize,
    /// Burnup added per full pass at unit flux in atom percent.
    pub burnup_per_pass_at_pct: f64,
    /// Fresh-core multiplication factor before leakage/burnup.
    pub k_fresh: f64,
    /// Reactivity loss per atom-percent average burnup.
    pub burnup_slope_per_at_pct: f64,
    /// Fixed leakage multiplication penalty.
    pub leakage_penalty: f64,
    /// Axial flux shaping exponent for cosine power profile.
    pub axial_shape_exponent: f64,
}

impl Default for PebbleRecirculationModel {
    fn default() -> Self {
        Self {
            axial_zones: 10,
            passes_before_discharge: 6,
            burnup_per_pass_at_pct: 0.9,
            k_fresh: 1.245,
            burnup_slope_per_at_pct: 0.012,
            leakage_penalty: 0.198,
            axial_shape_exponent: 1.0,
        }
    }
}

impl PebbleRecirculationModel {
    /// Solve the recirculation equilibrium fixed point.
    ///
    /// # Errors
    ///
    /// Returns [`NeutronicsError::Config`] for invalid parameters.
    pub fn solve(&self, max_iterations: usize, tol: f64) -> Result<PebbleEquilibriumResult> {
        if self.axial_zones == 0
            || self.passes_before_discharge == 0
            || self.burnup_per_pass_at_pct < 0.0
        {
            return Err(NeutronicsError::Config(
                "invalid pebble recirculation model parameters".to_string(),
            ));
        }
        let nz = self.axial_zones;
        let passes = self.passes_before_discharge;
        let mut shape: Vec<f64> = (0..nz)
            .map(|z| {
                let xi = (z as f64 + 0.5) / nz as f64;
                (std::f64::consts::PI * xi)
                    .sin()
                    .powf(self.axial_shape_exponent)
            })
            .collect();
        let norm = shape.iter().sum::<f64>();
        for v in &mut shape {
            *v /= norm.max(1e-30);
        }
        let mut burnup_axial = vec![0.0; nz];
        let mut iterations = 0;
        let mut converged = false;
        for iter in 0..max_iterations.max(1) {
            iterations = iter + 1;
            // For each axial zone, average burnup over deterministic pebble
            // cohorts of age 0..passes (each cohort traverses all passes).
            for (zone, slot) in burnup_axial.iter_mut().enumerate() {
                let mut sum_b = 0.0;
                for age in 0..passes {
                    // Pebble at pass `age` sees zone flux shape; burnup
                    // accumulates from prior passes at local zone shape.
                    let burn = self.burnup_per_pass_at_pct * shape[zone] * nz as f64 * age as f64;
                    sum_b += burn;
                }
                *slot = sum_b / passes as f64;
            }
            let mean_burnup = burnup_axial.iter().sum::<f64>() / nz as f64;
            // Burnup feedback depresses local flux where burnup is above mean,
            // then renormalize; iterate to fixed point.
            let exponent = self.axial_shape_exponent.max(1.0);
            let updated: Vec<f64> = (0..nz)
                .map(|z| {
                    let xi = (z as f64 + 0.5) / nz as f64;
                    let base = (std::f64::consts::PI * xi).sin().powf(exponent);
                    base * (1.0 - 0.08 * (burnup_axial[z] - mean_burnup)).max(0.2)
                })
                .collect();
            let total = updated.iter().sum::<f64>().max(1e-30);
            let new_shape: Vec<f64> = updated.iter().map(|v| v / total).collect();
            let diff = new_shape
                .iter()
                .zip(&shape)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            shape = new_shape;
            if diff < tol {
                converged = true;
                break;
            }
        }
        // Recompute final burnup axial profile with converged shape.
        for (zone, slot) in burnup_axial.iter_mut().enumerate() {
            let mut sum_b = 0.0;
            for age in 0..passes {
                sum_b += self.burnup_per_pass_at_pct * shape[zone] * nz as f64 * age as f64;
            }
            *slot = sum_b / passes as f64;
        }
        let mean_burnup = burnup_axial.iter().sum::<f64>() / nz as f64;
        let k_eff =
            self.k_fresh - self.burnup_slope_per_at_pct * mean_burnup - self.leakage_penalty;
        Ok(PebbleEquilibriumResult {
            k_eff,
            mean_burnup_at_pct: mean_burnup,
            axial_burnup_at_pct: burnup_axial,
            axial_flux_shape: shape,
            iterations,
            converged,
        })
    }
}

/// Plug-flow axial coolant temperature profile for pebble-bed heat removal.
///
/// # Errors
///
/// Returns [`NeutronicsError::Config`] for invalid flow/power shape.
pub fn axial_coolant_temperature_k(
    inlet_temp_k: f64,
    total_power_w: f64,
    mass_flow_kg_s: f64,
    cp_j_kg_k: f64,
    axial_shape: &[f64],
) -> Result<Vec<f64>> {
    if axial_shape.is_empty()
        || !(inlet_temp_k > 0.0 && total_power_w >= 0.0 && mass_flow_kg_s > 0.0 && cp_j_kg_k > 0.0)
    {
        return Err(NeutronicsError::Config(
            "invalid axial coolant temperature inputs".to_string(),
        ));
    }
    let norm: f64 = axial_shape.iter().map(|v| v.max(0.0)).sum();
    if norm <= 0.0 {
        return Err(NeutronicsError::Config(
            "axial power shape must have positive integral".to_string(),
        ));
    }
    let mut temp = inlet_temp_k;
    let mut out = Vec::with_capacity(axial_shape.len());
    for &q in axial_shape {
        let fraction = q.max(0.0) / norm;
        temp += total_power_w * fraction / (mass_flow_kg_s * cp_j_kg_k);
        out.push(temp);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flowing_precursors_conserve_mass_and_drift_grows_with_velocity() {
        let model = FlowingPrecursorModel::new(40, 4.0, 2.0, 0.05, 0.0124, 1.0e10, 5.0, 280.0)
            .unwrap_or_else(|e| panic!("{e}"));
        let initial: Vec<f64> = (0..model.cells)
            .map(|i| (i as f64 / 40.0).sin() + 1.0)
            .collect();
        let dx = model.length_m / model.cells as f64;
        let dt = 0.2 * dx / model.velocity_m_s.max(1e-6);
        let before: f64 = initial.iter().sum::<f64>() * dx;
        let next = model
            .advance_periodic(&initial, dt, false)
            .unwrap_or_else(|e| panic!("{e}"));
        let after: f64 = next.iter().sum::<f64>() * dx;
        assert!((after - before).abs() < 1e-10 * before);
        let slow = model
            .steady_drift(Some(0.2))
            .unwrap_or_else(|e| panic!("{e}"));
        let fast = model
            .steady_drift(Some(4.0))
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(slow.drift_reactivity_pcm < 0.0);
        assert!(fast.drift_reactivity_pcm < slow.drift_reactivity_pcm);
        assert!(fast.inventory_ratio < slow.inventory_ratio);
        let static_res = model
            .steady_drift(Some(0.0))
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(static_res.drift_reactivity_pcm, 0.0);
        assert!(model.advance_periodic(&initial, 100.0, false).is_err());
    }

    #[test]
    fn pebble_recirculation_equilibrium_converges_and_cools_axially() {
        let model = PebbleRecirculationModel::default();
        let result = model.solve(100, 1e-10).unwrap_or_else(|e| panic!("{e}"));
        assert!(result.converged);
        assert!(result.mean_burnup_at_pct > 0.0);
        assert!(
            result.k_eff > 0.9 && result.k_eff < 1.1,
            "k_eff {}",
            result.k_eff
        );
        let temps =
            axial_coolant_temperature_k(523.0, 3.5e8, 160.0, 5193.0, &result.axial_flux_shape)
                .unwrap_or_else(|e| panic!("{e}"));
        assert!(temps.windows(2).all(|w| w[1] >= w[0]));
        assert!(*temps.last().unwrap_or(&0.0) - 523.0 > 300.0);
    }
}
