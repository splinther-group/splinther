//! 1D compressible helium coolant channel solver with Gnielinski/Churchill
//! correlations, smooth transition blending, and parallel flow-split.

use splinther_data::HeliumEos;

use crate::error::{Result, ThermoError};

/// Helium channel geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelGeometry {
    /// Channel length in metres.
    pub length_m: f64,
    /// Hydraulic diameter in metres.
    pub diameter_m: f64,
    /// Flow cross-sectional area in m^2.
    pub flow_area_m2: f64,
    /// Wetted perimeter in metres.
    pub wetted_perimeter_m: f64,
    /// Relative surface roughness $\varepsilon/D_h$.
    pub relative_roughness: f64,
}

impl ChannelGeometry {
    /// Construct a circular channel from diameter and length.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoError::InvalidInput`] for non-positive geometry.
    pub fn circular(length_m: f64, diameter_m: f64, relative_roughness: f64) -> Result<Self> {
        if !(length_m.is_finite() && length_m > 0.0) {
            return Err(ThermoError::InvalidInput(format!(
                "channel length must be positive, got {length_m}"
            )));
        }
        if !(diameter_m.is_finite() && diameter_m > 0.0) {
            return Err(ThermoError::InvalidInput(format!(
                "channel diameter must be positive, got {diameter_m}"
            )));
        }
        let area = std::f64::consts::PI * diameter_m * diameter_m * 0.25;
        let perimeter = std::f64::consts::PI * diameter_m;
        Ok(Self {
            length_m,
            diameter_m,
            flow_area_m2: area,
            wetted_perimeter_m: perimeter,
            relative_roughness: relative_roughness.max(0.0),
        })
    }

    /// Number of axial cells.
    #[must_use]
    pub fn hydraulic_diameter(&self) -> f64 {
        self.diameter_m
    }
}

/// Inlet state for a channel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelInlet {
    /// Inlet bulk temperature in kelvin.
    pub temperature_k: f64,
    /// Inlet pressure in MPa.
    pub pressure_mpa: f64,
    /// Channel mass flow rate in kg/s.
    pub mass_flow_kg_s: f64,
}

/// Boundary representation along the channel axis.
#[derive(Debug, Clone, PartialEq)]
pub enum ChannelThermalBoundary {
    /// Prescribed wall heat flux per axial cell in W/m^2 (positive into fluid).
    HeatFlux(Vec<f64>),
    /// Prescribed wall temperature per axial cell in kelvin.
    WallTemperature(Vec<f64>),
    /// Prescribed total heat input distributed uniformly over the heated length.
    TotalHeat {
        /// Total heat input in watts.
        total_heat_w: f64,
        /// Fraction of the channel length over which heat is deposited.
        heated_fraction: f64,
    },
}

/// 1D channel solution.
#[derive(Debug, Clone)]
pub struct ChannelSolution {
    /// Axial bulk temperatures at cell centres / outlet in kelvin.
    pub bulk_temperature_k: Vec<f64>,
    /// Axial outlet temperatures after each cell.
    pub outlet_temperatures_k: Vec<f64>,
    /// Pressure after each cell in MPa.
    pub pressure_mpa: Vec<f64>,
    /// Local Reynolds numbers.
    pub reynolds: Vec<f64>,
    /// Local heat transfer coefficients in W/(m^2 K).
    pub h_w_m2_k: Vec<f64>,
    /// Local wall heat flux into the fluid in W/m^2.
    pub wall_heat_flux_w_m2: Vec<f64>,
    /// Total heat transferred to the fluid in watts.
    pub total_heat_w: f64,
    /// Total frictional + acceleration pressure drop in Pa.
    pub pressure_drop_pa: f64,
    /// Outlet bulk temperature in kelvin.
    pub outlet_temperature_k: f64,
    /// Outlet pressure in MPa.
    pub outlet_pressure_mpa: f64,
}

/// Smooth cubic Hermite blending weight between two correlation branches.
fn smoothstep(transition: f64) -> f64 {
    let t = transition.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Churchill friction factor combined with laminar Hagen-Poiseuille via smooth
/// transition blending (Re < 2300 laminar, Re >= 4000 turbulent).
#[must_use]
pub fn friction_factor(reynolds: f64, relative_roughness: f64) -> f64 {
    let re = reynolds.max(1.0);
    let laminar = 64.0 / re;
    let turbulent = {
        // Churchill turbulent approximation / Colebrook fixed-point iteration.
        let inv_sqrt = (relative_roughness / 3.7 + 2.51 / re).sqrt();
        let f_guess = (-2.0 * (relative_roughness / 3.7 + 2.457 / re).ln())
            .recip()
            .powi(2);
        let mut f = f_guess.max(1e-6);
        for _ in 0..8 {
            if relative_roughness > 0.0 || re > 2300.0 {
                let rhs = -2.0 * (relative_roughness / 3.7 + 2.51 / (re * f.sqrt())).log10();
                f = (1.0 / rhs).powi(2);
            } else {
                f = laminar;
            }
            let _ = inv_sqrt;
        }
        f.max(1e-6)
    };
    if re <= 2300.0 {
        laminar
    } else if re >= 4000.0 {
        turbulent
    } else {
        let w = smoothstep((re - 2300.0) / 1700.0);
        laminar * (1.0 - w) + turbulent * w
    }
}

/// Nusselt number with constant-Nusselt laminar limit and Gnielinski turbulent
/// correlation blended by cubic Hermite weight across the transition regime.
#[must_use]
pub fn nusselt_number(
    reynolds: f64,
    prandtl: f64,
    friction: f64,
    diameter_m: f64,
    length_m: f64,
) -> f64 {
    let re = reynolds.max(1.0);
    let pr = prandtl.max(0.01);
    let nu_laminar = 3.66;
    // Evaluate the Gnielinski turbulent branch for every Re so the branch is
    // continuous across the transition window (clamped at the laminar floor).
    let f = friction.max(1e-6);
    let numerator = (f / 8.0) * (re - 1000.0) * pr;
    let denominator = 1.0 + 12.7 * (f / 8.0).sqrt() * (pr.powf(2.0 / 3.0) - 1.0);
    let entrance = 1.0 + (diameter_m / length_m.max(1e-9)).powf(2.0 / 3.0);
    let nu_turbulent = (numerator / denominator * entrance).clamp(3.66, 1.0e5);
    if re <= 2300.0 {
        nu_laminar
    } else if re >= 4000.0 {
        nu_turbulent
    } else {
        let w = smoothstep((re - 2300.0) / 1700.0);
        nu_laminar * (1.0 - w) + nu_turbulent * w
    }
}

impl ChannelGeometry {
    /// Solve one axial cell march for a flow state and boundary.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoError`] for invalid mass flow, pressures/temperatures,
    /// or mismatched boundary vectors.
    pub fn solve(
        &self,
        inlet: ChannelInlet,
        boundary: &ChannelThermalBoundary,
        axial_cells: usize,
    ) -> Result<ChannelSolution> {
        if axial_cells == 0 {
            return Err(ThermoError::InvalidInput(
                "channel axial_cells must be > 0".to_string(),
            ));
        }
        if !(inlet.mass_flow_kg_s.is_finite() && inlet.mass_flow_kg_s > 0.0) {
            return Err(ThermoError::InvalidInput(format!(
                "mass flow must be positive, got {}",
                inlet.mass_flow_kg_s
            )));
        }
        if self.flow_area_m2 <= 0.0 || self.wetted_perimeter_m <= 0.0 {
            return Err(ThermoError::InvalidInput(
                "channel geometry must have positive area and perimeter".to_string(),
            ));
        }
        let dz = self.length_m / axial_cells as f64;
        let mdot = inlet.mass_flow_kg_s;
        let g_flux = mdot / self.flow_area_m2;
        let mut t_bulk = inlet.temperature_k;
        let mut p_mpa = inlet.pressure_mpa;
        let mut bulk_history = Vec::with_capacity(axial_cells);
        let mut outlet_history = Vec::with_capacity(axial_cells);
        let mut pressure_history = Vec::with_capacity(axial_cells);
        let mut reynolds_history = Vec::with_capacity(axial_cells);
        let mut h_history = Vec::with_capacity(axial_cells);
        let mut flux_history = Vec::with_capacity(axial_cells);
        let mut total_heat = 0.0;
        let mut total_dp = 0.0;

        for cell in 0..axial_cells {
            let props = HeliumEos::properties(p_mpa, t_bulk)?;
            let re = g_flux * self.hydraulic_diameter() / props.viscosity_pa_s.max(1e-30);
            let pr = props.cp_j_kg_k * props.viscosity_pa_s
                / props.thermal_conductivity_w_m_k.max(1e-30);
            let f = friction_factor(re, self.relative_roughness);
            let nu = nusselt_number(re, pr, f, self.hydraulic_diameter(), dz);
            let h = nu * props.thermal_conductivity_w_m_k / self.hydraulic_diameter();
            let area_cell = self.wetted_perimeter_m * dz;
            let q_flux = match boundary {
                ChannelThermalBoundary::HeatFlux(fluxes) => {
                    fluxes.get(cell).copied().ok_or_else(|| {
                        ThermoError::InvalidInput(format!(
                            "heat-flux vector has no entry for axial cell {cell}"
                        ))
                    })?
                }
                ChannelThermalBoundary::WallTemperature(walls) => {
                    let wall = walls.get(cell).copied().ok_or_else(|| {
                        ThermoError::InvalidInput(format!(
                            "wall-temperature vector has no entry for axial cell {cell}"
                        ))
                    })?;
                    h * (wall - t_bulk)
                }
                ChannelThermalBoundary::TotalHeat {
                    total_heat_w,
                    heated_fraction,
                } => {
                    let heated_cells = ((axial_cells as f64 * heated_fraction.clamp(0.0, 1.0))
                        .round() as usize)
                        .max(1);
                    if cell < heated_cells {
                        let total_area = self.wetted_perimeter_m
                            * self.length_m
                            * (heated_cells as f64 / axial_cells as f64).max(1e-12);
                        total_heat_w / total_area
                    } else {
                        0.0
                    }
                }
            };
            let q_w = q_flux * area_cell;
            let t_out = t_bulk + q_w / (mdot * props.cp_j_kg_k);
            if !t_out.is_finite() || t_out <= 0.0 {
                return Err(ThermoError::Convergence(format!(
                    "non-physical channel temperature {t_out} at cell {cell}"
                )));
            }
            // Momentum: friction + acceleration + gravitational head.
            let rho = props.density_kg_m3.max(1e-12);
            let friction_term = f / self.hydraulic_diameter() * g_flux * g_flux / (2.0 * rho);
            let props_out = HeliumEos::properties(p_mpa, t_out)?;
            let acceleration_term =
                g_flux * g_flux * (1.0 / props_out.density_kg_m3 - 1.0 / rho) / dz;
            let gravity_term = rho * 9.806_65;
            let dp_cell = (friction_term + acceleration_term + gravity_term) * dz;
            total_dp += dp_cell;
            p_mpa -= dp_cell * 1.0e-6;
            if p_mpa <= 0.0 {
                return Err(ThermoError::Convergence(
                    "channel pressure became non-positive".to_string(),
                ));
            }
            bulk_history.push(t_bulk);
            outlet_history.push(t_out);
            pressure_history.push(p_mpa);
            reynolds_history.push(re);
            h_history.push(h);
            flux_history.push(q_flux);
            total_heat += q_w;
            t_bulk = t_out;
        }
        Ok(ChannelSolution {
            bulk_temperature_k: bulk_history,
            outlet_temperatures_k: outlet_history,
            pressure_mpa: pressure_history,
            reynolds: reynolds_history,
            h_w_m2_k: h_history,
            wall_heat_flux_w_m2: flux_history,
            total_heat_w: total_heat,
            pressure_drop_pa: total_dp,
            outlet_temperature_k: t_bulk,
            outlet_pressure_mpa: p_mpa,
        })
    }
}

/// Solve parallel channel flow split enforcing equal inlet-to-outlet pressure
/// drop across all channels and total mass flow constraint.
///
/// # Errors
///
/// Returns [`ThermoError`] if any channel solve fails or convergence stalls.
pub fn solve_flow_split(
    geometries: &[ChannelGeometry],
    total_mass_flow_kg_s: f64,
    inlet_temperature_k: f64,
    inlet_pressure_mpa: f64,
    boundary: &ChannelThermalBoundary,
    axial_cells: usize,
) -> Result<(Vec<f64>, Vec<ChannelSolution>)> {
    if geometries.is_empty() {
        return Err(ThermoError::InvalidInput(
            "parallel flow split requires at least one channel".to_string(),
        ));
    }
    if !(total_mass_flow_kg_s.is_finite() && total_mass_flow_kg_s > 0.0) {
        return Err(ThermoError::InvalidInput(
            "total mass flow must be positive".to_string(),
        ));
    }
    let eval = |flows: &[f64]| -> Result<Vec<ChannelSolution>> {
        geometries
            .iter()
            .zip(flows)
            .map(|(geom, &mdot)| {
                geom.solve(
                    ChannelInlet {
                        temperature_k: inlet_temperature_k,
                        pressure_mpa: inlet_pressure_mpa,
                        mass_flow_kg_s: mdot.max(1e-12),
                    },
                    boundary,
                    axial_cells,
                )
            })
            .collect()
    };
    // For a candidate common pressure drop, find each channel flow via
    // bisection, then root-find common dp so total flow matches.
    let solve_for_dp = |target_dp: f64| -> Result<Vec<f64>> {
        let mut flows = Vec::with_capacity(geometries.len());
        for geom in geometries {
            let mut low = 1e-10_f64;
            let mut high = total_mass_flow_kg_s.max(1e-6);
            for _ in 0..80 {
                let mid = f64::midpoint(low, high);
                let sol = geom.solve(
                    ChannelInlet {
                        temperature_k: inlet_temperature_k,
                        pressure_mpa: inlet_pressure_mpa,
                        mass_flow_kg_s: mid,
                    },
                    boundary,
                    axial_cells,
                )?;
                if sol.pressure_drop_pa < target_dp {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            flows.push(f64::midpoint(low, high));
        }
        Ok(flows)
    };
    let mut low_dp = 1e-12_f64;
    let mut high_dp = {
        let mut hi = 1e-6_f64;
        loop {
            let flows = solve_for_dp(hi)?;
            if flows.iter().sum::<f64>() >= total_mass_flow_kg_s || hi > 1e12 {
                break hi;
            }
            hi *= 4.0;
        }
    };
    let mut flows = Vec::new();
    for _ in 0..80 {
        let mid = f64::midpoint(low_dp, high_dp);
        flows = solve_for_dp(mid)?;
        let sum: f64 = flows.iter().sum();
        if (sum - total_mass_flow_kg_s).abs() / total_mass_flow_kg_s < 1e-12 {
            break;
        }
        if sum < total_mass_flow_kg_s {
            low_dp = mid;
        } else {
            high_dp = mid;
        }
    }
    let scale = total_mass_flow_kg_s / flows.iter().sum::<f64>().max(1e-30);
    for flow in &mut flows {
        *flow *= scale;
    }
    let solutions = eval(&flows)?;
    Ok((flows, solutions))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_channel_energy_balance_and_analytical_total_heat() {
        let geom = ChannelGeometry::circular(1.0, 0.02, 1e-4).unwrap_or_else(|e| panic!("{e}"));
        let inlet = ChannelInlet {
            temperature_k: 600.0,
            pressure_mpa: 7.0,
            mass_flow_kg_s: 0.05,
        };
        let total_q = 50_000.0;
        let boundary = ChannelThermalBoundary::TotalHeat {
            total_heat_w: total_q,
            heated_fraction: 1.0,
        };
        let sol = geom
            .solve(inlet, &boundary, 20)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!((sol.total_heat_w - total_q).abs() / total_q < 1e-12);
        // cp is constant in Phase 1 HeliumEos, so T_out = T_in + Q/(mdot cp).
        let cp = HeliumEos::properties(7.0, 600.0)
            .unwrap_or_else(|e| panic!("{e}"))
            .cp_j_kg_k;
        let expected = inlet.temperature_k + total_q / (inlet.mass_flow_kg_s * cp);
        assert!(
            (sol.outlet_temperature_k - expected).abs() < 1e-10,
            "outlet {} expected {expected}",
            sol.outlet_temperature_k
        );
    }

    #[test]
    fn correlations_blend_smoothly_in_transition() {
        let f_lam = friction_factor(2299.0, 1e-4);
        let f_trans = friction_factor(3000.0, 1e-4);
        assert!(f_lam > 0.0 && f_trans > 0.0);
        let nu_lam = nusselt_number(2299.0, 0.7, f_lam, 0.01, 0.1);
        let nu_mid = nusselt_number(3000.0, 0.7, f_trans, 0.01, 0.1);
        let nu_turb = nusselt_number(4001.0, 0.7, friction_factor(4001.0, 1e-4), 0.01, 0.1);
        assert!((nu_lam - 3.66).abs() < 1e-12);
        assert!(nu_mid >= nu_lam && nu_turb > nu_lam);
        // Continuity and C1 blending across the old Re=3000 branch switch.
        for re in [2300.0, 3000.0, 4000.0] {
            let f0 = friction_factor(re, 1e-4);
            let left = nusselt_number(re - 1e-5, 0.7, f0, 0.01, 0.1);
            let mid = nusselt_number(re, 0.7, f0, 0.01, 0.1);
            let right = nusselt_number(re + 1e-5, 0.7, f0, 0.01, 0.1);
            assert!(
                (left - mid).abs() < 1e-5,
                "discontinuity at Re={re}: {left} {mid}"
            );
            assert!(
                (right - mid).abs() < 1e-5,
                "discontinuity at Re={re}: {mid} {right}"
            );
            let slope_left = (mid - nusselt_number(re - 2e-5, 0.7, f0, 0.01, 0.1)) / 2e-5;
            let slope_right = (nusselt_number(re + 2e-5, 0.7, f0, 0.01, 0.1) - mid) / 2e-5;
            let scale = slope_left.abs().max(slope_right.abs()).max(1.0);
            assert!(
                (slope_left - slope_right).abs() / scale < 1e-2,
                "slope jump at Re={re}: {slope_left} vs {slope_right}"
            );
        }
    }

    #[test]
    fn parallel_flow_split_equal_pressure_drop() {
        let g1 = ChannelGeometry::circular(1.0, 0.02, 1e-4).unwrap_or_else(|e| panic!("{e}"));
        let g2 = ChannelGeometry::circular(1.0, 0.03, 1e-4).unwrap_or_else(|e| panic!("{e}"));
        let boundary = ChannelThermalBoundary::HeatFlux(vec![1.0e4; 10]);
        let (flows, sols) = solve_flow_split(&[g1, g2], 0.1, 600.0, 7.0, &boundary, 10)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!((flows.iter().sum::<f64>() - 0.1).abs() < 1e-10);
        assert!(flows[1] > flows[0]);
        let dp0 = sols[0].pressure_drop_pa;
        let dp1 = sols[1].pressure_drop_pa;
        assert!((dp0 - dp1).abs() / dp0 < 1e-10, "dp0 {dp0} dp1 {dp1}");
    }
}
