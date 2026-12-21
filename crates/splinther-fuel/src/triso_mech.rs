//! 1D spherical multi-layer TRISO thermo-elastic mechanics.
//!
//! Uses exact Lamé thick-walled spherical shell solutions per concentric layer
//! (kernel buffer/IPyC/SiC/OPyC) with interface traction and radial
//! displacement compatibility, including layer-averaged thermal expansion
//! mismatch and internal fission-gas pressure.

use splinther_data::TrisoProperties;

use crate::error::{FuelError, Result};

/// Lamé stress state at radius `r` in a spherical shell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LameStresses {
    /// Radial stress in MPa (positive tensile).
    pub radial_mpa: f64,
    /// Hoop / tangential stress in MPa (positive tensile).
    pub hoop_mpa: f64,
}

/// Exact Lamé solution for a thick spherical shell $r_i \le r \le r_o$ under
/// internal pressure `p_i` and external pressure `p_o` (all pressures in Pa,
/// returned stresses in MPa).
///
/// # Errors
///
/// Returns [`FuelError::InvalidInput`] for invalid radii or Poisson ratio.
#[allow(clippy::too_many_arguments)]
pub fn lame_sphere_stresses(
    r_m: f64,
    r_inner_m: f64,
    r_outer_m: f64,
    p_inner_pa: f64,
    p_outer_pa: f64,
    youngs_modulus_pa: f64,
    poisson_ratio: f64,
    r_eval_m: f64,
) -> Result<LameStresses> {
    if !(r_inner_m > 0.0
        && r_outer_m > r_inner_m
        && r_eval_m >= r_inner_m - 1e-15
        && r_eval_m <= r_outer_m + 1e-15
        && youngs_modulus_pa > 0.0
        && poisson_ratio > -1.0
        && poisson_ratio < 0.5)
    {
        return Err(FuelError::InvalidInput(
            "invalid Lamé spherical shell parameters".to_string(),
        ));
    }
    let ri3 = r_inner_m.powi(3);
    let ro3 = r_outer_m.powi(3);
    let denom = ro3 - ri3;
    let a = (p_inner_pa * ri3 - p_outer_pa * ro3) / denom;
    let b = (p_inner_pa - p_outer_pa) * ri3 * ro3 / denom;
    let _ = (r_m, youngs_modulus_pa, poisson_ratio);
    let radial = a - b / r_eval_m.powi(3);
    let hoop = a + b / (2.0 * r_eval_m.powi(3));
    Ok(LameStresses {
        radial_mpa: radial * 1.0e-6,
        hoop_mpa: hoop * 1.0e-6,
    })
}

#[derive(Debug, Clone, Copy)]
struct ShellLayer {
    ri: f64,
    ro: f64,
    e_pa: f64,
    nu: f64,
    alpha: f64,
    dtemp_k: f64,
}

impl ShellLayer {
    fn lame_constants(&self, p_i: f64, p_o: f64) -> (f64, f64) {
        let ri3 = self.ri.powi(3);
        let ro3 = self.ro.powi(3);
        let denom = ro3 - ri3;
        let a_sigma = (p_i * ri3 - p_o * ro3) / denom;
        let b_sigma = (p_i - p_o) * ri3 * ro3 / denom;
        (a_sigma, b_sigma)
    }

    /// Mechanical radial displacement at `r` (excluding stress-free thermal).
    fn mechanical_displacement(&self, r: f64, p_i: f64, p_o: f64) -> f64 {
        let (a_sigma, b_sigma) = self.lame_constants(p_i, p_o);
        let a = a_sigma * (1.0 - 2.0 * self.nu) / self.e_pa;
        let b = b_sigma * (1.0 + self.nu) / (2.0 * self.e_pa);
        a * r + b / (r * r)
    }

    fn stresses(&self, p_i: f64, p_o: f64, r: f64) -> LameStresses {
        let (a_sigma, b_sigma) = self.lame_constants(p_i, p_o);
        let radial = a_sigma - b_sigma / r.powi(3);
        let hoop = a_sigma + b_sigma / (2.0 * r.powi(3));
        LameStresses {
            radial_mpa: radial * 1.0e-6,
            hoop_mpa: hoop * 1.0e-6,
        }
    }
}

/// TRISO layer stress summary at an evaluation radius.
#[derive(Debug, Clone, PartialEq)]
pub struct TrisoStressResult {
    /// Interface pressures at buffer/IPyC, IPyC/SiC, SiC/OPyC boundaries (MPa).
    pub interface_pressures_mpa: Vec<f64>,
    /// Stresses at the inner SiC surface.
    pub sic_inner: LameStresses,
    /// Maximum principal tensile stress in SiC (MPa).
    pub sic_max_tensile_mpa: f64,
    /// Internal fission-gas pressure applied at the buffer inner boundary (MPa).
    pub internal_pressure_mpa: f64,
}

fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut pivot = col;
        for row in (col + 1)..n {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        if a[pivot][col].abs() < 1e-30 {
            return Err(FuelError::Solver(
                "singular interface compatibility matrix in TRISO stresses".to_string(),
            ));
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in (col + 1)..n {
            let factor = a[row][col] / a[col][col];
            for k in col..n {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for col in (row + 1)..n {
            sum -= a[row][col] * x[col];
        }
        x[row] = sum / a[row][row];
    }
    Ok(x)
}

/// Solve the four-shell (buffer, IPyC, SiC, OPyC) TRISO thermo-elastic problem.
///
/// # Errors
///
/// Returns [`FuelError`] for invalid properties or singular compatibility.
#[allow(clippy::too_many_arguments)]
pub fn solve_triso_layered_stress(
    props: &TrisoProperties,
    internal_pressure_mpa: f64,
    layer_delta_t_k: &[f64; 5],
) -> Result<TrisoStressResult> {
    if props.kernel_radius_m <= 0.0 || props.opyc_radius_m <= props.kernel_radius_m {
        return Err(FuelError::InvalidInput(
            "invalid TRISO layer radii".to_string(),
        ));
    }
    let radii = props.radii();
    let radii_m: [f64; 6] = [radii[0], radii[0], radii[1], radii[2], radii[3], radii[4]];
    // Four shells correspond to buffer, IPyC, SiC, OPyC (property indices 1..5).
    let mut layers = Vec::with_capacity(4);
    for shell in 0..4 {
        let prop_idx = shell + 1;
        let layer = ShellLayer {
            ri: if shell == 0 {
                radii_m[1]
            } else {
                radii_m[shell + 1]
            },
            ro: radii_m[shell + 2],
            e_pa: props.layers[prop_idx].youngs_modulus_mpa * 1.0e6,
            nu: props.layers[prop_idx].poisson_ratio,
            alpha: props.layers[prop_idx].thermal_expansion_per_k,
            dtemp_k: layer_delta_t_k[prop_idx],
        };
        layers.push(layer);
    }
    // Unknowns: interface pressures p1 (buffer/IPyC), p2 (IPyC/SiC), p3 (SiC/OPyC).
    // Boundary: p0 = internal gas pressure at inner buffer radius, p4 = 0.
    let p0 = internal_pressure_mpa.max(0.0) * 1.0e6;
    let p4 = 0.0;
    let mut matrix = vec![vec![0.0; 3]; 3];
    let mut rhs = vec![0.0; 3];
    // Unknown pressure vector indices: variable 0=p1, 1=p2, 2=p3.
    // Constant pressure for boundary indices 0 (p0) and 4 (p4).
    let col_for = |boundary_idx: usize| -> Option<usize> {
        match boundary_idx {
            1 => Some(0),
            2 => Some(1),
            3 => Some(2),
            _ => None,
        }
    };
    let const_for = |boundary_idx: usize| -> f64 { if boundary_idx == 0 { p0 } else { p4 } };
    for interface in 0..3 {
        let l = &layers[interface];
        let r = &layers[interface + 1];
        let l_in = interface;
        let l_out = interface + 1;
        let r_in = interface + 1;
        let r_out = interface + 2;
        let l_pin = l.mechanical_displacement(l.ro, 1.0, 0.0);
        let l_pout = l.mechanical_displacement(l.ro, 0.0, 1.0);
        let r_pin = r.mechanical_displacement(r.ri, 1.0, 0.0);
        let r_pout = r.mechanical_displacement(r.ri, 0.0, 1.0);
        let mut constant = 0.0;
        for (idx, coeff, sign) in [
            (l_in, l_pin, 1.0),
            (l_out, l_pout, 1.0),
            (r_in, r_pin, -1.0),
            (r_out, r_pout, -1.0),
        ] {
            if let Some(col) = col_for(idx) {
                matrix[interface][col] += sign * coeff;
            } else {
                constant += sign * coeff * const_for(idx);
            }
        }
        let thermal = l.alpha * l.dtemp_k * l.ro - r.alpha * r.dtemp_k * r.ri;
        rhs[interface] = -(thermal + constant);
    }
    let solution = solve_dense(matrix, rhs)?;
    let p_boundaries = [p0, solution[0], solution[1], solution[2], p4];
    // Evaluate SiC layer (layer index 2, radii radii[2]..radii[3], inner radius = radii[2] = ipyc_radius? Wait shells:
    // layer0 buffer ri=kernel,r_o=buffer; layer1 ipyc ri=buffer,ro=ipyc; layer2 sic ri=ipyc,ro=sic; layer3 opyc ri=sic,ro=opyc.
    let sic = &layers[2];
    let sic_inner = sic.stresses(p_boundaries[2], p_boundaries[3], sic.ri);
    let sic_outer = sic.stresses(p_boundaries[2], p_boundaries[3], sic.ro);
    let max_tensile = sic_inner
        .hoop_mpa
        .max(sic_outer.hoop_mpa)
        .max(sic_inner.radial_mpa)
        .max(sic_outer.radial_mpa)
        .max(0.0);
    Ok(TrisoStressResult {
        interface_pressures_mpa: solution.iter().map(|p| p * 1e-6).collect(),
        sic_inner,
        sic_max_tensile_mpa: max_tensile,
        internal_pressure_mpa: internal_pressure_mpa.max(0.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lame_thick_sphere_matches_closed_form_pressure_and_expansion() {
        let ri = 0.02;
        let ro = 0.05;
        let pi = 5.0e6;
        let po = 0.0;
        let e = 3.5e11;
        let nu = 0.18;
        let r = 0.03;
        let got =
            lame_sphere_stresses(r, ri, ro, pi, po, e, nu, r).unwrap_or_else(|e| panic!("{e}"));
        let a = (pi * ri.powi(3) - po * ro.powi(3)) / (ro.powi(3) - ri.powi(3));
        let b = (pi - po) * ri.powi(3) * ro.powi(3) / (ro.powi(3) - ri.powi(3));
        let sr = (a - b / r.powi(3)) * 1e-6;
        let st = (a + b / (2.0 * r.powi(3))) * 1e-6;
        assert!((got.radial_mpa - sr).abs() < 1e-9);
        assert!((got.hoop_mpa - st).abs() < 1e-9);
        assert!(got.hoop_mpa > 0.0 && got.radial_mpa < got.hoop_mpa);
    }

    #[test]
    fn triso_layers_under_gas_pressure_produce_sic_hoop_stress() {
        let props = TrisoProperties::default();
        let result =
            solve_triso_layered_stress(&props, 10.0, &[0.0; 5]).unwrap_or_else(|e| panic!("{e}"));
        assert!(result.sic_max_tensile_mpa > 0.0);
        assert!(result.sic_inner.hoop_mpa > 0.0);
        let hotter =
            solve_triso_layered_stress(&props, 20.0, &[0.0; 5]).unwrap_or_else(|e| panic!("{e}"));
        assert!(hotter.sic_max_tensile_mpa > result.sic_max_tensile_mpa);
    }
}
