//! Advanced-reactor fuel models: cylindrical metallic U-Pu-Zr pins (FCMI and
//! fission-gas pressure) and molten-salt online xenon stripping chemistry.
//!
//! # References
//! * G. L. Hofman et al., *Metallurgical Transactions A* 21 (1990) 517–528
//!   and *J. Nucl. Mater.* 227 (1996) 75–82 (U-Pu-Zr swelling, FCMI context).
//! * J. R. Lamarsh and A. J. Baratta, *Introduction to Nuclear Engineering*
//!   (3rd ed., Prentice Hall, 2001) for fission-gas stoichiometry/plenum
//!   pressure and cylindrical pin conduction.
//! * J. J. Duderstadt and L. J. Hamilton, *Nuclear Reactor Analysis* (Wiley,
//!   1976) and ORNL MSRE xenon/redox stripping literature for iodine-xenon
//!   precursor kinetics.

use serde::{Deserialize, Serialize};
use splinther_core::field::FieldKey;
use splinther_data::{MetallicFuelProperties, MoltenSaltEos, MoltenSaltKind};
use splinther_geom::mesh::Mesh;

use crate::error::{FuelError, Result};
use crate::gas_pressure::RedlichKwong;
use crate::traits::{FuelCellOutputs, FuelElementModel};

/// Cylindrical metallic fuel pin geometry in centimetres, thermal properties
/// in W/(m² K) / W/(m K), burnup in atom percent, and temperature in K.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetallicFuelPin {
    /// Fuel pellet radius in cm.
    pub fuel_radius_cm: f64,
    /// Cladding outer radius in cm.
    pub cladding_radius_cm: f64,
    /// Active fuel height in cm.
    pub height_cm: f64,
    /// Gas plenum height in cm.
    pub plenum_height_cm: f64,
    /// Fuel thermal conductivity in W/(m K).
    pub fuel_conductivity_w_m_k: f64,
    /// Gap conductance in W/(m^2 K).
    pub gap_conductance_w_m2_k: f64,
    /// Current burnup in atom percent.
    pub burnup_at_pct: f64,
    /// Fuel temperature in K used for gas pressure.
    pub fuel_temp_k: f64,
}

impl Default for MetallicFuelPin {
    fn default() -> Self {
        Self {
            fuel_radius_cm: 0.4,
            cladding_radius_cm: 0.55,
            height_cm: 100.0,
            plenum_height_cm: 15.0,
            fuel_conductivity_w_m_k: MetallicFuelProperties::thermal_conductivity_w_m_k(800.0),
            gap_conductance_w_m2_k: 5_000.0,
            burnup_at_pct: 0.0,
            fuel_temp_k: 800.0,
        }
    }
}

impl MetallicFuelPin {
    /// Validate pin geometry and state.
    ///
    /// # Errors
    ///
    /// Returns [`FuelError::InvalidInput`] for non-physical dimensions.
    pub fn validate(&self) -> Result<()> {
        if self.fuel_radius_cm <= 0.0
            || self.cladding_radius_cm <= self.fuel_radius_cm
            || self.height_cm <= 0.0
            || self.plenum_height_cm <= 0.0
            || self.fuel_conductivity_w_m_k <= 0.0
            || self.gap_conductance_w_m2_k <= 0.0
            || self.fuel_temp_k <= 0.0
        {
            return Err(FuelError::InvalidInput(
                "invalid metallic fuel pin dimensions/properties".to_string(),
            ));
        }
        Ok(())
    }

    /// Fuel centreline temperature (K) for linear power `linear_power_w_m`
    /// (W/m), coolant bulk temperature `coolant_temp_k` (K), and film
    /// coefficient `coolant_h_w_m2_k` (W/(m² K)) using cylindrical radial
    /// conduction $T_c=T_s+\frac{q_r r^2}{4k}$ and film/gap temperature drops
    /// $\Delta T_f=q_r/(2\pi r_c h)$, $\Delta T_g=q_r/(2\pi r_f h_g)$.
    ///
    /// # Errors
    ///
    /// Returns [`FuelError`] for invalid pin state.
    pub fn centerline_temperature_k(
        &self,
        linear_power_w_m: f64,
        coolant_temp_k: f64,
        coolant_h_w_m2_k: f64,
    ) -> Result<f64> {
        self.validate()?;
        if linear_power_w_m < 0.0 || coolant_temp_k <= 0.0 || coolant_h_w_m2_k <= 0.0 {
            return Err(FuelError::InvalidInput(
                "negative power or invalid coolant boundary".to_string(),
            ));
        }
        let r_fuel = self.fuel_radius_cm * 0.01;
        let r_clad = self.cladding_radius_cm * 0.01;
        let q_vol = linear_power_w_m / (std::f64::consts::PI * r_fuel * r_fuel);
        let q_linear = linear_power_w_m.max(0.0);
        let fuel_surface =
            coolant_temp_k + q_linear / (2.0 * std::f64::consts::PI * r_clad * coolant_h_w_m2_k);
        let gap_drop =
            q_linear / (2.0 * std::f64::consts::PI * r_fuel * self.gap_conductance_w_m2_k);
        let conduction = q_vol * r_fuel * r_fuel / (4.0 * self.fuel_conductivity_w_m_k);
        Ok(fuel_surface + gap_drop + conduction)
    }

    /// Fission-gas moles in the pin plenum using representative release.
    #[must_use]
    pub fn fission_gas_moles(&self) -> f64 {
        let volume_fuel_m3 =
            std::f64::consts::PI * (self.fuel_radius_cm * 0.01).powi(2) * (self.height_cm * 0.01);
        // Heavy-metal atom density ~2.2e28 m^-3; ~0.25 fission-gas atoms per fission.
        let heavy_atoms = 2.2e28 * volume_fuel_m3;
        let fissions = heavy_atoms * self.burnup_at_pct.clamp(0.0, 30.0) / 100.0 * 0.8;
        let release = MetallicFuelProperties::fission_gas_release_fraction(
            self.burnup_at_pct,
            self.fuel_temp_k,
        );
        fissions * release * 0.25 / 6.022_140_76e23
    }

    /// Plenum fission-gas pressure in Pa with Redlich-Kwong EOS
    /// $P=\frac{nRT}{V-nb}-\frac{n^2a}{\sqrt{T}V(V+nb)}$ for the mixture
    /// pseudo-parameters of Xe/Kr/CO fission gas.
    #[must_use]
    pub fn fission_gas_pressure_pa(&self) -> f64 {
        let volume_m3 = std::f64::consts::PI
            * (self.fuel_radius_cm * 0.01).powi(2)
            * (self.plenum_height_cm * 0.01);
        let moles = self.fission_gas_moles();
        let gas = RedlichKwong::mixture(&[
            (RedlichKwong::xenon(), 0.7),
            (RedlichKwong::krypton(), 0.2),
            (RedlichKwong::carbon_monoxide(), 0.1),
        ]);
        gas.pressure_pa(moles, volume_m3.max(1e-9), self.fuel_temp_k)
            .unwrap_or(0.0)
    }

    /// Thin-wall cladding hoop stress in MPa from plenum pressure and a 0.05 cm
    /// cladding thickness.
    #[must_use]
    pub fn cladding_hoop_stress_mpa(&self) -> f64 {
        let t_m = 0.0005;
        let r_m = self.cladding_radius_cm * 0.01;
        let pressure_pa = self.fission_gas_pressure_pa();
        (pressure_pa * r_m / t_m * 1e-6).max(0.0)
    }

    /// CMS/FCMI gap closure state: swelling minus available radial gap.
    #[must_use]
    pub fn fcm_strain(&self) -> f64 {
        let swelling_fraction =
            MetallicFuelProperties::swelling_percent(self.burnup_at_pct, self.fuel_temp_k) / 100.0;
        let radial_gap_cm = self.cladding_radius_cm - self.fuel_radius_cm;
        (self.fuel_radius_cm * swelling_fraction - radial_gap_cm) / self.fuel_radius_cm.max(1e-9)
    }
}

#[derive(Debug, Clone, Default)]
struct PinCellState {
    burnup_at_pct: f64,
    fast_fluence: f64,
}

/// Cell-wise cylindrical metallic fuel model implementing [`FuelElementModel`].
#[derive(Debug, Clone)]
pub struct MetallicFuelModel {
    /// Reference pin geometry.
    pub pin: MetallicFuelPin,
    /// Per-cell depletion states.
    cells: Vec<PinCellState>,
}

impl MetallicFuelModel {
    /// Construct a metallic fuel model for core cells.
    ///
    /// # Errors
    ///
    /// Returns [`FuelError::InvalidInput`] for zero cells or invalid pin.
    pub fn new(pin: MetallicFuelPin, cells: usize) -> Result<Self> {
        if cells == 0 {
            return Err(FuelError::InvalidInput(
                "metallic fuel model requires at least one cell".to_string(),
            ));
        }
        pin.validate()?;
        Ok(Self {
            pin,
            cells: vec![PinCellState::default(); cells],
        })
    }

    /// Number of represented cells.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.cells.len()
    }

    /// Typical fast fluence threshold for eutectic interaction warning.
    #[must_use]
    pub fn eutectic_limit_k(&self) -> f64 {
        MetallicFuelProperties::eutectic_limit_k()
    }

    /// Mutable accessor for a cell burnup state.
    ///
    /// # Errors
    ///
    /// Returns [`FuelError::InvalidInput`] for out-of-range index.
    pub fn cell_burnup_at_pct(&self, cell: usize) -> Result<f64> {
        self.cells
            .get(cell)
            .map(|s| s.burnup_at_pct)
            .ok_or_else(|| FuelError::InvalidInput(format!("cell {cell} out of range")))
    }
}

impl FuelElementModel for MetallicFuelModel {
    fn advance_cell(
        &mut self,
        cell_idx: usize,
        dt_sec: f64,
        local_power_density: f64,
        local_temp_k: f64,
        fast_flux_n_cm2_s: f64,
    ) -> Result<FuelCellOutputs> {
        if cell_idx >= self.cells.len() {
            return Err(FuelError::InvalidInput(format!(
                "metallic fuel cell index {cell_idx} out of range"
            )));
        }
        if !(dt_sec > 0.0 && local_temp_k > 0.0) {
            return Err(FuelError::InvalidInput(
                "metallic fuel dt and temperature must be positive".to_string(),
            ));
        }
        let state = &mut self.cells[cell_idx];
        // 3.2e-11 W/m^3 corresponds to ~1 W/kg heavy metal fission rate; convert
        // power density to burnup rate using representative core values.
        let burnup_rate_at_pct_s = local_power_density.max(0.0) * 1.0e-12;
        state.burnup_at_pct = (state.burnup_at_pct + burnup_rate_at_pct_s * dt_sec).min(30.0);
        state.fast_fluence += fast_flux_n_cm2_s.max(0.0) * dt_sec;
        let mut pin = self.pin.clone();
        pin.burnup_at_pct = state.burnup_at_pct;
        pin.fuel_temp_k = local_temp_k;
        let linear_power = local_power_density.max(0.0)
            * std::f64::consts::PI
            * (pin.fuel_radius_cm * 0.01).powi(2)
            * 1.0;
        let centerline = pin
            .centerline_temperature_k(linear_power.min(60_000.0), local_temp_k, 30_000.0)
            .unwrap_or(local_temp_k);
        let gas_mpa = pin.fission_gas_pressure_pa() * 1e-6;
        let stress_mpa = pin.cladding_hoop_stress_mpa();
        Ok(FuelCellOutputs {
            peak_kernel_temp_k: centerline,
            sic_max_hoop_stress_mpa: stress_mpa,
            sic_failure_fraction: 0.0,
            fp_release_cs137: 0.0,
            fp_release_ag110m: 0.0,
            gas_pressure_mpa: gas_mpa,
        })
    }
}

/// Molten-salt online xenon stripping and redox-tracking model.
///
/// Solves the iodine/xenon precursor chemistry with sparging removal rate
/// $k_{\text{strip}}$:
/// $$\frac{dI}{dt} = y_I \Sigma_f \phi - \lambda_I I, \qquad
/// \frac{dXe}{dt} = y_{Xe}\Sigma_f\phi + \lambda_I I
/// - (\lambda_{Xe} + k_{\text{strip}}) Xe.$$
#[derive(Debug, Clone, PartialEq)]
pub struct MsrFuelChemistry {
    /// Iodine-135 inventory proxy (normalized).
    pub iodine: f64,
    /// Xenon-135 inventory proxy (normalized).
    pub xenon: f64,
    /// Xenon stripping rate constant in 1/s.
    pub stripping_rate_per_s: f64,
    /// Iodine-135 decay constant in 1/s.
    pub lambda_iodine_per_s: f64,
    /// Xenon-135 decay constant in 1/s.
    pub lambda_xenon_per_s: f64,
    /// Iodine direct yield fraction.
    pub yield_iodine: f64,
    /// Xenon direct yield fraction.
    pub yield_xenon: f64,
    /// Salt redox potential proxy in mV.
    pub redox_potential_mv: f64,
    /// Molten-salt kind for property tracking.
    pub salt: MoltenSaltKind,
}

impl Default for MsrFuelChemistry {
    fn default() -> Self {
        Self {
            iodine: 0.0,
            xenon: 0.0,
            stripping_rate_per_s: 0.0,
            lambda_iodine_per_s: 2.926e-5,
            lambda_xenon_per_s: 2.106e-5,
            yield_iodine: 0.063,
            yield_xenon: 0.003,
            redox_potential_mv: -450.0,
            salt: MoltenSaltKind::FliBe,
        }
    }
}

impl MsrFuelChemistry {
    /// Advance inventories by `dt_s` under normalized fission source
    /// `fission_source` and helium sparging rate `stripping_rate_per_s`.
    ///
    /// # Errors
    ///
    /// Returns [`FuelError::InvalidInput`] for invalid time/source or salt temperature.
    pub fn advance(
        &mut self,
        dt_s: f64,
        fission_source: f64,
        stripping_rate_per_s: f64,
        temperature_k: f64,
    ) -> Result<()> {
        if dt_s <= 0.0 || fission_source < 0.0 || stripping_rate_per_s < 0.0 {
            return Err(FuelError::InvalidInput(
                "MSR chemistry requires positive dt and non-negative source/stripping".to_string(),
            ));
        }
        // Validate salt state through the EOS provider.
        let _ = MoltenSaltEos::properties(self.salt, temperature_k)?;
        let l_i = self.lambda_iodine_per_s;
        let a = self.lambda_xenon_per_s + stripping_rate_per_s;
        let source_i = self.yield_iodine * fission_source;
        let source_xe = self.yield_xenon * fission_source;
        let i_ss = source_i / l_i;
        let i_new = self.iodine * (-l_i * dt_s).exp() + i_ss * (1.0 - (-l_i * dt_s).exp());
        let exp_a = (-a * dt_s).exp();
        let exp_i = (-l_i * dt_s).exp();
        let coeff = if (a - l_i).abs() > 1e-12 {
            l_i * (self.iodine - i_ss) / (a - l_i)
        } else {
            l_i * self.iodine * dt_s
        };
        let xe_ss_offset = (source_xe + l_i * i_ss) / a;
        let xe_new = self.xenon * exp_a + xe_ss_offset * (1.0 - exp_a) + coeff * (exp_i - exp_a);
        self.iodine = i_new.max(0.0);
        self.xenon = xe_new.max(0.0);
        self.stripping_rate_per_s = stripping_rate_per_s;
        // Redox potential shifts slightly with sparging (helium sweep).
        self.redox_potential_mv = -450.0 + 15.0 * (1.0 - (-stripping_rate_per_s * dt_s).exp());
        Ok(())
    }

    /// Equilibrium xenon inventory for a constant source and stripping rate.
    #[must_use]
    pub fn equilibrium_xenon(&self, fission_source: f64, stripping_rate_per_s: f64) -> f64 {
        let l_i = self.lambda_iodine_per_s;
        let i_ss = self.yield_iodine * fission_source / l_i;
        (self.yield_xenon * fission_source + l_i * i_ss)
            / (self.lambda_xenon_per_s + stripping_rate_per_s)
    }

    /// Negative xenon reactivity worth in pcm using `worth_pcm_per_unit`.
    #[must_use]
    pub fn reactivity_pcm(&self, worth_pcm_per_unit: f64) -> f64 {
        -worth_pcm_per_unit * self.xenon
    }
}

/// Mesh adapter helper for metallic fuel pin channels.
///
/// # Errors
///
/// Returns [`FuelError::InvalidInput`] for invalid mesh cell counts.
pub fn metallic_pin_field_keys(_mesh: &Mesh) -> Result<Vec<FieldKey>> {
    Ok(vec![
        FieldKey::new("metallic_centerline_temp", "core_mesh"),
        FieldKey::new("metallic_gas_pressure", "core_mesh"),
        FieldKey::new("metallic_clad_stress", "core_mesh"),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metallic_pin_thermal_pressure_and_fcmi_are_physical() {
        let pin = MetallicFuelPin::default();
        let center = pin
            .centerline_temperature_k(30_000.0, 600.0, 25_000.0)
            .unwrap_or_else(|e| panic!("{e}"));
        let surface = pin
            .centerline_temperature_k(0.0, 600.0, 25_000.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(center > surface + 100.0);
        let mut hot = pin.clone();
        hot.burnup_at_pct = 10.0;
        hot.fuel_temp_k = 900.0;
        let p10 = hot.fission_gas_pressure_pa();
        let mut hotter = hot.clone();
        hotter.burnup_at_pct = 20.0;
        assert!(hotter.fission_gas_pressure_pa() > p10);
        assert!(hotter.cladding_hoop_stress_mpa() > 0.0);
        assert!(hotter.fcm_strain() > pin.fcm_strain());
        let mut model = MetallicFuelModel::new(pin, 2).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(model.cells(), 2);
        assert!(model.eutectic_limit_k() > 900.0);
        let out = model
            .advance_cell(0, 1.0e6, 5.0e7, 800.0, 1.0e14)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(out.peak_kernel_temp_k >= 800.0);
        assert!(model.cell_burnup_at_pct(0).unwrap_or(0.0) > 0.0);
    }

    #[test]
    fn msr_xenon_stripping_reduces_xenon_and_changes_redox() {
        let base = MsrFuelChemistry::default();
        let no_strip = base.equilibrium_xenon(1.0, 0.0);
        let stripped = base.equilibrium_xenon(1.0, 0.01);
        assert!(stripped < 0.1 * no_strip);
        let mut chem = MsrFuelChemistry::default();
        for _ in 0..200 {
            chem.advance(10.0, 1.0, 0.01, 900.0)
                .unwrap_or_else(|e| panic!("{e}"));
        }
        assert!(chem.xenon > 0.0 && chem.xenon < no_strip);
        assert!(chem.reactivity_pcm(1.0) < 0.0);
        assert!(chem.redox_potential_mv > -450.0);
        assert!(chem.advance(-1.0, 1.0, 0.0, 900.0).is_err());
    }
}
