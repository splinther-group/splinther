//! Lightweight SI and nuclear engineering newtypes.
//!
//! The newtypes are `#[repr(transparent)]` wrappers around `f64` so they incur
//! no runtime cost while preventing accidental unit mixing (e.g. MeV vs. eV or
//! metres vs. centimetres).
//!
//! # Examples
//!
//! ```
//! use splinther_core::units::{Centimeters, Kelvin, Meters};
//!
//! let m = Meters(1.0);
//! let cm = Centimeters::from(m);
//! assert!((cm.0 - 100.0).abs() < 1e-12);
//! assert!(Kelvin::new(900.0).is_ok());
//! ```

use crate::error::CoreError;
use serde::{Deserialize, Serialize};

/// Neutron or photon energy in electron-volts (eV), standard for ENDF/OpenMC.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct EnergyEv(pub f64);

impl EnergyEv {
    /// Construct an energy from mega-electron-volts (MeV).
    #[must_use]
    pub const fn from_mev(mev: f64) -> Self {
        Self(mev * 1.0e6)
    }

    /// Convert this energy to mega-electron-volts (MeV).
    #[must_use]
    pub const fn to_mev(self) -> f64 {
        self.0 * 1.0e-6
    }

    /// Convert this energy to joules using `1 eV = 1.602176634e-19 J`.
    #[must_use]
    pub const fn to_joules(self) -> f64 {
        self.0 * 1.602_176_634e-19
    }

    /// Construct an energy from joules.
    #[must_use]
    pub const fn from_joules(joules: f64) -> Self {
        Self(joules / 1.602_176_634e-19)
    }
}

/// Thermodynamic temperature in kelvin, guaranteed finite and strictly positive.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Kelvin(pub f64);

impl Kelvin {
    /// Construct a validated temperature in kelvin.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidTemperature`] if `value` is not finite or
    /// is not strictly positive.
    pub fn new(value: f64) -> Result<Self, CoreError> {
        if value.is_finite() && value > 0.0 {
            Ok(Self(value))
        } else {
            Err(CoreError::InvalidTemperature(value))
        }
    }

    /// Raw temperature value in kelvin.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.0
    }
}

/// Length in metres.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Meters(pub f64);

/// Length in centimetres.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Centimeters(pub f64);

impl From<Meters> for Centimeters {
    fn from(value: Meters) -> Self {
        Self(value.0 * 100.0)
    }
}

impl From<Centimeters> for Meters {
    fn from(value: Centimeters) -> Self {
        Self(value.0 / 100.0)
    }
}

impl Meters {
    /// Convert to centimetres.
    #[must_use]
    pub const fn to_cm(self) -> Centimeters {
        Centimeters(self.0 * 100.0)
    }
}

impl Centimeters {
    /// Convert to metres.
    #[must_use]
    pub const fn to_m(self) -> Meters {
        Meters(self.0 / 100.0)
    }
}

/// Microscopic cross-section in barns (`1 b = 1e-24 cm^2`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Barns(pub f64);

impl Barns {
    /// Convert to square centimetres.
    #[must_use]
    pub const fn to_cm2(self) -> f64 {
        self.0 * 1.0e-24
    }

    /// Convert to square metres.
    #[must_use]
    pub const fn to_m2(self) -> f64 {
        self.0 * 1.0e-28
    }
}

/// Macroscopic cross-section in inverse centimetres (`cm^-1`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct InvCm(pub f64);

/// Volumetric heat generation rate in watts per cubic metre (`W / m^3`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct WattsPerCubicMeter(pub f64);

/// Atom number density in atoms per barn-centimetre (`atoms / (b cm)`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default, Serialize, Deserialize)]
#[repr(transparent)]
pub struct AtomsPerBarnCm(pub f64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_round_trip() {
        let m = Meters(2.5);
        let cm: Centimeters = m.into();
        assert!((cm.0 - 250.0).abs() < 1e-12);
        let back: Meters = cm.into();
        assert!((back.0 - 2.5).abs() < 1e-12);
    }

    #[test]
    fn energy_conversions() {
        let e = EnergyEv::from_mev(2.0);
        assert!((e.0 - 2.0e6).abs() < 1e-6);
        assert!((e.to_mev() - 2.0).abs() < 1e-12);
        let joules = e.to_joules();
        assert!((EnergyEv::from_joules(joules).0 - e.0).abs() < 1e-6);
    }

    #[test]
    fn barn_conversion() {
        let b = Barns(1.0);
        assert!((b.to_cm2() - 1.0e-24).abs() < 1e-40);
        assert!((b.to_m2() - 1.0e-28).abs() < 1e-44);
    }

    #[test]
    fn kelvin_validation() {
        assert!(Kelvin::new(900.0).is_ok());
        assert!(Kelvin::new(0.0).is_err());
        assert!(Kelvin::new(-1.0).is_err());
        assert!(Kelvin::new(f64::NAN).is_err());
        assert!(Kelvin::new(f64::INFINITY).is_err());
    }
}
