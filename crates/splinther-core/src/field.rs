//! In-memory data bus: solvers exchange typed contiguous field buffers here
//! instead of writing intermediate files.
//!
//! # Example
//!
//! ```
//! use splinther_core::field::{FieldData, FieldKey, FieldRegistry};
//!
//! let key = FieldKey::new("power_density", "core_mesh");
//! let mut registry = FieldRegistry::new();
//! registry.insert(key.clone(), FieldData::scalar("W/m^3", vec![1.0, 2.0]));
//! assert_eq!(registry.get(&key).map(|f| f.values.len()), Some(2));
//! ```

use std::collections::HashMap;

use crate::error::CoreError;

/// Unique identifier for a physical quantity on a specific spatial
/// discretization.
#[derive(Debug, Clone, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub struct FieldKey {
    /// Physical quantity name, e.g. `"power_density"`, `"coolant_temp"`.
    pub name: String,
    /// Spatial discretization name, e.g. `"core_mesh"`, `"fuel_compacts"`.
    pub domain: String,
}

impl FieldKey {
    /// Construct a new field key.
    #[must_use]
    pub fn new(name: impl Into<String>, domain: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            domain: domain.into(),
        }
    }
}

/// Self-describing scalar, vector, or tensor field stored in contiguous memory
/// (zero-copy friendly for SIMD, HDF5, and PyO3 buffer export).
#[derive(Debug, Clone, PartialEq)]
pub struct FieldData {
    /// Physical unit string, e.g. `"W/m^3"`, `"K"`.
    pub units: String,
    /// Number of components per spatial location: 1 scalar, 3 vector, 6/9 tensor.
    pub components: usize,
    /// Contiguous flat buffer in row-major `[location][component]` order.
    pub values: Vec<f64>,
}

impl FieldData {
    /// Construct a field, validating that the buffer length is a multiple of
    /// `components` and that `components > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::FieldShapeMismatch`] when the buffer length is not
    /// divisible by `components`, or when `components == 0`.
    pub fn new(
        units: impl Into<String>,
        components: usize,
        values: Vec<f64>,
    ) -> Result<Self, CoreError> {
        if components == 0 || values.len() % components != 0 {
            return Err(CoreError::FieldShapeMismatch {
                expected: components.max(1),
                actual: values.len(),
            });
        }
        Ok(Self {
            units: units.into(),
            components,
            values,
        })
    }

    /// Construct a scalar field (`components = 1`).
    #[must_use]
    pub fn scalar(units: impl Into<String>, values: Vec<f64>) -> Self {
        Self {
            units: units.into(),
            components: 1,
            values,
        }
    }

    /// Number of spatial locations stored in this field.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len().checked_div(self.components).unwrap_or(0)
    }

    /// Returns `true` when no locations are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Central in-memory exchange bus. Future coupling orchestration in
/// `splinther-coupling` manages read/write access; Phase 0 provides direct typed
/// insertion and lookup with deterministic iteration order.
#[derive(Debug, Clone, Default)]
pub struct FieldRegistry {
    fields: HashMap<FieldKey, FieldData>,
}

impl FieldRegistry {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace a field, returning any previous value.
    pub fn insert(&mut self, key: FieldKey, data: FieldData) -> Option<FieldData> {
        self.fields.insert(key, data)
    }

    /// Borrow a field by key.
    #[must_use]
    pub fn get(&self, key: &FieldKey) -> Option<&FieldData> {
        self.fields.get(key)
    }

    /// Mutably borrow a field by key.
    pub fn get_mut(&mut self, key: &FieldKey) -> Option<&mut FieldData> {
        self.fields.get_mut(key)
    }

    /// Remove a field by key.
    pub fn remove(&mut self, key: &FieldKey) -> Option<FieldData> {
        self.fields.remove(key)
    }

    /// Number of registered fields.
    #[must_use]
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// Returns `true` when no fields are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Iterate over registered fields in deterministic key order.
    pub fn iter(&self) -> impl Iterator<Item = (&FieldKey, &FieldData)> {
        let mut entries: Vec<_> = self.fields.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        entries.into_iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_get_remove() {
        let mut registry = FieldRegistry::new();
        let key = FieldKey::new("temperature", "mesh_a");
        assert!(registry.is_empty());
        registry.insert(key.clone(), FieldData::scalar("K", vec![1.0, 2.0, 3.0]));
        assert_eq!(registry.len(), 1);
        assert_eq!(registry.get(&key).map(FieldData::len), Some(3));
        assert!(registry.remove(&key).is_some());
        assert!(registry.get(&key).is_none());
    }

    #[test]
    fn rejects_misshapen_field() {
        assert!(FieldData::new("m/s", 3, vec![1.0, 2.0]).is_err());
        assert!(FieldData::new("m", 0, vec![]).is_err());
        assert!(FieldData::new("m", 3, vec![1.0, 2.0, 3.0]).is_ok());
    }
}
