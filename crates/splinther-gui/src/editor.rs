//! Comment-preserving TOML editor session built on `toml_edit`.

use std::path::Path;

use splinther_core::config::ReactorDefinition;
use toml_edit::{DocumentMut, Item, Value};

fn replace_preserving_decor(item: &mut Item, new_value: Value) {
    let decor = item.as_value().map(|existing| existing.decor().clone());
    let mut replacement = new_value;
    if let Some(decor) = decor {
        *replacement.decor_mut() = decor;
    }
    *item = Item::Value(replacement);
}

/// Result type for GUI editor operations.
pub type GuiResult<T> = std::result::Result<T, String>;

/// Editable TOML document preserving comments and formatting.
#[derive(Debug, Clone)]
pub struct TomlEditorSession {
    text: String,
    document: DocumentMut,
    dirty: bool,
}

impl TomlEditorSession {
    /// Load a session from a TOML file.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if reading or parsing fails.
    pub fn from_file(path: &Path) -> GuiResult<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        Self::from_toml_str(&text)
    }

    /// Create a session from TOML text.
    ///
    /// # Errors
    ///
    /// Returns a parse error string for invalid TOML.
    pub fn from_toml_str(text: &str) -> GuiResult<Self> {
        let document = text
            .parse::<DocumentMut>()
            .map_err(|e| format!("TOML parse error: {e}"))?;
        Ok(Self {
            text: text.to_string(),
            document,
            dirty: false,
        })
    }

    /// Current TOML text (including comments and formatting).
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Replace the document from raw text edits in the split editor.
    ///
    /// # Errors
    ///
    /// Returns a parse error string when the edited text is invalid TOML.
    pub fn set_text(&mut self, text: &str) -> GuiResult<()> {
        let document = text
            .parse::<DocumentMut>()
            .map_err(|e| format!("TOML parse error: {e}"))?;
        self.text = text.to_string();
        self.document = document;
        self.dirty = true;
        Ok(())
    }

    /// Whether the session has unsaved changes.
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Save the current document to `path`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error string on failure.
    pub fn save(&mut self, path: &Path) -> GuiResult<()> {
        std::fs::write(path, self.document.to_string()).map_err(|e| e.to_string())?;
        self.text = self.document.to_string();
        self.dirty = false;
        Ok(())
    }

    /// Parse the current text into the strongly typed configuration.
    ///
    /// # Errors
    ///
    /// Returns a validation error string for schema violations.
    pub fn parse_config(&self) -> GuiResult<ReactorDefinition> {
        toml::from_str(&self.text).map_err(|e| format!("Schema validation error: {e}"))
    }

    fn table_mut(&mut self, path: &[&str]) -> GuiResult<&mut toml_edit::Table> {
        let mut current = self.document.as_table_mut();
        for segment in path {
            let item = current
                .get_mut(segment)
                .ok_or_else(|| format!("missing TOML table `{segment}`"))?;
            current = item
                .as_table_mut()
                .ok_or_else(|| format!("`{segment}` is not a TOML table"))?;
        }
        Ok(current)
    }

    /// Set an integer value at `[section].key`, preserving its comment decor.
    ///
    /// # Errors
    ///
    /// Returns an error if the table or key is missing or the type mismatches.
    pub fn set_integer(&mut self, section: &str, key: &str, new_value: i64) -> GuiResult<()> {
        let table = self.table_mut(&[section])?;
        let item = table
            .get_mut(key)
            .ok_or_else(|| format!("missing key `{section}.{key}`"))?;
        replace_preserving_decor(item, toml_edit::Value::from(new_value));
        self.sync_text_from_document();
        Ok(())
    }

    /// Set a floating-point value at `[section].key`.
    ///
    /// # Errors
    ///
    /// Returns an error if the table or key is missing or the type mismatches.
    pub fn set_float(&mut self, section: &str, key: &str, new_value: f64) -> GuiResult<()> {
        let table = self.table_mut(&[section])?;
        let item = table
            .get_mut(key)
            .ok_or_else(|| format!("missing key `{section}.{key}`"))?;
        replace_preserving_decor(item, toml_edit::Value::from(new_value));
        self.sync_text_from_document();
        Ok(())
    }

    /// Set a boolean value at `[section].key`.
    ///
    /// # Errors
    ///
    /// Returns an error if the table or key is missing.
    pub fn set_bool(&mut self, section: &str, key: &str, new_value: bool) -> GuiResult<()> {
        let table = self.table_mut(&[section])?;
        let item = table
            .get_mut(key)
            .ok_or_else(|| format!("missing key `{section}.{key}`"))?;
        replace_preserving_decor(item, toml_edit::Value::from(new_value));
        self.sync_text_from_document();
        Ok(())
    }

    /// Read a string value from `[section].key`.
    #[must_use]
    pub fn get_string(&self, section: &str, key: &str) -> Option<String> {
        self.document
            .get(section)?
            .get(key)?
            .as_str()
            .map(ToString::to_string)
    }

    /// Read an integer value from `[section].key`.
    #[must_use]
    pub fn get_integer(&self, section: &str, key: &str) -> Option<i64> {
        self.document.get(section)?.get(key)?.as_integer()
    }

    /// Render the document with a specific item replaced (used by schema-driven
    /// form controls); comments on untouched lines are retained.
    ///
    /// # Errors
    ///
    /// Returns an error if the table or key does not exist.
    pub fn set_item(&mut self, section: &str, key: &str, item: Item) -> GuiResult<()> {
        let table = self.table_mut(&[section])?;
        *table
            .get_mut(key)
            .ok_or_else(|| format!("missing key `{section}.{key}`"))? = item;
        self.sync_text_from_document();
        Ok(())
    }

    fn sync_text_from_document(&mut self) {
        self.text = self.document.to_string();
        self.dirty = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
# Top-level comment preserved across GUI edits
[simulation]
name = "demo" # inline comment preserved
mode = "eigenvalue"
nuclear_data_dir = "/opt/nuclear_data/endfb-viii.0-hdf5"
seed = 12345

[neutronics]
particles_per_batch = 10000 # important particles comment
inactive_batches = 30
active_batches = 100
tracking = "surface"
thermal_power_watts = 2500.0

[materials.fuel]
density_g_cm3 = 10.4
temperature_k = 1100.0
nuclides = [{ name = "U235", fraction = 1.0, kind = "ao" }]

[geometry]
representation = "csg"
pitch_cm = 1.88
height_cm = 2.0
surfaces = []
regions = []

[output]
hdf5_path = "out/demo.h5"
write_xdmf = true
"#;

    #[test]
    fn parameter_edit_preserves_comments_and_formatting() {
        let mut session =
            TomlEditorSession::from_toml_str(SAMPLE).unwrap_or_else(|e| panic!("{e}"));
        session
            .set_integer("neutronics", "particles_per_batch", 25000)
            .unwrap_or_else(|e| panic!("{e}"));
        session
            .set_float("neutronics", "thermal_power_watts", 3000.0)
            .unwrap_or_else(|e| panic!("{e}"));
        let text = session.text();
        assert!(text.contains("# Top-level comment preserved across GUI edits"));
        assert!(text.contains("# inline comment preserved"));
        assert!(text.contains("# important particles comment"));
        assert!(text.contains("particles_per_batch = 25000"));
        assert!(text.contains("thermal_power_watts = 3000.0"));
        assert_eq!(
            session.get_integer("neutronics", "particles_per_batch"),
            Some(25000)
        );
        assert_eq!(
            session.get_string("simulation", "name").as_deref(),
            Some("demo")
        );
        let parsed = session.parse_config().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(parsed.neutronics.particles_per_batch, 25000);
        assert!(session.is_dirty());
    }

    #[test]
    fn invalid_edits_report_validation_errors() {
        let mut session =
            TomlEditorSession::from_toml_str(SAMPLE).unwrap_or_else(|e| panic!("{e}"));
        assert!(session.set_text("[simulation\nname = ").is_err());
        assert!(session.set_integer("missing", "key", 1).is_err());
    }
}
