//! Self-describing HDF5 output/input, XDMF sidecars, and JSON Schema export.
//!
//! # HDF5 layout
//!
//! ```text
//! output.h5
//! ├── /metadata          (Attributes: splinther_version, git_sha, timestamp,
//! │                       input_toml_string)
//! ├── /mesh              (Datasets: nodes [N, 3], connectivity [M, K],
//! │                       cell_types [M])
//! └── /fields
//!     └── /step_000000   (Attribute: time_sec; Datasets: field names)
//! ```
//!
//! Scalar fields are stored as `[M]` datasets and vector/tensor fields as
//! `[M, components]` datasets. Each field dataset carries `units`, `domain`,
//! and `components` attributes.

use std::fmt::Write as _;
use std::path::Path;
use std::str::FromStr;

use hdf5::File;
use hdf5::types::VarLenUnicode;
use hdf5_metno as hdf5;
use schemars::JsonSchema;

use crate::error::{CoreError, Result};
use crate::field::{FieldData, FieldKey, FieldRegistry};

/// Cell type tag for an 8-node hexahedral element (VTK/XDMF compatible).
pub const CELL_TYPE_HEX8: u8 = 1;
/// Cell type tag for a 4-node tetrahedral element.
pub const CELL_TYPE_TET4: u8 = 2;

/// Simulation metadata stored as attributes on `/metadata`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Metadata {
    /// SPLINTHER version string.
    pub splinther_version: String,
    /// Git commit SHA of the generating build (may be `"unknown"`).
    pub git_sha: String,
    /// ISO-8601 timestamp of generation.
    pub timestamp: String,
    /// Verbatim input TOML string (for provenance and restart).
    pub input_toml_string: String,
}

/// Mesh snapshot exchanged with the HDF5 layer.
///
/// The core crate intentionally keeps this as plain arrays so `splinther-core`
/// never depends on the geometry crate.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MeshSnapshot {
    /// Node coordinates `[x, y, z]` in centimetres.
    pub nodes: Vec<[f64; 3]>,
    /// Flat row-major element connectivity (`cells_per_element` node indices per cell).
    pub connectivity: Vec<u32>,
    /// Number of nodes per element (8 for `Hex8`, 4 for `Tet4`).
    pub cells_per_element: usize,
    /// Cell type tags (see [`CELL_TYPE_HEX8`] and [`CELL_TYPE_TET4`]).
    pub cell_types: Vec<u8>,
}

impl MeshSnapshot {
    /// Number of cells in the mesh.
    #[must_use]
    pub fn num_cells(&self) -> usize {
        self.connectivity
            .len()
            .checked_div(self.cells_per_element)
            .unwrap_or(0)
    }

    /// Validate internal shape consistency.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Unsupported`] when shapes are inconsistent.
    pub fn validate(&self) -> Result<()> {
        if self.cells_per_element == 0 {
            return Err(CoreError::Unsupported(
                "mesh cells_per_element must be > 0".to_string(),
            ));
        }
        if self.connectivity.len() % self.cells_per_element != 0 {
            return Err(CoreError::Unsupported(
                "mesh connectivity length is not a multiple of cells_per_element".to_string(),
            ));
        }
        if self.cell_types.len() != self.num_cells() {
            return Err(CoreError::Unsupported(
                "mesh cell_types length does not match number of cells".to_string(),
            ));
        }
        for &idx in &self.connectivity {
            if idx as usize >= self.nodes.len() {
                return Err(CoreError::Unsupported(format!(
                    "mesh connectivity references out-of-range node {idx}"
                )));
            }
        }
        Ok(())
    }
}

/// Full output payload read back from an HDF5 file.
#[derive(Debug, Clone)]
pub struct OutputData {
    /// Simulation metadata from `/metadata`.
    pub metadata: Metadata,
    /// Mesh geometry from `/mesh`.
    pub mesh: MeshSnapshot,
    /// Step time in seconds from `/fields/step_000000`.
    pub time_sec: f64,
    /// Registered fields.
    pub fields: FieldRegistry,
}

/// Export the JSON Schema for configuration type `T` to `path`.
///
/// # Errors
///
/// Returns [`CoreError`] if the parent directory cannot be created or the file
/// cannot be written.
pub fn export_json_schema<T: JsonSchema>(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|source| CoreError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let schema = schemars::schema_for!(T);
    let json = serde_json::to_string_pretty(&schema)?;
    std::fs::write(path, json).map_err(|source| CoreError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn write_string_attr(location: &hdf5::Location, name: &str, value: &str) -> Result<()> {
    let unicode = VarLenUnicode::from_str(value)
        .map_err(|err| CoreError::Hdf5(format!("invalid HDF5 string attribute `{name}`: {err}")))?;
    let attr = location
        .new_attr::<VarLenUnicode>()
        .shape(())
        .create(name)?;
    attr.write_scalar(&unicode)?;
    Ok(())
}

fn read_string_attr(location: &hdf5::Location, name: &str) -> Result<String> {
    let attr = location
        .attr(name)
        .map_err(|err| CoreError::Hdf5(format!("missing HDF5 attribute `{name}`: {err}")))?;
    let value: VarLenUnicode = attr.read_scalar()?;
    Ok(value.to_string())
}

fn write_field_dataset(group: &hdf5::Group, key: &FieldKey, data: &FieldData) -> Result<()> {
    if data.components == 0 {
        return Err(CoreError::Unsupported(format!(
            "field `{}` has zero components",
            key.name
        )));
    }
    let dataset = if data.components == 1 {
        let builder = group.new_dataset::<f64>().shape([data.values.len()]);
        let dataset = builder.create(key.name.as_str())?;
        dataset.write_raw(&data.values)?;
        dataset
    } else {
        let rows = data.len();
        let builder = group.new_dataset::<f64>().shape([rows, data.components]);
        let dataset = builder.create(key.name.as_str())?;
        dataset.write_raw(&data.values)?;
        dataset
    };
    write_string_attr(&dataset, "units", &data.units)?;
    write_string_attr(&dataset, "domain", &key.domain)?;
    let components_attr = dataset.new_attr::<u64>().shape(()).create("components")?;
    components_attr.write_scalar(&(data.components as u64))?;
    Ok(())
}

/// Write metadata, mesh, and all fields at `time_sec = 0` to an HDF5 file.
///
/// # Errors
///
/// Returns [`CoreError`] on shape validation or HDF5 failures.
pub fn write_hdf5(
    path: &Path,
    metadata: &Metadata,
    mesh: &MeshSnapshot,
    fields: &FieldRegistry,
) -> Result<()> {
    mesh.validate()?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|source| CoreError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let file = File::create(path)?;

    let metadata_group = file.create_group("metadata")?;
    write_string_attr(
        &metadata_group,
        "splinther_version",
        &metadata.splinther_version,
    )?;
    write_string_attr(&metadata_group, "git_sha", &metadata.git_sha)?;
    write_string_attr(&metadata_group, "timestamp", &metadata.timestamp)?;
    write_string_attr(
        &metadata_group,
        "input_toml_string",
        &metadata.input_toml_string,
    )?;

    let mesh_group = file.create_group("mesh")?;
    let node_count = mesh.nodes.len();
    let flat_nodes: Vec<f64> = mesh
        .nodes
        .iter()
        .flat_map(|node| node.iter().copied())
        .collect();
    let nodes = mesh_group
        .new_dataset::<f64>()
        .shape([node_count, 3])
        .create("nodes")?;
    nodes.write_raw(&flat_nodes)?;

    let num_cells = mesh.num_cells();
    let connectivity = mesh_group
        .new_dataset::<u32>()
        .shape([num_cells, mesh.cells_per_element])
        .create("connectivity")?;
    connectivity.write_raw(&mesh.connectivity)?;

    let cell_types = mesh_group
        .new_dataset::<u8>()
        .shape([num_cells])
        .create("cell_types")?;
    cell_types.write_raw(&mesh.cell_types)?;

    let fields_group = file.create_group("fields")?;
    let step_group = fields_group.create_group("step_000000")?;
    let time_attr = step_group.new_attr::<f64>().shape(()).create("time_sec")?;
    time_attr.write_scalar(&0.0_f64)?;

    for (key, data) in fields.iter() {
        write_field_dataset(&step_group, key, data)?;
    }

    Ok(())
}

/// Read back an HDF5 output written by [`write_hdf5`].
///
/// # Errors
///
/// Returns [`CoreError`] on missing groups/datasets or malformed shapes.
pub fn read_hdf5(path: &Path) -> Result<OutputData> {
    let file = File::open(path)?;

    let metadata_group = file.group("metadata")?;
    let metadata = Metadata {
        splinther_version: read_string_attr(&metadata_group, "splinther_version")?,
        git_sha: read_string_attr(&metadata_group, "git_sha")?,
        timestamp: read_string_attr(&metadata_group, "timestamp")?,
        input_toml_string: read_string_attr(&metadata_group, "input_toml_string")?,
    };

    let mesh_group = file.group("mesh")?;
    let nodes_ds = mesh_group.dataset("nodes")?;
    let nodes_shape = nodes_ds.shape();
    if nodes_shape.len() != 2 || nodes_shape[1] != 3 {
        return Err(CoreError::Unsupported(
            "HDF5 mesh/nodes must have shape [N, 3]".to_string(),
        ));
    }
    let flat_nodes = nodes_ds.read_raw::<f64>()?;
    let nodes: Vec<[f64; 3]> = flat_nodes
        .chunks_exact(3)
        .map(|chunk| [chunk[0], chunk[1], chunk[2]])
        .collect();

    let connectivity_ds = mesh_group.dataset("connectivity")?;
    let connectivity_shape = connectivity_ds.shape();
    let cells_per_element = if connectivity_shape.len() == 2 {
        connectivity_shape[1]
    } else {
        return Err(CoreError::Unsupported(
            "HDF5 mesh/connectivity must have shape [M, K]".to_string(),
        ));
    };
    let connectivity = connectivity_ds.read_raw::<u32>()?;
    let cell_types = mesh_group.dataset("cell_types")?.read_raw::<u8>()?;
    let mesh = MeshSnapshot {
        nodes,
        connectivity,
        cells_per_element,
        cell_types,
    };
    mesh.validate()?;

    let step_group = file.group("fields/step_000000")?;
    let time_sec: f64 = step_group.attr("time_sec")?.read_scalar()?;

    let mut registry = FieldRegistry::new();
    for name in step_group.member_names()? {
        let dataset = step_group.dataset(&name)?;
        let shape = dataset.shape();
        let units = read_string_attr(&dataset, "units")?;
        let domain = read_string_attr(&dataset, "domain")?;
        let components_raw: u64 = dataset.attr("components")?.read_scalar()?;
        let components = usize::try_from(components_raw).map_err(|_| {
            CoreError::Unsupported(format!("field `{name}` components value too large"))
        })?;
        let values = dataset.read_raw::<f64>()?;
        let data = FieldData::new(units, components, values)?;
        if shape.len() == 2 && shape[1] != components {
            return Err(CoreError::Unsupported(format!(
                "field `{name}` shape {shape:?} disagrees with components={components}"
            )));
        }
        registry.insert(FieldKey::new(name, domain), data);
    }

    Ok(OutputData {
        metadata,
        mesh,
        time_sec,
        fields: registry,
    })
}

/// Write an XDMF sidecar XML file referencing `h5_filename` for ParaView.
///
/// `h5_filename` should be the HDF5 file name relative to the XDMF directory
/// (e.g. `"htgr_pin_cell.h5"`).
///
/// # Errors
///
/// Returns [`CoreError`] on shape validation or filesystem failures.
pub fn write_xdmf_sidecar(
    xdmf_path: &Path,
    h5_filename: &str,
    mesh: &MeshSnapshot,
    fields: &FieldRegistry,
) -> Result<()> {
    mesh.validate()?;
    if let Some(parent) = xdmf_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|source| CoreError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let topology_type = match mesh.cell_types.first().copied() {
        Some(CELL_TYPE_HEX8) => "Hexahedron",
        Some(CELL_TYPE_TET4) => "Tetrahedron",
        _ => {
            return Err(CoreError::Unsupported(
                "XDMF export requires at least one hex or tet cell".to_string(),
            ));
        }
    };
    if let Some(&first) = mesh.cell_types.first()
        && mesh.cell_types.iter().any(|&tag| tag != first)
    {
        return Err(CoreError::Unsupported(
            "XDMF export does not support mixed cell topologies yet".to_string(),
        ));
    }

    let num_nodes = mesh.nodes.len();
    let num_cells = mesh.num_cells();
    let mut xml = String::new();
    xml.push_str("<?xml version=\"1.0\" ?>\n");
    xml.push_str("<Xdmf Version=\"3.0\">\n  <Domain>\n");
    xml.push_str("    <Grid Name=\"SPLINTHER\" GridType=\"Uniform\">\n");
    write!(
        xml,
        "      <Topology TopologyType=\"{topology_type}\" NumberOfElements=\"{num_cells}\">\n        <DataItem Format=\"HDF\" Dimensions=\"{} {}\">{h5_filename}:/mesh/connectivity</DataItem>\n      </Topology>\n",
        num_cells, mesh.cells_per_element
    )
    .map_err(|err| CoreError::Unsupported(err.to_string()))?;
    write!(
        xml,
        "      <Geometry GeometryType=\"XYZ\">\n        <DataItem Format=\"HDF\" Dimensions=\"{num_nodes} 3\">{h5_filename}:/mesh/nodes</DataItem>\n      </Geometry>\n"
    )
    .map_err(|err| CoreError::Unsupported(err.to_string()))?;
    for (key, data) in fields.iter() {
        let dims = if data.components == 1 {
            format!("{num_cells}")
        } else {
            format!("{num_cells} {}", data.components)
        };
        let kind = if data.components == 1 {
            "Scalar"
        } else {
            "Vector"
        };
        write!(
            xml,
            "      <Attribute Name=\"{}\" AttributeType=\"{kind}\" Center=\"Cell\">\n        <DataItem Format=\"HDF\" Dimensions=\"{dims}\">{h5_filename}:/fields/step_000000/{}</DataItem>\n      </Attribute>\n",
            key.name, key.name
        )
        .map_err(|err| CoreError::Unsupported(err.to_string()))?;
    }
    xml.push_str("    </Grid>\n  </Domain>\n</Xdmf>\n");

    std::fs::write(xdmf_path, xml).map_err(|source| CoreError::Io {
        path: xdmf_path.to_path_buf(),
        source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_file(name: &str) -> std::path::PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "splinther_core_test_{}_{}_{name}.h5",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        path
    }

    fn sample_mesh() -> MeshSnapshot {
        MeshSnapshot {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ],
            connectivity: vec![0, 1, 2, 3, 4, 5, 6, 7],
            cells_per_element: 8,
            cell_types: vec![CELL_TYPE_HEX8],
        }
    }

    #[test]
    fn hdf5_round_trip_bit_exact() {
        let path = temp_file("roundtrip");
        let metadata = Metadata {
            splinther_version: "0.1.0-alpha.0".to_string(),
            git_sha: "abc123".to_string(),
            timestamp: "2026-12-20T00:00:00Z".to_string(),
            input_toml_string: "[simulation]\nname = \"test\"\n".to_string(),
        };
        let mesh = sample_mesh();
        let mut fields = FieldRegistry::new();
        fields.insert(
            FieldKey::new("power_density", "core_mesh"),
            FieldData::scalar("W/m^3", vec![1.5, 2.5, 3.5]),
        );
        let velocity = FieldData::new("m/s", 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap_or_else(|e| panic!("velocity: {e}"));
        fields.insert(FieldKey::new("velocity", "core_mesh"), velocity);

        write_hdf5(&path, &metadata, &mesh, &fields).unwrap_or_else(|e| panic!("write: {e}"));
        let read = read_hdf5(&path).unwrap_or_else(|e| panic!("read: {e}"));
        let _ = std::fs::remove_file(&path);

        assert_eq!(read.metadata, metadata);
        assert_eq!(read.mesh, mesh);
        assert!((read.time_sec - 0.0).abs() < f64::EPSILON);
        assert_eq!(
            read.fields
                .get(&FieldKey::new("power_density", "core_mesh")),
            fields.get(&FieldKey::new("power_density", "core_mesh"))
        );
        assert_eq!(
            read.fields.get(&FieldKey::new("velocity", "core_mesh")),
            fields.get(&FieldKey::new("velocity", "core_mesh"))
        );
        for (key, data) in fields.iter() {
            let back = read
                .fields
                .get(key)
                .unwrap_or_else(|| panic!("missing {key:?}"));
            for (a, b) in data.values.iter().zip(back.values.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }

        let xdmf = temp_file("roundtrip").with_extension("xdmf");
        write_xdmf_sidecar(&xdmf, "roundtrip.h5", &mesh, &fields)
            .unwrap_or_else(|e| panic!("xdmf: {e}"));
        let xml = std::fs::read_to_string(&xdmf).unwrap_or_default();
        let _ = std::fs::remove_file(&xdmf);
        assert!(xml.contains("Hexahedron"));
        assert!(xml.contains("power_density"));
    }

    #[test]
    fn schema_export_writes_valid_json() {
        #[derive(JsonSchema)]
        struct Sample {
            #[allow(dead_code)]
            value: f64,
        }
        let path = temp_file("schema").with_extension("json");
        export_json_schema::<Sample>(&path).unwrap_or_else(|e| panic!("schema: {e}"));
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let _ = std::fs::remove_file(&path);
        let parsed: serde_json::Value =
            serde_json::from_str(&text).unwrap_or(serde_json::Value::Null);
        assert_eq!(parsed["type"], "object");
    }
}
