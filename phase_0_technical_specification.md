# Phase 0 Technical Specification: Foundation & Core Architecture

> **Parent Document:** `superapp_master_plan.md`
> **Target Timeline:** Months 1–3
> **Goal:** Establish a rock-solid, MPL-2.0 compliant, self-documenting Rust workspace that can parse a TOML reactor definition, load OpenMC-format ENDF/B-VIII.0 HDF5 nuclear data, ray-trace and query differentiable/CSG/mesh geometries, and export 3D mesh fields to HDF5.

---

## 1. Phase 0 Exit Gate (Definition of Done)

Phase 0 is complete **only** when the following automated end-to-end integration test (`splinther-cli --check-phase0 examples/htgr_pin_cell.toml`) passes in CI on Linux:
1. Parses `htgr_pin_cell.toml` into strongly typed Rust structs and generates a valid JSON Schema (`schema/splinther.schema.json`).
2. Loads at least three nuclides (`U235`, `U238`, `C12` + `c_Graphite` thermal scattering) from an OpenMC-format HDF5 nuclear data library and computes macroscopic total cross-sections $\Sigma_t(E, T)$ at $T = 900\text{ K}$.
3. Constructs a 3D prismatic HTGR fuel-compact + helium-coolant-channel geometry using both CSG and SDF primitives, and passes $10^6$ deterministic ray-casting and point-location consistency tests with zero lost particles.
4. Generates a 3D unstructured tetrahedral/hexahedral mesh of the geometry, populates a synthetic analytical scalar field $f(x,y,z)$ via the in-memory `FieldRegistry`, and writes it to a self-describing HDF5 file (readable by `h5dump` / ParaView via XDMF sidecar).
5. Passes `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo doc --workspace --no-deps`, and `cargo deny check` (enforcing MPL-2.0 license hygiene).

---

## 2. Repository Layout & Workspace Configuration

### Directory Structure (Phase 0 Scope)
```text
splinther/
├── Cargo.toml
├── deny.toml                       # Strict MPL-2.0 dependency license guard
├── rust-toolchain.toml             # Pinned stable Rust + clippy/rustfmt
├── .github/workflows/ci.yml        # Linux CI pipeline
├── examples/
│   └── htgr_pin_cell.toml          # Canonical Phase 0 integration input
├── crates/
│   ├── splinther-core/                # Units, ComputeBackend, FieldRegistry, Traits, TOML/HDF5 I/O
│   ├── splinther-geom/                # CSG, Unstructured Mesh, Differentiable SDFs, Hex Lattices
│   ├── splinther-data/                # OpenMC HDF5 Nuclear Data Loader & Material/EOS Library
│   └── splinther-cli/                 # CLI binary, schema exporter, Phase 0 integration runner
└── docs/
    └── adr/
        └── 0001-phase0-architecture.md
```

### Root `Cargo.toml`
```toml
[workspace]
resolver = "2"
members = [
    "crates/splinther-core",
    "crates/splinther-geom",
    "crates/splinther-data",
    "crates/splinther-cli",
]

[workspace.package]
version = "0.1.0-alpha.0"
edition = "2024"
rust-version = "1.85"
license = "MPL-2.0"
repository = "https://github.com/your-org/splinther"
authors = ["SPLINTHER Contributors"]

[workspace.lints.rust]
missing_docs = "deny"
unsafe_code = "deny" # Overridden only in audited FFI modules if needed

[workspace.lints.clippy]
all = { level = "deny", priority = -1 }
pedantic = { level = "warn", priority = -1 }
unwrap_used = "deny"
expect_used = "warn"

[workspace.dependencies]
# Core & Parallelism
rayon = "1.10"
thiserror = "2.0"
anyhow = "1.0"
tracing = "0.1"
tracing-subscriber = "0.3"

# Math & Linear Algebra (Permissive MIT/Apache-2.0 only)
glam = { version = "0.29", features = ["serde"] }   # Fast 3D f64 geometry/ray-tracing
faer = "0.21"                                       # High-performance dense/sparse linear algebra
ndarray = "0.16"                                    # N-dimensional arrays (PyO3/NumPy friendly)

# Config, Schema, & Data I/O
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
toml = "0.8"
toml_edit = "0.22"                                  # Comment-preserving GUI TOML round-tripping
schemars = "0.8"                                    # Auto JSON Schema from Rust structs
hdf5-metno = { version = "0.10", features = ["static"] } # Actively maintained HDF5 Rust binding

# CLI
clap = { version = "4.5", features = ["derive"] }
```

### License Hygiene (`deny.toml`)
```toml
[licenses]
confidence-threshold = 0.8
allow = [
    "MPL-2.0",
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Zlib",
    "Unicode-3.0",
    "CDLA-Permissive-2.0",
]
# Any GPL, LGPL, or AGPL crate will immediately fail CI.
```

---

## 3. Crate Specification: `splinther-core`

`splinther-core` has **zero physics logic**. It defines the contracts, memory layouts, units, and I/O primitives that allow all future physics crates to remain strictly isolated from one another.

### 3.1 Physical Units & Type Safety (`src/units.rs`)
To prevent catastrophic unit-conversion bugs (e.g., $\text{MeV}$ vs. $\text{eV}$, $\text{cm}$ vs. $\text{m}$, $\text{barns}$ vs. $\text{cm}^2$) without heavy compile-time bloat, define lightweight `#[repr(transparent)]` SI/nuclear newtypes:
* `EnergyEv(pub f64)` — Neutron energy in $\text{eV}$ (standard for ENDF/OpenMC).
* `Kelvin(pub f64)` — Thermodynamic temperature in $\text{K}$ (enforces $T > 0$).
* `Meters(pub f64)` / `Centimeters(pub f64)` — Explicit `From` conversions (`1 m = 100 cm`).
* `Barns(pub f64)` — Microscopic cross-section ($1\text{ b} = 10^{-24}\text{ cm}^2$).
* `InvCm(pub f64)` — Macroscopic cross-section ($\text{cm}^{-1}$).
* `WattsPerCubicMeter(pub f64)` — Volumetric heat generation rate ($q'''$).

### 3.2 Adaptive Compute Backend (`src/backend.rs`)
```rust
/// Abstraction over execution hardware.
/// Feature flags: `cpu` (default), `gpu-wgpu`, `gpu-cuda`, `hpc-mpi`.
pub trait ComputeBackend: Send + Sync {
    /// Human-readable backend identifier (e.g., "CPU-Rayon-16T", "CUDA-RTX4090").
    fn name(&self) -> &str;

    /// Number of logical parallel execution lanes / threads.
    fn concurrency(&self) -> usize;

    /// Parallel map-reduce primitive for embarrassingly parallel loops (e.g., particle batches).
    fn parallel_for<F>(&self, len: usize, f: F)
    where
        F: Fn(usize) + Sync + Send;
}
```
*Phase 0 implements `CpuBackend` backed by `rayon`. GPU and MPI backends are feature-gated stubs to be implemented in Phase 4.*

### 3.3 In-Memory Data Bus (`src/field.rs`)
Solvers never pass files to one another. They read and write typed, Struct-of-Arrays (SoA) buffers registered in a central `FieldRegistry`.

```rust
/// Unique identifier for a physical quantity on a specific spatial discretization.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct FieldKey {
    pub name: String,       // e.g., "power_density", "coolant_temp", "flux_g0"
    pub domain: String,     // e.g., "core_mesh", "fuel_compacts"
}

/// Self-describing scalar or vector field stored in contiguous memory (zero-copy friendly).
pub struct FieldData {
    pub units: String,
    pub components: usize,  // 1 for scalar, 3 for vector, 6/9 for symmetric/full tensor
    pub values: Vec<f64>,   // Contiguous flat buffer for SIMD, HDF5, and PyO3 Buffer Protocol
}

/// Central in-memory exchange bus managed by `splinther-coupling`.
pub struct FieldRegistry {
    fields: std::collections::HashMap<FieldKey, FieldData>,
}
```

### 3.4 Physics Module Lifecycle Trait (`src/module.rs`)
Every future crate (`splinther-neutronics`, `splinther-thermo`, `splinther-fuel`, etc.) will implement this trait:
```rust
pub trait PhysicsModule: Send + Sync {
    /// Module name (e.g., "neutronics-mc", "thermo-porous").
    fn name(&self) -> &str;

    /// Declares which fields this solver consumes and produces.
    fn required_inputs(&self) -> Vec<FieldKey>;
    fn provided_outputs(&self) -> Vec<FieldKey>;

    /// Initializes internal data structures before the first solve.
    fn initialize(&mut self, registry: &mut FieldRegistry) -> Result<(), CoreError>;

    /// Advances steady-state (dt = None) or transient (dt = Some(dt_sec)).
    fn step(
        &mut self,
        dt_sec: Option<f64>,
        registry: &mut FieldRegistry,
        backend: &dyn ComputeBackend,
    ) -> Result<StepMetrics, CoreError>;
}
```

### 3.5 HDF5 I/O & Schema Utilities (`src/io.rs`)
* **Schema Generator:** Function `export_json_schema<T: schemars::JsonSchema>(path: &Path)` so `splinther-cli` can automatically emit JSON Schemas for GUI form generation and IDE validation.
* **HDF5 Writer/Reader:** Standardized HDF5 group hierarchy:
  ```text
  output.h5
  ├── /metadata          (Attributes: splinther_version, git_sha, timestamp, input_toml_string)
  ├── /mesh              (Datasets: nodes [N, 3], connectivity [M, K], cell_types [M])
  └── /fields
      └── /step_000000   (Attribute: time_sec; Datasets: power_density [M], temperature [M])
  ```
* **XDMF Sidecar Writer:** Lightweight XML writer pointing to `output.h5` so users can open any Phase 0 output directly in ParaView before `splinther-gui` is built.

---

## 4. Crate Specification: `splinther-geom`

`splinther-geom` is the spatial backbone designed to simultaneously serve **exact Monte Carlo ray-tracing**, **finite-volume/finite-element meshing**, and **differentiable topology optimization**.

### 4.1 Unified Spatial Query Trait (`src/traits.rs`)
```rust
use glam::DVec3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegionId(pub u32);

#[derive(Debug, Clone, Copy)]
pub struct Ray {
    pub origin: DVec3,
    pub direction: DVec3, // Must be unit-normalized
}

#[derive(Debug, Clone, Copy)]
pub struct RayHit {
    pub distance: f64,          // Positive distance to boundary
    pub normal: DVec3,          // Outward unit normal at hit point
    pub boundary_id: u32,       // Surface/boundary tag (for reflective/vacuum BCs)
}

/// Core geometry interface implemented by CSG, Unstructured Mesh, and SDF worlds.
pub trait SpatialWorld: Send + Sync {
    /// Returns the RegionId containing `point`, or `None` if outside the universe.
    fn locate(&self, point: DVec3) -> Option<RegionId>;

    /// Computes exact distance to the nearest boundary along `ray`.
    fn distance_to_boundary(&self, ray: Ray, current_region: RegionId) -> Option<RayHit>;

    /// Differentiable query: returns `(signed_distance, gradient)` to the nearest boundary.
    /// Negative inside, positive outside. Used for topology optimization and boundary projection.
    fn signed_distance(&self, point: DVec3, region: RegionId) -> (f64, DVec3);
}
```

### 4.2 Geometry Representations to Implement in Phase 0
1. **Analytical CSG (`src/csg.rs`):**
   * Surfaces: `Plane`, `Sphere`, `ZCylinder`, `XCylinder`, `YCylinder`, `HexPrismZ` (critical for HTGR prismatic blocks).
   * Boolean Trees: `HalfSpace(SurfaceId, Sense)`, `Intersection`, `Union`, `Complement`.
   * Boundary Conditions: `Transmissive`, `Vacuum`, `Reflective`, `Periodic`.
2. **Differentiable Implicit SDFs (`src/sdf.rs`):**
   * Analytical SDF primitives (`SdfSphere`, `SdfCylinder`, `SdfHexPrism`) with exact analytical gradients $\nabla \phi(\mathbf{x})$.
   * Smooth boolean operators (`smooth_union`, `smooth_subtract` with smoothing parameter $k$) so topology optimizers can blend cooling channels smoothly.
   * Sphere-tracing ray-caster implementing `SpatialWorld::distance_to_boundary` so Monte Carlo neutronics can ray-trace directly inside AI-generated SDF geometries.
3. **Unstructured Mesh (`src/mesh.rs`):**
   * SoA storage for 3D `Hex8` and `Tet4` cells, face connectivity, cell volumes, and centroids.
   * Built-in **structured/hexagonal-prism mesh generator** (for Phase 0 testing without needing external Gmsh binaries) plus a `.msh` (Gmsh v4 ASCII) reader stub.
4. **HTGR Hexagonal Lattice (`src/lattice.rs`):**
   * Axial coordinate $(q, r)$ hexagonal grid indexing to lay out prismatic HTGR fuel columns and cooling channels cleanly without duplicating CSG definitions.

---

## 5. Crate Specification: `splinther-data`

Rather than writing a raw ENDF-6 Fortran-format parser, `splinther-data` adopts **OpenMC's open HDF5 nuclear data schema (v2.0)**. This gives immediate access to ENDF/B-VIII.0, JEFF-3.3, and JENDL-5 libraries.

### 5.1 HDF5 Nuclear Data Loader (`src/nuclide.rs`)
* **Target Schema:** Parse standard OpenMC HDF5 nuclide files (`U235.h5`, `C12.h5`, etc.):
  * Read atomic weight ratio (`awr`), metastable state, and available temperatures (`294K`, `600K`, `900K`, `1200K`, etc.).
  * Read continuous-energy union grid $E \in [10^{-5}\text{ eV}, 20\text{ MeV}]$.
  * Read key MT reaction cross-sections:
    * `MT=1` (Total), `MT=2` (Elastic), `MT=18` (Fission), `MT=102` (Radiative Capture $(n,\gamma)$), and inelastic channels (`MT=51..91`).
  * Read prompt/delayed $\bar{\nu}(E)$ (average neutrons per fission) for fissile isotopes.
* **Thermal Scattering Law $S(\alpha,\beta)$ (`src/sab.rs`):**
  * Load `c_Graphite.h5` (essential for HTGR neutron thermalization in graphite).
* **Lookup Performance:**
  * Implement logarithmic energy-grid hashing ($O(1)$ bucket lookup + binary search within bucket) for fast microscopic cross-section evaluation $\sigma_x(E, T)$ with linear temperature interpolation between tabulated grids.

### 5.2 Materials & HTGR Equations of State (`src/material.rs`, `src/eos.rs`)
* **Material Builder:** Accepts mass density ($\text{g/cm}^3$) or atom density ($\text{atoms/b-cm}$) and nuclide fractions (`ao` atomic or `wo` weight percent). Computes exact macroscopic cross-section:
  $$\Sigma_x(E, T) = \sum_i N_i \sigma_{x,i}(E, T)$$
* **Helium EOS (`HeliumEos`):** Ideal + Petersen real-gas compressibility correlation for Helium coolant ($\rho(P,T)$, $c_p(P,T)$, $\mu(T)$, $k(T)$) across HTGR operating ranges ($T \in [300, 1500]\text{ K}$, $P \in [0.1, 10]\text{ MPa}$).

---

## 6. Initial TOML Input Schema (`examples/htgr_pin_cell.toml`)

Every section below maps 1-to-1 to a `#[derive(Serialize, Deserialize, JsonSchema)]` struct in `splinther-core` / `splinther-cli`. This ensures the future GUI can render a live form directly from the compiled schema.

```toml
[simulation]
name = "htgr_prismatic_unit_cell"
mode = "geometry_check" # Phase 1 adds: "eigenvalue", "depletion", "coupled_steady"
nuclear_data_dir = "/opt/nuclear_data/endfb-viii.0-hdf5"
seed = 42

[materials.triso_compact]
density_g_cm3 = 1.75
temperature_k = 1100.0
# Phase 0 homogenized compact; Phase 1 adds explicit TRISO particle lattices
nuclides = [
    { name = "U235", fraction = 0.015, kind = "wo" },
    { name = "U238", fraction = 0.085, kind = "wo" },
    { name = "O16",  fraction = 0.014, kind = "wo" },
    { name = "C12",  fraction = 0.886, kind = "wo" },
]
sab = ["c_Graphite"]

[materials.graphite_matrix]
density_g_cm3 = 1.74
temperature_k = 900.0
nuclides = [
    { name = "C12", fraction = 1.0, kind = "ao" },
]
sab = ["c_Graphite"]

[materials.helium_coolant]
eos = "helium"
pressure_mpa = 7.0
temperature_k = 850.0
nuclides = [
    { name = "He4", fraction = 1.0, kind = "ao" },
]

[geometry]
representation = "csg" # Options: "csg", "sdf", "mesh"
pitch_cm = 1.88
height_cm = 79.3

[[geometry.surfaces]]
id = 1
type = "z_cylinder"
radius_cm = 0.6225 # Fuel compact radius

[[geometry.surfaces]]
id = 2
type = "hex_prism_z"
flat_to_flat_cm = 1.88
boundary = "reflective"

[[geometry.regions]]
id = 1
name = "fuel_compact"
material = "triso_compact"
expression = "-1 & -2"

[[geometry.regions]]
id = 2
name = "moderator_block"
material = "graphite_matrix"
expression = "+1 & -2"

[output]
hdf5_path = "out/htgr_pin_cell.h5"
write_xdmf = true
```

---

## 7. Agentic Execution Breakdown (Ordered Tasks)

The coding agent should execute the following tasks **strictly in order**, opening one atomic commit/PR per task and verifying all tests pass before advancing.

| Task ID | Crate(s) | Deliverable | Mandatory Verification Test |
| :--- | :--- | :--- | :--- |
| **P0.1** | Root, CI | Initialize Cargo workspace, `rust-toolchain.toml`, `deny.toml`, `.github/workflows/ci.yml`. | `cargo check --workspace` & `cargo deny check` pass cleanly. |
| **P0.2** | `splinther-core` | Implement `units.rs`, `backend.rs` (`CpuBackend`), `field.rs` (`FieldRegistry`), `module.rs` (`PhysicsModule`), and HDF5/XDMF writer (`io.rs`). | Unit tests for unit conversions, parallel `rayon` reduction, and HDF5 write $\rightarrow$ read round-trip bit-exact equality. |
| **P0.3** | `splinther-geom` | Implement `SpatialWorld` trait, CSG primitives (`Plane`, `Sphere`, `ZCylinder`, `HexPrismZ`), and boolean expression parser (`-1 & -2`). | $10^6$ random rays cast inside a reflective `HexPrismZ` containing a `ZCylinder`; verify exact distance-to-boundary vs. analytical intersection and zero lost rays. |
| **P0.4** | `splinther-geom` | Implement differentiable `SdfNode` primitives, smooth booleans, sphere-tracer, and 3D hex-prism unstructured mesh generator (`mesh.rs`). | Finite-difference gradient check: verify analytical $\nabla \phi(\mathbf{x})$ matches central finite differences within $10^{-6}$ everywhere off the medial axis. |
| **P0.5** | `splinther-data` | Implement OpenMC HDF5 nuclide & $S(\alpha,\beta)$ reader, log-hash energy lookup, `Material` macroscopic cross-section builder, and `HeliumEos`. | Synthetic HDF5 fixture test (so CI runs without 4GB ENDF downloads) + optional integration test against real `U235.h5`/`C12.h5` verifying $\Sigma_t$ and Helium density at $7\text{ MPa}, 850\text{ K}$ against NIST within $0.5\%$. |
| **P0.6** | `splinther-cli` | Wire TOML parser, `schemars` JSON Schema exporter, and `--check-phase0` end-to-end command using `examples/htgr_pin_cell.toml`. | Full Phase 0 Exit Gate passes in CI; `cargo doc --workspace --no-deps` builds with zero warnings. |

---

## 8. Key Risks & Guardrails for Phase 0

* **CI Data Size Risk:** Full ENDF/B-VIII.0 HDF5 libraries are several gigabytes. *Guardrail:* Commit a tiny, valid synthetic HDF5 test fixture (`tests/fixtures/mock_u235.h5`, < 50 KB) generated via a build/test helper so CI tests `splinther-data` on every commit without external downloads.
* **Floating-Point Ray-Tracing Tolerance:** Grazing rays on CSG cylinder/hex boundaries can cause particles to get stuck on surfaces. *Guardrail:* Use a documented geometric bump epsilon ($\epsilon = 10^{-9}\text{ cm}$) and include an explicit grazing-angle stress test in Task P0.3.
* **HDF5 System Dependency on Linux:** Dynamically linking system `libhdf5-dev` varies across Linux distros. *Guardrail:* Enable `hdf5-metno`'s `static` feature by default (with an opt-in `system-hdf5` feature for HPC clusters) so `cargo build` works out of the box on Ubuntu, Fedora, and Arch.