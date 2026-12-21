# Phase 1 Technical Specification: Standalone Neutronics MVP & Ecosystem Hooks

> **Parent Document:** `superapp_master_plan.md`
> **Prerequisite:** `phase0_tech_spec.md` (Exit Gate passed)
> **Target Timeline:** Months 4–12
> **Goal:** Deliver a standalone, releasable (`v0.1.0`) continuous-energy Monte Carlo neutronics engine with HTGR TRISO double-heterogeneity, CRAM depletion, zero-copy Python bindings (`splinther-py`), and an initial native Linux GUI (`splinther-gui` v0.1)—validated within $\pm 50\text{ pcm}$ of OpenMC.

---

## 1. Phase 1 Exit Gate (Definition of Done)

Phase 1 is complete **only** when all of the following automated benchmarks and packaging checks pass in Linux CI:
1. **ICSBEP Criticality Verification:** `splinther-neutronics` reproduces the bare HEU sphere (**Godiva**, `HEU-MET-FAST-001`) within $\pm 50\text{ pcm}$ of OpenMC using identical ENDF/B-VIII.0 HDF5 data.
2. **HTGR Double-Heterogeneity Benchmark:** `splinther-neutronics` simulates a prismatic HTGR unit cell containing explicit 5-layer TRISO particles embedded in a graphite compact and matches OpenMC within $\pm 50\text{ pcm}$ for $k_{\infty}$ and within $1\%$ for pin-power tallies.
3. **Depletion Verification:** The `CRAM-16` Bateman solver matches analytical decay/transmutation chains (including $\text{I-135} \rightarrow \text{Xe-135} \rightarrow \text{Xe-136}$) to $< 10^{-8}$ relative error, and matches an OpenMC pin-cell burnup step within $0.5\%$ for key actinides ($\text{U-235}, \text{Pu-239}$) and poisons ($\text{Xe-135}, \text{Sm-149}$).
4. **Strict Standalone Modularity:** A user or student can install and run *only* the neutronics engine via `cargo install splinther-cli --no-default-features --features neutronics` or `pip install splinther-neutronics` (built via `maturin`) without pulling in GUI or future T/H dependencies.
5. **GUI & Visualization Smoke Test:** `splinther-gui` v0.1 opens `examples/htgr_triso_block.toml`, edits a parameter while preserving TOML comments, renders a 2D slice / 3D flux heatmap on Linux `wgpu`, and streams live $k_{\text{eff}}$ and Shannon entropy plots during a solve.
6. **Quality & License Hygiene:** `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo doc --workspace --no-deps`, and `cargo deny check` (zero GPL/LGPL dependencies) all pass.

---

## 2. Workspace Expansion & Dependencies

### New Crates Added to Workspace
```text
splinther/
├── crates/
│   ├── splinther-core/         # (Phase 0) + Telemetry channels & RNG traits
│   ├── splinther-geom/         # (Phase 0) + Universe nesting & TRISO stochastic lattices
│   ├── splinther-data/         # (Phase 0) + Secondary angle/energy laws & decay/yield chains
│   ├── splinther-neutronics/   # NEW: Continuous-energy MC, TRISO, Tallies, CRAM depletion
│   ├── splinther-py/           # NEW: PyO3 Python bindings (zero-copy NumPy interop)
│   ├── splinther-gui/          # NEW: Native Linux egui + wgpu TOML editor & 3D/2D viewer
│   └── splinther-cli/          # Updated: `run`, `deplete`, `schema` subcommands
└── benchmarks/
    ├── icsbep_godiva.toml
    └── htgr_triso_unit_cell.toml
```

### Additional Workspace Dependencies (All MIT / Apache-2.0 / MPL-2.0)
```toml
[workspace.dependencies]
# Deterministic Parallel RNG (Counter-based / splittable for reproducible Rayon runs)
rand = "0.9"
rand_xoshiro = "0.7"
# Complex linear algebra for CRAM-16 poles/residues (uses faer from Phase 0)
num-complex = "0.4"

# Python Bindings (splinther-py)
pyo3 = { version = "0.23", features = ["extension-module"] }
numpy = "0.23"

# Native Linux GUI & GPU Visualization (splinther-gui)
eframe = "0.31"
egui = "0.31"
egui_plot = "0.31"
wgpu = "24.0"
crossbeam-channel = "0.5"
```

---

## 3. Crate Specification: `splinther-neutronics`

`splinther-neutronics` depends **only** on `splinther-core`, `splinther-geom`, and `splinther-data`. It implements `splinther_core::PhysicsModule` so Phase 2 can drop it directly into `splinther-coupling`.

### 3.1 SoA Particle Bank & Deterministic Parallelism (`src/particle.rs`, `src/rng.rs`)
To ensure straightforward portability to GPUs in Phase 4 and **bit-exact reproducibility** regardless of CPU thread count:
* **Struct-of-Arrays (SoA) Bank:** Store active particles in contiguous parallel vectors (`pos_x`, `pos_y`, `pos_z`, `dir_x`, `dir_y`, `dir_z`, `energy_ev`, `weight`, `alive`, `particle_id`).
* **Deterministic Per-Particle RNG:** Seed each particle's RNG stream uniquely from `(global_seed, batch_index, particle_id)` using a splittable/hash-seeded generator (`Xoshiro256PlusPlus` or Philox-style counter RNG). Parallel execution via `ComputeBackend::parallel_for` must produce identical $k_{\text{eff}}$ whether run on 1 thread or 64 threads.

### 3.2 Continuous-Energy Transport Kernel (`src/transport.rs`, `src/physics.rs`)
* **Tracking Modes:**
  * **Surface-Tracking (Default):** Uses `SpatialWorld::distance_to_boundary` alongside sampled distance to collision $d_c = -\frac{\ln \xi}{\Sigma_t(E, T)}$.
  * **Woodcock Delta-Tracking (Optional):** Essential for dense stochastic TRISO particle beds and differentiable SDF geometries where ray-surface intersections are frequent or expensive.
* **Collision Physics (extending `splinther-data`):**
  * **Elastic Scattering (`MT=2`):** Exact free-gas target velocity sampling (SVT/DBRC approximation for heavy nuclides at HTGR temperatures $T \ge 900\text{ K}$) and lab-to-CM kinematics.
  * **Thermal Scattering $S(\alpha,\beta)$:** Bound-atom incoherent/coherent elastic and inelastic scattering for graphite (`c_Graphite`) below $E \approx 4\text{ eV}$.
  * **Inelastic & Secondary Distributions:** Parse OpenMC HDF5 secondary angle-energy laws (Law 3 discrete level, Law 4 tabular, Law 7 Maxwellian, Law 9 evaporation, Law 11 Watt fission spectrum, Law 44/61 Kalbach-Mann & correlated angle-energy).
  * **Fission (`MT=18`):** Sample prompt/delayed neutron multiplicity $\nu$ using $\bar{\nu}(E)$, bank fission sites for the next generation, and score $k_{\text{eff}}$ estimators.
* **Implicit Capture & Russian Roulette:** Survival biasing at collisions with configurable weight cutoff ($w_{\text{cut}} = 0.25$) and survival weight ($w_{\text{surv}} = 0.5$) to reduce tally variance.

### 3.3 Criticality Eigenvalue Solver (`src/eigenvalue.rs`)
* **Power Iteration:** Inactive batches (source convergence) followed by active batches (tally accumulation).
* **Combined $k_{\text{eff}}$ Estimator:** Track Collision ($k_c$), Track-Length ($k_{tl}$), and Absorption ($k_a$) estimators per batch and compute the minimum-variance combined estimator with standard error $\sigma_k$.
* **Shannon Entropy ($H_{\text{src}}$):** Overlays a coarse 3D Cartesian mesh over fissile regions to compute source entropy per batch:
  $$H_{\text{src}} = -\sum_{i} S_i \log_2 S_i$$
  Streamed live to CLI/GUI so users can verify fission source convergence before active tallies begin.

### 3.4 HTGR TRISO Double-Heterogeneity (`splinther-geom` + `splinther-neutronics`)
HTGR fuel compacts contain thousands of sub-millimeter 5-layer TRISO particles (Fuel Kernel, Buffer, IPyC, SiC, OPyC). Phase 1 implements two complementary methods:
1. **Explicit Stochastic TRISO Packing (Reference Mode):**
   * Extend `splinther-geom` with nested `Universe`s and a `TrisoLattice` spatial acceleration structure (uniform 3D background grid hashing spheres).
   * Implement a deterministic **Random Sequential Addition (RSA) + Close-Packing** generator (`pack_spheres`) supporting packing fractions up to $35\text{--}40\%$ inside cylindrical compacts or spherical pebbles without overlaps.
2. **Reactivity-Equivalent Physical Transformation (RPT) Helper (Fast Mode):**
   * Utility that maps a TRISO compact into an equivalent two-region homogenized fuel/matrix cylinder for rapid scoping studies.

### 3.5 Tally Engine & `FieldRegistry` Integration (`src/tally.rs`)
* **Estimators:** Track-length and collision estimators supporting filters (`RegionFilter`, `MeshFilter`, `EnergyGroupFilter`) and scores (`flux`, `fission`, `heating`, `nu-fission`, `absorption`).
* **Zero-Copy Field Export:** At the end of an eigenvalue solve, normalize volumetric heating ($q'''$, $\text{W/m}^3$) to the user-specified thermal power $P_{\text{th}}$ and write `power_density` and `neutron_flux` directly into `splinther_core::FieldRegistry` (and HDF5 output).
* **Thread-Local Accumulation:** Workers accumulate into thread-local tally buffers and perform a single deterministic reduction at batch end to avoid atomic contention.

### 3.6 CRAM Depletion & Burnup (`src/depletion.rs`)
Solves the Bateman transmutation equations over burnup step $\Delta t$:
$$\frac{d\mathbf{N}}{dt} = \mathbf{A}(\phi) \mathbf{N}(t), \quad \mathbf{N}(t + \Delta t) = \exp\left(\mathbf{A}\Delta t\right)\mathbf{N}(t)$$
* **CRAM-16 Solver:** Implement the 16th-order Chebyshev Rational Approximation Method (partial fraction form with 8 complex conjugate pole-residue pairs, requiring only 8 sparse complex linear solves via `faer`).
* **Depletion Chain Loader (`splinther-data`):** Parse OpenMC-format XML/JSON depletion chains (decay constants $\lambda_i$, branching ratios, thermal/fast fission product yields, and reaction pathways $(n,\gamma)$, $(n,2n)$, $(n,\alpha)$, $(n,p)$).
* **Time Integration:** Implement Predictor and **CE/CM (Constant Extrapolation / Constant Midpoint)** predictor-corrector schemes, updating `Material` nuclide densities in-memory between transport steps.

---

## 4. Crate Specification: `splinther-py` (Python Bindings)

Built with `PyO3` + `maturin` so Python users, students, and ML frameworks (PyTorch/JAX) can drive the Rust engine directly without subprocesses or file parsing.

### Public Python API (`splinther_neutronics`)
```python
import splinther_neutronics as an
import numpy as np

# Load from TOML or construct programmatically
sim = an.Simulation.from_toml("examples/htgr_triso_block.toml")
result = sim.run_eigenvalue(particles=10_000, inactive=20, active=100)

print(f"k_eff = {result.keff:.5f} +/- {result.keff_std:.5f}")

# Zero-copy NumPy array view over Rust FieldRegistry buffer
power_density: np.ndarray = result.field("power_density")  # shape: (N_cells,)
entropy: np.ndarray = result.shannon_entropy               # shape: (N_batches,)
```
* **GIL Release:** All long-running Rust compute calls (`run_eigenvalue`, `run_depletion`) must release the Python GIL (`py.allow_threads(...)`) so Python UI/ML threads remain responsive.
* **Standalone Wheel:** Configure `crates/splinther-py/pyproject.toml` so `maturin build --release` emits a self-contained Linux `manylinux` wheel containing *only* `splinther-core`, `splinther-geom`, `splinther-data`, and `splinther-neutronics`.

---

## 5. Crate Specification: `splinther-gui` v0.1

Built in pure Rust with `eframe` (`egui` + `wgpu`) targeting Linux Wayland/X11.

### Core Panels & Features
1. **Bidirectional TOML Editor Panel:**
   * Auto-renders structured form controls (numeric inputs, dropdowns, material tables) from the `schemars` JSON Schema generated by `splinther-core`.
   * Writes edits back to disk via `toml_edit`, strictly preserving user comments and formatting.
   * Split-view option showing raw TOML alongside the form with real-time validation errors.
2. **Interactive Geometry & Flux Viewport (`wgpu`):**
   * **2D Cross-Section Slicer:** Interactive XY / XZ / YZ plane slice rendered directly via `SpatialWorld::locate` (color-coded by material ID, displaying explicit TRISO particles when zoomed in).
   * **3D Mesh & Field Renderer:** Renders unstructured mesh surfaces from `splinther-geom` colored by `power_density` or `neutron_flux` from `FieldRegistry` with orbit/pan/zoom camera controls and a colormap legend.
3. **Live Run Telemetry Panel (`egui_plot`):**
   * Spawns `splinther-neutronics` on a background thread pool; streams per-batch telemetry `(batch_id, k_eff, k_std, shannon_entropy, particles_per_sec)` over a `crossbeam-channel` to update live convergence charts and allow clean cancellation.

---

## 6. Expanded TOML Schema (`examples/htgr_triso_block.toml`)

Phase 1 extends the Phase 0 TOML schema with `[neutronics]`, `[geometry.triso]`, `[tallies]`, and optional `[depletion]` blocks:

```toml
[simulation]
name = "htgr_triso_unit_cell"
mode = "eigenvalue" # Options: "geometry_check", "eigenvalue", "depletion"
nuclear_data_dir = "/opt/nuclear_data/endfb-viii.0-hdf5"
seed = 12345

[neutronics]
particles_per_batch = 10000
inactive_batches = 30
active_batches = 100
tracking = "surface" # Options: "surface", "delta"
thermal_power_watts = 2500.0
entropy_mesh = { lower = [-1.0, -1.0, 0.0], upper = [1.0, 1.0, 79.3], dims = [5, 5, 10] }

[geometry.triso.uo2_particle]
packing_fraction = 0.30
outer_radius_cm = 0.0455
layers = [
    { name = "kernel", radius_cm = 0.02125, material = "uo2_fuel" },
    { name = "buffer", radius_cm = 0.03125, material = "porous_carbon" },
    { name = "ipyc",   radius_cm = 0.03525, material = "pyrolytic_carbon" },
    { name = "sic",    radius_cm = 0.03875, material = "silicon_carbide" },
    { name = "opyc",   radius_cm = 0.04275, material = "pyrolytic_carbon" },
]
matrix_material = "graphite_matrix"

[[tallies]]
name = "axial_power_profile"
estimator = "track_length"
scores = ["heating", "flux"]
mesh_domain = "core_mesh"
energy_bins_ev = [1e-5, 0.625, 1e5, 2e7] # 3-group thermal/epithermal/fast

[depletion]
enabled = false
chain_file = "/opt/nuclear_data/chain_endfb80_pwr.xml"
integrator = "cecm" # Options: "predictor", "cecm"
timesteps_days = [1.0, 5.0, 10.0, 30.0]
```

---

## 7. Agentic Execution Breakdown (Ordered Tasks)

Execute tasks **strictly in order**, maintaining atomic PRs and passing all verification tests before advancing.

| Task ID | Crate(s) | Deliverable | Mandatory Verification Test |
| :--- | :--- | :--- | :--- |
| **P1.1** | `splinther-data` | Extend HDF5 loader for secondary angle/energy distributions (Laws 3, 4, 7, 9, 11, 44, 61), $\bar{\nu}(E)$, and depletion chain XML parser. | Unit tests verifying energy conservation, PDF normalization ($\int p(E')dE' = 1$), and Watt spectrum mean energy against analytical formulas. |
| **P1.2** | `splinther-geom` | Add nested `Universe`s, `TrisoLattice` uniform-grid spatial accelerator, and deterministic RSA sphere packing (`pack_spheres`). | Verify zero sphere overlaps at $35\%$ packing fraction; benchmark $10^6$ rays through $5,000$ nested TRISO particles with zero lost particles. |
| **P1.3** | `splinther-neutronics` | Implement SoA `ParticleBank`, deterministic per-particle RNG, surface-tracking + delta-tracking loops, elastic/inelastic/$S(\alpha,\beta)$/fission collision physics. | **Analytical Benchmarks:** 1-group infinite medium $k_{\infty} = \frac{\nu \Sigma_f}{\Sigma_a}$ and 1D slab bare critical thickness match analytical solutions within $2\sigma$. |
| **P1.4** | `splinther-neutronics` | Implement criticality eigenvalue loop, combined $k_{\text{eff}}$ estimator, Shannon entropy, and thread-local `TallyEngine` exporting to `FieldRegistry`. | **ICSBEP Godiva Benchmark:** Match OpenMC $k_{\text{eff}}$ within $\pm 50\text{ pcm}$; verify bit-exact determinism between 1-thread and multi-thread runs. |
| **P1.5** | `splinther-neutronics` | Integrate explicit TRISO double-heterogeneity + RPT helper and `PhysicsModule` trait implementation. | **HTGR TRISO Unit Cell Benchmark:** Match OpenMC $k_{\infty}$ within $\pm 50\text{ pcm}$ and axial flux/heating tallies within $1\%$. |
| **P1.6** | `splinther-neutronics` | Implement `CRAM-16` Bateman solver and CE/CM depletion loop updating `Material` compositions in-memory. | Verify analytical 3-nuclide decay/build-up ($\text{I-135} \rightarrow \text{Xe-135}$) to $< 10^{-8}$ relative error; verify burnup step against OpenMC reference. |
| **P1.7** | `splinther-py`, `splinther-cli` | Build `PyO3` bindings with zero-copy NumPy buffer exposure (`maturin`), and wire `eigenvalue`/`depletion` CLI commands with standalone feature flags. | `pytest` suite verifying zero-copy NumPy views, GIL release, and `pip install` of standalone wheel in a clean Linux venv. |
| **P1.8** | `splinther-gui` | Build `egui` + `wgpu` v0.1 app: schema-driven TOML editor (`toml_edit`), 2D CSG/TRISO slice viewer, 3D mesh flux heatmap, and live convergence plots. | Headless/software-rasterizer CI test verifying TOML comment-preserving round-trip, 2D slice rasterization, and live telemetry channel rendering. |

---

## 8. Key Risks & Guardrails for Phase 1

* **Complex ENDF Secondary Scattering Laws:** Full ENDF-6 has dozens of obscure reaction laws. *Guardrail:* Implement the core laws covering $>99\%$ of thermal/fast reactor physics first (Laws 3, 4, 7, 9, 11, 44, 61 + isotropic/tabular angular distributions) and emit a clear, explicit warning or fallback error if an unimplemented exotic law is encountered—never silently drop neutrons.
* **Memory Overhead of Explicit TRISO Particles:** Storing full CSG trees for $10^5$ TRISO particles will exhaust RAM. *Guardrail:* Define the 5-layer TRISO sphere **once** as a single reusable `Universe`, and store only `(x, y, z)` center coordinates (24 bytes per particle) inside `TrisoLattice`.
* **Cross-Platform / Wayland Linux GPU Quirks in `splinther-gui`:** Headless CI runners lack physical GPUs. *Guardrail:* Keep all GUI state and 2D slice generation decoupled from `wgpu` rendering surfaces so unit tests run headlessly, and use Mesa `lavapipe` software Vulkan in Linux CI for `wgpu` smoke tests.
* **Stochastic Verification Flakiness in CI:** Monte Carlo tests have statistical variance. *Guardrail:* Fix deterministic RNG seeds in all CI tests and size particle counts so $3\sigma$ bounds are tight enough to catch physics regressions without causing false CI failures.