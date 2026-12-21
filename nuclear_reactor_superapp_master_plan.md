# Project Master Plan: Open-Source Differentiable Nuclear Multiphysics Superapp

> **Document Purpose:** Master architecture, technical specification, and multi-year execution roadmap designed to be ingested by an agentic engineering client and human contributors.
> **Working Codename:** `SPLINTHER` (Adaptive Engine for Thermal, High-Energy, & Reactor Multiphysics) — *placeholder*
> **License:** Mozilla Public License 2.0 (`MPL-2.0`)
> **Primary Platform:** Linux (`x86_64` / `aarch64`)
> **Core Language:** Rust (with Python bindings via `PyO3` and native/GPU-accelerated GUI)

---

## 1. Vision & Architectural North Star

### The "Czinger 21C" Paradigm for Nuclear Engineering
Traditional nuclear engineering relies on fragmented, legacy FOSS and national-lab codes (e.g., OpenMC, OpenFOAM, MOOSE, RELAP5) glued together by brittle Python wrapper scripts and slow disk I/O. This fragmentation makes **automated generative design** nearly impossible.

The ultimate goal of this superapp is to enable **AI-driven and Adjoint Topology Optimization** of nuclear reactors—allowing algorithms to co-optimize core geometry, cooling channels, moderator layouts, fuel loading, and shielding as a single coupled physical system.

### Core Architectural Pillars
1. **Modular by Default, Unified by Design:** A university student can install and run *only* the Neutronics crate (`splinther-neutronics`), while full-plant researchers get zero-copy, in-memory multiphysics coupling across all six domains.
2. **Differentiability & Adjoint-First:** Geometry and physics kernels must expose sensitivity gradients (adjoint fluxes, shape derivatives, or automatic differentiation hooks) from Day 1 so ML/topology optimizers can navigate the design space without running millions of brute-force forward solves.
3. **HTGR-First, Reactor-Agnostic Core:** Initial validation targets a **High-Temperature Gas-Cooled Reactor (HTGR)** (starting with a prismatic block core, then extending to pebble-bed). Helium is single-phase (avoiding brutal two-phase boiling instabilities during early engine development), while graphite and TRISO fuel exercise rich multiscale physics. All solvers must remain abstracted via Rust traits to later support MSRs, SFRs, LWRs, and microreactors.
4. **Adaptive Compute:** Runs seamlessly on a Linux laptop CPU out of the box, with optional feature-flagged acceleration modules for GPUs (`wgpu` / `CUDA`) and multi-node HPC (`MPI`).
5. **Strict MPL-2.0 Hygiene:** All dependencies must be permissive or MPL-2.0 compatible (`MIT`, `Apache-2.0`, `BSD`, `Zlib`). **Strictly forbid GPL/LGPL-viral dependencies** (e.g., no OpenFOAM, no FFTW) to keep the ecosystem commercially and academically frictionless.

---

## 2. System Architecture & Rust Workspace Layout

The project is organized as a **Cargo Workspace**. Every physics domain is an independent library crate that depends only on `splinther-core` and `splinther-geom`, enabling standalone compilation and clean modularity.

```text
splinther/
├── Cargo.toml                  # Workspace manifest & shared feature flags
├── docs/                       # Architecture Decision Records (ADRs) & Theory Manual
├── crates/
│   ├── splinther-core/            # Traits, Field/Mesh abstractions, Units, ComputeBackend, TOML/HDF5 I/O
│   ├── splinther-geom/            # Unified Geometry Kernel (CSG, Unstructured Mesh, Implicit SDFs for Topo-Opt)
│   ├── splinther-data/            # Nuclear data reader (OpenMC-compatible HDF5/ENDF), Material/EOS library
│   ├── splinther-neutronics/      # Module 1: Monte Carlo + Deterministic (Diffusion/SP3/SN) + Adjoint + Depletion
│   ├── splinther-thermo/          # Module 2: Thermal-Hydraulics (Porous Media, Subchannel, 3D FVM/FEM CFD)
│   ├── splinther-fuel/            # Module 3: Multiscale Fuel Performance (TRISO particle -> compact -> pin)
│   ├── splinther-mechanics/       # Module 4: Structural Mechanics, Thermal Expansion, Irradiation Creep
│   ├── splinther-coupling/        # Module 5: In-Memory Data Bus, Conservative Field Mapping, Multi-rate Transients
│   ├── splinther-plant/           # Module 6a: 1D Balance of Plant (Brayton/Rankine cycles, Heat Exchangers)
│   ├── splinther-shielding/       # Module 6b: Deep-Penetration Radiation Transport, Variance Reduction, Activation
│   ├── splinther-opt/             # AI/ML & Adjoint Topology Optimization Engine, Surrogates/ROMs
│   ├── splinther-cli/             # Unified CLI runner & TOML schema validator
│   ├── splinther-gui/             # Visual TOML editor, 3D geometry/field visualizer, live convergence plots
│   └── splinther-py/              # PyO3 Python bindings (zero-copy NumPy/PyTorch/JAX interop)
└── benchmarks/                 # Automated V&V suite (Analytical, MMS, IAEA HTGR, ICSBEP)
```

### Key Technical Patterns
* **Unified In-Memory Data Bus (`splinther-core`):** Instead of serializing files between apps, solvers register named physical fields (`PowerDensity`, `CoolantTemp`, `FluidDensity`, `Displacement`) onto a shared typed registry.
* **Conservative Field Transfer (`splinther-coupling`):** Built-in mortar/projection operators guarantee strict energy and mass conservation when mapping fields between mismatched discretizations (e.g., Monte Carlo tallies $\rightarrow$ Finite Volume CFD mesh $\rightarrow$ Finite Element structural mesh).
* **Adaptive Compute Abstraction (`ComputeBackend` trait):**
  * `cpu` (default): `rayon` multi-threading + SIMD (`faer` / `nalgebra` for sparse/dense linear algebra).
  * `gpu-wgpu`: Cross-vendor GPU compute shaders (AMD/NVIDIA/Intel on Linux).
  * `gpu-cuda`: Optional high-throughput NVIDIA backend (`cudarc` / `cubecl`) for Monte Carlo ray-tracing and sparse iterative solvers.
  * `hpc-mpi`: Domain decomposition and particle-parallelism across Linux clusters (`mpi` crate).

---

## 3. Designing for AI & Topology Optimization (Day-1 Requirements)

To achieve Czinger-style generative reactor design, the following mechanisms must be built into the foundation rather than bolted on later:

1. **Differentiable Geometry Kernel (`splinther-geom`):**
   * Support **Signed Distance Fields (SDFs)** and parametric B-rep/voxel density fields alongside traditional CSG and unstructured meshes.
   * Topology optimizers can smoothly morph coolant channel shapes, reflector thickness, and burnable poison distributions via continuous density fields ($\rho(\mathbf{x}) \in [0, 1]$) with SIMP/level-set penalization.
2. **Native Adjoint Capabilities:**
   * **Neutronics:** Implement both deterministic adjoint flux solvers ($\mathbf{L}^\dagger \phi^\dagger = \frac{1}{k_{\text{eff}}} \mathbf{F}^\dagger \phi^\dagger$) and Monte Carlo Iterated Fission Probability (IFP) for exact reactivity sensitivity to material/geometry perturbations.
   * **Thermal-Hydraulics & Mechanics:** Structure discrete residuals so reverse-mode adjoints (or Rust `std::autodiff` / Enzyme-AD as it matures) can compute $\frac{d(\text{Peak Fuel Temp})}{d(\text{Geometry})}$ in $O(1)$ cost relative to the number of design variables.
3. **Zero-Copy ML Bridge (`splinther-py`):**
   * Expose internal Rust field buffers directly as NumPy arrays / PyTorch / JAX tensors via `PyO3` and the Python Buffer Protocol / DLPack.
   * Allows external ML frameworks (GNNs, Neural Operators, Reinforcement Learning, Bayesian Optimization) to drive the Rust engine at native C/Rust speed as a differentiable physics layer or fast surrogate trainer.

---

## 4. Data Formats, Self-Documenting Code, & UX

### Configuration & Data Formats
* **TOML (Inputs & Workflows):** Every physics module defines strongly typed Rust `struct`s using `serde` + `schemars`.
  * *Benefit:* The Rust code is the **single source of truth**. JSON Schemas are auto-generated from Rust structs at compile time, automatically powering CLI validation, IDE autocompletion, and **GUI form generation** (GUI edits write back clean, comment-preserving TOML via `toml_edit`).
* **HDF5 (Heavy Data & Outputs):**
  * **Nuclear Data:** Adopt OpenMC's open HDF5 cross-section schema so users can immediately leverage existing ENDF/B-VIII.0 and JEFF libraries without writing a new ENDF parser from scratch.
  * **Simulation Artifacts:** Store meshes, time-series 3D fields, burnup isotopics, and full checkpoint/restart states in self-describing HDF5 files (plus optional VTK/XDMF sidecar generation for ParaView compatibility).

### Self-Documenting Code Standards (For Human & AI Contributors)
* `#![deny(missing_docs)]` enforced across all public APIs.
* Every physics kernel must include `rustdoc` docstrings containing:
  1. Governing equations in LaTeX (rendered via KaTeX in `rustdoc`).
  2. Physical units (enforced at compile time using `uom` or strict SI newtypes).
  3. Literature citations (e.g., IAEA TECDOC, textbook equations).
  4. Executable doctests verifying limiting analytical cases.

### GUI & Visualization (`splinther-gui`)
* Built in pure Rust using `egui` + `wgpu` (zero Electron bloat, native Linux GPU performance, shares `splinther-geom` directly in-memory).
* **Capabilities:**
  * Visual Node/Form Editor synced bidirectionally with TOML input files.
  * Real-time 3D viewport for CSG/mesh/SDF geometry slicing, flux/temperature heatmaps, and deformed structural meshes.
  * Live convergence monitors ($k_{\text{eff}}$ entropy, Picard residuals, transient strip charts).

---

## 5. Physics Module Specifications (HTGR-First)

### Module 1: Neutronics & Core Physics (`splinther-neutronics`)
* **HTGR Specifics:** Explicit handling of **double heterogeneity** (microscopic TRISO particles embedded in fuel compacts/pebbles inside macroscopic graphite blocks) via explicit stochastic geometry or reactivity-equivalent physical transformations (RPT).
* **Solvers:**
  * Continuous-energy Monte Carlo (eigenvalue $k_{\text{eff}}$, fixed-source, Shannon entropy convergence, on-the-fly Doppler broadening, $S(\alpha,\beta)$ graphite thermal scattering).
  * Fast Multi-group Diffusion / $SP_3$ / $S_N$ deterministic solver (crucial for fast transients and adjoint topology optimization) with automated cross-section tallying from the built-in MC engine.
  * Depletion & Burnup: CRAM (Chebyshev Rational Approximation Method) Bateman solver for Xenon-135, Samarium-149, and actinide transmutation.

### Module 2: Thermal-Hydraulics (`splinther-thermo`)
* **HTGR Specifics:** Compressible, single-phase Helium gas equations of state; **radiative heat transfer** across coolant channels and pebble beds (dominant during passive decay heat removal); conjugate heat transfer between helium and graphite blocks.
* **Solvers:**
  * Tier 1 (Fast/Conceptual): 1D/3D Porous-Media & Subchannel solver with empirical friction/Nusselt correlations.
  * Tier 2 (High-Fidelity): 3D Finite-Volume RANS/LES solver for plenum mixing, hot-streaking, and bypass flows.

### Module 3: Fuel Performance & Materials (`splinther-fuel`)
* **HTGR Specifics:** Multiscale **TRISO particle** thermo-mechanical model (fuel kernel swelling, buffer layer shrinkage, IPyC/SiC/OPyC layer stress & Weibull failure probability, CO gas pressure buildup, and fission product diffusion/release such as Silver-110m and Cesium-137).
* **Extensibility:** Modular fuel-element trait so cylindrical oxide/metallic fuel pins (for LWR/SFR) or liquid salt chemistry (for MSR) can be added cleanly.

### Module 4: Structural Mechanics & Core Deformation (`splinther-mechanics`)
* **HTGR Specifics:** Nuclear graphite irradiation-induced dimensional change (shrinkage followed by turnaround/swelling), irradiation creep, thermal shock, and seismic/block-stacking contact mechanics.
* **Solvers:** 3D Finite-Element elasticity/thermo-elasticity/creep solver with mesh-displacement export back to `splinther-geom` for geometry-reactivity feedback.

### Module 5: Multiphysics Coupling & Preliminary Transients (`splinther-coupling`)
* **Steady-State:** Configurable Picard iteration with relaxation/Anderson acceleration, plus Jacobian-Free Newton-Krylov (JFNK) for deterministic coupled modes.
* **Transients:** Multi-rate sub-cycling orchestrator (e.g., ms fluid steps, s heat conduction, hr Xenon/depletion).
* **HTGR Screening Transients:** Pressurized Loss of Forced Cooling (PLOFC), Depressurized Loss of Forced Cooling (DLOFC), Control Rod Withdrawal, and Air/Water Ingress scoping.

### Module 6: Balance of Plant & Radiation Shielding (`splinther-plant`, `splinther-shielding`)
* **Balance of Plant (`splinther-plant`):** 1D network solver for primary/secondary loops, Intermediate Heat Exchangers (IHX), recuperated Helium Brayton turbines, Steam Generators (Rankine), blowers, and grid load-following controllers.
* **Radiation Shielding (`splinther-shielding`):** Coupled neutron-photon transport with automated variance reduction (weight windows generated via deterministic adjoints) to compute biological dose rates, reactor pressure vessel (RPV) fluence, and structural activation/decay heat.

---

## 6. Multi-Year Execution Roadmap (5-Year Program)

### Phase 0: Foundation & Developer Experience (Months 1–3)
* **Deliverables:** Cargo workspace setup, CI/CD (Linux test/lint/doc/benchmark pipeline), `splinther-core` (units, fields, TOML schema generator, HDF5 I/O), `splinther-geom` (CSG + basic unstructured mesh + SDF trait), `splinther-data` (OpenMC HDF5 nuclear data loader).
* **Exit Gate:** Load ENDF/B-VIII.0 HDF5 data, parse a TOML reactor definition, ray-trace a simple geometry, and export a 3D mesh to HDF5.

### Phase 1: Standalone Neutronics MVP & Ecosystem Hooks (Months 4–12)
* **Deliverables:** `splinther-neutronics` continuous-energy Monte Carlo solver (CPU `rayon` parallel), TRISO double-heterogeneity support, CRAM depletion, `splinther-cli`, initial `splinther-py` (`PyO3`) bindings, and `splinther-gui` v0.1 (TOML form editor + 3D geometry/flux viewer).
* **Exit Gate:** Standalone `splinther-neutronics` matches OpenMC within $\pm 50\text{ pcm}$ on standard ICSBEP and IAEA prismatic HTGR pin/block benchmarks. A student can install *only* neutronics via `cargo` or `pip`.

### Phase 2: Thermal-Hydraulics, Coupling, & Adjoint MVP (Year 2)
* **Deliverables:** `splinther-thermo` (Helium EOS, porous-media/channel T/H + radiative heat transfer), `splinther-coupling` (in-memory conservative field transfer + Anderson-accelerated steady-state Picard loop), deterministic multi-group diffusion/$SP_3$ + **Adjoint solver** in `splinther-neutronics`.
* **Exit Gate:** Converged steady-state Neutronics $\leftrightarrow$ T/H full-core prismatic HTGR simulation (e.g., MHTGR-350 benchmark) running in-memory with zero intermediate files, plus verified adjoint sensitivity maps.

### Phase 3: Fuel, Mechanics, & Transients (Year 3)
* **Deliverables:** `splinther-fuel` (TRISO thermo-mechanics & fission product diffusion), `splinther-mechanics` (graphite thermal/irradiation stress & mesh deformation), multi-rate transient orchestrator in `splinther-coupling`.
* **Exit Gate:** Successful simulation of an HTGR DLOFC (Depressurized Loss of Forced Cooling) passive safety transient tracking peak TRISO fuel temperature, SiC failure probability, and graphite core stresses.

### Phase 4: Balance of Plant, Shielding, & Adaptive Hardware (Year 4)
* **Deliverables:** `splinther-plant` (Brayton/Rankine 1D BoP coupled to core boundaries), `splinther-shielding` (neutron-photon transport + adjoint-driven weight windows), `gpu-wgpu`/`gpu-cuda` compute backends for MC ray-tracing and linear solvers, and `hpc-mpi` scaling.
* **Exit Gate:** End-to-end "core-to-grid" transient simulation with biological shielding dose map; demonstrable >10x speedup on Linux GPU nodes vs. CPU baseline.

### Phase 5: AI/ML Generative Design Studio & Multi-Reactor Expansion (Year 5)
* **Deliverables:** `splinther-opt` (topology optimization loop combining SDF geometry, adjoint gradients, and PyTorch/JAX surrogates via `splinther-py`), GUI optimization studio, and expansion modules for Pebble-Bed HTGRs, Molten Salt Reactors (precursor advection), and Sodium Fast Reactors (core flowering).
* **Exit Gate:** Automated AI/adjoint optimization run that discovers a non-intuitive, physically verified HTGR core/cooling-channel topology achieving lower peak fuel temperature or higher power density than a human baseline design.

---

## 7. Directives for the Agentic Engineering Client

When breaking this master plan into sprints, issues, and pull requests, the agentic client must enforce the following engineering rules:

1. **Verification-Driven Development (VDD):** Never implement a physics solver without simultaneously writing:
   * A **Method of Manufactured Solutions (MMS)** test proving theoretical order of convergence (for PDE solvers).
   * An **analytical benchmark** test (e.g., 1D slab diffusion, infinite-medium slowing down, 1D steady conduction).
   * A **regression benchmark** comparing against published IAEA / ICSBEP / OpenMC reference data.
2. **Strict Crate Isolation:** Physics crates (`splinther-neutronics`, `splinther-thermo`, etc.) must **never** depend on each other directly. All cross-physics interaction must go through traits in `splinther-core` and orchestrators in `splinther-coupling`.
3. **Zero-Cost Abstractions & Memory Safety:** Avoid `unsafe` Rust outside audited FFI boundaries (HDF5, MPI, CUDA). Prefer flat, cache-friendly Struct-of-Arrays (SoA) data layouts for particles and mesh cells to ensure straightforward GPU portability later.
4. **Incremental Vertical Slices:** Do not attempt to build all 6 modules at once. Complete Phase 0 and Phase 1 to a releasable, documented, benchmarked `v0.1.0` state so early contributors and students can adopt the neutronics module immediately.
5. **Maintain License Purity:** Before adding any crate to `Cargo.toml`, verify its SPDX license expression is compatible with `MPL-2.0` (`MIT`, `Apache-2.0`, `BSD-*`, `ISC`, `MPL-2.0`, `Zlib`). Reject `GPL-*` crates automatically via `cargo-deny`.