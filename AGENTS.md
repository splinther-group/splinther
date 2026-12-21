# AGENTS.md — Instructions for Agentic Engineering Clients

> **Project:** `SPLINTHER`
> **License:** `MPL-2.0` (Strict permissive/MPL-2.0 dependency tree only)
> **Primary Target:** Linux (`x86_64` / `aarch64`), Rust Edition 2024

This file is the authoritative operational contract for autonomous and semi-autonomous coding agents working in this repository. Read this file and the active phase specification completely before modifying any code.

---

## 1. Canonical Specification Map

Do not invent architecture or skip phases. All implementation work must trace directly to a Task ID (`P0.1` through `P5.8`) in the master specifications. Check the active specification and `CAVEAT.md` before coding:

1. `nuclear_reactor_superapp_master_plan.md` — System vision, workspace topology, and 5-year roadmap.
2. `phase_0_technical_specification.md` — Foundation (`splinther-core`, `splinther-geom`, `splinther-data`, `splinther-cli`).
3. `phase_1_technical_specification.md` — Standalone Neutronics MVP (`splinther-neutronics`, `splinther-py`, `splinther-gui` v0.1).
4. `phase_2_technical_specification.md` — Thermal-Hydraulics, Coupling, & Deterministic Adjoint (`splinther-thermo`, `splinther-coupling`).
5. `phase_3_technical_specification.md` — Fuel Performance, Structural Mechanics, & DLOFC Transients (`splinther-fuel`, `splinther-mechanics`).
6. `phase_4_technical_specification.md` — Balance of Plant, Shielding, & GPU/MPI Backends (`splinther-plant`, `splinther-shielding`).
7. `phase_5_technical_specification.md` — AI/ML Generative Design Studio & Multi-Reactor Expansion (`splinther-opt`, PBMR/MSR/SFR).
8. `CAVEAT.md` — Living limitations and verification-status register; update it with every phase/change (see Section 5).

---

## 2. Non-Negotiable Architectural Invariants

Violating any of the following rules is an automatic PR rejection:

### 2.1 Strict Crate Isolation (Modularity Rule)
* Physics crates (`splinther-neutronics`, `splinther-thermo`, `splinther-fuel`, `splinther-mechanics`, `splinther-plant`, `splinther-shielding`, `splinther-opt`) must **NEVER** depend on one another directly in `Cargo.toml`.
* Physics crates may depend **only** on `splinther-core`, `splinther-geom`, and `splinther-data`; `splinther-opt` may additionally depend on `splinther-coupling` (per Phase 5 specification).
* All cross-physics data exchange must occur **in-memory** through `splinther_core::FieldRegistry` and be orchestrated by `splinther-coupling`.
* **Zero Intermediate Disk I/O:** Never serialize temporary TOML, XML, or CSV files to pass data between physics modules.

### 2.2 MPL-2.0 License Purity
* Every new crate added to `Cargo.toml` must have an SPDX license allowed by `deny.toml` (MPL-2.0/MIT/Apache-2.0/BSD/ISC/Zlib plus the HDF5, font, and other permissive exceptions listed in `deny.toml`).
* **Hard Prohibition:** Never add `GPL`, `LGPL`, or `AGPL` dependencies (e.g., no OpenFOAM bindings, no FFTW, no GSL). Run `cargo deny check` after every dependency change.

### 2.3 Safety, Determinism, & GPU-Ready Memory Layout
* `#![deny(unsafe_code)]` is enforced workspace-wide. Current audited exceptions: the PyO3/NumPy/DLPack bridge in `splinther-py` (`#![allow(unsafe_code)]`), where every unsafe block requires a `// SAFETY:` comment. Future FFI modules (`hdf5`, `mpi`, `cudarc`, `dlpack`) follow the same rule; `hdf5-metno` itself is used through its safe API.
* `#![deny(clippy::unwrap_used)]` is enforced. Propagate errors cleanly via `thiserror` domain error enums.
* Store particle banks, mesh cells, and physical fields in contiguous **Struct-of-Arrays (SoA)** buffers (`Vec<f64>`) so they remain SIMD-friendly, zero-copy compatible with NumPy/DLPack, and portable to `wgpu`/`CUDA`.
* Parallel Monte Carlo loops must use deterministic per-particle RNG seeding `(global_seed, batch_id, particle_id)` so 1-thread, multi-thread, and multi-rank MPI runs produce identical results.

### 2.4 Differentiability & Adjoint-First Design
* Geometry primitives in `splinther-geom` must expose signed distances and analytical gradients $\nabla \phi(\mathbf{x})$ where applicable.
* All empirical T/H and fuel correlations across regime boundaries (e.g., laminar-to-turbulent transition, boiling onset) must use $C^1$-smooth blending functions so Jacobians and adjoint gradients remain well-conditioned.
* Every PDE solver must expose its transposed operator or discrete adjoint hook for `splinther-opt`.

### 2.5 Single Source of Truth for Configuration
* All TOML configuration structs must derive `serde::Serialize`, `serde::Deserialize`, and `schemars::JsonSchema`.
* GUI modifications to TOML files must use `toml_edit` to preserve user comments and formatting.

---

## 3. Verification-Driven Development (VDD) Rules

Never submit a physics implementation without its corresponding automated verification test in the same commit/PR:

1. **PDE Solvers:** Must include a **Method of Manufactured Solutions (MMS)** test proving theoretical spatial convergence order (e.g., $O(h^2)$) across at least 3 mesh refinements.
2. **Analytical Benchmarks:** Must verify limiting closed-form physics (e.g., 1-group $k_{\infty}$, 1D slab conduction, Lamé spherical shell stress, step-reactivity inhour equation, Brayton/Rankine efficiency).
3. **Adjoint / Sensitivity Solvers:** Every new adjoint or shape derivative must pass a **central finite-difference check** matching $\frac{dJ}{d\theta}$ to $< 10^{-5}$ (or $< 10^{-6}$ for single-physics) relative error across at least 20 random design variables.
4. **Conservation Checks:** Field transfers and thermal/hydraulic loops must explicitly assert global energy/mass conservation to $< 10^{-10}$ (or $< 10^{-12}$ for conservative overlap projection).
5. **Lightweight CI Fixtures:** Never commit multi-gigabyte ENDF/B-VIII.0 libraries to Git. Use small (< 50 KB) synthetic HDF5 fixtures for fast unit tests, and gate full ENDF/OpenMC benchmark tests behind `#[ignore]` or a dedicated benchmark feature flag.

---

## 4. Mandatory Agent Workflow & Command Checklist

1. **Work Sequentially:** Execute tasks strictly in the order defined in the active `phaseX_tech_spec.md` (e.g., `P0.1` $\to$ `P0.2` $\to$ `P0.3`). Do not start Phase $N+1$ until every criterion in the Phase $N$ Exit Gate passes.
2. **Atomic PRs / Commits:** Keep each commit scoped to a single Task ID (e.g., `feat(splinther-geom): implement CSG primitives and ray-casting [P0.3]`).
3. **Self-Documenting Code:** `#![deny(missing_docs)]` is active. Every public physics struct, trait, and function must include `rustdoc` comments with:
   * Governing equations in LaTeX (`$` / `$$`).
   * Explicit SI or nuclear units (using `splinther_core::units` newtypes).
   * Literature citations (e.g., IAEA TECDOC, Duderstadt & Hamilton, Incropera & DeWitt).
4. **Pre-Completion Verification Gate:** Before declaring any task complete, run and pass **all** of the following commands:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo deny check
```

If modifying optional backends or Python bindings, also run:
```bash
cargo check --workspace --all-features
cargo check -p splinther-py --no-default-features
# Python wheel + bindings tests:
maturin build --profile dev --manifest-path crates/splinther-py/Cargo.toml
pip install --force-reinstall target/wheels/splinther_neutronics-*.whl
pytest crates/splinther-py/tests
```
*(Note: Phase 4 `gpu-wgpu`/`gpu-cuda`/`hpc-mpi` feature flags currently gate interface code with deterministic CPU fallbacks; `splinther-cli`'s `neutronics` feature is currently a marker feature and all CLI workspace dependencies are still compiled. Do not claim hardware validation from feature-flag compilation alone — record it in `CAVEAT.md`.)*

---

## 5. Escalation & Ambiguity Policy

* If a physical correlation, benchmark reference value, or ENDF law is ambiguous or missing from the spec, **do not silently approximate or drop particles/terms**. Return an explicit error variant (e.g. `Unsupported`/`Config`/`InvalidInput`), or log a `tracing::warn!` where appropriate, and document the assumption in an Architecture Decision Record (`docs/adr/`).
* If a test fails due to numerical instability or failed convergence, diagnose the root mathematical cause—**never loosen error tolerances** to force a test to pass.
* **Caveat maintenance:** before finishing any implementation/change request, append newly discovered limitations, spec deviations, deferred features, approximations, and unvalidated claims to the matching phase section of `CAVEAT.md` and add a dated line to its `Future Update Log`. Never delete a caveat without committed verification evidence. `CAVEAT.md` is the authoritative limitations register; ADRs and README must stay consistent with it.
