# Contributing to SPLINTHER

Thank you for your interest in **SPLINTHER** — an open-source (`MPL-2.0`), Rust-based, differentiable nuclear reactor multiphysics simulator designed to unify neutronics, thermal-hydraulics, fuel performance, structural mechanics, balance of plant, shielding, and AI/adjoint topology optimization.

Whether you are a nuclear engineering student running standalone neutronics, a numerical methods researcher, a Rust/GPU systems engineer, or an ML practitioner, we welcome your contributions!

---

## 1. Quick Start & Linux Development Environment

SPLINTHER prioritizes Linux (`x86_64` and `aarch64`).

### Prerequisites
* **Rust Toolchain:** Managed automatically via `rust-toolchain.toml` (stable Rust $\ge 1.85$, `clippy`, `rustfmt`).
* **System Packages (Ubuntu/Debian example):**
  ```bash
  sudo apt-get update
  sudo apt-get install -y build-essential pkg-config cmake libssl-dev libxkbcommon-dev libwayland-dev
  ```
* **Cargo Tools:**
  ```bash
  cargo install cargo-deny
  ```
* **Optional (Phase 1+ Python Bindings):** Python $\ge 3.9$ and `maturin` (`pip install maturin pytest numpy`).
* **Optional (Phase 4+ HPC/GPU interfaces):** Vulkan drivers (or Mesa `lavapipe` for headless software rendering). The `gpu-wgpu`/`gpu-cuda`/`hpc-mpi` Cargo features currently compile interface/fallback code to deterministic CPU paths; real CUDA/MPI runtime validation is a follow-up (see `CAVEAT.md`).

### Clone & Verify Build
```bash
git clone https://github.com/splinther-group/splinther.git
cd splinther
cargo test --workspace
cargo deny check
```

*(Note: `hdf5-metno` builds with its `static` feature by default so you do not need to wrestle with distro-specific `libhdf5-dev` packages. A workspace-wide `system-hdf5` opt-in feature is not wired yet; see `CAVEAT.md`.)*

---

## 2. Project Architecture & Modularity

SPLINTHER is organized as a **Cargo Workspace** so users can compile only what they need:

* **Foundation:** `splinther-core` (units, traits, `FieldRegistry`, TOML/HDF5 I/O), `splinther-geom` (CSG, unstructured mesh, differentiable SDFs), `splinther-data` (OpenMC HDF5 nuclear data & EOS).
* **Physics Modules:** `splinther-neutronics`, `splinther-thermo`, `splinther-fuel`, `splinther-mechanics`, `splinther-plant`, `splinther-shielding`.
* **Integration & Optimization:** `splinther-coupling` (in-memory conservative field transfer & multi-rate transients), `splinther-opt` (coupled block-adjoint, SIMP/SDF topology optimization, MMA-style optimizer, POD-ROM, and verification gate).
* **Interfaces:** `splinther-cli`, `splinther-py` (`PyO3`), `splinther-gui` (`egui` + `wgpu`).

### The Golden Rule of Modularity
Physics crates **must not** import each other directly. All coupling flows through `splinther-core` traits and `splinther-coupling`. The individual physics crates (`splinther-neutronics`, `splinther-thermo`, etc.) are independently consumable. The current `splinther-cli` depends on all workspace physics crates and its `neutronics` feature is a marker feature; granular CLI dependency feature-gating is a Phase 4/5 follow-up (see `CAVEAT.md`). The GUI is a separate crate and is never pulled in by `splinther-cli`.

---

## 3. Coding & Self-Documentation Standards

Nuclear simulation code must be transparent, auditable, and educational.

### 3.1 Self-Documenting Physics (`rustdoc`)
We enforce `#![deny(missing_docs)]` workspace-wide. Every public physics kernel must include a docstring containing:
1. **Governing Equations** formatted in LaTeX (`$` / `$$`).
2. **Physical Units** enforced via `splinther_core::units` newtypes (`Kelvin`, `EnergyEv`, `Barns`, `Meters`, etc.).
3. **Literature Reference** (textbook, IAEA TECDOC, or peer-reviewed paper).
4. **Executable Doctest** verifying a simple analytical case.

**Example:**
```rust
use splinther_core::units::{Centimeters, Meters};

/// Converts a length in metres to centimetres.
///
/// # Units
/// Input in metres (`Meters`), output in centimetres (`Centimeters`).
///
/// # References
/// SI Brochure, 9th ed. (2019); `1 m = 100 cm`.
///
/// # Examples
/// ```
/// use splinther_core::units::{Centimeters, Meters};
///
/// let cm = Centimeters::from(Meters(1.0));
/// assert!((cm.0 - 100.0).abs() < 1e-12);
/// ```
pub fn metres_to_centimetres(m: Meters) -> Centimeters {
    Centimeters::from(m)
}
```

### 3.2 Safety, Units, & Error Handling
* Current audited `unsafe` exception: the PyO3/NumPy/DLPack bridge in `splinther-py` (every unsafe block carries `// SAFETY:`). All other library code denies unsafe.
* No `.unwrap()` in library code (`#![deny(clippy::unwrap_used)]`). Return structured `thiserror` errors.
* Prefer flat Struct-of-Arrays (SoA) data layouts for large meshes and particle banks.
* No `unsafe` code outside audited FFI wrappers (`hdf5`, `mpi`, `cudarc`, `dlpack`).
* No `.unwrap()` in library code (`#![deny(clippy::unwrap_used)]`). Return structured `thiserror` errors.
* Prefer flat Struct-of-Arrays (SoA) data layouts for large meshes and particle banks.

---

## 4. Verification-Driven Development (VDD)

Every physics PR must prove mathematical correctness before merge:

* **Unit Tests:** Test edge cases (e.g., grazing rays on cylinders, zero flow, $T \to T_{\text{bounds}}$).
* **MMS Tests (PDEs):** Prove formal order of spatial/temporal convergence (e.g., $O(h^2)$) on manufactured solutions.
* **Analytical & Literature Benchmarks:** Compare against closed-form analytical solutions, ICSBEP criticality benchmarks, or IAEA/NEA HTGR benchmarks (e.g., MHTGR-350).
* **Adjoint Gradient Checks:** Any new sensitivity or adjoint calculation must include a finite-difference verification test ($< 10^{-5}$ relative error across 20 design variables).
* **Synthetic CI Fixtures:** Keep committed HDF5 fixtures under 50 KB; real ENDF/OpenMC/NIST/ICRP reference benchmarks must be gated behind `#[ignore]` or optional features and documented in `CAVEAT.md`.

---

## 5. Pull Request & Review Process

1. **Check the Roadmap:** Review `nuclear_reactor_superapp_master_plan.md`, the active `phase_N_technical_specification.md`, and `CAVEAT.md` before starting major work.
2. **Architecture Decision Records (ADRs):** For significant design choices (e.g., new solver algorithms, HDF5 schema changes, GPU kernel layouts), add a short ADR in `docs/adr/NNNN-title.md`.
3. **Commit Style:** Use Conventional Commits scoped by crate:
   * `feat(splinther-thermo): add Gnielinski Nusselt correlation`
   * `fix(splinther-geom): handle grazing ray epsilon on HexPrismZ`
   * `docs(splinther-neutronics): add CRAM-16 theory references`
4. **Local Pre-Flight Checklist:**
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
   cargo deny check
   # Optional backends / Python changes:
   cargo check --workspace --all-features
   cargo check -p splinther-py --no-default-features
   maturin build --profile dev --manifest-path crates/splinther-py/Cargo.toml
   pytest crates/splinther-py/tests
   ```
5. **Limitations Register (`CAVEAT.md`):** Append any new approximation, deferred feature, spec deviation, or unverified claim to the matching phase section and dated `Future Update Log` before opening/updating a PR. Do not remove earlier caveats unless committed verification evidence supersedes them.

---

## 6. Licensing & Third-Party Dependencies

SPLINTHER is licensed under the **Mozilla Public License 2.0 (`MPL-2.0`)**. By submitting a pull request, you agree that your contributions will be licensed under `MPL-2.0`.

To preserve frictionless academic and commercial adoption, **copyleft GPL/LGPL/AGPL dependencies are strictly prohibited** and automatically rejected by `cargo-deny` in CI. Only permissive (`MIT`, `Apache-2.0`, `BSD-*`, `ISC`, `Zlib`) and `MPL-2.0` dependencies are allowed.
