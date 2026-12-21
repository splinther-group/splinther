# Phase 5 Technical Specification: AI/ML Generative Design Studio & Multi-Reactor Expansion

> **Parent Document:** `superapp_master_plan.md`
> **Prerequisite:** `phase4_tech_spec.md` (Exit Gate passed, `v0.4.0` released)
> **Target Timeline:** Year 5 (Months 49–60)
> **Goal:** Deliver the `v1.0.0` flagship release featuring `splinther-opt`—a Czinger-style AI/ML and coupled-adjoint topology optimization studio with zero-copy PyTorch/JAX differentiable physics layers—and prove the reactor-agnostic architecture by expanding to Pebble-Bed HTGRs, Molten Salt Reactors (MSRs), and Sodium Fast Reactors (SFRs).

---

## 1. Phase 5 Exit Gate (Definition of Done — `v1.0.0`)

Phase 5 is complete **only** when all of the following automated verification, generative design, and multi-reactor benchmarks pass in Linux CI:
1. **Coupled Multiphysics Adjoint Verification:** Total design sensitivities $\frac{dJ}{d\boldsymbol{\theta}}$ computed by the coupled block-adjoint solver (Neutronics $\leftrightarrow$ Thermal-Hydraulics $\leftrightarrow$ Structural Mechanics) match central finite-difference perturbations of the full coupled forward solve to $< 10^{-5}$ relative error across 20 random design variables.
2. **Generative Reactor Discovery Benchmark ("Czinger 21C" Milestone):** `splinther-opt` executes an automated topology optimization of a prismatic HTGR fuel-and-coolant block (optimizing non-intuitive cooling channel and fuel-density/SDF layouts) that:
   * Reduces Peak Fuel Temperature by $\ge 50\text{ K}$ (or increases power density by $\ge 15\%$) relative to a uniform circular-channel baseline while strictly satisfying criticality ($k_{\text{eff}} \ge k_{\min}$), pressure-drop ($\Delta P \le \Delta P_{\max}$), peak graphite stress, and minimum manufacturable feature-size constraints.
   * **Independent High-Fidelity Verification:** Exports the converged SDF/mesh geometry and passes an automated, un-approximated verification run using GPU continuous-energy Monte Carlo (`splinther-neutronics`) + 3D conjugate T/H (`splinther-thermo`), confirming the performance gain holds within $2\sigma$.
3. **Differentiable PyTorch/JAX Bridge:** `splinther-py` exposes zero-copy DLPack tensors and a custom differentiable physics layer (`torch.autograd.Function` / `jax.custom_vjp`) that passes `torch.autograd.gradcheck` against the Rust coupled adjoint engine.
4. **Multi-Reactor Expansion Benchmarks:**
   * **Pebble-Bed HTGR:** Reproduces equilibrium core $k_{\text{eff}}$ and axial temperature profile on a PBMR-400 benchmark within $\pm 150\text{ pcm}$ and $15\text{ K}$ of published NEA reference values.
   * **Molten Salt Reactor (MSR):** Reproduces flowing-fuel delayed neutron precursor drift ($\Delta \rho_{\text{drift}}$ vs. salt velocity) on the MSRE / CNRS molten salt benchmark within $5\%$ of reference solutions.
   * **Sodium Fast Reactor (SFR):** Reproduces negative radial core-flowering reactivity feedback ($\frac{\partial \rho}{\partial T_{\text{grid}}}$) via coupled `splinther-mechanics` $\to$ `splinther-geom` $\to$ `splinther-neutronics` deformation on an ABTR/EBR-II style hex assembly.
5. **Quality, Packaging, & `v1.0.0` Release Hygiene:** Full workspace passes `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo doc --workspace --no-deps`, `cargo deny check` (zero GPL/LGPL dependencies), and publishes modular `crates.io` crates, Linux `AppImage`/`deb`, and `PyPI` wheels.

---

## 2. Workspace Expansion & Dependencies

### New & Updated Crates in Workspace
```text
splinther/
├── crates/
│   ├── splinther-core/         # (Updated) Differentiable objective/constraint traits, DLPack FFI struct
│   ├── splinther-geom/         # (Updated) Level-set SDF morphing, Marching Cubes STL/OBJ export, Pebble bed packer
│   ├── splinther-data/         # (Updated) FLiBe/NaCl Molten Salt EOS, Liquid Sodium EOS, metallic U-Pu-Zr fuel data
│   ├── splinther-neutronics/   # (Updated) Flowing-fuel precursor advection, Pebble recirculation equilibrium solver
│   ├── splinther-thermo/       # (Updated) Liquid-metal Nusselt correlations (Schad/Subbotin), ZBS pebble conductivity
│   ├── splinther-fuel/         # (Updated) Cylindrical metallic/oxide pin FuelElementModel, MSR xenon stripping
│   ├── splinther-mechanics/    # (Updated) Hex-duct bowing & core-flowering contact stiffness model
│   ├── splinther-coupling/     # (Updated) Coupled block-adjoint linear solver across all active modules
│   ├── splinther-opt/          # NEW: Topology optimization (SIMP/SDF), MMA/L-BFGS-B, Manufacturability filters, ROMs
│   ├── splinther-py/           # (Updated) Zero-copy DLPack + PyTorch/JAX differentiable layer + Surrogate hooks
│   ├── splinther-gui/          # (Updated) v1.0: Live Generative Design Studio, Pareto explorer, 3D STL export
│   └── splinther-cli/          # (Updated) `optimize`, `verify-design`, `export-cad` subcommands
└── benchmarks/
    ├── htgr_generative_topo_opt.toml
    ├── pbmr400_equilibrium.toml
    ├── msr_precursor_drift.toml
    └── sfr_core_flowering.toml
```

### Additional Workspace Dependencies (All MIT / Apache-2.0 / MPL-2.0)
```toml
[workspace.dependencies]
# Pure-Rust numerical optimization primitives (L-BFGS, line search)
argmin = "0.10"              # MIT / Apache-2.0
argmin-math = "0.4"          # MIT / Apache-2.0

# Watertight STL/mesh export for additive manufacturing / external CAD
stl_io = "0.8"               # MIT / Apache-2.0
```

---

## 3. Crate Specification: `splinther-opt` (AI & Adjoint Topology Optimization Engine)

`splinther-opt` depends on `splinther-core`, `splinther-geom`, and `splinther-coupling`. It transforms the superapp from an analysis simulator into a **generative reactor design engine**.

### 3.1 Dual Design Parameterization (`src/param.rs`)
Supports both free-form voxel topology optimization and smooth CAD-ready implicit geometry optimization:
1. **Density-Based Topology Optimization (SIMP + Projection):**
   * Assigns continuous material design variables $\theta_e \in [0, 1]$ per cell (e.g., interpolating between graphite/fuel and helium coolant, or fuel enrichment / burnable poison loading).
   * Applies a **Helmholtz PDE Density Filter** ($-r_{\min}^2 \nabla^2 \tilde{\theta} + \tilde{\theta} = \theta$) followed by a **Smooth Heaviside Projection** ($\bar{\theta} = \frac{\tanh(\beta\eta) + \tanh(\beta(\tilde{\theta}-\eta))}{\tanh(\beta\eta) + \tanh(\beta(1-\eta))}$) with continuation on $\beta$ to eliminate gray-scale artifacts and enforce a strict minimum wall/channel thickness $r_{\min}$.
2. **Parametric & Level-Set SDF Optimization (`splinther-geom`):**
   * Optimizes control parameters $\boldsymbol{\theta}$ of `SdfNode` trees (e.g., B-spline cooling channel paths, variable-radius helical channels, radial reflector zoning) using exact analytical shape derivatives $\frac{\partial \phi}{\partial \boldsymbol{\theta}}$ built in Phase 0.

### 3.2 Coupled Multiphysics Block-Adjoint Solver (`src/coupled_adjoint.rs`)
Optimizing a nuclear reactor requires gradients that account for **all cross-physics feedbacks** (e.g., widening a coolant channel lowers temperature, which alters Doppler broadening, which shifts the power profile).

Let $\mathbf{u} = [\boldsymbol{\phi}, \mathbf{T}, \mathbf{d}]^T$ be the converged coupled state vector solving $\mathbf{R}(\mathbf{u}, \boldsymbol{\theta}) = \mathbf{0}$. Rather than differentiating through the forward Picard iterations, `splinther-opt` solves the **coupled discrete adjoint system** once per objective/constraint functional $J(\mathbf{u}, \boldsymbol{\theta})$:
$$\begin{bmatrix}
\frac{\partial \mathbf{R}_N}{\partial \boldsymbol{\phi}} & \frac{\partial \mathbf{R}_N}{\partial \mathbf{T}} & \frac{\partial \mathbf{R}_N}{\partial \mathbf{d}} \\
\frac{\partial \mathbf{R}_{TH}}{\partial \boldsymbol{\phi}} & \frac{\partial \mathbf{R}_{TH}}{\partial \mathbf{T}} & \frac{\partial \mathbf{R}_{TH}}{\partial \mathbf{d}} \\
\frac{\partial \mathbf{R}_M}{\partial \boldsymbol{\phi}} & \frac{\partial \mathbf{R}_M}{\partial \mathbf{T}} & \frac{\partial \mathbf{R}_M}{\partial \mathbf{d}}
\end{bmatrix}^T
\begin{bmatrix}
\boldsymbol{\lambda}_N \\
\boldsymbol{\lambda}_{TH} \\
\boldsymbol{\lambda}_M
\end{bmatrix}
= -\begin{bmatrix}
\left(\frac{\partial J}{\partial \boldsymbol{\phi}}\right)^T \\
\left(\frac{\partial J}{\partial \mathbf{T}}\right)^T \\
\left(\frac{\partial J}{\partial \mathbf{d}}\right)^T
\end{bmatrix}$$
* Solved via **Block-Gauss-Seidel / GMRES** reusing the individual Phase 2 & Phase 3 module adjoint solvers (`splinther-neutronics`, `splinther-thermo`, `splinther-mechanics`).
* Evaluates the exact total gradient across $10^5\text{--}10^7$ design variables in $O(1)$ solves:
  $$\frac{dJ}{d\boldsymbol{\theta}} = \frac{\partial J}{\partial \boldsymbol{\theta}} + \boldsymbol{\lambda}^T \frac{\partial \mathbf{R}}{\partial \boldsymbol{\theta}}$$

### 3.3 Optimization Solvers & Manufacturability Constraints (`src/optimizers.rs`, `src/constraints.rs`)
* **Method of Moving Asymptotes (MMA):** Pure-Rust implementation of Svanberg's MMA (the gold standard for high-dimensional constrained topology optimization with thousands of variables and multiple inequality constraints).
* **Bound-Constrained L-BFGS-B:** Available via `argmin` for smooth parametric SDF and fuel-loading optimization.
* **Nuclear & Additive-Manufacturing Constraints:**
  * **Criticality Floor:** $k_{\text{eff}}(\boldsymbol{\theta}) \ge k_{\text{target}}$ (with margin for burnup swing).
  * **Thermal-Hydraulic Limits:** Smooth Kreisselmeier-Steinhauser (KS) / $p$-norm aggregation of Peak Fuel Temperature $T_{\max} \le T_{\text{limit}}$ and Pumping Power / Pressure Drop $\Delta P \le \Delta P_{\max}$.
  * **Structural Integrity:** $p$-norm peak graphite tensile stress $\sigma_{1,\max} \le \sigma_{\text{allow}}$.
  * **Additive Manufacturing (3D-Printed SiC/Alloy) Overhang Filter:** Optional directional projection filter preventing unsupported $>45^\circ$ overhangs and trapped internal voids so AI-discovered cores can actually be fabricated.

### 3.4 Automated High-Fidelity Verification Gate (`src/verify.rs`)
Gradient-based topology optimization runs on fast deterministic solvers (Multi-group Diffusion/$SP_3$ + Porous/FVM T/H). To prevent the optimizer from exploiting coarse-mesh or diffusion-theory blind spots:
1. Extracts the converged iso-surface ($\phi(\mathbf{x}) = 0$ or $\bar{\theta} = 0.5$) via Marching Cubes into a watertight `SpatialWorld` mesh/SDF and optional `.stl` CAD file.
2. Automatically invokes GPU continuous-energy Monte Carlo (`splinther-neutronics`) + full conjugate 3D T/H (`splinther-thermo`) on the extracted geometry.
3. Flags any discrepancy exceeding user tolerances (e.g., $\vert k_{\text{eff}}^{\text{MC}} - k_{\text{eff}}^{\text{det}} \vert > 300\text{ pcm}$) and optionally triggers a **Multi-Fidelity Trust-Region Update** (re-tallying MGXS on the new geometry and resuming optimization).

---

## 4. Zero-Copy ML & Differentiable Surrogate Bridge (`splinther-py`)

To let users combine `splinther`'s exact physics with modern deep learning (Graph Neural Networks, Fourier Neural Operators, Diffusion Models, or Reinforcement Learning):
* **Zero-Copy DLPack Protocol:** Exposes Rust `FieldData` and GPU `wgpu`/`CUDA` buffers via the Python **DLPack** standard (`__dlpack__`, `__dlpack_device__`) so PyTorch and JAX read/write simulation fields directly in RAM/VRAM with zero copies.
* **Custom Differentiable Physics Layer:** Ships a ready-to-use `splinther.torch.DifferentiableReactor` (`torch.autograd.Function`) and `splinther.jax.differentiable_reactor` (`jax.custom_vjp`):
  ```python
  import torch
  import splinther.torch as aet

  # Wrap the Rust coupled solver as a native PyTorch differentiable layer
  reactor = aet.DifferentiableReactor("benchmarks/htgr_generative_topo_opt.toml")

  # Neural implicit field (SIREN / MLP) generating a 3D reactor core topology
  design_field = neural_generator(coords) # PyTorch tensor on GPU
  keff, peak_temp, stress, dP = reactor(design_field)

  loss = peak_temp + 1e4 * torch.relu(1.02 - keff) + 1e2 * torch.relu(dP - 5e4)
  loss.backward() # Invokes Rust coupled block-adjoint solver automatically!
  ```
* **Active-Learning Surrogate Trainer (`splinther-opt/src/rom.rs`):** Implements Proper Orthogonal Decomposition (POD) Reduced-Order Models natively in Rust (`faer` SVD) and HDF5 dataset streaming for training external GNN/FNO surrogates, with automatic high-fidelity fallback when surrogate epistemic uncertainty exceeds a threshold.

---

## 5. Multi-Reactor Expansion (Validating Reactor-Agnostic Traits)

To demonstrate that `splinther`'s trait architecture generalizes cleanly beyond prismatic HTGRs, Phase 5 adds three flagship advanced reactor modules without modifying `splinther-core` or `splinther-coupling`:

### 5.1 Pebble-Bed HTGR (`PBMR-400` / `HTR-PM`)
* **Geometry (`splinther-geom`):** Multi-scale stochastic pebble bed packer (Discrete Element Method / gravitational settling mock-up packing $10^5$ spherical pebbles with embedded TRISO lattices).
* **Neutronics (`splinther-neutronics`):** Multi-pass pebble recirculation equilibrium solver tracking burnup distributions across axial/radial flow streamlines.
* **Thermal-Hydraulics (`splinther-thermo`):** **Zehner-Bauer-Schlünder (ZBS)** effective pebble-bed thermal conductivity (combining solid conduction, contact conduction, and inter-pebble thermal radiation) + KTA pebble-bed pressure drop and Wakao Nusselt correlations.

### 5.2 Molten Salt Reactor (`MSRE` / `MSFR`)
* **Fluid Data (`splinther-data`):** Molten salt EOS library ($\text{FLiBe}$, $\text{FLiNaK}$, $\text{NaCl-UCl}_3$) for density, viscosity, thermal conductivity, and heat capacity.
* **Neutronics (`splinther-neutronics`):** Extends the 6-group delayed neutron precursor equation in deterministic kinetics with **fluid advection and turbulent diffusion**:
  $$\frac{\partial C_k}{\partial t} + \nabla \cdot (\mathbf{u} C_k) - \nabla \cdot (D_t \nabla C_k) = \beta_k \sum_{g'} \nu \Sigma_{f,g'} \phi_{g'} - \lambda_k C_k$$
  plus primary-loop recirculation delay boundary conditions (precursors decaying in the external heat exchanger).
* **Fuel Chemistry (`splinther-fuel`):** Liquid-fuel `FuelElementModel` modeling online helium-sparging $\text{Xe-135}$ gas stripping and redox potential tracking.

### 5.3 Sodium Fast Reactor (`ABTR` / `EBR-II`)
* **Fluid & Fuel Data (`splinther-data`):** Liquid Sodium EOS + metallic $\text{U-Pu-Zr}$ alloy thermal conductivity, swelling, and eutectic melting limits.
* **Thermal-Hydraulics (`splinther-thermo`):** Low-Prandtl-number liquid-metal convective heat transfer correlations (**Schad-Modified**, **Subbotin**, **Mikityuk**) and wire-wrapped hexagonal subchannel friction (**Cheng-Todreas**).
* **Fuel & Core Flowering (`splinther-fuel`, `splinther-mechanics`):** Implements a 1D cylindrical metallic fuel pin `FuelElementModel` (FCMI, fission gas plenum pressure) and couples thermal expansion of the lower core support grid plate + hex-duct radial bowing from `splinther-mechanics` $\to$ `splinther-geom` $\to$ `splinther-neutronics` to capture passive negative core-flowering reactivity feedback.

---

## 6. Ecosystem Extensions: `splinther-gui` v1.0 (Generative Design Studio)

Upgrades `splinther-gui` to a production `v1.0.0` interactive engineering workstation:
* **Live Topology Evolution Viewport:** Streams SDF iso-surfaces and material density fields from `splinther-opt` directly to `wgpu`, allowing engineers to watch cooling channels and fuel regions organically morph in 3D across optimization iterations.
* **Pareto Front & Trade-Off Explorer:** Interactive 2D/3D scatter plots (`Peak Fuel Temp` vs. `Pumping Power` vs. `Fuel Mass`) where clicking any Pareto point instantly loads its 3D geometry, flux, temperature, and stress fields.
* **One-Click CAD & Report Export:** Exports watertight `.stl` / `.obj` meshes for additive manufacturing / external CAD, alongside an automated Markdown/PDF verification summary comparing baseline vs. AI-optimized designs.

---

## 7. Expanded TOML Schema (`benchmarks/htgr_generative_topo_opt.toml`)

```toml
[simulation]
name = "htgr_czinger_block_topo_opt"
mode = "topology_optimization"
backend = "auto"

[optimization]
algorithm = "mma" # Options: "mma", "lbfgsb", "pytorch_external"
max_iterations = 150
parameterization = "simp_density" # Options: "simp_density", "sdf_parametric"
filter_radius_cm = 0.25 # Enforces minimum manufacturable wall/channel thickness
heaviside_beta_schedule = [1.0, 2.0, 4.0, 8.0, 16.0]
enforce_overhang_deg = 45.0

[optimization.objective]
type = "minimize_pnorm_fuel_temp"
p_norm = 12.0

[[optimization.constraints]]
type = "keff_min"
value = 1.05

[[optimization.constraints]]
type = "pressure_drop_max_pa"
value = 45000.0

[[optimization.constraints]]
type = "pnorm_graphite_stress_max_mpa"
value = 18.0
p_norm = 8.0

[optimization.verification]
run_final_mc_check = true
mc_particles_per_batch = 50000
mc_active_batches = 100
max_keff_discrepancy_pcm = 300.0
export_stl_path = "out/optimized_htgr_block.stl"
```

---

## 8. Agentic Execution Breakdown (Ordered Tasks)

Execute tasks **strictly in order**, maintaining atomic PRs and passing all verification tests before advancing.

| Task ID | Crate(s) | Deliverable | Mandatory Verification Test |
| :--- | :--- | :--- | :--- |
| **P5.1** | `splinther-opt`, `splinther-geom` | Implement SIMP density parameterization, Helmholtz PDE filter, Heaviside projection (`param.rs`), and SDF Marching Cubes `.stl` exporter. | Verify analytical chain-rule derivatives of Helmholtz filter + Heaviside projection against central finite differences to $< 10^{-7}$; verify exported `.stl` is watertight. |
| **P5.2** | `splinther-coupling`, `splinther-opt` | Implement coupled block-adjoint linear solver (`coupled_adjoint.rs`) assembling cross-physics Jacobian blocks across Neutronics, T/H, and Mechanics. | **Coupled Gradient Gate:** Verify total $\frac{dJ}{d\boldsymbol{\theta}}$ matches central finite differences of the full coupled forward solve to $< 10^{-5}$ across 20 random cells. |
| **P5.3** | `splinther-opt` | Implement pure-Rust MMA optimizer (`optimizers.rs`), nuclear/AM overhang constraints (`constraints.rs`), and automated GPU MC/T/H verification gate (`verify.rs`). | **Generative HTGR Milestone:** Run `htgr_generative_topo_opt.toml`; verify $\ge 50\text{ K}$ peak fuel temperature reduction over circular-channel baseline, all constraints met, and GPU MC verification within $2\sigma$. |
| **P5.4** | `splinther-py`, `splinther-opt` | Implement zero-copy DLPack protocol, `splinther.torch.DifferentiableReactor` / `splinther.jax` wrappers, and POD-ROM surrogate module (`rom.rs`). | Pass `torch.autograd.gradcheck` on a 3D differentiable HTGR unit cell; verify zero-copy VRAM/RAM tensor pointer identity via DLPack. |
| **P5.5** | `splinther-geom`, `splinther-neutronics`, `splinther-thermo` | Implement Pebble-Bed HTGR support: pebble packer, recirculation equilibrium burnup solver, and ZBS/KTA pebble-bed T/H correlations. | **PBMR-400 Benchmark:** Match published NEA reference equilibrium $k_{\text{eff}}$ within $\pm 150\text{ pcm}$ and peak fuel/coolant temperatures within $15\text{ K}$. |
| **P5.6** | `splinther-data`, `splinther-neutronics`, `splinther-fuel` | Implement Molten Salt Reactor support: FLiBe/NaCl EOS, flowing-fuel delayed neutron precursor advection, and online $\text{Xe-135}$ gas stripping. | **MSRE / CNRS Benchmark:** Verify precursor drift reactivity loss $\Delta \rho_{\text{drift}}$ vs. velocity within $5\%$ of published reference solutions; verify mass conservation of advected precursors. |
| **P5.7** | `splinther-data`, `splinther-thermo`, `splinther-fuel`, `splinther-mechanics` | Implement Sodium Fast Reactor support: Sodium EOS, Schad/Subbotin/Cheng-Todreas correlations, cylindrical metallic fuel pin, and hex-duct core flowering. | **SFR Core Flowering Benchmark:** Verify negative radial expansion reactivity coefficient $\frac{\partial \rho}{\partial T_{\text{grid}}}$ matches analytical perturbation theory within $5\%$ with zero inverted elements. |
| **P5.8** | `splinther-gui`, `splinther-cli`, Release | Upgrade `splinther-gui` to `v1.0.0` Generative Design Studio (live 3D morphing, Pareto explorer, STL/report export); finalize `v1.0.0` packaging (`crates.io`, `PyPI`, Linux `AppImage`). | Full workspace CI + GPU/MPI benchmark suite passes; headless GUI test verifies live topology mesh updates and `.stl` export; `cargo deny check` passes with zero GPL/LGPL violations. |

---

## 9. Key Risks & Guardrails for Phase 5

* **Optimizer Exploiting Coarse-Mesh or Diffusion Blind Spots ("Physics Hacking"):** A topology optimizer driven solely by multi-group diffusion can invent ultra-thin, jagged neutron-streaming channels where diffusion theory overpredicts $k_{\text{eff}}$ or underpredicts pressure drop. *Guardrail:* Enforce a strict Helmholtz minimum feature radius ($r_{\min} \ge 2 \times \text{cell size}$) and mandate the automated Phase 5.3 GPU Monte Carlo + conjugate T/H verification gate (with trust-region MGXS updates) before any generated design is accepted.
* **Discrete vs. Continuous Adjoint Mismatch:** If the coupled adjoint solver drops a cross-physics Jacobian term (e.g., ignoring $\frac{\partial \mathbf{R}_N}{\partial \mathbf{T}}$ Doppler feedback), MMA line searches will stall or oscillate. *Guardrail:* Make Task P5.2's finite-difference gradient check ($< 10^{-5}$ relative error) a hard CI gate before Task P5.3 begins.
* **Surrogate Model Extrapolation / Hallucination:** Neural surrogates (GNN/FNO) can confidently predict unphysical $k_{\text{eff}}$ or temperatures when an RL/Bayesian optimizer wanders into novel topologies outside the training distribution. *Guardrail:* Never accept a surrogate-only optimum; restrict ML surrogates to proposal generation / multi-fidelity warm-starting, and always evaluate final Pareto candidates with the exact Rust physics engine.
