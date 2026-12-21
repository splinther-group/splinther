# Phase 2 Technical Specification: Thermal-Hydraulics, Multiphysics Coupling, & Adjoint MVP

> **Parent Document:** `superapp_master_plan.md`
> **Prerequisite:** `phase1_tech_spec.md` (Exit Gate passed, `v0.1.0` released)
> **Target Timeline:** Year 2 (Months 13–24)
> **Goal:** Deliver a converged, zero-file-I/O steady-state Neutronics $\leftrightarrow$ Thermal-Hydraulics coupled simulation of a prismatic HTGR (MHTGR-350 benchmark), alongside a deterministic multi-group diffusion/$SP_3$ + **Adjoint Sensitivity** engine laying the mathematical groundwork for AI topology optimization.

---

## 1. Phase 2 Exit Gate (Definition of Done)

Phase 2 is complete **only** when all of the following automated verification gates pass in Linux CI:
1. **Method of Manufactured Solutions (MMS) for PDE Solvers:**
   * `splinther-thermo` 3D solid heat conduction and 1D compressible channel flow demonstrate formal 2nd-order spatial convergence ($O(h^2)$) on refined meshes.
   * `splinther-neutronics` deterministic multi-group diffusion/$SP_3$ solver demonstrates formal 2nd-order convergence on a manufactured 3D heterogeneous source problem.
2. **Conservative Field Transfer Verification:** Energy conservation error between Monte Carlo power tallies and the Thermal-Hydraulics finite-volume mesh satisfies:
   $$\frac{\left|\int_{\Omega} q'''_{\text{neutronics}}\,dV - \int_{\Omega} q'''_{\text{thermo}}\,dV\right|}{\int_{\Omega} q'''_{\text{neutronics}}\,dV} < 10^{-12}$$
3. **Adjoint Identity & Sensitivity Verification:** The deterministic adjoint solver satisfies the bi-orthogonality / eigenvalue identity $|k_{\text{eff}}^{\text{fwd}} - k_{\text{eff}}^{\text{adj}}| < 10^{-8}$, and first-order perturbation theory sensitivity coefficients $\frac{\partial k_{\text{eff}}}{\partial \Sigma_x}$ match direct finite-difference perturbations within $1\%$.
4. **Coupled MHTGR-350 Benchmark (Zero Disk I/O):** `splinther-coupling` converges a coupled steady-state prismatic HTGR column/full-core model (OECD/NEA MHTGR-350 benchmark specification) with Picard + Anderson acceleration, achieving relative residuals $< 10^{-5}$ in both power density and temperature fields with zero intermediate files written between solvers.
5. **Standalone Modularity Preserved:** `splinther-thermo` compiles and runs standalone (e.g., driven by an analytical cosine power profile) without depending on `splinther-neutronics`.
6. **Quality & License Hygiene:** `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo doc --workspace --no-deps`, and `cargo deny check` (zero GPL/LGPL dependencies) all pass.

---

## 2. Workspace Expansion & Dependencies

### New & Updated Crates in Workspace
```text
splinther/
├── crates/
│   ├── splinther-core/         # (Updated) Sparse matrix traits, convergence norms, adjoint field tags
│   ├── splinther-geom/         # (Updated) Mesh-to-mesh BVH spatial index & conservative overlap integrator
│   ├── splinther-data/         # (Updated) Graphite thermal properties k(T), cp(T), radiative emissivity
│   ├── splinther-neutronics/   # (Updated) MGXS generator, Multi-Group Diffusion/SP3, Adjoint solver
│   ├── splinther-thermo/       # NEW: HTGR Conjugate Heat Transfer (3D FVM Solid + 1D Helium Channels + Radiation)
│   ├── splinther-coupling/     # NEW: Conservative Field Mapper, Picard + Anderson Acceleration, OTF Feedback
│   ├── splinther-py/           # (Updated) Coupled runner & zero-copy adjoint sensitivity NumPy exports
│   ├── splinther-gui/          # (Updated) v0.2: Side-by-side T/H + Flux + Adjoint Importance heatmaps & residual plots
│   └── splinther-cli/          # (Updated) `coupled-steady`, `adjoint`, `mgxs` subcommands
└── benchmarks/
    ├── mms_heat_conduction.toml
    ├── mms_mg_diffusion.toml
    └── mhtgr350_coupled_steady.toml
```

### Additional Workspace Dependencies (All MIT / Apache-2.0 / MPL-2.0)
*No new heavy external math libraries are needed*—Phase 2 builds directly on `faer` (sparse CSC/CSR matrices + LU/GMRES/BiCGSTAB linear algebra) and `rayon` from Phase 0.
```toml
[workspace.dependencies]
# Fast BVH spatial acceleration for conservative mesh-to-mesh intersection
bvh = "0.11" # MIT
```

---

## 3. Crate Specification: `splinther-thermo`

`splinther-thermo` depends **only** on `splinther-core`, `splinther-geom`, and `splinther-data`. It implements `splinther_core::PhysicsModule` and provides a Tier-1 HTGR thermal-hydraulics engine optimized for speed, stability, and differentiability.

### 3.1 3D Solid Graphite Heat Conduction (`src/solid_fvm.rs`)
Solves steady-state nonlinear heat conduction on unstructured `Hex8`/`Tet4` meshes via cell-centered Finite Volume Method (FVM):
$$-\nabla \cdot \left( k_{\text{eff}}(T) \nabla T \right) = q'''(\mathbf{x})$$
* **Nonlinear Material Properties (`splinther-data`):** Implement nuclear-grade graphite (IG-110 / H-451) temperature-dependent thermal conductivity $k(T)$ and homogenized compact effective conductivity (Maxwell-Eucken / Chiew-Glandt model accounting for TRISO packing fraction).
* **Non-Orthogonal Mesh Correction:** Include explicit skewness/over-relaxed gradient correction for arbitrary unstructured meshes so AI-morphed coolant channel geometries preserve 2nd-order accuracy.
* **Linear Solver:** Assemble sparse matrix in `faer::sparse` and solve via preconditioned BiCGSTAB/CG with Picard linearization for $k(T)$.

### 3.2 1D Compressible Helium Coolant Channels (`src/channel_1d.rs`)
Models the network of parallel axial helium cooling channels and bypass gaps in a prismatic HTGR block:
* **Conservation Equations:** 1D steady mass, momentum (pressure drop + gravitational head + friction), and enthalpy conservation coupled to `HeliumEos` ($\rho(P,T)$, $c_p(P,T)$, $\mu(T)$, $k_f(T)$):
  $$\frac{d(\dot{m} h)}{dz} = P_w h_{\text{conv}} \left(T_{\text{wall}}(z) - T_{\text{bulk}}(z)\right), \qquad \frac{dP}{dz} = -\frac{f}{D_h}\frac{G^2}{2\rho} - \rho g - \frac{d}{dz}\left(\frac{G^2}{\rho}\right)$$
* **Heat Transfer & Friction Correlations:**
  * Laminar ($Re < 2300$): Constant Nusselt ($Nu = 3.66$ or $4.36$) and Hagen-Poiseuille $f = 64/Re$.
  * Turbulent ($Re \ge 4000$): **Gnielinski** correlation for $Nu$ and **Churchill/Colebrook** friction factor $f$, with smooth cubic-Hermite blending in the transition regime ($2300 \le Re \le 4000$) to ensure smooth derivatives for optimization.
* **Flow Split Solver:** Enforces equal total pressure drop ($\Delta P_{\text{inlet}\rightarrow\text{outlet}}$) across parallel coolant channels by iteratively adjusting channel mass flow rates $\dot{m}_j$ subject to $\sum_j \dot{m}_j = \dot{m}_{\text{total}}$.

### 3.3 Radiative Heat Transfer & Porous-Media Mode (`src/radiation.rs`, `src/porous.rs`)
* **Surface-to-Surface Radiation:** View-factor / gray-body net radiation exchange across helium gaps, control rod channels, and the outer reactor vessel boundary:
  $$q''_{\text{rad}, i \to j} = \frac{\sigma_{\text{SB}} \left(T_i^4 - T_j^4\right)}{\frac{1 - \varepsilon_i}{\varepsilon_i} + \frac{1}{F_{ij}} + \frac{1 - \varepsilon_j}{\varepsilon_j} \frac{A_i}{A_j}}$$
  Linearized via $T_i^4 - T_j^4 = (T_i^2 + T_j^2)(T_i + T_j)(T_i - T_j)$ for unconditional stability.
* **Porous-Media Core Option:** For full-core conceptual sweeps (MHTGR-350), supports a homogenized porous-media dual-temperature formulation ($T_{\text{solid}}$ and $T_{\text{fluid}}$ coupled via volumetric interstitial heat transfer coefficient $h_{sf} a_v$) so a full core solves in seconds on a laptop.

### 3.4 Conjugate Coupling & Discrete Thermal Adjoint (`src/adjoint.rs`)
* **Conjugate Boundary Iteration:** Exchanges wall heat flux $q''_w$ and wall temperature $T_w$ between the 3D solid FVM solver and 1D channel solver via Robin boundary conditions until interface energy balance converges to $< 10^{-8}$.
* **Thermal Adjoint Hook:** Given an objective functional $J(T)$ (e.g., smooth p-norm approximation of Peak Fuel Temperature $J = \left(\sum_i T_i^p V_i\right)^{1/p}$), solves the transposed linear system:
  $$\left(\frac{\partial \mathbf{R}_{\text{TH}}}{\partial \mathbf{T}}\right)^T \boldsymbol{\lambda}_T = -\frac{\partial J}{\partial \mathbf{T}}$$
  yielding exact sensitivities of peak temperature with respect to local power density $q'''_i$ and conductivity $k_i$ in a single sparse linear solve.

---

## 4. Crate Specification: `splinther-neutronics` (Phase 2 Extensions)

While Monte Carlo (Phase 1) provides gold-standard accuracy, deterministic multi-group solvers are essential for rapid coupled design iterations and exact full-core adjoint sensitivity maps.

### 4.1 Automated Multi-Group Cross-Section (MGXS) Generator (`src/mgxs.rs`)
Uses the existing Phase 1 Monte Carlo engine to tally flux-weighted $G$-group macroscopic cross-sections ($\Sigma_{t,g}$, $\Sigma_{tr,g}$, $\Sigma_{a,g}$, $\nu\Sigma_{f,g}$, $\chi_g$, and scattering matrix $\Sigma_{s,g'\to g}$) parameterized across a table of `(fuel_temp, moderator_temp, helium_density)` states—eliminating external cross-section generation scripts.

### 4.2 Deterministic Multi-Group Diffusion & $SP_3$ Solver (`src/deterministic.rs`)
Solves the 3D multi-group neutron diffusion (and optional Simplified $P_3$ for high-leakage/reflector accuracy in HTGRs) eigenvalue problem on `splinther-geom` unstructured meshes:
$$-\nabla \cdot \left(D_g \nabla \phi_g\right) + \Sigma_{r,g} \phi_g - \sum_{g' \neq g} \Sigma_{s,g' \to g} \phi_{g'} = \frac{\chi_g}{k_{\text{eff}}} \sum_{g'=1}^G \nu \Sigma_{f,g'} \phi_{g'}$$
* **Compact Matrix Form:** $\mathbf{L}\boldsymbol{\phi} = \frac{1}{k_{\text{eff}}} \mathbf{F}\boldsymbol{\phi}$.
* **Eigenvalue Acceleration:** Power iteration accelerated with Wielandt shift or Implicitly Restarted Arnoldi (via `faer`), with inner group solves using preconditioned GMRES/BiCGSTAB.
* **Temperature Feedback:** Interpolates multi-group cross-sections locally per mesh cell directly from `FieldRegistry`'s `fuel_temp` and `moderator_temp` fields.

### 4.3 Deterministic Adjoint Solver & Sensitivity Engine (`src/adjoint.rs`)
To power future topology optimization, `splinther-neutronics` solves the discrete transposed (adjoint) eigenvalue problem:
$$\mathbf{L}^T \boldsymbol{\phi}^\dagger = \frac{1}{k_{\text{eff}}} \mathbf{F}^T \boldsymbol{\phi}^\dagger$$
* **Adjoint Importance Field:** Exports `adjoint_flux_g*` to `FieldRegistry` (visualizable in `splinther-gui` to show where neutrons are most valuable in the core).
* **First-Order Perturbation Theory (GPT) Sensitivity Map:** Computes exact reactivity sensitivity to any local cross-section or material density perturbation $\delta \alpha_i$ in mesh cell $i$ in $O(1)$ solves:
  $$S_{k,\alpha_i} = \frac{\alpha_i}{k_{\text{eff}}} \frac{\partial k_{\text{eff}}}{\partial \alpha_i} = \frac{\left\langle \boldsymbol{\phi}^\dagger, \left(\frac{1}{k_{\text{eff}}} \frac{\partial \mathbf{F}}{\partial \alpha_i} - \frac{\partial \mathbf{L}}{\partial \alpha_i}\right) \boldsymbol{\phi} \right\rangle}{\left\langle \boldsymbol{\phi}^\dagger, \frac{1}{k_{\text{eff}}} \mathbf{F} \boldsymbol{\phi} \right\rangle}$$
  This immediately tells an engineer (or Phase 5 AI optimizer) how moving graphite, fuel, or coolant in every single cell affects $k_{\text{eff}}$.

---

## 5. Crate Specification: `splinther-coupling`

`splinther-coupling` is the defining integration layer of the superapp. It depends on `splinther-core` and `splinther-geom`, and orchestrates any combination of `Box<dyn PhysicsModule>` instances entirely in memory.

### 5.1 Conservative Mesh-to-Mesh Field Transfer (`src/transfer.rs`)
Neutronics and Thermal-Hydraulics rarely share identical grids (e.g., coarse CSG/tally regions vs. fine FVM thermal cells).
* **Overlap Matrix Construction:** Uses a BVH spatial index (`splinther-geom`) to compute exact or high-order quadrature volume overlaps $V_{ij} = \text{Vol}(\Omega^{\text{src}}_i \cap \Omega^{\text{tgt}}_j)$ once at initialization, storing a sparse projection matrix $\mathbf{P}$.
* **Strict Conservation Modes:**
  * **Extensive / Density Quantities (`power_density` $q'''$):** Volume-weighted conservative projection guaranteeing $\sum_j q'''_{\text{tgt},j} V_j = \sum_i q'''_{\text{src},i} V_i$ to machine precision ($< 10^{-12}$).
  * **Intensive Quantities (`fuel_temp`, `coolant_density`):** Volume-weighted averaging (or power-weighted effective Doppler temperature $T_{\text{eff}}$ for fuel compacts).

### 5.2 Steady-State Nonlinear Coupling Orchestrator (`src/steady.rs`)
Manages the coupled fixed-point loop $\mathbf{x}^{(k+1)} = G(\mathbf{x}^{(k)})$ where $\mathbf{x} = [q''', T_{\text{fuel}}, T_{\text{mod}}, \rho_{\text{He}}]^T$:
* **Picard Iteration with Under-Relaxation:** Configurable damping $\mathbf{x}^{(k+1)} = (1 - \omega)\mathbf{x}^{(k)} + \omega G(\mathbf{x}^{(k)})$.
* **Anderson Acceleration (AA):** Stores the last $m$ residual histories ($m \approx 3\text{--}8$) and solves a tiny $m \times m$ least-squares problem via `faer` QR decomposition to accelerate deterministic Neutronics $\leftrightarrow$ T/H convergence by $3\text{--}5\times$.
* **Stochastic Damping (MC-Coupled Mode):** When coupled to Monte Carlo neutronics, supports **Robbins-Monro** relaxation ($\omega_k = \frac{1}{k + 1}$) to suppress stochastic tally noise amplification in the thermal solver.
* **In-Memory Feedback:** Updates `splinther-neutronics` material temperatures and densities directly in RAM via `FieldRegistry`—zero XML/TOML rewriting and zero disk I/O between iterations.

---

## 6. Ecosystem Extensions: `splinther-py` & `splinther-gui` v0.2

### 6.1 Python Bindings (`splinther-py`)
Expose coupled solves and adjoint sensitivity vectors directly to Python/NumPy so researchers can prototype gradient-based design scripts immediately:
```python
import splinther as ae

sim = ae.CoupledSimulation.from_toml("benchmarks/mhtgr350_coupled_steady.toml")
res = sim.run_steady()

print(f"Converged k_eff = {res.keff:.5f}, Peak Fuel T = {res.peak_fuel_temp_k:.1f} K")

# Zero-copy NumPy arrays for ML / optimization prototyping
power = res.field("power_density")
temp = res.field("solid_temp")
dk_dmat = res.adjoint_sensitivity("fuel_density")  # d(k_eff)/d(rho_fuel) per cell
```

### 6.2 Native Linux GUI (`splinther-gui` v0.2)
* **Multi-Field 3D Viewport:** Split-screen or toggleable overlays for `power_density`, `solid_temp`, `coolant_temp`, and `adjoint_flux` on the same 3D core mesh.
* **Coupled Convergence Monitor:** Real-time `egui_plot` log-scale chart tracking Picard/Anderson residuals ($\| \Delta q''' \|_2$, $\| \Delta T \|_\infty$) and $k_{\text{eff}}$ across coupling iterations.

---

## 7. Expanded TOML Schema (`benchmarks/mhtgr350_coupled_steady.toml`)

```toml
[simulation]
name = "mhtgr350_coupled_steady"
mode = "coupled_steady"
nuclear_data_dir = "/opt/nuclear_data/endfb-viii.0-hdf5"
seed = 42

[neutronics]
solver = "mg_diffusion" # Options: "monte_carlo", "mg_diffusion", "mg_sp3"
groups = 8
compute_adjoint = true
thermal_power_watts = 350.0e6
mgxs_library = "data/mhtgr350_mgxs.h5" # Auto-generated via `splinther-cli mgxs`

[thermo]
mode = "conjugate_block" # Options: "conjugate_block", "porous_core"
coolant_eos = "helium"
inlet_temp_k = 532.15
inlet_pressure_mpa = 6.39
total_mass_flow_kg_s = 157.1
enable_radiation = true
compute_thermal_adjoint = true

[coupling]
algorithm = "anderson" # Options: "picard", "anderson", "robbins_monro"
anderson_depth = 5
relaxation = 0.7
max_iterations = 50
power_tol = 1e-5
temp_tol_k = 0.05
field_transfer = "conservative_overlap"
```

---

## 8. Agentic Execution Breakdown (Ordered Tasks)

Execute tasks **strictly in order**, maintaining atomic PRs and passing all verification tests before advancing.

| Task ID | Crate(s) | Deliverable | Mandatory Verification Test |
| :--- | :--- | :--- | :--- |
| **P2.1** | `splinther-data`, `splinther-thermo` | Add graphite thermal properties $k(T)$, $c_p(T)$ and implement 3D nonlinear FVM solid heat conduction solver (`solid_fvm.rs`). | **MMS Test:** Verify 2nd-order convergence $O(h^2)$ on a 3D cube with $T_{\text{exact}} = \sin(\pi x)\sin(\pi y)\sin(\pi z)$ and nonlinear $k(T) = k_0(1 + \alpha T)$. |
| **P2.2** | `splinther-thermo` | Implement 1D compressible Helium channel solver (`channel_1d.rs`), Gnielinski/Churchill correlations, parallel flow-split, and surface radiation (`radiation.rs`). | Verify single-channel analytical outlet temperature ($T_{\text{out}} = T_{\text{in}} + \frac{Q}{\dot{m}c_p}$) and parallel flow-split pressure equality to $< 10^{-10}$. |
| **P2.3** | `splinther-thermo` | Wire conjugate solid-fluid coupling, porous-media core mode, `PhysicsModule` trait, and discrete thermal adjoint solver (`adjoint.rs`). | Verify thermal adjoint gradient $\frac{\partial J}{\partial q'''_i}$ against central finite differences across 20 random cells to $< 10^{-6}$ relative error. |
| **P2.4** | `splinther-neutronics` | Implement automated Monte Carlo MGXS tally generator (`mgxs.rs`) and 3D Multi-Group Diffusion / $SP_3$ deterministic solver (`deterministic.rs`). | **MMS & Analytical Test:** Verify 2nd-order convergence on 2-group 3D heterogeneous MMS problem; match analytical 2-group bare slab $k_{\text{eff}}$ to $< 10^{-6}$. |
| **P2.5** | `splinther-neutronics` | Implement deterministic Adjoint Flux solver ($\mathbf{L}^T \boldsymbol{\phi}^\dagger = \frac{1}{k}\mathbf{F}^T \boldsymbol{\phi}^\dagger$) and GPT sensitivity calculator (`adjoint.rs`). | Verify $|k_{\text{eff}}^{\text{fwd}} - k_{\text{eff}}^{\text{adj}}| < 10^{-8}$ and GPT sensitivities $\frac{\partial k}{\partial \Sigma_a}, \frac{\partial k}{\partial \nu\Sigma_f}$ within $1\%$ of direct perturbations. |
| **P2.6** | `splinther-geom`, `splinther-coupling` | Implement BVH-accelerated conservative mesh-to-mesh overlap projection (`transfer.rs`). | Map an arbitrary 3D power field between two non-conforming rotated meshes; verify total integrated power conservation error $< 10^{-12}$. |
| **P2.7** | `splinther-coupling`, `splinther-cli` | Implement Picard, Anderson Acceleration, and Robbins-Monro steady-state orchestrator (`steady.rs`) with in-memory `FieldRegistry` feedback. | **MHTGR-350 Coupled Benchmark:** Converge deterministic and MC-coupled steady-state HTGR column/core runs; verify Anderson converges in $< 50\%$ the iterations of raw Picard. |
| **P2.8** | `splinther-py`, `splinther-gui` | Expose coupled runner and adjoint sensitivity views in `splinther-py`; upgrade `splinther-gui` to v0.2 with multi-field overlays and live residual plots. | `pytest` verification of zero-copy sensitivity arrays; headless GUI test verifying multi-field rendering and residual telemetry updates. |

---

## 9. Key Risks & Guardrails for Phase 2

* **MC-Coupled Noise Oscillations:** Passing noisy Monte Carlo tallies into a sensitive thermal solver can stall Picard convergence. *Guardrail:* Support both **deterministic MG diffusion** (noise-free, fast Anderson acceleration) and **MC-coupled mode** (using Robbins-Monro damping + adaptive batch growth, where early coupling iterations use fewer particles and later iterations ramp up particle count).
* **Sparse Linear Solver Stagnation on Anisotropic HTGR Meshes:** Prismatic HTGR blocks are tall and slender ($z \gg r$), creating high-aspect-ratio cells that ill-condition naive iterative solvers. *Guardrail:* Implement an algebraic ILU(0) or block-Jacobi preconditioner over `faer` sparse matrices from the start, and include a high-aspect-ratio ($1:50$) mesh convergence test in Task P2.1.
* **Cross-Section Interpolation Out-of-Bounds:** During early unconverged Picard iterations, intermediate temperatures can momentarily overshoot the MGXS table bounds. *Guardrail:* Clamp or smoothly extrapolate MGXS lookups with an explicit `tracing::warn!` during intermediate iterations, and fail hard only if the *final converged* state lies outside the tabulated temperature range.