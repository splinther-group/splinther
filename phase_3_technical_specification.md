# Phase 3 Technical Specification: Fuel Performance, Structural Mechanics, & Multi-Rate Transients

> **Parent Document:** `superapp_master_plan.md`
> **Prerequisite:** `phase2_tech_spec.md` (Exit Gate passed, `v0.2.0` released)
> **Target Timeline:** Year 3 (Months 25–36)
> **Goal:** Deliver multiscale TRISO fuel performance (`splinther-fuel`), 3D nuclear graphite thermo-mechanics and irradiation deformation (`splinther-mechanics`), and a multi-rate transient orchestrator (`splinther-coupling`) capable of simulating a full 72-hour HTGR Depressurized Loss of Forced Cooling (DLOFC) passive safety transient end-to-end in memory.

---

## 1. Phase 3 Exit Gate (Definition of Done)

Phase 3 is complete **only** when all of the following automated verification gates pass in Linux CI:
1. **Analytical & MMS Verification of New Solvers:**
   * `splinther-fuel`: 1D spherical multi-layer thermo-elasticity reproduces the analytical Lamé thick-walled spherical shell stress distribution to $< 10^{-6}$ relative error; 1D spherical Fickian fission-product diffusion matches the analytical eigenfunction series solution to $< 10^{-5}$.
   * `splinther-mechanics`: 3D FEM linear thermo-elasticity demonstrates formal 2nd-order spatial convergence ($O(h^2)$) in the $L_2$ displacement norm under MMS, and reproduces the analytical Maxwell irradiation-creep stress relaxation curve to $< 10^{-6}$.
   * `splinther-neutronics` Kinetics: 6-group delayed-neutron spatial kinetics matches the analytical step-reactivity inhour equation (prompt jump + asymptotic period) to $< 10^{-4}$ relative error.
2. **Deforming Geometry Feedback Integrity:** Displacements $\mathbf{u}(\mathbf{x})$ from `splinther-mechanics` update `splinther-geom` mesh coordinates and cell volumes without producing any inverted elements ($\det \mathbf{J} > 0$ everywhere), and feed back into `splinther-neutronics` and `splinther-thermo` seamlessly.
3. **HTGR DLOFC Passive Safety Transient Benchmark:** `splinther-coupling` executes a 72-hour MHTGR-350 Depressurized Loss of Forced Cooling (DLOFC) transient (scram $\rightarrow$ depressurization $\rightarrow$ passive decay-heat conduction/radiation to RCCS) using multi-rate sub-cycling, tracking:
   * Peak Fuel Temperature (verifying passive turnaround below the $1600^\circ\text{C}$ / $1873\text{ K}$ TRISO safety limit),
   * TRISO SiC Weibull failure fraction and $\text{Cs-137}$ / $\text{Ag-110m}$ fractional release,
   * Peak graphite tensile stress and fast-fluence irradiation strain.
4. **Bit-Exact Checkpoint/Restart:** Pausing the DLOFC transient at $t = 12\text{ hr}$, serializing state to HDF5, and restarting produces bit-identical fields at $t = 72\text{ hr}$ compared to an uninterrupted run.
5. **Standalone Modularity Preserved:** `splinther-fuel` and `splinther-mechanics` compile and execute standalone (driven by prescribed temperature/fluence histories) without depending on `splinther-neutronics` or `splinther-thermo`.
6. **Quality & License Hygiene:** `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo doc --workspace --no-deps`, and `cargo deny check` (zero GPL/LGPL dependencies) all pass.

---

## 2. Workspace Expansion & Dependencies

### New & Updated Crates in Workspace
```text
splinther/
├── crates/
│   ├── splinther-core/         # (Updated) Transient clock, Checkpointable trait, time-series HDF5 writer
│   ├── splinther-geom/         # (Updated) Mesh coordinate deformation & Jacobian positivity verifier
│   ├── splinther-data/         # (Updated) TRISO layer properties, graphite irradiation laws, ANS-5.1 decay heat
│   ├── splinther-neutronics/   # (Updated) 6-group MG spatial kinetics, decay heat source, Xe-135 transient
│   ├── splinther-thermo/       # (Updated) Transient thermal inertia, depressurization, RCCS radiation BC
│   ├── splinther-fuel/         # NEW: Multiscale TRISO thermo-mechanics, Weibull failure, & FP diffusion
│   ├── splinther-mechanics/    # NEW: 3D FEM thermo-elasticity, graphite irradiation creep, & structural adjoint
│   ├── splinther-coupling/     # (Updated) Multi-rate sub-cycling transient orchestrator & adaptive dt controller
│   ├── splinther-py/           # (Updated) Transient runner & time-series NumPy array exports
│   ├── splinther-gui/          # (Updated) v0.3: Timeline scrubber, deformed 3D mesh view, DLOFC safety charts
│   └── splinther-cli/          # (Updated) `transient`, `fuel`, `mechanics` subcommands
└── benchmarks/
    ├── triso_lame_benchmark.toml
    ├── mms_3d_thermoelasticity.toml
    └── mhtgr350_dlofc_transient.toml
```

### Additional Workspace Dependencies (All MIT / Apache-2.0 / MPL-2.0)
*Zero new heavy dependencies are required*—both `splinther-fuel` and `splinther-mechanics` build directly on `faer`, `glam`, and `rayon`.
```toml
[workspace.dependencies]
# Pure-Rust special math functions (erf, erfc, gamma) for Weibull/diffusion analytical checks
libm = "0.2" # MIT / Apache-2.0
```

---

## 3. Crate Specification: `splinther-fuel`

`splinther-fuel` depends **only** on `splinther-core`, `splinther-geom`, and `splinther-data`. It implements `splinther_core::PhysicsModule` and models the multiscale jump from macroscopic core temperatures/power densities down to microscopic 5-layer TRISO particles.

### 3.1 Extensible Fuel Element Trait (`src/traits.rs`)
To ensure Phase 5 can add LWR/SFR cylindrical pins or MSR salt chemistry without rewriting `splinther-coupling`:
```rust
/// Abstraction for any fuel micro-structure evaluated at macroscopic core mesh cells.
pub trait FuelElementModel: Send + Sync {
    /// Advances local fuel thermo-mechanics and fission product inventory by `dt_sec`.
    fn advance_cell(
        &mut self,
        cell_idx: usize,
        dt_sec: f64,
        local_power_density: f64,
        local_temp_k: f64,
        fast_flux_n_cm2_s: f64,
    ) -> Result<FuelCellOutputs, FuelError>;
}
```

### 3.2 1D Spherical Multi-Layer TRISO Thermo-Mechanics (`src/triso_mech.rs`)
Solves coupled 1D spherical heat conduction and quasi-static mechanical equilibrium across the 5 concentric layers (UO$_2$/UCO Kernel, Porous Carbon Buffer, IPyC, SiC, OPyC):
$$\frac{d\sigma_r}{dr} + \frac{2}{r}(\sigma_r - \sigma_\theta) = 0, \qquad \varepsilon_r = \frac{du}{dr}, \qquad \varepsilon_\theta = \frac{u}{r}$$
* **Constitutive Strains:** Includes thermal expansion $\alpha(T)\Delta T$, kernel burnup swelling, anisotropic irradiation-induced PyC dimensional change ($\varepsilon^{\text{irr}}_r \neq \varepsilon^{\text{irr}}_\theta$), and irradiation-induced PyC creep ($\dot{\varepsilon}^{\text{cr}} \propto K_{\text{cr}} \sigma \dot{\Phi}$).
* **Buffer-IPyC Gap & Debonding:** Tracks radial gap formation as the porous buffer shrinks under fast neutron fluence, applying internal gas pressure directly to the inner IPyC surface once debonded.
* **Internal Gas Pressure (`src/gas_pressure.rs`):** Computes internal cavity pressure $P_{\text{int}}$ using the Redlich-Kwong real-gas equation of state for released fission gases ($\text{Xe}$, $\text{Kr}$) plus carbon monoxide ($\text{CO}$) production (Proksch / General Atomics correlation for $\text{UO}_2$/$\text{UCO}$ kernels).

### 3.3 Probabilistic SiC Fracture & Weibull Failure (`src/weibull.rs`)
Because silicon carbide (SiC) is a brittle ceramic, failure is governed by statistical flaw distributions rather than deterministic yield stress.
* **Weibull Stress-Volume Integral:** Evaluates survival probability for each representative particle state using maximum principal tensile stress $\sigma_1$:
  $$P_f = 1 - \exp\left( -\int_{V_{\text{SiC}}} \left(\frac{\max(\sigma_1(r), 0)}{\sigma_0}\right)^m \frac{dV}{V_0} \right)$$
* **Population Sampling:** Supports fast Gauss-Hermite quadrature or lightweight Monte Carlo sub-sampling over manufacturing tolerances (kernel diameter, buffer thickness, IPyC/SiC thickness) in each core cell to compute the aggregate `triso_failure_fraction` field.

### 3.4 Fission Product Diffusion & Release (`src/fp_diffusion.rs`)
Solves 1D transient spherical Fickian diffusion for key HTGR radiological source-term nuclides ($\text{Ag-110m}$, $\text{Cs-137}$, $\text{Sr-90}$, $\text{Kr-85}$):
$$\frac{\partial C_i}{\partial t} = \frac{1}{r^2}\frac{\partial}{\partial r}\left( r^2 D_i(T) \frac{\partial C_i}{\partial r} \right) - \lambda_i C_i + S_i(r, t)$$
* **Arrhenius Diffusivity:** Layer-specific diffusion coefficients $D_i(T) = D_{0,i} \exp(-Q_i / R T)$ with jump conditions for failed SiC layers (where failed particles bypass the SiC retention barrier).
* **Outputs to `FieldRegistry`:** Exports `triso_peak_kernel_temp`, `triso_sic_hoop_stress`, `triso_failure_fraction`, and `fp_release_rate_cs137` / `fp_release_rate_ag110m`.

---

## 4. Crate Specification: `splinther-mechanics`

`splinther-mechanics` depends **only** on `splinther-core`, `splinther-geom`, and `splinther-data`. It models 3D macroscopic structural stresses, irradiation distortion, and core deformation of nuclear graphite blocks and metallic core support structures.

### 4.1 3D Finite-Element Thermo-Elasticity & Creep (`src/fem_elastic.rs`)
Solves 3D quasi-static mechanical equilibrium on `Hex8` and `Tet4` meshes from `splinther-geom`:
$$\nabla \cdot \boldsymbol{\sigma} + \mathbf{b} = \mathbf{0}, \qquad \boldsymbol{\sigma} = \mathbb{C}(\Phi, T) : \left(\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}^{\text{th}} - \boldsymbol{\varepsilon}^{\text{irr}} - \boldsymbol{\varepsilon}^{\text{cr}}\right)$$
* **Element Formulation:** Standard 8-point Gauss quadrature for `Hex8` with **B-bar (selective reduced integration)** option to prevent volumetric shear locking on high-aspect-ratio prismatic blocks.
* **Linear Solver:** Assembles global symmetric positive-definite (SPD) stiffness matrix $\mathbf{K}$ in `faer::sparse` and solves via Preconditioned Conjugate Gradient (PCG) with Jacobi/ILU(0) preconditioning.

### 4.2 Nuclear Graphite Irradiation Constitutive Laws (`src/graphite_laws.rs`)
Nuclear graphite (e.g., IG-110, H-451, NBG-18) undergoes dramatic property evolution under fast neutron fluence $\Phi$ ($E > 0.18\text{ MeV}$):
* **Turnaround Dimensional Change:** Polynomial/spline model capturing initial irradiation shrinkage followed by volume turnaround and swelling $\varepsilon^{\text{irr}}(\Phi, T)$.
* **Irradiation Creep:** Implicit backward-Euler integration of primary + secondary linear irradiation creep $\dot{\boldsymbol{\varepsilon}}^{\text{cr}} = K_{\text{cr}}(T) \mathbf{M} \boldsymbol{\sigma} \dot{\Phi}$.
* **Property Degradation Feedback:** Computes irradiated Young's modulus $E(\Phi, T)$ and degraded graphite thermal conductivity $k_{\text{irr}}(\Phi, T)$, exporting `graphite_k_factor` back to `FieldRegistry` so `splinther-thermo` captures conductivity loss over fuel life.

### 4.3 Mesh Deformation & Structural Adjoint (`src/deform.rs`, `src/adjoint.rs`)
* **Geometry Feedback:** Exports nodal displacements `displacement_xyz` ($\mathbf{u}$) to `FieldRegistry`. `splinther-geom` applies $\mathbf{x}_{\text{new}} = \mathbf{x}_0 + \mathbf{u}$ and enforces $\det \mathbf{J} > 0$ on every element before neutronics or T/H reads the updated geometry.
* **Discrete Structural Adjoint Hook:** Given a smooth p-norm peak tensile stress objective $J(\mathbf{u}) = \left(\sum_e \max(\sigma_{1,e}, 0)^p V_e\right)^{1/p}$, solves the single linear adjoint system:
  $$\mathbf{K}^T \boldsymbol{\lambda}_u = -\frac{\partial J}{\partial \mathbf{u}}$$
  exposing stress sensitivities with respect to local material stiffness and geometry for Phase 5 topology optimization.

---

## 5. Transient Physics Extensions

### 5.1 `splinther-neutronics`: Spatial Kinetics & Decay Heat (`src/kinetics.rs`, `src/decay_heat.rs`)
* **Time-Dependent Multi-Group Kinetics:** Extends the Phase 2 deterministic diffusion/$SP_3$ solver to solve coupled neutron flux $\phi_g(\mathbf{x}, t)$ and 6-group delayed neutron precursors $C_k(\mathbf{x}, t)$:
  $$\frac{1}{v_g}\frac{\partial \phi_g}{\partial t} = \nabla \cdot (D_g \nabla \phi_g) - \Sigma_{r,g}\phi_g + \sum_{g'\neq g}\Sigma_{s,g'\to g}\phi_{g'} + (1-\beta)\chi_{p,g}\sum_{g'}\nu\Sigma_{f,g'}\phi_{g'} + \sum_{k=1}^6 \chi_{d,g,k}\lambda_k C_k$$
  $$\frac{\partial C_k}{\partial t} = \beta_k \sum_{g'}\nu\Sigma_{f,g'}\phi_{g'} - \lambda_k C_k$$
  Integrated via Implicit Backward Euler / BDF2 (unconditionally stable for stiff prompt-neutron time scales).
* **Control Rod Scram & Decay Heat:** Supports time-tabulated control rod insertion $\Sigma_{a,\text{rod}}(z, t)$ and switches smoothly to **ANSI/ANS-5.1** 23-group decay heat summation curves (plus $\text{I-135}/\text{Xe-135}$ transient ODEs) post-scram.

### 5.2 `splinther-thermo`: Thermal Inertia, Depressurization, & RCCS (`src/transient.rs`)
* **Transient Solid Conduction:** Adds thermal capacitance $\rho c_p(T) \frac{\partial T}{\partial t}$ to the 3D FVM solid solver via Implicit Backward Euler / Crank-Nicolson.
* **Depressurization & Natural Circulation:** Supports prescribed system pressure ramps $P(t)$ (e.g., $6.39\text{ MPa} \to 0.1\text{ MPa}$ over $60\text{ s}$) and buoyancy-driven natural circulation / near-stagnant helium conduction when primary blowers trip ($\dot{m}_{\text{forced}} \to 0$).
* **Passive RCCS Boundary Condition:** Applies a coupled radiative + natural-convection heat sink on the outer Reactor Pressure Vessel (RPV) surface to model the air/water Reactor Cavity Cooling System:
  $$q''_{\text{RCCS}} = \varepsilon_{\text{eff}}\sigma_{\text{SB}}\left(T_{\text{RPV}}^4 - T_{\text{RCCS}}^4\right) + h_{\text{nat}}\left(T_{\text{RPV}} - T_{\text{air}}\right)$$

---

## 6. Crate Specification: `splinther-coupling` (Multi-Rate Transient Orchestrator)

To simulate a 72-hour DLOFC transient without stepping at millisecond prompt-neutron scales for 72 hours, `splinther-coupling` implements a **Multi-Rate Sub-Cycling Orchestrator (`src/transient.rs`)**.

### 6.1 Hierarchical Time-Stepping Architecture
```text
Macro Step (dt_macro: minutes -> hours, driven by T/H & Mechanics)
 ├── Fast Sub-Cycle: Neutronics Kinetics (dt_kin: 1 ms -> 1 s during scram, skipped/decay-only once subcritical)
 ├── Medium Step:    Thermal-Hydraulics (dt_th: 1 s -> 300 s, adaptive via max |dT| <= 5 K/step)
 └── Slow Step:      Fuel Performance (TRISO) & Structural Mechanics (dt_mech: 60 s -> 1800 s)
```
* **Adaptive Step-Size Controller:** Automatically grows $\Delta t$ as fast scram transients decay into slow passive conduction/radiation, and automatically cuts $\Delta t$ and retries a step if nonlinear Picard convergence stalls or $|\Delta T|_{\max}$ exceeds user tolerance.
* **Tight vs. Loose Transient Coupling:** Configurable per-step Picard iteration between active solvers at synchronization points to guarantee energy balance across the entire transient.
* **HDF5 Checkpoint / Restart (`splinther-core`):** Every `PhysicsModule` implements a `Checkpointable` trait (`save_state(&hdf5::Group)` / `load_state(&hdf5::Group)`), enabling bit-exact pause/resume and post-mortem inspection.

---

## 7. Ecosystem Extensions: `splinther-py` & `splinther-gui` v0.3

### 7.1 Python Bindings (`splinther-py`)
Expose transient execution and time-series safety metrics directly to Python/NumPy:
```python
import splinther as ae

sim = ae.TransientSimulation.from_toml("benchmarks/mhtgr350_dlofc_transient.toml")
history = sim.run_transient(checkpoint_every_hr=12.0)

# Zero-copy time-series NumPy arrays
times_hr = history.times_sec / 3600.0
peak_fuel_c = history.scalar_series("peak_fuel_temp_k") - 273.15
sic_fail_frac = history.scalar_series("max_triso_failure_fraction")
peak_stress_mpa = history.scalar_series("peak_graphite_tensile_stress_mpa")
```

### 7.2 Native Linux GUI (`splinther-gui` v0.3)
* **Interactive Timeline Scrubber:** Loads HDF5 transient archives and scrubs smoothly across time steps (`t = 0 hr` to `72 hr`), updating 3D temperature, flux, and stress color maps in real time.
* **Exaggerated 3D Deformed Mesh View:** Applies vertex displacement scaling (`u * scale_factor`) in the `wgpu` shader to visualize thermal bowing and graphite irradiation shrinkage directly in the viewport.
* **Safety Margin Strip Charts (`egui_plot`):** Live dual-axis plots of Peak Fuel Temperature vs. the $1600^\circ\text{C}$ TRISO limit, total decay heat vs. RCCS heat removal, and cumulative SiC failure fraction.

---

## 8. Expanded TOML Schema (`benchmarks/mhtgr350_dlofc_transient.toml`)

```toml
[simulation]
name = "mhtgr350_dlofc_72hr"
mode = "coupled_transient"
initial_steady_checkpoint = "out/mhtgr350_steady.h5"

[transient]
t_start_sec = 0.0
t_end_sec = 259200.0 # 72 hours
checkpoint_interval_sec = 43200.0 # Every 12 hours

[transient.events]
scram_time_sec = 0.0
scram_worth_pcm = -8000.0
depressurization_start_sec = 0.0
depressurization_end_sec = 60.0
final_pressure_mpa = 0.101325
blower_coastdown_sec = 30.0

[fuel.triso]
model = "spherical_5layer"
kernel_type = "UCO"
kernel_radius_um = 212.5
buffer_thickness_um = 100.0
ipyc_thickness_um = 40.0
sic_thickness_um = 35.0
opyc_thickness_um = 40.0
weibull_modulus = 7.5
weibull_strength_mpa = 350.0
track_nuclides = ["Cs137", "Ag110m", "Kr85"]

[mechanics]
graphite_grade = "H-451"
enable_irradiation_creep = true
enable_mesh_deformation = true
compute_structural_adjoint = true

[thermo.rccs]
enabled = true
sink_temp_k = 313.15
effective_emissivity = 0.80
convection_h_w_m2k = 5.0

[coupling.multirate]
dt_min_sec = 1e-3
dt_max_sec = 1800.0
max_delta_t_k_per_step = 5.0
neutronics_subcycle_threshold_power_frac = 1e-2
mechanics_sync_interval_sec = 600.0
```

---

## 9. Agentic Execution Breakdown (Ordered Tasks)

Execute tasks **strictly in order**, maintaining atomic PRs and passing all verification tests before advancing.

| Task ID | Crate(s) | Deliverable | Mandatory Verification Test |
| :--- | :--- | :--- | :--- |
| **P3.1** | `splinther-data`, `splinther-fuel` | Add TRISO material properties and implement 1D spherical multi-layer thermo-elasticity (`triso_mech.rs`) + Redlich-Kwong gas pressure (`gas_pressure.rs`). | **Analytical Benchmark:** Match Lamé thick-walled spherical shell radial/hoop stress $\sigma_r(r), \sigma_\theta(r)$ under internal pressure and thermal gradient to $< 10^{-6}$ relative error. |
| **P3.2** | `splinther-fuel` | Implement Weibull SiC failure model (`weibull.rs`), 1D spherical Fickian fission-product diffusion (`fp_diffusion.rs`), and `PhysicsModule` trait. | Match analytical spherical diffusion release fraction (Booth/Crank series solution) to $< 10^{-5}$; verify standalone `splinther-fuel` run on a $1600^\circ\text{C}$ heating ramp. |
| **P3.3** | `splinther-data`, `splinther-mechanics` | Add nuclear graphite irradiation laws and implement 3D `Hex8`/`Tet4` FEM thermo-elasticity (`fem_elastic.rs`) with B-bar integration and PCG solver. | **MMS Test:** Verify formal 2nd-order convergence $O(h^2)$ in $L_2$ displacement norm on a 3D inhomogeneous thermo-elastic cube. |
| **P3.4** | `splinther-mechanics`, `splinther-geom` | Implement graphite irradiation shrinkage/creep (`graphite_laws.rs`), mesh deformation + Jacobian check (`deform.rs`), and discrete structural adjoint (`adjoint.rs`). | Match analytical Maxwell creep stress relaxation to $< 10^{-6}$; verify structural adjoint gradient against central finite differences to $< 10^{-6}$ and confirm $\det \mathbf{J} > 0$. |
| **P3.5** | `splinther-neutronics` | Implement 6-group delayed-neutron spatial kinetics (`kinetics.rs`), control rod scram, ANS-5.1 decay heat (`decay_heat.rs`), and transient $\text{I-135}/\text{Xe-135}$ ODEs. | **Analytical Kinetics Benchmark:** Match step-reactivity inhour equation (prompt jump + asymptotic period) for $+100\text{ pcm}$ and $-500\text{ pcm}$ insertions to $< 10^{-4}$. |
| **P3.6** | `splinther-thermo` | Add transient solid thermal inertia, depressurization pressure ramp, natural-circulation/stagnant helium mode, and passive RCCS boundary condition (`transient.rs`). | Verify 1D transient slab cooling against analytical Heisler/Fourier series solution to $< 10^{-4}$; verify global energy conservation (decay heat = stored heat + RCCS removal) to $< 10^{-10}$. |
| **P3.7** | `splinther-core`, `splinther-coupling`, `splinther-cli` | Implement `Checkpointable` HDF5 state serialization and the multi-rate sub-cycling transient orchestrator (`transient.rs`) with adaptive $\Delta t$. | **MHTGR-350 DLOFC Benchmark:** Run full 72-hour DLOFC transient verifying peak fuel temperature turnaround $< 1600^\circ\text{C}$ and bit-exact 12-hour checkpoint/restart identity. |
| **P3.8** | `splinther-py`, `splinther-gui` | Expose transient runner and time-series NumPy arrays in `splinther-py`; upgrade `splinther-gui` to v0.3 with timeline scrubber, deformed 3D mesh view, and DLOFC strip charts. | `pytest` verification of transient time-series & checkpoint restart; headless GUI test verifying timeline playback and deformed vertex buffer updates. |

---

## 10. Key Risks & Guardrails for Phase 3

* **Stiff Prompt-Neutron vs. Thermal Time Scales:** Explicit time integration of neutron kinetics requires nanosecond steps in fast/epithermal groups. *Guardrail:* Strictly use **Implicit Backward Euler / BDF2** for spatial kinetics, and automatically transition `splinther-neutronics` to pure decay-heat mode once subcritical fission power drops below $10^{-4}$ of nominal power during a scram transient.
* **Mesh Inversion Under Large Irradiation Swelling:** High fast fluence late in core life can cause aggressive graphite distortion near reflector boundaries. *Guardrail:* `splinther-geom` must evaluate $\min_e \det \mathbf{J}_e$ after every deformation update and return a clean, recoverable `GeometryError::InvertedElement(elem_id)` to `splinther-coupling` so the adaptive controller can cut $\Delta t$ rather than producing silent `NaN`s.
* **TRISO Micro-Scale Compute Overhead:** Running 1D spherical mechanics + diffusion + Monte Carlo Weibull sampling at every single 3D core cell can dominate runtime. *Guardrail:* Group core cells with similar `(T, burnup, fluence)` states or parallelize cell-level `FuelElementModel::advance_cell` embarrassingly across `ComputeBackend::parallel_for` with zero heap allocations per step.
