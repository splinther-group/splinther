# Phase 4 Technical Specification: Balance of Plant, Radiation Shielding, & Adaptive Hardware

> **Parent Document:** `superapp_master_plan.md`
> **Prerequisite:** `phase3_tech_spec.md` (Exit Gate passed, `v0.3.0` released)
> **Target Timeline:** Year 4 (Months 37–48)
> **Goal:** Complete the six physics domains by delivering a 1D Balance of Plant (BoP) network solver (`splinther-plant`) and deep-penetration coupled neutron-photon shielding with adjoint-driven variance reduction (`splinther-shielding`), while activating adaptive GPU (`gpu-wgpu` / `gpu-cuda`) and multi-node HPC (`hpc-mpi`) compute backends for $>10\times$ throughput scaling.

---

## 1. Phase 4 Exit Gate (Definition of Done)

Phase 4 is complete **only** when all of the following automated verification and performance gates pass in Linux CI (and on a Linux GPU/MPI runner):
1. **Balance of Plant Thermodynamic & Transient Verification:**
   * `splinther-plant` reproduces the analytical ideal/real recuperated Helium Brayton cycle thermal efficiency and IAPWS-IF97 Steam Rankine cycle enthalpy balance to $< 10^{-4}$ relative error, with global loop energy conservation error $< 10^{-10}$.
   * **End-to-End Core-to-Grid Transient:** `splinther-coupling` executes a coupled 100% $\to$ 50% $\to$ 100% grid load-following transient (Core Neutronics $\leftrightarrow$ T/H $\leftrightarrow$ IHX $\leftrightarrow$ Brayton/Rankine BoP + PID controller) without instability or intermediate disk I/O.
2. **Deep-Penetration Shielding & Variance Reduction Verification:**
   * `splinther-shielding` coupled neutron-photon transport matches OpenMC within $2\sigma$ on a 1D/3D iron-water / graphite-steel-concrete biological shield benchmark (attenuation $> 10^{-6}$).
   * Adjoint-driven **CADIS / FW-CADIS** weight windows improve the Monte Carlo Figure of Merit ($\text{FOM} = \frac{1}{R^2 T}$) for biological dose rate outside the reactor vessel by at least $100\times$ compared to analog transport.
3. **Adaptive Hardware Speedup & Bit-Exactness:**
   * **GPU Acceleration:** Event-based Monte Carlo transport and sparse matrix-vector products (`SpMV`) achieve $>10\times$ wall-clock speedup on a Linux GPU node (`gpu-wgpu` or `gpu-cuda`) versus the single-node CPU baseline, matching CPU $k_{\text{eff}}$ within statistical tolerance (or bit-exact when using identical counter-based RNG streams).
   * **MPI Scaling:** `hpc-mpi` achieves $>80\%$ weak/strong parallel efficiency for Monte Carlo transport across 4+ MPI ranks with bit-exact reproducibility independent of rank count.
4. **Standalone Modularity Preserved:** `splinther-plant` and `splinther-shielding` compile and run standalone without pulling in unrelated physics crates; `gpu-*` and `hpc-mpi` remain strictly opt-in Cargo feature flags so a CPU-only Linux laptop compiles with zero CUDA/MPI SDK dependencies.
5. **Quality & License Hygiene:** `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo doc --workspace --no-deps`, and `cargo deny check` (zero GPL/LGPL dependencies) all pass across all feature combinations.

---

## 2. Workspace Expansion & Dependencies

### New & Updated Crates in Workspace
```text
splinther/
├── crates/
│   ├── splinther-core/         # (Updated) GPU buffer traits, MPI communicator abstraction, BoP boundary keys
│   ├── splinther-data/         # (Updated) Photoatomic HDF5 reader, IAPWS-IF97 Steam/Water EOS, ICRP-74 dose tables
│   ├── splinther-neutronics/   # (Updated) Event-based GPU particle tracking kernel & MPI particle banking
│   ├── splinther-plant/        # NEW: 1D Balance of Plant (Brayton/Rankine loops, IHX, Turbomachinery, PID)
│   ├── splinther-shielding/    # NEW: Coupled n-gamma transport, CADIS/FW-CADIS weight windows, activation
│   ├── splinther-coupling/     # (Updated) Core-to-BoP boundary handshake & shielding fixed-source pipeline
│   ├── splinther-py/           # (Updated) Plant cycle metrics, 3D dose maps, & backend selector API
│   ├── splinther-gui/          # (Updated) v0.4: Interactive BoP P&ID schematic, 3D dose contours, GPU profiler
│   └── splinther-cli/          # (Updated) `plant`, `shielding`, `--backend cpu|wgpu|cuda`, MPI launch support
└── benchmarks/
    ├── htgr_brayton_cycle.toml
    ├── shielding_concrete_attenuation.toml
    └── htgr_core_to_grid_load_follow.toml
```

### Additional Workspace Dependencies (All MIT / Apache-2.0 / MPL-2.0 / BSD)
```toml
[workspace.dependencies]
# Adaptive Hardware Backends (strictly optional via Cargo feature flags)
# Note: `wgpu` is already in workspace from Phase 1 (MIT / Apache-2.0)
bytemuck = { version = "1.21", features = ["derive"] }   # Zero-copy GPU buffer casting (MIT/Apache-2.0/Zlib)
cudarc = { version = "0.13", optional = true }           # Safe NVIDIA CUDA driver/NVRTC wrapper (MIT/Apache-2.0)
mpi = { version = "0.8", optional = true }               # Rust MPI bindings for Linux HPC clusters (MIT/Apache-2.0)

# Graph topology for 1D Balance of Plant hydraulic networks
petgraph = "0.7"                                         # MIT / Apache-2.0
```

---

## 3. Crate Specification: `splinther-plant` (Balance of Plant)

`splinther-plant` depends **only** on `splinther-core` and `splinther-data`. It implements `splinther_core::PhysicsModule` and models the 1D thermal-hydraulic loop connecting the reactor core outlet/inlet plenums to electrical power conversion and grid demand.

### 3.1 Component Network Graph (`src/network.rs`)
Represents arbitrary primary, intermediate, and secondary fluid loops as a directed graph (`petgraph`) of **Control Volumes (Nodes)** and **Flow Junctions (Edges)** solving 1D transient mass, momentum, and energy conservation:
$$\frac{dM_i}{dt} = \sum_{\text{in}} \dot{m} - \sum_{\text{out}} \dot{m}, \qquad \frac{d(M_i u_i)}{dt} = \sum_{\text{in}} \dot{m} h - \sum_{\text{out}} \dot{m} h + \dot{Q}_i - \dot{W}_i$$
* **Working Fluids (`splinther-data`):** Supports `HeliumEos` (primary/Brayton) and a newly added pure-Rust **IAPWS-IF97 Steam/Water EOS** (`src/steam_eos.rs`, Regions 1–4 including two-phase saturation domes for Rankine steam generators and condensers).
* **Implicit DAE Integration:** Uses Backward Euler / BDF2 with sparse Newton-Raphson (via `faer`) so acoustic pressure waves do not force sub-millisecond time steps during multi-minute load-following transients.

### 3.2 Component Library (`src/components.rs`)
Every component implements a `PlantComponent` trait with analytical Jacobian entries (preserving end-to-end differentiability for Phase 5 optimization):
* **Intermediate Heat Exchanger (IHX) / Steam Generator:** Discretized 1D counter-flow / printed-circuit heat exchanger (PCHE) with wall thermal inertia and phase-change heat transfer correlations (Dittus-Boelter, Chen boiling, Shah condensation).
* **Turbomachinery (Turbine, Compressor, Blower):** Isentropic efficiency maps $\eta_s(\dot{m}_{\text{corr}}, N_{\text{corr}})$, pressure ratio curves, and coupled shaft rotational inertia:
  $$I_{\text{shaft}} \frac{d\omega}{dt} = \tau_{\text{turbine}} - \tau_{\text{compressor}} - \tau_{\text{generator}}$$
* **Valves, Pipes, & Plena:** Controllable bypass/throttle valves ($C_v(u)$), pipe friction/elevation head, and thermal-mixing plenums.
* **Control Systems (`src/controls.rs`):** Configurable PID controllers and inventory-control logic (e.g., helium inventory pressure control for HTGR Brayton load-following, or control-rod/blower speed feedback to maintain constant core outlet temperature $T_{\text{out}} = 750^\circ\text{C}$).

### 3.3 Core-to-BoP Coupling Handshake (`splinther-coupling`)
`splinther-plant` exchanges scalar/1D boundary conditions with `splinther-thermo` through `FieldRegistry`:
* **Core $\to$ Plant:** `core_outlet_temp_k`, `core_outlet_pressure_pa`, `core_pressure_drop_pa`.
* **Plant $\to$ Core:** `core_inlet_temp_k`, `core_inlet_pressure_pa`, `core_mass_flow_kg_s`.

---

## 4. Crate Specification: `splinther-shielding` (Radiation Shielding & Activation)

`splinther-shielding` depends on `splinther-core`, `splinther-geom`, `splinther-data`, and (via shared traits/data structures) reuses the Monte Carlo particle transport kernel for deep-penetration fixed-source calculations.

### 4.1 Coupled Neutron-Photon Transport (`src/photon.rs`, `splinther-data`)
* **Photoatomic Data (`splinther-data`):** Extend the OpenMC HDF5 reader to load photoatomic libraries (`C.h5`, `Fe.h5`, `Pb.h5`, `O.h5`) covering incoherent (Compton) scattering, coherent (Rayleigh) scattering, photoelectric absorption, and pair production, plus neutron-induced photon production ($\text{MT}=3\text{--}107$ secondary gamma yields).
* **Fixed-Source Mode:** Converts the converged core fission power distribution (`power_density`) and delayed/activation gamma inventories from `FieldRegistry` into a 3D volumetric fixed neutron/photon source.

### 4.2 Automated Adjoint Variance Reduction: CADIS & FW-CADIS (`src/weight_windows.rs`)
Analog Monte Carlo cannot practically sample neutrons or gammas penetrating $2\text{ m}$ of graphite, steel RPV, and biological concrete ($10^{-8}$ attenuation). `splinther-shielding` automates variance reduction using the Phase 2 deterministic adjoint solver:
1. **Deterministic Adjoint Solve:** Solves the coarse-mesh multi-group coupled neutron-photon adjoint equation $\mathbf{L}^T \boldsymbol{\phi}^\dagger = \mathbf{q}^\dagger$, where $\mathbf{q}^\dagger$ is the ICRP-74 flux-to-dose response function in the detector/maintenance region (CADIS) or weighted inversely by forward flux across the whole plant (FW-CADIS for global dose maps).
2. **Consistent Source Biasing & Weight Windows:** Automatically constructs biased source probabilities $\hat{q}(\mathbf{r}, E) \propto q(\mathbf{r}, E)\phi^\dagger(\mathbf{r}, E)$ and space-energy **Weight Window** lower bounds:
   $$w_L(\mathbf{r}, E) = \frac{R}{\phi^\dagger(\mathbf{r}, E) \left(\frac{c_u + 1}{2}\right)}$$
3. **Particle Splitting & Roulette:** During transport, particles entering high-importance regions split into lower-weight clones, while particles drifting into low-importance regions play Russian roulette—eliminating manual variance-reduction tuning.

### 4.3 Dose Maps, RPV Fluence, & Structural Activation (`src/activation.rs`)
* **Biological Dose Rate:** Convolves neutron and photon mesh flux tallies with **ICRP-74** / ANSI-ANS-6.1.1 flux-to-effective-dose conversion factors to export 3D `dose_rate_msv_hr` to `FieldRegistry`.
* **Vessel Fluence & DPA:** Tallies fast neutron fluence ($\Phi_{E > 1.0\text{ MeV}}$) and iron Displacements Per Atom (DPA) on the Reactor Pressure Vessel (RPV) inner wall to evaluate 60-year structural embrittlement margins.
* **Shutdown Activation & Decay Gamma Source:** Feeds tallied multi-group neutron fluxes in structural steel/concrete regions into the `CRAM-16` Bateman solver to compute post-shutdown radionuclide inventories ($\text{Co-60}$, $\text{Fe-55}$, $\text{Mn-54}$) and residual maintenance dose rates.

---

## 5. Adaptive Hardware Backends (`gpu-wgpu`, `gpu-cuda`, `hpc-mpi`)

To keep the core physics code clean and maintainable, hardware acceleration is isolated behind `splinther-core::ComputeBackend` and opt-in Cargo feature flags.

### 5.1 Event-Based Monte Carlo Engine (`splinther-neutronics/src/event_mc.rs`)
Traditional history-based Monte Carlo (tracking one particle from birth to death) causes severe thread divergence on GPUs. Phase 4 adds an **Event-Based Transport Loop** operating directly on the Phase 1 SoA `ParticleBank`:
1. **Queue Partitioning:** Sort/partition active particle indices into homogeneous event queues: `[AdvanceRay, SampleCollision, SampleFission, TallyScore]`.
2. **Coalesced Dispatch:** Launch each queue as a tight, branch-minimal parallel kernel across GPU warps/workgroups (`wgpu` WGSL compute shaders or `cudarc` PTX kernels).
3. **Cross-Vendor Support:**
   * `--features gpu-wgpu`: Works out of the box on Linux AMD (RADV), NVIDIA (Vulkan), and Intel GPUs with zero proprietary SDKs.
   * `--features gpu-cuda`: Optional high-throughput NVIDIA path using `cudarc` for maximum FP64 throughput on data-center GPUs (A100/H100/B200).

### 5.2 GPU-Accelerated Sparse Linear Algebra (`splinther-core/src/sparse_gpu.rs`)
* Offloads CSR Sparse Matrix-Vector Multiplication (`SpMV`) and dot-product reductions for BiCGSTAB/PCG/GMRES solvers (`splinther-thermo`, `splinther-mechanics`, `splinther-neutronics` deterministic diffusion/adjoint) to GPU buffers via `wgpu` / `cudarc`, keeping the high-level Krylov solver logic shared in pure Rust.

### 5.3 Multi-Node HPC Scaling (`--features hpc-mpi`)
* **Particle-Parallel Monte Carlo:** Splits particle batches evenly across $P$ MPI ranks, preserving deterministic per-particle RNG seeds `(global_seed, batch_id, global_particle_id)` so 1-rank and $P$-rank runs yield bit-identical $k_{\text{eff}}$ and tallies after `MPI_Allreduce`.
* **Domain-Decomposed PDEs (Halo Exchange):** Implements a clean `HaloExchanger` abstraction in `splinther-core` over `mpi` non-blocking sends/receives (`Isend`/`Irecv`) for multi-node deterministic neutronics and thermal-hydraulics solves.

---

## 6. Ecosystem Extensions: `splinther-py` & `splinther-gui` v0.4

### 6.1 Python Bindings (`splinther-py`)
Expose backend selection, BoP telemetry, and 3D biological dose arrays cleanly to Python:
```python
import splinther as ae

# Select adaptive hardware backend at runtime
backend = ae.ComputeBackend.auto_select(prefer_gpu=True) # Falls back cleanly to CPU
sim = ae.PlantSimulation.from_toml("benchmarks/htgr_core_to_grid_load_follow.toml", backend=backend)

res = sim.run_transient()
net_eff = res.plant_series("net_thermal_efficiency")
electric_mw = res.plant_series("generator_power_mwe")

# Run coupled shielding pass using converged core power
shield = ae.ShieldingSimulation.from_toml("benchmarks/shielding_concrete_attenuation.toml", backend=backend)
dose_map = shield.run_with_cadis(source_field=res.final_field("power_density"))
dose_msv_hr = dose_map.field("dose_rate_msv_hr") # Zero-copy NumPy array
```

### 6.2 Native Linux GUI (`splinther-gui` v0.4)
* **Interactive 1D BoP P&ID Schematic View:** Renders the `petgraph` plant topology as an interactive flow diagram with live color-coded pipes (temperature/pressure) and component badges (turbine RPM, IHX duty, net MWe).
* **3D Logarithmic Biological Dose Overlay:** Adds log-scale ISO-contour slicing in the `wgpu` 3D viewport to visualize shielding attenuation across the RPV and concrete bioshield (e.g., $10^2 \to 10^{-3}\text{ mSv/hr}$).
* **Hardware Profiler Bar:** Live telemetry displaying active backend (`CPU-Rayon`, `WGPU-Vulkan`, `CUDA`, `MPI`), particles/sec throughput, and GPU VRAM utilization.

---

## 7. Expanded TOML Schema (`benchmarks/htgr_core_to_grid_load_follow.toml`)

```toml
[simulation]
name = "htgr_core_to_grid_load_follow"
mode = "core_to_grid_transient"
backend = "auto" # Options: "cpu", "wgpu", "cuda", "auto"

[plant]
cycle_type = "indirect_brayton" # Options: "direct_brayton", "indirect_brayton", "rankine"
target_net_electric_mw = 165.0

[[plant.components]]
id = "ihx"
type = "counterflow_hx"
primary_fluid = "helium"
secondary_fluid = "helium"
ua_w_per_k = 8.5e6

[[plant.components]]
id = "turbine"
type = "turbine"
fluid = "helium"
isentropic_efficiency = 0.92
pressure_ratio = 2.6

[[plant.components]]
id = "compressor"
type = "compressor"
fluid = "helium"
isentropic_efficiency = 0.89
pressure_ratio = 2.65

[plant.controller]
mode = "load_follow_pid"
demand_schedule = [
    { time_sec = 0.0,    power_frac = 1.0 },
    { time_sec = 600.0,  power_frac = 0.5 },
    { time_sec = 1800.0, power_frac = 1.0 },
]

[shielding]
enabled = true
particles = ["neutron", "photon"]
variance_reduction = "fw_cadis" # Options: "analog", "cadis", "fw_cadis"
dose_conversion = "icrp74_ap"
compute_rpv_dpa = true
shutdown_cooling_days = [1.0, 7.0, 30.0]
```

---

## 8. Agentic Execution Breakdown (Ordered Tasks)

Execute tasks **strictly in order**, maintaining atomic PRs and passing all verification tests before advancing.

| Task ID | Crate(s) | Deliverable | Mandatory Verification Test |
| :--- | :--- | :--- | :--- |
| **P4.1** | `splinther-data`, `splinther-plant` | Implement IAPWS-IF97 Steam/Water EOS (`steam_eos.rs`), `petgraph` 1D hydraulic network solver (`network.rs`), and implicit Newton-Raphson integrator. | Verify IAPWS-IF97 density/enthalpy against official NIST verification tables to $< 10^{-5}$; verify steady-state loop mass/energy conservation to $< 10^{-10}$. |
| **P4.2** | `splinther-plant` | Implement IHX/Steam Generator, Turbine/Compressor/Blower maps, shaft dynamics (`components.rs`), PID controllers (`controls.rs`), and `PhysicsModule` trait. | **Thermodynamic Benchmarks:** Match analytical recuperated Brayton and Rankine cycle thermal efficiencies to $< 10^{-4}$; verify standalone 100% $\to$ 50% load-rejection stability. |
| **P4.3** | `splinther-coupling` | Implement Core-to-BoP boundary handshake (`core_inlet`/`core_outlet` exchange) in the multi-rate transient orchestrator. | **Core-to-Grid Load-Following Benchmark:** Converge full 100% $\to$ 50% $\to$ 100% HTGR load-following transient with zero disk I/O and bounded core outlet temperature. |
| **P4.4** | `splinther-data`, `splinther-shielding` | Extend HDF5 loader for OpenMC photoatomic data; implement coupled neutron-photon fixed-source transport (`photon.rs`) and ICRP-74 dose tallies. | Verify Compton scattering Klein-Nishina angular distribution and match OpenMC coupled n-gamma flux/dose on a 1D graphite-steel-water slab within $2\sigma$. |
| **P4.5** | `splinther-shielding` | Implement CADIS / FW-CADIS deterministic adjoint weight-window generator (`weight_windows.rs`), particle splitting/roulette, RPV DPA, and `CRAM-16` structural activation (`activation.rs`). | **Deep-Penetration Shielding Benchmark:** Verify $>100\times$ FOM speedup over analog MC through $2\text{ m}$ concrete shield while matching unbiased reference dose within $2\sigma$. |
| **P4.6** | `splinther-core`, `splinther-neutronics` | Implement event-based SoA Monte Carlo transport (`event_mc.rs`) and GPU backends (`gpu-wgpu` WGSL compute shaders + optional `gpu-cuda` via `cudarc`). | Verify GPU event-based transport matches CPU history-based $k_{\text{eff}}$ on Godiva and HTGR unit cell within $2\sigma$ and achieves $>10\times$ particles/sec on Linux GPU hardware. |
| **P4.7** | `splinther-core`, `splinther-neutronics` | Implement GPU CSR `SpMV` linear solver acceleration (`sparse_gpu.rs`) and `hpc-mpi` particle-parallelism + `HaloExchanger`. | Verify bit-exact $k_{\text{eff}}$ between 1-rank and 4-rank MPI runs; verify $>80\%$ parallel scaling efficiency and GPU `SpMV` bit-level agreement with CPU `faer` to $< 10^{-12}$. |
| **P4.8** | `splinther-py`, `splinther-gui`, `splinther-cli` | Wire runtime backend selector, BoP/shielding APIs in `splinther-py`/`splinther-cli`; upgrade `splinther-gui` to v0.4 with BoP P&ID schematic, 3D log dose contours, and GPU profiler. | `pytest` verification of BoP/shielding/backend APIs; headless GUI CI test verifying P&ID layout rendering and log-scale dose colormap buffers. |

---

## 9. Key Risks & Guardrails for Phase 4

* **FP32 vs. FP64 Precision on Cross-Vendor `wgpu` Shaders:** Standard WGSL (`wgpu`) primarily targets `f32`, which can cause ray-tracing boundary epsilon failures or Krylov stagnation on large meshes. *Guardrail:* Use `f64` natively in `gpu-cuda`, and in `gpu-wgpu` either require the Vulkan `SHADER_F64` extension (widely supported on Linux desktop/workstation GPUs) or use double-single (`vec2<f32>`) emulated precision for ray coordinates while keeping cross-section lookups in `f32`.
* **Two-Phase Chattering in Rankine Steam Generators:** Abrupt switching between subcooled, boiling, and superheated heat transfer correlations can stall Newton-Raphson convergence in `splinther-plant`. *Guardrail:* Use $C^1$-continuous smooth blending functions across phase boundaries (boiling onset and dryout) so analytical Jacobians remain well-conditioned.
* **Weight Window Explosion in CADIS:** If the coarse deterministic adjoint flux $\phi^\dagger$ drops to near-zero in a deep corner, $w_L \propto 1/\phi^\dagger$ can cause runaway particle splitting. *Guardrail:* Enforce a configurable maximum split ratio per event (e.g., `max_split = 5`) and a floor clamp on $\phi^\dagger$ inside `weight_windows.rs`.
