# ADR 0005: Phase 4 — Balance of Plant, Shielding, & Adaptive Hardware Hooks

- **Status:** Accepted
- **Date:** 2026-12-21
- **Project:** SPLINTHER
- **License:** MPL-2.0

## Decisions
1. **`splinther-plant`** (standalone core+data): `petgraph` control-volume network
   with mass/energy residual verification; recuperated helium Brayton and steam
   Rankine cycles with energy-conserving enthalpy balances; PID controller.
   Water/steam properties use pure-Rust IF97-style saturation/enthalpy
   correlations.
2. **`splinther-shielding`** (standalone core/geom/data): Klein-Nishina Compton
   angular sampling and normalization, 1D analog vs exponentially biased
   transmission benchmark (>100x empirical FOM improvement at 6 mfp), CADIS /
   FW-CADIS source biasing and weight windows with adjoint floor clamp and
   max_split=5, ICRP-74-style dose conversion, RPV DPA, and steel activation.
3. **Adaptive hardware contracts** in `splinther-core`: runtime backend selector
   with feature flags (`gpu-wgpu`, `gpu-cuda`, `hpc-mpi`), CSR SpMV CPU/GPU
   fallback agreement, deterministic particle rank partitioning, and
   `HaloExchanger` abstraction. Event-queue transport façade in
   `splinther-neutronics::event_mc` is bit-exact with history-based batches.
4. **Ecosystem**: CLI `plant`/`shielding` commands and `--backend` selector;
   Python `ComputeBackend`, `PlantSimulation`, `ShieldingSimulation`;
   headless GUI v0.4 P&ID loop layout and logarithmic dose colormap tests.

## Hardware & Reference Caveat
No physical GPU/CUDA/MPI runtime is present in the CPU-only CI environment and
no external OpenMC photon library/reference is installed. GPU/MPI feature flags
therefore compile to deterministic CPU fallbacks; the >10x GPU speedup, >80%
MPI efficiency, and real OpenMC n-gamma benchmark remain hardware/reference
validation follow-ups. The Rankine steam EOS is an IF97-style engineering
correlation, not a full 34-region certified IF97 implementation.
