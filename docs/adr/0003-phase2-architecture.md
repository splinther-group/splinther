# ADR 0003: Phase 2 Architecture — Thermal-Hydraulics, Coupling & Adjoint MVP

- **Status:** Accepted
- **Date:** 2026-12-21
- **Project:** SPLINTHER — all crates/identifiers renamed to `splinther-*`
- **License:** MPL-2.0

## Decisions

1. **Thermo crate isolation.** `splinther-thermo` depends only on `splinther-core`,
   `splinther-geom`, and `splinther-data`. It supplies:
   - `solid_fvm`: cell-centred nonlinear 3D FVM conduction with Picard k(T),
     harmonic face conductivity, matrix-free Jacobi-preconditioned CG, and a
     2nd-order nonlinear manufactured-solution test on a 1 m cube.
   - `channel_1d`: compressible helium energy/momentum march using `HeliumEos`,
     laminar/transition/turbulent friction, Gnielinski Nu with smooth cubic
     Hermite transition blending, and bisection-based equal-pressure-drop
     parallel flow split.
   - `radiation`: gray-body two-surface exchange with linearized conductance.
   - `porous`: homogenized dual-temperature porous core mode.
   - `adjoint`: linearized thermal adjoint `K^T λ = -∂J/∂T` with smooth p-norm
     peak temperature objective, source sensitivities verified against finite
     differences over 20 cells.
2. **Deterministic neutronics.** `splinther-neutronics` adds an MGXS library
   and 1/E-weighted generator, a 3D multi-group diffusion FVM solver
   (matrix-free BiCGSTAB + Jacobi preconditioning), power-iteration eigenvalue
   solver, transposed adjoint eigen-solver, and GPT sensitivity maps with frozen
   diffusion coefficients. Verified by 3D two-group MMS convergence (order 2),
   Richardson-extrapolated 2-group bare-slab analytic k_eff (<1e-6), adjoint
   k identity (<1e-8), and ±1% GPT vs finite differences.
3. **Conservative transfer.** `splinther-coupling::ConservativeTransfer` builds
   deterministic tetrahedral-quadrature overlap matrices, row-normalized to
   source cell volumes, giving exact density-integral conservation.
   `project_intensive` performs overlap-volume-weighted averaging.
4. **Steady coupling.** `run_fixed_point` supports Picard relaxation,
   Anderson Acceleration (AA-II via small KKT least squares), and Robbins-Monro
   damping entirely through cloned `FieldRegistry` states. Tests verify AA
   converges in <50% of Picard iterations.
5. **API/CLI ecosystem.** `splinther-cli` adds `coupled-steady`, `adjoint`, and
   `mgxs`; `splinther-py` exposes `adjoint_sensitivity` zero-copy views;
   `splinther-gui` adds multi-field overlay utilities and residual telemetry
   channel with headless tests.

## Honest Verification Scope

Full-core MHTGR-350 benchmark convergence against OECD/NEA reference data and
real ENDF/B-VIII.0 multi-group tables is prepared as
`benchmarks/mhtgr350_coupled_steady.toml` and an executable in-memory
deterministic-feedback surrogate workflow, but not compared to proprietary/full
reference outputs in this fixture-only CI environment. SP3 is represented in
the schema but the Phase 2 numerical implementation focuses on diffusion;
SP3 moment equations remain a Phase 3 follow-up.
