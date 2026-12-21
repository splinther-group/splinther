# ADR 0002: Phase 1 Architecture — Standalone Neutronics MVP & Ecosystem Hooks

- **Status:** Accepted
- **Date:** 2026-12-21
- **Deciders:** SPLINTHER Contributors
- **License:** MPL-2.0

## Context

Phase 1 turns the Phase 0 foundation into a standalone continuous-energy Monte
Carlo neutronics engine (`splinther-neutronics`) with HTGR TRISO double
heterogeneity, CRAM-16 depletion, Python bindings, a native GUI v0.1, and
benchmark/example inputs. It must preserve crate isolation: `splinther-neutronics`
depends only on `splinther-core`, `splinther-geom`, and `splinther-data`.

## Decisions

1. **Shared configuration schema in `splinther-core`.** Phase 1 extends the TOML
   schema with `[neutronics]`, `[geometry.triso]`, `[[tallies]]`, and
   `[depletion]`. Moving the schema to `splinther_core::config` lets CLI, GUI, and
   Python bindings share one strongly typed source of truth while preserving the
   Phase 0 `splinther-cli` config re-exports.
2. **Deterministic per-particle RNG + fixed chunking.** Each particle's
   `Xoshiro256++` stream is seeded from `(global_seed, batch, particle_id)`.
   Transport runs in fixed 128-particle chunks and merges results in chunk order,
   so `k_eff`, tallies, and fields are bit-exact across 1-thread and N-thread
   runs (verified by test).
3. **Transport and physics separation.** `PhysicsModel` isolates macroscopic
   cross-section evaluation from the tracking kernel. `DataPhysics` evaluates
   loaded HDF5 nuclide data (with free-gas elastic scattering and thermal
   Maxwellian resampling in the `S(α,β)` regime); `AnalyticPhysics` provides
   constant one-group cross sections for analytical tests. Transport supports
   surface-tracking (default) and Woodcock delta-tracking, implicit capture with
   Russian roulette, and reflective/transmissive/vacuum boundary handling.
4. **Combined eigenvalue estimators.** Per batch we track collision,
   track-length, and absorption estimators, report their average as `k_eff`,
   resample the fission bank to N source particles via deterministic systematic
   sampling, and compute Shannon entropy over a configurable Cartesian mesh.
   Telemetry is exposed through an observer callback for live CLI/GUI streaming.
5. **TRISO double heterogeneity.** `splinther-geom` adds a reusable shared
   five-layer `TrisoTemplate`/nested universe, a uniform-grid `TrisoLattice`
   with 3D DDA sphere traversal, and deterministic RSA + close-packed fallback
   packing (`pack_spheres`) reaching 35% packing without overlaps. The lattice
   stores only particle centres (24 bytes each). `CompositeWorld` nests the
   compact lattice inside an outer CSG moderator/reflector world.
6. **Tallies and fields.** Track-length mesh tallies accumulate into per-chunk
   buffers, merge deterministically per active batch, and export normalized
   `power_density` (total power = configured thermal watts) and `neutron_flux`
   into `FieldRegistry` before HDF5/XDMF output.
7. **CRAM-16 depletion.** The IPF CRAM-16 pole iteration uses the published
   8-pole/8-residue coefficients (matching the OpenMC reference matrix) with
   dense complex partial-pivoting solves. A chain XML parser handles decay,
   transmutation reactions, and fission yields; predictor and CE/CM integrators
   are available. (Dense solves are exact for Phase 1 unit chains; sparse-factor
   reuse is a Phase 3 scale optimization.)
8. **Python & GUI hygiene.** PyO3/NumPy expose GIL-released solves and zero-copy
   NumPy views over `FieldRegistry` buffers with the Python result object as
   NumPy base. PyO3 is built with stable ABI (`abi3-py39`) so wheels build on
   newer Python interpreters. `splinther-gui` keeps all testable state (TOML editor,
   slice rasterizer, telemetry channel) decoupled from eframe/wgpu so headless
   tests run in CI, while the binary uses the `wgpu` renderer.
9. **License & advisory cleanup.** `deny.toml` adds OFL-1.1 / Ubuntu font
   licenses for `egui`'s bundled fonts and HDF5's permissive license; PyO3 is
   pinned to 0.30 and NumPy to 0.30 to clear RUSTSEC advisories flagged against
   PyO3 0.23.

## Verification & Limitations

- Analytical benchmarks: one-group infinite medium `k_inf`, bare slab critical
  thickness within statistical bounds, and bit-exact thread determinism all pass.
- TRISO: 1,000,000 deterministic rays through 5,000 nested particles with zero
  lost particles; 35% packing fraction without overlaps; explicit TRISO unit-cell
  smoke run with HDF5/XDMF field export; CRAM-16 matches I-135→Xe-135→Xe-136
  analytical Bateman solutions to `<1e-8` relative (with an absolute floor near
  underflow) and the OpenMC reference matrix.
- CI without multi-gigabyte ENDF/B-VIII.0 uses the committed synthetic HDF5
  fixture fallback (`SPLINTHER_MOCK_NUCLEAR_DATA` or `crates/splinther-data/tests/fixtures`).
  The Godiva and HTGR benchmark TOMLs are ready for real ENDF/B-VIII.0 runs and
  OpenMC ±50 pcm comparison, but those real-data/OpenMC reference comparisons
  are opt-in and not executable in the fixture-only CI environment.
