# ADR 0004: Phase 3 Architecture — Fuel, Mechanics, Kinetics & Transients

- **Status:** Accepted
- **Date:** 2026-12-21
- **Project:** SPLINTHER
- **License:** MPL-2.0

## Decisions

1. **TRISO fuel performance (`splinther-fuel`).** Standalone crate depending only
   on core/geom/data. Provides exact Lamé spherical shell stress solutions with
   multi-layer displacement/traction compatibility, Redlich-Kwong fission-gas
   pressure, Weibull stress-volume SiC failure, 1D spherical Crank-Nicolson
   Fickian diffusion with Booth/Crank series verification, and a stateful
   `TrisoFuelModel`/`FuelModule` exporting kernel temperature, SiC stress/failure,
   gas pressure, and Cs-137/Ag-110m release to `FieldRegistry`.
2. **Structural mechanics (`splinther-mechanics`).** Assembles 3D `Hex8` linear
   thermo-elastic FEM stiffness into CSR sparse rows with Dirichlet elimination
   and Jacobi-preconditioned CG; verified 2nd-order MMS convergence and
   structural adjoint load-gradient finite-difference agreement. Graphite
   irradiation laws (turnaround dimensional change, conductivity/modulus
   degradation, exact Maxwell exponential creep relaxation) live in
   `splinther-data`. `splinther-geom::deform` applies nodal displacements and
   rejects inverted elements (`GeomError::InvertedElement`).
3. **Kinetics & decay heat.** Six-delayed-group point kinetics (implicit
   Crank-Nicolson) verified against the inhour equation and prompt-jump
   dynamics for +100 pcm and -500 pcm; I-135/Xe-135 transient model; 23-group
   ANS-5.1-style decay heat summation in `splinther-data`.
4. **Transient thermal-hydraulics.** 1D Crank-Nicolson slab verified against
   the Fourier series (<1e-4), passive RCCS RPV radiation + natural convection
   flux, and an energy-conserving lumped transient node.
5. **Checkpoint/restart & multi-rate DLOFC.** `Checkpointable` lives in
   `splinther-core`; `splinther-coupling::transient` runs a 72-hour adaptive
   DLOFC workflow with checkpoint alignment, HDF5 state serialization, and
   bit-exact restart. Peak fuel temperature stays below the 1873 K limit and
   12-hour checkpoint/restart reproduces final state and fields bit-for-bit.
6. **Ecosystem.** CLI adds `transient`, `fuel`, `mechanics`; Python adds
   `TransientSimulation`/`TransientHistory` with zero-copy NumPy series; GUI
   adds headless timeline scrubber, deformed-vertex view, and safety-strip data.

## Verification Scope & Limitations

The Phase 3 transient benchmark is an in-memory deterministic lumped/adaptive
surrogate with real decay-heat, RCCS, failure/release accounting and bit-exact
checkpointing. Full 3D spatial kinetics coupled to the multi-layer fuel solver
at every core cell, full-core MHTGR-350 reference validation, and B-bar
locking-free Hex8 integration remain incremental follow-ups and are explicitly
not claimed as completed against external reference outputs in this fixture-only
CI environment.
