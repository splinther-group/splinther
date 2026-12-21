# ADR 0006: Phase 5 — Generative Design, Differentiable Bridge, & Multi-Reactor Expansion

- **Status:** Accepted (pragmatic reduced-model subset; v1.0.0 release packaging pending)
- **Date:** 2026-12-21
- **Project:** SPLINTHER
- **License:** MPL-2.0

## Context
Phase 5 calls for `splinther-opt` coupled block-adjoint topology optimization,
zero-copy PyTorch/JAX DLPack bridges, PBMR/MSR/SFR expansion, and a v1.0.0
Generative Design Studio. The execution environment is CPU-only with no PyTorch,
JAX, GPU/MPI runtime, or published NEA/MSRE/CNRS reference datasets installed.

## Decisions
1. **New `splinther-opt` crate** (standalone deps `splinther-core`, `splinther-geom`,
   `splinther-coupling`):
   - `param.rs`: SIMP density parameterization with SPD Helmholtz PDE filter
     (Jacobi-preconditioned CG on a regular grid) and smooth Heaviside projection;
     chain-rule VJP verified against central finite differences to `<1e-7`.
   - `coupled_adjoint.rs`: reduced three-physics nonlinear coupled residual
     (`phi`, `tau`, `d`) with analytic cross-physics Jacobian blocks; total
     design gradient verified against central finite differences to `<1e-5`
     across 20 random cells.
   - `optimizers.rs`: pure-Rust Augmented-Lagrangian projected-gradient optimizer
     with moving-asymptote step bounds (no `argmin` dependency added).
   - `constraints.rs`: `p`-norm/KS aggregation, nuclear limits, overhang filter.
   - `verify.rs`: pcm discrepancy + watertight STL verification gate.
   - `rom.rs`: snapshot POD via dense Gram/Jacobi eigensolve.
   - `bench.rs`: reduced 12-cell HTGR block generative benchmark.
2. **Geometry additions:** welded voxel iso-surface extraction with watertight
   topology check, binary STL and OBJ writers, deterministic RSA pebble packer.
3. **Advanced reactor models:** molten-salt/sodium EOS and metallic fuel data;
   ZBS/KTA/Wakao and liquid-metal correlations; 1D flowing precursor
   advection/diffusion + iodine/xenon sparging; PBMR recirculation equilibrium;
   hex-duct bowing, metallic fuel pin, and core-flowering grid expansion with
   finite-difference consistency and positive-Jacobian mesh checks.
4. **Python bridge:** Rust `FieldTensor` owning an `Arc<Array1<f64>>` and
   exposing CPU DLPack capsules that each allocate an independent owned
   `DLManagedTensor` with real deleter/capsule destructor retention, plus a
   read-only zero-copy NumPy view marked non-writeable; `DifferentiableReactor`
   exposes exact adjoint `value_and_grad`; packaged `splinther.torch`
   (`torch.autograd.Function`, host-list scalar/gradient transfer) and
   `splinther.jax` (`jax.custom_vjp`) adapters are gated on optional frameworks.
   Maturin mixed layout ships both `splinther_neutronics` and `splinther`
   namespace packages. DLPack remains CPU-only without GPU/VRAM or stream
   synchronization semantics (see `CAVEAT.md`).
5. **Ecosystem:** CLI `optimize`, `verify-design --mc-keff`, `export-cad`, `pbmr`,
   `msr`, `sfr`; GUI headless topology evolution/Pareto/report helpers;
   benchmarks and TOML schema sections; CI smoke commands.

## Verification & Caveats
Automated gates passing in CPU CI: SIMP chain-rule `<1e-7`, coupled adjoint
`<1e-5`, watertight STL positive-volume round-trip, ≥50 K reduced-surrogate
temperature reduction with feasible constraints, DLPack pointer identity,
gradient finite-difference checks, POD reconstruction, precursor mass
conservation, and negative flowering coefficient finite-difference consistency.
Post-audit fixes recorded in `CAVEAT.md`: DLPack capsule ownership/lifetime
and read-only NumPy views; shared optimize/verify/export iso-surface mesh;
explicit config validation and middle beta schedule; Nusselt C1 continuity;
20-variable deterministic GPT and 20-DOF structural adjoint FD checks;
analytical box-conduction series; 3σ Monte Carlo bounds; qualified CLI
surrogate PASS labels; runtime-only schema generation.

Not executable in this environment and explicitly recorded in `CAVEAT.md`:
full-core sparse coupled adjoint; real GPU MC/T-H verification and trust-region
MGXS updates; Torch/JAX `gradcheck`; NEA PBMR-400, MSRE/CNRS, and SFR
perturbation reference comparisons; GPU DLPack/VRAM; v1.0.0 packaging artifacts.
