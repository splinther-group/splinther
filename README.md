# SPLINTHER

Open-source differentiable nuclear multiphysics superapp. The workspace
currently implements Phases 0–5 as pragmatic, test-verified subsets; see
`CAVEAT.md` for the authoritative limitations and deferred hardware/reference
validation list.

## Workspace

- `crates/splinther-core` — units, compute backend, `FieldRegistry`, config schema, HDF5/XDMF I/O
- `crates/splinther-geom` — CSG, differentiable SDFs, unstructured meshes, TRISO lattice/packing
- `crates/splinther-data` — OpenMC-format HDF5 nuclides, secondary laws, depletion chain, helium EOS
- `crates/splinther-neutronics` — continuous-energy Monte Carlo transport, criticality eigenvalue,
  tallies, CRAM-16 depletion, TRISO double heterogeneity
- `crates/splinther-thermo` — 3D solid FVM conduction, 1D channels, porous media, pebble/liquid-metal correlations
- `crates/splinther-fuel` — TRISO thermo-mechanics, fission-gas diffusion, metallic pins, MSR Xe stripping
- `crates/splinther-mechanics` — `Hex8` thermo-elastic FEM, irradiation creep, mesh deformation, core flowering
- `crates/splinther-plant` — 1D BoP network, recuperated Brayton / Rankine cycles, PID load-following
- `crates/splinther-shielding` — photon/Klein-Nishina attenuation, CADIS/FW-CADIS weight windows, dose/DPA/activation
- `crates/splinther-opt` — SIMP/Helmholtz parameterization, coupled block-adjoint, MMA-style optimizer, POD-ROM, STL export
- `crates/splinther-cli` — typed TOML schema, `run`, `deplete`, `adjoint`, `transient`, `plant`, `shielding`, `optimize`, `verify-design`, `export-cad`, `pbmr`, `msr`, `sfr`
- `crates/splinther-py` — PyO3/NumPy bindings (`splinther_neutronics`) + CPU DLPack and optional Torch/JAX differentiable adapters
- `crates/splinther-gui` — native `egui` + `wgpu` editor/slicer/telemetry plus headless studio Pareto/topology helpers

## Quick start

```bash
# Phase 0 exit gate
cargo run -p splinther-cli -- --check-phase0 examples/htgr_pin_cell.toml

# Phase 1 eigenvalue run (synthetic fixtures are used automatically when the
# configured /opt ENDF/B-VIII.0 directory is absent)
cargo run -p splinther-cli -- run examples/htgr_triso_block.toml \
  --particles 200 --inactive 2 --active 3

# CRAM-16 depletion
cargo run -p splinther-cli -- deplete examples/htgr_triso_block.toml

# JSON Schema export
cargo run -p splinther-cli -- schema --out schema/splinther.schema.json

# Native GUI (Linux Wayland/X11 + wgpu)
cargo run -p splinther-gui -- examples/htgr_triso_block.toml
```

# Phase 2 deterministic + coupled commands
cargo run -p splinther-cli -- mgxs benchmarks/mhtgr350_coupled_steady.toml
cargo run -p splinther-cli -- adjoint benchmarks/mms_mg_diffusion.toml
cargo run -p splinther-cli -- coupled-steady benchmarks/mms_heat_conduction.toml

# Phase 3 fuel, mechanics, and 72-hour DLOFC transient
cargo run -p splinther-cli -- fuel benchmarks/triso_lame_benchmark.toml
cargo run -p splinther-cli -- mechanics benchmarks/mms_3d_thermoelasticity.toml
cargo run -p splinther-cli -- transient benchmarks/mhtgr350_dlofc_transient.toml

# Phase 4 Balance of Plant and shielding
cargo run -p splinther-cli -- plant benchmarks/htgr_brayton_cycle.toml
cargo run -p splinther-cli -- shielding benchmarks/shielding_concrete_attenuation.toml

# Numerical verification (run workspace tests)
cargo test --workspace

Python bindings:

```bash
maturin build --release --manifest-path crates/splinther-py/Cargo.toml
pip install target/wheels/splinther_neutronics-*.whl
pytest crates/splinther-py/tests -q
```

## Releases

Pushing a version tag (for example `git tag v0.1.0-alpha.0 && git push origin v0.1.0-alpha.0`)
or manually running the **Release Executable** GitHub Actions workflow builds
the Linux `x86_64` `splinther-cli` binary and attaches a `.tar.gz` archive plus
its `.sha256` checksum to the GitHub Releases page. Pre-release tags containing
`alpha`, `beta`, or `rc` are published as GitHub pre-releases.

## Documentation

The Quarto website documentation lives in `docs/` (project type `website`,
rendered to `docs/_site/` and deployed to GitHub Pages by
`.github/workflows/pages.yml`):

```bash
quarto preview docs
quarto render docs
```

Start with [docs/index.qmd](docs/index.qmd) or the published site at
<https://splinther-group.github.io/splinther/>. See `docs/adr/` (0001–0006) for
architecture and verification notes, and `CAVEAT.md` for known limitations. Phase 5 verification in CPU-only CI covers
reduced surrogate models; real GPU MC, Torch/JAX gradcheck, and PBMR/MSR/SFR
reference benchmarks remain external/hardware-gated follow-ups.
