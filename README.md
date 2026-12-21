# SPLINTHER

Open-source differentiable nuclear multiphysics superapp (Phase 0 foundation +
Phase 1 standalone neutronics MVP).

## Workspace

- `crates/splinther-core` — units, compute backend, `FieldRegistry`, config schema, HDF5/XDMF I/O
- `crates/splinther-geom` — CSG, differentiable SDFs, unstructured meshes, TRISO lattice/packing
- `crates/splinther-data` — OpenMC-format HDF5 nuclides, secondary laws, depletion chain, helium EOS
- `crates/splinther-neutronics` — continuous-energy Monte Carlo transport, criticality eigenvalue,
  tallies, CRAM-16 depletion, TRISO double heterogeneity
- `crates/splinther-cli` — `run`, `deplete`, `schema`, and Phase 0 `--check-phase0` runner
- `crates/splinther-py` — PyO3/NumPy bindings (`splinther_neutronics`)
- `crates/splinther-gui` — native `egui` + `wgpu` TOML editor, 2D slicer, heatmap, live telemetry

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

See `docs/adr/0001-phase0-architecture.md` and `docs/adr/0002-phase1-architecture.md`
for architecture and verification notes.
