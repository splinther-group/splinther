# splinther-neutronics Python bindings

Built with `maturin` from the `splinther-py` crate:

```bash
maturin build --release --manifest-path crates/splinther-py/Cargo.toml
pip install target/wheels/splinther_neutronics-*.whl
```

The wheel contains the compiled PyO3 extension plus `splinther_neutronics`
and `splinther` namespace packages. The default `python` feature links
`splinther-core`, `splinther-neutronics`, `splinther-coupling`,
`splinther-plant`, `splinther-shielding`, and `splinther-opt` (plus `toml`,
PyO3, and NumPy). Long-running solve calls release the Python GIL, and exported
fields are read-only zero-copy NumPy views backed by Rust-owned buffers.
`--no-default-features` builds an empty placeholder library without the Python
dependencies.
