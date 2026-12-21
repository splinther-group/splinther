# splinther-neutronics Python bindings

Built with `maturin` from the `splinther-py` crate:

```bash
maturin build --release --manifest-path crates/splinther-py/Cargo.toml
pip install target/wheels/splinther_neutronics-*.whl
```

The wheel contains only `splinther-core`, `splinther-geom`, `splinther-data`,
`splinther-neutronics`, and the PyO3 extension. Long-running solve calls release
the Python GIL, and exported fields are zero-copy NumPy views backed by the
Rust `FieldRegistry` buffers.
