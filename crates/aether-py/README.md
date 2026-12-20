# aether-neutronics Python bindings

Built with `maturin` from the `aether-py` crate:

```bash
maturin build --release --manifest-path crates/aether-py/Cargo.toml
pip install target/wheels/aether_neutronics-*.whl
```

The wheel contains only `aether-core`, `aether-geom`, `aether-data`,
`aether-neutronics`, and the PyO3 extension. Long-running solve calls release
the Python GIL, and exported fields are zero-copy NumPy views backed by the
Rust `FieldRegistry` buffers.
