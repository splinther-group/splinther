"""JAX custom-VJP differentiable physics layer wrapping SPLINTHER's Rust
coupled block-adjoint engine.

Requires JAX (`pip install jax`). Gradients are exact discrete adjoint values
evaluated by the Rust engine. Parameter/gradient transfer uses host Python
lists (copies); use float64 x64 mode for tight comparisons.
"""

from __future__ import annotations

try:
    import jax
    import jax.numpy as jnp
except ImportError as exc:  # pragma: no cover - exercised when jax missing
    raise ImportError(
        "splinther.jax requires JAX; install it with `pip install jax`"
    ) from exc

import splinther_neutronics as _native


class DifferentiableReactor:
    """Wrap a TOML reactor definition as a JAX custom-VJP callable."""

    def __init__(self, toml_path: str):
        self.toml_path = str(toml_path)
        self.engine = _native.DifferentiableReactor.from_toml(self.toml_path)
        self.cells = int(self.engine.cells())

    def __call__(self, theta):
        return _make_value_and_grad(self.engine)(theta)


def _make_value_and_grad(engine):  # type: ignore[no-untyped-def]
    def value_fn(theta):
        values = [float(v) for v in theta.reshape(-1).tolist()]
        value, _ = engine.value_and_grad(values)
        return jnp.asarray(value, dtype=theta.dtype)

    def value_and_grad_fn(theta):
        values = [float(v) for v in theta.reshape(-1).tolist()]
        value, grad = engine.value_and_grad(values)
        return (
            jnp.asarray(value, dtype=theta.dtype),
            jnp.asarray(grad, dtype=theta.dtype).reshape(theta.shape),
        )

    @jax.custom_vjp
    def wrapped(theta):
        return value_fn(theta)

    def fwd(theta):
        values = [float(v) for v in theta.reshape(-1).tolist()]
        value, grad = engine.value_and_grad(values)
        grad_arr = jnp.asarray(grad, dtype=theta.dtype).reshape(theta.shape)
        return jnp.asarray(value, dtype=theta.dtype), (grad_arr,)

    def bwd(residual, cotangent):
        (grad_arr,) = residual
        return (cotangent * grad_arr,)

    wrapped.defvjp(fwd, bwd)
    return wrapped
