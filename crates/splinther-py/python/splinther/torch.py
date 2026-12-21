"""PyTorch differentiable physics layer wrapping SPLINTHER's Rust coupled
block-adjoint engine.

Requires PyTorch (`pip install torch`). The custom autograd Function returns a
scalar coupled objective; backward calls the exact Rust adjoint gradient.
This adapter transfers the parameter vector through host Python lists (copies);
true zero-copy DLPack tensors are exposed separately by `FieldTensor`.
"""

from __future__ import annotations

try:
    import torch
except ImportError as exc:  # pragma: no cover - exercised when torch missing
    raise ImportError(
        "splinther.torch requires PyTorch; install it with `pip install torch`"
    ) from exc

import splinther_neutronics as _native


class _CoupledObjective(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta, engine):  # type: ignore[no-untyped-def]
        values = theta.detach().to("cpu", torch.float64).reshape(-1).tolist()
        value, grad = engine.value_and_grad(list(values))
        ctx.engine = engine  # type: ignore[attr-defined]
        ctx.theta_values = list(values)  # type: ignore[attr-defined]
        ctx.grad_values = list(grad)  # type: ignore[attr-defined]
        ctx.input_shape = theta.shape  # type: ignore[attr-defined]
        return torch.tensor(value, dtype=theta.dtype, device=theta.device)

    @staticmethod
    def backward(ctx, grad_output):  # type: ignore[no-untyped-def]
        grad_tensor = torch.tensor(
            ctx.grad_values, dtype=torch.float64, device=grad_output.device
        )
        return (grad_output * grad_tensor).reshape(ctx.input_shape), None


class DifferentiableReactor:
    """Wrap a TOML reactor definition as a PyTorch differentiable layer."""

    def __init__(self, toml_path: str):
        self.toml_path = str(toml_path)
        self.engine = _native.DifferentiableReactor.from_toml(self.toml_path)
        self.cells = int(self.engine.cells())

    def __call__(self, theta):  # type: ignore[no-untyped-def]
        return _CoupledObjective.apply(theta, self.engine)
