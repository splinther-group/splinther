"""SPLINTHER Python differentiable physics namespace (v1.0).

The compiled extension module is imported as ``splinther_neutronics``.
Optional deep-learning bridges live in ``splinther.torch`` and
``splinther.jax`` and import their third-party framework lazily.
"""

from __future__ import annotations

__all__ = ["torch", "jax"]
