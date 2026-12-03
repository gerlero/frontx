"""Exact solution test for the neural PINN (`frontx.neural.fit`).

This verifies the classic Philip (1960) case:
    D(theta) = (1 - log(theta)) / 2
whose exact solution is:
    theta(o) = exp(-o)

We check that the neural fit reproduces the reference curve.
"""

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import frontx
import frontx.neural

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("method", ["collocation", "hp-vpinn"])
def test_exact(method: Literal["collocation", "hp-vpinn"]) -> None:
    """The neural fit reproduces the exact exp(-o) solution within tolerance."""

    def D(
        theta: float
        | jax.Array
        | np.ndarray[tuple[int], np.dtype[np.floating | np.integer]],
    ) -> float | jax.Array:
        return (1 - jnp.log(theta)) / 2

    o = np.linspace(0, 20, 100)
    ref = np.exp(-o)

    sol = frontx.neural.fit(D, o, ref, i=0, b=1, method=method)

    assert sol(o) == pytest.approx(ref, abs=1e-3)
