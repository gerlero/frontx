import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import erfc

from frontx import Param, neural, solve
from frontx.models import LETd
from frontx.neural import _Quadrature


def test_weak_residuals() -> None:
    grid = _Quadrature(elements=4, modes=3, order=24)
    oi, i, b = 7.0, 0.2, 0.8

    def profile(x):
        return jnp.exp(-oi * x)

    def residuals(scale):
        def diffusivity(theta):
            return scale * (1 - jnp.log((theta - i) / (b - i))) / 2

        return grid.residuals(profile, diffusivity, i=i, b=b, oi=oi)

    moments = residuals(1.0)
    assert moments.shape == (4, 3)
    assert moments == pytest.approx(0, abs=2e-7)
    assert jax.jacfwd(residuals)(1.0) == pytest.approx(residuals(2.0), abs=2e-7)
    assert jnp.max(jnp.abs(residuals(2.0))) > 1e-3

    linear = grid.residuals(lambda x: 1 - x, lambda theta: 1.0, i=i, b=b, oi=oi)
    midpoints = (np.arange(4) + 0.5) / 4
    assert linear[:, 0] == pytest.approx(-midpoints / 8, abs=2e-7)


def test_unknown_method() -> None:
    o = jnp.array([0.0, 1.0])
    with pytest.raises(ValueError, match="Unknown neural fit method"):
        neural.fit(lambda theta: 1.0, o, 1 - o, i=0, b=1, method="other")  # ty: ignore[invalid-argument-type]


def test_exhausted_step_budget() -> None:
    o = jnp.array([0.0, 1.0])

    def D(theta):
        return 1.0

    with pytest.raises(eqx.EquinoxRuntimeError, match="physics loss did not converge"):
        sol = neural.fit(D, o, 1 - o, i=0, b=1, method="hp-vpinn", max_steps=0)
        jax.block_until_ready(sol)


def test_fit_diffusivity() -> None:
    o = np.linspace(0.0, 6.0, 48)
    i, b = 0.2, 0.8
    theta = i + (b - i) * erfc(o / np.sqrt(2))
    D = LETd(L=0, E=1, T=0, Dwt=Param(0.4, min=0), theta_range=(i, b))

    sol = neural.fit(
        D,
        o,
        theta,
        np.full_like(o, 0.002),
        i=i,
        b=b,
        oi=jnp.asarray(7.0),
        method="hp-vpinn",
        max_steps=40_000,
    )

    assert sol.D(0.5) == pytest.approx(0.5, abs=0.005)
    assert sol(2 * o, 4) == pytest.approx(theta, abs=1e-3)
    forward = solve(sol.D, i=i, b=b, itol=1e-6)
    assert forward(o) == pytest.approx(theta, abs=2e-3)
