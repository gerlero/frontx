"""Physics-Informed Neural Network (PINN) utilities for Frontx.

This module provides the public API to train a PINN and to evaluate the learned
solution. The internal training network is implementation detail; consumers
should use the :class:`Solution` class (immutable wrapper around the trained
network) and the :func:`fit` routine to obtain it.

The PINN models a scalar mapping ``o -> theta(o)`` constrained by data and a
physics residual defined via a diffusivity-like callable ``D``.
"""

from collections.abc import Callable
from typing import Literal, cast, override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree
from numpy.polynomial.legendre import leggauss, legvander

from ._boltzmann import AbstractSolution, boltzmannmethod
from ._util import vmap

__all__ = ["Solution", "fit"]


class _PINN(eqx.Module):
    D: Callable[
        [
            float
            | jax.Array
            | np.ndarray[tuple[int], np.dtype[np.floating | np.integer]]
        ],
        float | jax.Array | np.ndarray[tuple[int], np.dtype[np.floating | np.integer]],
    ]
    _net: eqx.nn.MLP = eqx.field(
        default_factory=lambda: eqx.nn.MLP(
            "scalar",
            "scalar",
            8,
            3,
            jax.nn.tanh,
            key=jax.random.PRNGKey(1199692436803635474),  # = hash("frontx"))
        )
    )

    def __call__(
        self,
        x: float
        | jax.Array
        | np.ndarray[tuple[int], np.dtype[np.floating | np.integer]],
    ) -> jax.Array:
        return 2 * jax.nn.sigmoid(-x * jax.nn.softplus(vmap(self._net)(x)))  # ty: ignore[invalid-argument-type]

    def data_loss(
        self,
        x_data: jax.Array | np.ndarray[tuple[int], np.dtype[np.floating | np.integer]],
        y_data: jax.Array | np.ndarray[tuple[int], np.dtype[np.floating | np.integer]],
        /,
        y_sigma: float
        | jax.Array
        | np.ndarray[tuple[int], np.dtype[np.floating | np.integer]] = 1,
    ) -> jax.Array:
        return jnp.mean(((self(x_data) - y_data) / (y_sigma)) ** 2)

    def physics_residuals(
        self, /, *, i: float | jax.Array, b: float | jax.Array, oi: float | jax.Array
    ) -> jax.Array:
        x = jnp.linspace(0, 1, 501)[1:]

        lhs = -x / 2 * vmap(jax.grad(self))(x)
        rhs = (
            vmap(
                jax.grad(
                    lambda x: self.D(i + (b - i) * self(x)) * vmap(jax.grad(self))(x)
                )
            )(x)
            / oi**2
        )

        return lhs - rhs

    def physics_loss(
        self,
        /,
        *,
        i: float | jax.Array,
        b: float | jax.Array,
        oi: float | jax.Array,
        residual_cutoff: float | jax.Array = jnp.inf,
    ) -> jax.Array:
        residuals = self.physics_residuals(i=i, b=b, oi=oi)

        residuals = jnp.where(
            jnp.abs(residuals) > residual_cutoff,
            jnp.nan,
            residuals,
        )

        return jnp.nanmean(residuals**2) + self(1.0) ** 2 + jax.grad(self)(1.0) ** 2


def _train_collocation(
    net: _PINN,
    data_loss: Callable[[_PINN], jax.Array],
    optim: optax.GradientTransformation,
    *,
    i: float | jax.Array,
    b: float | jax.Array,
    oi: float | jax.Array,
    max_steps: int | jax.Array,
) -> _PINN:
    initial_data_loss = data_loss(net)
    trainable_net, static_net = eqx.partition(net, eqx.is_array)
    opt_state = optim.init(trainable_net)

    def loss(
        trainable_net: _PINN,
        *,
        step: int | jax.Array,
        residual_cutoff: float | jax.Array = jnp.inf,
    ) -> jax.Array:
        net = eqx.combine(trainable_net, static_net)

        physics_loss = net.physics_loss(
            i=i, b=b, oi=oi, residual_cutoff=residual_cutoff
        )

        lambda_ = initial_data_loss * 10 ** (-2 + step / 100_000)

        return data_loss(net) + lambda_ * physics_loss

    def train_step(
        trainable_net: _PINN,
        opt_state: optax.OptState,
        step: int | jax.Array,
        physics_loss: float | jax.Array,
        residual_cutoff: float | jax.Array,
    ) -> tuple[_PINN, optax.OptState, int | jax.Array, jax.Array, jax.Array]:
        net = eqx.combine(trainable_net, static_net)

        residuals = net.physics_residuals(i=i, b=b, oi=oi)
        spike_score = (
            jnp.max(jnp.abs(residuals)) - jnp.percentile(jnp.abs(residuals), 99)
        ) / (jnp.median(jnp.abs(jnp.abs(residuals) - jnp.median(jnp.abs(residuals)))))
        residual_cutoff = jax.lax.select(
            (step >= 50_000) & (residual_cutoff == jnp.inf) & (spike_score > 200),
            jnp.mean(jnp.abs(residuals)),
            residual_cutoff,
        )

        physics_loss = net.physics_loss(
            i=i, b=b, oi=oi, residual_cutoff=residual_cutoff
        )

        grads = jax.grad(loss)(
            trainable_net,
            step=step,
            residual_cutoff=residual_cutoff,
        )

        updates, opt_state = optim.update(grads, opt_state)

        trainable_net = eqx.apply_updates(trainable_net, updates)

        return trainable_net, opt_state, step + 1, physics_loss, residual_cutoff

    physics_loss_target = 1e-5

    trainable_net, opt_state, _, physics_loss, _ = jax.lax.while_loop(
        lambda val: (val[2] <= max_steps) & (val[3] > physics_loss_target),
        lambda val: train_step(*val),
        (
            trainable_net,
            opt_state,
            0,
            jnp.inf,
            jnp.inf,
        ),
    )

    trainable_net = eqx.error_if(
        trainable_net,
        physics_loss > physics_loss_target,
        "Physics loss did not converge",
    )

    return eqx.combine(trainable_net, static_net)


class _Quadrature(eqx.Module):
    """Integrate Legendre bubbles P[k+1] - P[k-1] on uniform elements.

    Each bubble has reference derivative (2k + 1) P[k]. Mapping that
    derivative to the element cancels the Jacobian of the quadrature weights.
    """

    x: jax.Array
    weighted_tests: jax.Array
    weighted_derivatives: jax.Array

    def __init__(self, *, order: int, elements: int = 40, modes: int = 6) -> None:
        nodes, weights = leggauss(order)
        polys = legvander(nodes, modes + 1)
        self.x = jnp.asarray(
            (np.arange(elements)[:, None] + (nodes + 1) / 2) / elements
        )
        self.weighted_tests = jnp.asarray(
            weights[:, None] * (polys[:, 2:] - polys[:, :-2]) / (2 * elements)
        )
        self.weighted_derivatives = jnp.asarray(
            weights[:, None] * polys[:, 1:-1] * (2 * np.arange(1, modes + 1) + 1)
        )

    def residuals(self, profile, D, *, i, b, oi) -> jax.Array:
        u, du = jax.vmap(jax.value_and_grad(profile))(self.x.ravel())
        flux = jax.vmap(D)(i + (b - i) * u) * du / oi**2
        return (
            flux.reshape(self.x.shape) @ self.weighted_derivatives
            - (self.x * du.reshape(self.x.shape) / 2) @ self.weighted_tests
        )


def _train_hp_vpinn(
    net: _PINN,
    data_loss: Callable[[_PINN], jax.Array],
    optim: optax.GradientTransformation,
    *,
    i: float | jax.Array,
    b: float | jax.Array,
    oi: float | jax.Array,
    max_steps: int | jax.Array,
) -> _PINN:
    """https://github.com/btourn/hpvpinn-capillarity"""
    params, static = eqx.partition(net, eqx.is_array)
    grid = _Quadrature(order=24)
    initial_weight = 0.01 * data_loss(net)

    def physics_loss(params, grid):
        model = eqx.combine(params, static)
        residuals = grid.residuals(model, model.D, i=i, b=b, oi=oi)
        end, slope = jax.value_and_grad(model)(1.0)
        return jnp.mean(residuals**2) + 10 * (end**2 + slope**2)

    def step(k, state):
        params, opt_state, weight = state
        data_grads = jax.grad(lambda p: data_loss(eqx.combine(p, static)))(params)
        physics_grads = jax.grad(physics_loss)(params, grid)
        target = jnp.max(jnp.abs(ravel_pytree(data_grads)[0])) / (
            jnp.mean(jnp.abs(ravel_pytree(physics_grads)[0])) + 1e-8
        )
        weight = 0.9 * weight + 0.1 * jnp.clip(target, 1e-6, 1e9)
        blend = jnp.minimum(k / 20_000, 1)
        scheduled = initial_weight * 10 ** (jnp.minimum(k, 20_000) / 100_000)
        physics_weight = (1 - blend) * scheduled + blend * weight
        grads = jax.tree.map(
            lambda d, p: d + physics_weight * p, data_grads, physics_grads
        )
        updates, opt_state = optim.update(grads, opt_state)
        return eqx.apply_updates(params, updates), opt_state, weight

    params, _, _ = jax.lax.fori_loop(
        0, max_steps, step, (params, optim.init(params), initial_weight)
    )
    loss = physics_loss(params, _Quadrature(order=40))
    params = eqx.error_if(
        params, ~(loss <= 1e-5), "Held-out hp-VPINN physics loss did not converge"
    )
    return eqx.combine(params, static)


class Solution(AbstractSolution):
    """Trained PINN solution wrapper.

    This class exposes a callable solution ``theta(o)`` together with its
    configuration. The underlying neural network and training logic are
    internal; users typically obtain an instance via :func:`fit`.

    The solution maps an observable/coordinate ``o`` to a scalar response
    constrained to lie between ``i`` and ``b`` after a normalized transform.
    The scaling parameter ``oi`` provides a characteristic range for ``o`` and
    is used to normalize inputs during training and inference.

    Attributes:
        oi: Characteristic scale used to normalize inputs ``o`` (``x = o/oi``).
    """

    _oi: float | jax.Array
    _net: _PINN
    _i: float | jax.Array
    _b: float | jax.Array

    def __init__(
        self,
        net: _PINN,
        *,
        i: float | jax.Array,
        b: float | jax.Array,
        oi: float | jax.Array,
    ) -> None:
        """Initialize a :class:`Solution`.

        Args:
            net: Trained internal PINN network (implementation detail).
            i: Lower bound (baseline) of the response range.
            b: Upper bound (saturation) of the response range.
            oi: Characteristic input scale used for normalization.
        """
        self._net = net
        self._i = i
        self._b = b
        self._oi = oi
        super().__init__()

    @override
    @property
    def D(
        self,
    ) -> Callable[
        [
            float
            | jax.Array
            | np.ndarray[tuple[int, ...], np.dtype[np.floating | np.integer]]
        ],
        float
        | jax.Array
        | np.ndarray[tuple[int, ...], np.dtype[np.floating | np.integer]],
    ]:
        """Return the diffusivity-like callable used in the physics term.

        Returns:
            A callable that accepts a scalar/array and returns a scalar/array
            with the same broadcastable shape. It is the same function that was
            passed to :func:`fit` as ``D``.
        """
        return cast(
            Callable[
                [
                    float
                    | jax.Array
                    | np.ndarray[tuple[int, ...], np.dtype[np.floating | np.integer]]
                ],
                float
                | jax.Array
                | np.ndarray[tuple[int, ...], np.dtype[np.floating | np.integer]],
            ],
            self._net.D,
        )

    @override
    @boltzmannmethod
    def __call__(
        self,
        o: float
        | jax.Array
        | np.ndarray[tuple[int], np.dtype[np.floating | np.integer]],
    ) -> jax.Array:
        """Evaluate the trained solution at input ``o``.

        The input is clipped to ``[0, oi]`` (after normalization) and the
        network prediction is rescaled back to the original range ``[i, b]``.

        Args:
            o: Input coordinate(s) at which to evaluate the solution.

        Returns:
            The predicted response with the same shape broadcasting as ``o``.
        """
        x = jnp.clip(o / self._oi, 0, 1)

        return self._i + (self._b - self._i) * self._net(x)

    @override
    @property
    def oi(self) -> float | jax.Array:
        return self._oi


@eqx.filter_jit
def fit(
    D: Callable[
        [
            float
            | jax.Array
            | np.ndarray[tuple[int], np.dtype[np.floating | np.integer]]
        ],
        float | jax.Array | np.ndarray[tuple[int], np.dtype[np.floating | np.integer]],
    ],
    o: jax.Array | np.ndarray[tuple[int], np.dtype[np.floating | np.integer]],
    theta: jax.Array | np.ndarray[tuple[int], np.dtype[np.floating | np.integer]],
    /,
    sigma: float
    | jax.Array
    | np.ndarray[tuple[int], np.dtype[np.floating | np.integer]]
    | None = None,
    *,
    i: float | jax.Array,
    b: float | jax.Array,
    oi: float | jax.Array | None = None,
    max_steps: int | jax.Array = 300_000,
    method: Literal["collocation", "hp-vpinn"] = "collocation",
) -> Solution:
    """Train a PINN against data and physics, returning a callable solution.

    This routine fits a physics-informed neural network using paired data
    ``(o, theta)`` and a weighted physics residual.
    Inputs are normalized by ``oi`` and outputs are scaled to ``[i, b]``.
    Collocation stops when its physics loss reaches the target. The hp-VPINN
    runs for ``max_steps`` and checks its final loss at a higher quadrature order.

    Args:
        D: Diffusivity-like callable used in the physics residual.
        o: Input coordinates (1D array-like). Typically monotonically increasing.
        theta: Target responses aligned with ``o``.
        sigma: Optional observational noise (scalar or array-like) to weight the
            data loss. If ``None``, unit weight is used.
        i: Lower bound (baseline) of the response range.
        b: Upper bound (saturation) of the response range.
        oi: Optional input scale. If ``None``, it defaults to ``1.05 * o[-1]``.
        max_steps: Maximum number of optimization steps.
        method: Use ``"collocation"`` for a pointwise residual or ``"hp-vpinn"``
            for an elementwise weak residual with gradient balancing.

    Returns:
        A :class:`Solution` object wrapping the trained network.

    Raises:
        ValueError: If the method is unknown.
        RuntimeError: If the physics loss misses the method's convergence target.
        AssertionError: If internal normalization parameters are missing.
    """
    if method == "collocation":
        train = _train_collocation
    elif method == "hp-vpinn":
        train = _train_hp_vpinn
    else:
        raise ValueError(f"Unknown neural fit method {method!r}")

    if oi is None:
        oi = o[-1] * 1.05

    assert oi is not None

    net = _PINN(D)

    x_data = o / oi
    y_data = (theta - i) / (b - i)
    y_sigma = sigma / (b - i) if sigma is not None else 1

    optim = optax.adam(
        learning_rate=optax.exponential_decay(1e-3, 100_000, 0.1, end_value=1e-4)
    )

    def data_loss(model: _PINN) -> jax.Array:
        return model.data_loss(x_data, y_data, y_sigma=y_sigma)  # ty: ignore[invalid-argument-type]

    net = train(net, data_loss, optim, i=i, b=b, oi=oi, max_steps=max_steps)
    return Solution(net, i=i, b=b, oi=oi)
