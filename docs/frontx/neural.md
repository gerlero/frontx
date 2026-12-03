# frontx.neural

`frontx.neural.fit` uses collocation by default. Select the hp-VPINN to fit the
same profile using an elementwise weak form of the Boltzmann equation.

```python
from frontx import neural, solve

sol = neural.fit(D, o, theta, sigma, i=i, b=b, method="hp-vpinn")
forward = solve(sol.D, i=i, b=b)
```

The hp-VPINN uses 40 uniform elements and six Legendre test functions per
element. It trains for `max_steps` using 24 Gauss–Legendre nodes per element
and checks the final residual with 40 nodes per element.

Compare `forward(o)` with the measurements when inferring diffusivity. A small
weak residual can occur even when the fitted diffusivity gives a poor forward
prediction.

Two runnable examples demonstrate both methods.

- [Compare the fitted profile with an exact solution](examples/neural/exact.md)
- [Infer LETd diffusivity from experimental data and check it with the forward solver](examples/neural/Validity/letd.md)

::: frontx.neural
    options:
      show_source: true
      members: [Solution, fit]
      members_order: source
