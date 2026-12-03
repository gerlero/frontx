# Neural fit to an exact profile

For `D(theta) = (1 - log(theta)) / 2`, the exact profile is `theta(o) = exp(-o)`.
The example fits 100 samples on `0 ≤ o ≤ 20`, prints the maximum absolute
error at those points, and plots the fitted and exact profiles together.

Run the hp-VPINN with the examples extra installed.

```bash
python -m frontx.examples.neural.exact --method hp-vpinn
```

Omit `--method` to fit the same data with collocation.
