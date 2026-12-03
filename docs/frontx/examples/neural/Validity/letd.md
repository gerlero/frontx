# Fit LETd to experimental imbibition data

Fit a neural profile and the LETd diffusivity parameters together, weighting
the measurements by their reported uncertainties. The example then passes the
fitted diffusivity to `frontx.solve`, plots both profiles against the data,
and prints the reduced chi-squared for each. The forward result shows how
well the inferred diffusivity reproduces the measurements on its own.

Run the hp-VPINN with the examples extra installed.

```bash
python -m frontx.examples.neural.validity.letd --method hp-vpinn
```

Omit `--method` to fit the same data with collocation.
