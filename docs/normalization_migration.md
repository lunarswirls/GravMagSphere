# Spherical harmonic normalization

Use `spectral` for spherical harmonics and `gauss_legendre` for volume quadrature. We use the same three spectral options in Python, Fortran and the shell scripts.

| Option | Python name | Method |
|---|---|---|
| 1 (default) | `unnormalized` | Dense regularized least squares on a regular latitude and longitude grid |
| 2 | `schmidt` | Schmidt semi-normalized harmonics |
| 3 | `fully_normalized` | Geodetic fully normalized harmonics (4π) |

## Updating an existing model

If you specified Schmidt or fully normalized harmonics, change the solver to `spectral` and keep the normalization and harmonic controls. For volume integration, keep `gauss_legendre` and remove the normalization setting. The input cards stay the same.

```python
schmidt = run_sphere_model(model, solver="spectral", solver_options={"normalization": 2})
volume = run_sphere_model(model, solver="gauss_legendre")
```

For the [Fortran executables](../fortran/README.md), append `--normalization 2` or `--normalization 3` after the spectral controls. Omit the four volume placeholders used in earlier calls. All three spectral options use the same default output filename. Give each run a different output path to keep all three fields.

## Conventions

Option 1 retains the Condon–Shortley phase. Options 2 and 3 exclude it and use Gauss–Legendre nodes in latitude and Fourier transforms in longitude. This quadrature projects the sampled field onto spherical harmonics. The separate `gauss_legendre` solver integrates over the source volume.

The real geodetic fully normalized basis is `F_lm = sqrt(2*l+1) * S_lm`, with `S_lm` the Schmidt semi-normalized basis. Projection norms scale by `2*l+1`. Coefficients scale inversely. The definitions follow [SHTOOLS normalization conventions](https://shtools.github.io/SHTOOLS/fortran-real-spherical-harmonics.html). These option numbers are specific to GravMagSphere and do not correspond to SHTOOLS's numerical selectors.

## Reference results

The [native high-degree results](../diagnostics/native_high_degree/README.md) use the historical Schmidt implementation. Use `spectral` option 2 to repeat those checks. The recorded timings and degree limits apply to that implementation.

The [degree-600 reference](../diagnostics/harmonic_validation/reference_degree600.json) includes a coefficient roundtrip and analytical magnetic and gravity fields for each normalized option. Each source uses a single cell. These checks isolate the transforms from finite-body discretization.

[Normalization tests](../tests/test_normalization.py) compare the public methods with [historical fields](../tests/fixtures/solver_method_baselines.json) and independent harmonic references.

## Repeating the checks

```sh
python diagnostics/run.py --run harmonic_validation
python diagnostics/run.py --run solver_convergence
```

See the [diagnostics guide](../diagnostics/README.md) for dependencies, outputs and the separate high-degree sweep.
