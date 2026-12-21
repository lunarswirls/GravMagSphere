# Solver restoration and normalization validation

## Method mapping

| Public method | Implementation and provenance |
|---|---|
| `spectral` | Original unnormalized dense least-squares fit, restored exactly from `9b7e7ef` (the parent of the Schmidt conversion commit `45423d1`). |
| `gauss_legendre`, normalization **1** | Original nested volume quadrature from `398edc8`, with its numerical calculation unchanged. This remains the default. No harmonic basis is used. |
| `gauss_legendre`, normalization **2** | Recent Schmidt semi-normalized implementation from `398edc8`, moved from the spectral program into `gravmag_sphere_normalized.f90`. Retains native Fourier transforms, extended-range recurrences, automatic parameter selection, regularization, fixed gravity mass term, collective bodies, edge corrections, hybrid mode, diagnostics and memory preflight. |
| `gauss_legendre`, normalization **3** | Extension of the same implementation to geodetic fully normalized (4pi) harmonics. Analysis, vector norms, filtering, point evaluation and correction synthesis all use the selected normalization. |

Normalized options exclude the Condon–Shortley phase. The restored spectral method retains its original phase-bearing unnormalized recurrence. Both normalized options support magnetic and gravity inputs.

The real geodetic fully normalized basis is `F_lm = sqrt(2*l+1) * S_lm`, with `S_lm` the Schmidt semi-normalized basis. Projection norms scale by `2*l+1`. Coefficients scale inversely. The definitions follow [SHTOOLS normalization conventions](https://shtools.github.io/SHTOOLS/fortran-real-spherical-harmonics.html). These option numbers are specific to GravMagSphere and do not correspond to SHTOOLS's numerical selectors.

## Reference results

The [native high-degree results](../diagnostics/native_high_degree/README.md) use the historical Schmidt implementation. Its old `spectral` label corresponds to Gauss–Legendre option 2 today. The recorded timings and degree limits apply to that implementation.

The [degree-600 reference](../diagnostics/harmonic_validation/reference_degree600.json) includes a coefficient roundtrip and analytical magnetic and gravity fields for each normalized option. Each source uses a single cell. These checks isolate the transforms from finite-body discretization.

[Normalization tests](../tests/test_normalization.py) compare the public methods with [historical fields](../tests/fixtures/solver_method_baselines.json) and independent harmonic references.

## Repeating the checks

```sh
python diagnostics/run.py --run harmonic_validation
python diagnostics/run.py --run solver_convergence
```

See the [diagnostics guide](../diagnostics/README.md) for dependencies, outputs and the separate high-degree sweep.
