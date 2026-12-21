# GravMagSphere diagnostics

Run from the repository root with Python 3.13 or later and gfortran with OpenMP support. The standard checks use NumPy, SciPy, pandas, Matplotlib, mpmath and pyshtools.

```sh
python -m pip install -e '.[plot,validation]'
python diagnostics/run.py
```

The preview lists the commands without compiling or running the solvers. Run all five groups or select one or more by name.

```sh
python diagnostics/run.py --run
python diagnostics/run.py --run solver_convergence polygon_convergence
```

Each group writes to its own `output/` directory. Repeating a run replaces files with the same names. The launcher continues after a failed command and exits with a list of failures. A successful run means the scripts finished and any explicit tolerances passed. Review convergence curves and residuals separately.

## Analytical validation

[analytical_fields.py](analytical_validation/analytical_fields.py) compares direct summation and volume quadrature with the exterior fields of a uniform sphere at 0, 18 and 30 km. The sphere has a radius of 6 km and its center is 20 km below the surface. Increasing the number of polygon layers refines the geometry. A separate magnetic block shrinks at fixed moment to check the point dipole limit.

`analytical_fields.csv` gives the relative vector L2 error and maximum vector error in nT or mGal.

## Solver convergence

[gauss_legendre_compare.py](solver_convergence/gauss_legendre_compare.py) varies source mesh refinement, quadrature order and harmonic degree. Each case uses the same observation grid for all methods. The cases include magnetic and gravity fields, blocks and polygons, and altitudes of 0, 30 and 5000 km.

| Method | Calculation |
|---|---|
| `direct_sum` | Direct summation |
| `spectral` option 1 | Unnormalized dense regularized least squares |
| `spectral` option 2 | Schmidt semi-normalized harmonics |
| `spectral` option 3 | Fully normalized harmonics |
| `gauss_legendre` | Volume quadrature |

Check the reference convergence table in `output/README.md` before using the residuals. The script compares two composite quadrature resolutions and flags a relative difference of 1e-4 or larger. It saves the input cards, fields, metrics and convergence plot. See [normalization conventions](../docs/normalization_migration.md).

## Polygon convergence

- [Fixed limits and polygon](polygon_convergence/plot_fixed_polygon_compare.py) runs direct summation for the same rectangular source defined both ways. It saves component maps and errors. Use `--fixed FILE --polygon FILE` to plot existing single-body tables.
- [Boundary residuals](polygon_convergence/complexlarge_direct_vs_spectral_analysis.py) compares the large lunar polygon with spectral edge correction on and off. Hybrid evaluation is off. Use `--plots-only` to reuse the XYZ tables.
- [Vertex sweep](polygon_convergence/hybrid_vertex_sweep.py) compares hybrid evaluation off and forced on for regular and wavy polygons. The first vertex count meeting the error and timing criteria depends on the geometry and hardware.

See [magnetic coordinates](../docs/magnetic_coordinates.md) for the angle and component conventions.

## Harmonic validation

[coefficient_synthesis.py](harmonic_validation/coefficient_synthesis.py) compares radial, south and east components from identical Schmidt coefficients in gravmagpy and pyshtools at degrees 1, 12 and 48. The relative L2 tolerance is 1e-10.

[normalization_validation.py](harmonic_validation/normalization_validation.py) checks coefficient roundtrips and single-cell magnetic and gravity fields at degree 600 for spectral options 2 and 3. The [saved reference](harmonic_validation/reference_degree600.json) is separate from new results.

## Performance

[diagnostic_fortran.py](performance/diagnostic_fortran.py) benchmarks available compilers and sweeps spectral degrees 8 through 32. The sweep compares radial fields near and away from the polygon boundary. Both commands disable automatic degree selection, edge correction and hybrid evaluation and verify the degree used.

[scaling.py](performance/scaling.py) varies the number of source cells, observation points and harmonic degree separately. Timings include Python, file I/O and process startup after compilation. The default is three repeats.

## Native high degree

Run the [Schmidt validation](native_high_degree/README.md) separately. A degree argument selects one case. Omitting it starts the full resource-limited sweep. The historical results remain in `native_high_degree/` and new runs write to `native_high_degree/output/`.

```sh
python diagnostics/native_high_degree/native_high_degree.py 600
```

## Regional Ravat inversion

Run the synthetic recovery separately with `python diagnostics/ravat_l2resl1/run.py --demo --plot`. The [pipeline notebook](ravat_l2resl1/ravat_l2resl1_pipeline.ipynb) defaults to filtered wake data. Set `DEMO = True` for synthetic observations. See the [method guide](../docs/ravat.md).
