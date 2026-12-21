<p align="center"><img src="docs/avatars/gravmagsphere_social_preview.png" height="400" alt="GravMagSphere logo"></p>

# GravMagSphere

GravMagSphere is a modernized Fortran magnetic and gravity solver and inversion toolkit. Its Python frontend, the `gravmagpy` package, provides source geometry, observation ingestion, bounded inversion, model execution, diagnostics, and plotting. Fortran provides the numerical field solvers and equivalent-dipole fitter.

The toolkit models finite blocks, polygonal bodies, and source layers on a spherical reference body with a configurable radius. Magnetic and gravity forward models share the same geometry and grid interfaces. The implemented inversion workflows fit magnetic source geometry and magnetization or equivalent point-dipole moments to observations at their actual three-dimensional positions.

## Forward methods and inversion

| Method | Fortran source / executable | Calculation |
|---|---|---|
| `direct_sum` | `gravmag_sphere_direct_sum` | Uses magnetic surface-charge quadrature or gravity midpoint-volume quadrature, summing contributions on a regular observation grid |
| `spectral` | `gravmag_sphere_spectral` | Unnormalized spherical-harmonic fit with dense regularized least squares and optional local/hybrid corrections |
| `gauss_legendre` | `gravmag_sphere_gauss_legendre` | Three options: unnormalized volume quadrature (1), Schmidt normalized harmonics (2), fully normalized harmonics (3) |
| `orbital` | `orbital.f90` shared library | Evaluates magnetic volume kernels at arbitrary observation positions for prediction and inversion |
| `dipole_grid` | `gravmag_sphere_dipole_grid_fit` | Fits equivalent magnetic point-dipole moments on a fixed source grid |

Choose a grid method with `run_sphere_model(..., solver="direct_sum")`, `solver="spectral"`, or `solver="gauss_legendre"`. Direct summation field calculations use single precision; the spectral, Gauss–Legendre, and orbital kernels use double precision. Resolution controls differ by method, so compare refined solutions when assessing accuracy. The [modeling guide](docs/sphere.md) and [solver comparison](diagnostics/README.md#solver-convergence) describe controls and limits.

`direct_sum` models extended blocks and polygonal bodies. Its magnetic surface patches and gravity volume cells are represented by weighted points for numerical integration; those points are determined by the body geometry and mesh resolution.

`fit_sources` uses Python optimization and the orbital Fortran kernel to fit finite-volume geometry and magnetization. `fit_equivalent_sources` calls the Fortran dipole-grid fitter. Gravity forward modeling is supported; these inversion interfaces currently target magnetic observations.

Python calls and the generic shell/batch runners accept the former `direct` selector as an alias for `direct_sum`, and `gauss` as an alias for `spectral`. Source files, executable names, and individual solver launchers use the canonical names.

## Repository layout

```text
src/gravmagpy/              Python frontend
  data.py                  wake-sorted LPMAG CSV ingestion
  geometry.py              spherical block geometry and coordinate conversion
  forward.py               double-precision orbital Fortran interface
  inversion.py             weighted geometry/magnetization fitting and output
  cards.py                 .in cards, grid runs, fitted-model export
  sphere.py                Python block/polygon models, equivalent volume grids, solver calls
  equivalent.py            Python interface to the equivalent dipole-grid fitter
  plotting.py              Bx/By/Bz/Btot grid and orbital-fit plots
  maps.py                  georeferenced GeoTIFF panels and equivalent-source maps
  utils/fortran.py          cached compilation and GravMagSphere executable calls
  utils/paths.py            input-relative output and figure destinations
fortran/
  orbital.f90              shared-library kernel for arbitrary spacecraft positions
  gravmag_sphere_*.f90      direct summation, spectral, quadrature, and dipole-fit backends
  gravmag_xyz_to_brtp.f90   Cartesian-to-spherical field conversion
examples/                  introductory models, notebooks and solver launchers
data/                      advanced case studies, observation workflows and datasets
Projects/moon/             Reiner Gamma models, visualization and comparisons
diagnostics/               analytical checks, solver convergence, benchmarks and inversion studies
docs/                      architecture, modeling, mapping, and execution guides
tests/                     numerical and integration checks
data/spice_kernels/         SPICE kernels, separate from package code
```

## Install

Use a virtual environment and an installed `gfortran` compiler, e.g.:

```bash
/user/venvs/gravmagpy/bin/python -m pip install -e '.[plot]'
```

To run the numerical checks, install the validation dependencies and execute the test suite.

```bash
/user/venvs/gravmagpy/bin/python -m pip install -e '.[plot,validation]'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg /user/venvs/gravmagpy/bin/python -m unittest discover -s tests -v
```

Gauss–Legendre option 2 retains the recent Schmidt implementation and its recorded test results. Option 3 extends the same routines to geodetic fully normalized harmonics. Select with `solver_options={"normalization": 1}`, `2`, or `3`; the default is `1`. [Normalization and migration checks](docs/normalization_migration.md) explain the preserved methods.

The historical Schmidt [native high-degree benchmark](diagnostics/native_high_degree/README.md) completed the full validation protocol at degrees 600, 1200, 2800, 4096, 5600, 8192, and 10000. Degree 10,000 took 27.79 minutes with eight threads on an Apple M4 Max. Degree 11200 passed the transform and gravity checks but reached the 30-minute protocol limit during the magnetic check.

Imports do not compile or run models. `build_fortran()` or the first forward call compiles into a temporary-directory cache keyed by source contents, compiler version, flags, and platform. Pass `compiler=` and `build_dir=` to `build_fortran` for other locations. Wheels include the Fortran source and compile locally when used, they do not include machine-specific binaries. See [the architecture notes](docs/architecture.md).

## Model magnetic and gravity fields

Define sources and observation grids in Python; the frontend generates input cards and runs the selected Fortran method:

```python
import numpy as np
from gravmagpy import equivalent_source_grid, sphere_model, run_sphere_model, write_model_input

sources = equivalent_source_grid(
    latitude_edges_deg=[6, 7, 8], longitude_edges_deg=[-61, -60, -59],
    depth_edges_km=[5, 10], magnetization_a_m=[1, 0, 0],
)
model = sphere_model(sources, latitude_deg=np.linspace(5, 9, 21),
                     longitude_deg=np.linspace(-62, -58, 21), altitude_km=40)
result = run_sphere_model(model, solver="direct_sum", solver_options={"refine_factor": 2})
bx, by, bz, btot = (result[key] for key in ("bx_nt", "by_nt", "bz_nt", "btot_nt"))
write_model_input(model, "output/equivalent_layer.in")
```

Use `block` or `polygon` for individual magnetic or gravity volumes. `fit_equivalent_sources(observations, depth_km=10, spacing_deg=(1, 1))` calls the Fortran dipole-grid fitter, using the same observation dictionary as `load_lpmag_csv`. It estimates point-dipole moments on a fixed grid; `fit_sources` instead optimizes finite-volume geometry. See the [Python modeling guide](docs/sphere.md) for runnable examples, units, regularization, and import/export.

### Spherical-harmonic (Gauss coefficient) crustal models

`read_gauss_coefficients` reads `n m g h` files [nT] such as Ravat et al. (2020) `LP1999_L1_d450.cof` (reference radius taken from its SHTOOLS-style header) or Purucker's `Sequential.cof` (no header: pass `radius_km`). The expansion is Schmidt semi-normalised, without the Condon-Shortley phase, with B = -grad V. `predict_gauss_field` returns the same `xyz_nt` / `rtp_nt` / `total_nt` dictionary as `predict_dipole_grid_field`. On maps, `gauss_angular_terms` runs the Legendre recursion once per point set; `gauss_field_from_terms` then gives any radius, scale factor, degree band or degree taper (`weights=w_n`) cheaply:

```python
import numpy as np
from gravmagpy import read_gauss_coefficients, gauss_angular_terms, gauss_field_from_terms, predict_gauss_field

ravat = read_gauss_coefficients("LP1999_L1_d450.cof")                    # radius_km 1737.4 from the header
lat, lon = np.meshgrid(np.linspace(1, 14, 261), np.linspace(296, 308, 241), indexing="ij")
terms = gauss_angular_terms(ravat, lat, lon, workers=8)                  # per-degree sums, radius-independent
b30 = gauss_field_from_terms(terms, 1737.4 + 30, reference_radius_km=1737.4, factor=1.35)   # (..., 3) Br, Btheta, Bphi
b30_low = gauss_field_from_terms(terms, 1737.4 + 30, reference_radius_km=1737.4, nmax=200)  # degrees 1-200 only
```

`dipole_gauss_coefficients(source_xyz_km, moments, nmax)` gives the exact Gauss coefficients of point dipoles, e.g. a `fit_multialtitude_dipoles` solution. Truncated to a model's degree, it shows the dipole field at that model's resolution, which is the fair comparison close above shallow sources.

Tests: `tests/test_gauss_coefficients.py` (Schmidt functions vs scipy and their normalisation, the degree-1 point-dipole limit, B = -grad V by finite differences, file reading, dipole coefficients vs the Fortran dipole kernel).

## Fortran input-card models

```python
from gravmagpy import run_grid_model
from gravmagpy.plotting import plot_fields

input_path = 'data/seafloor_spreading_cases/st_paul_symmetric_stripes.in'
result = run_grid_model(input_path, radius_km=6371.2, solver='direct_sum', options=(1,))
plot_fields(input_path, result['output_path'])
```

`build_fortran` supports `orbital`, `direct_sum`, `spectral`, `gauss_legendre`, `xyz_to_brtp`, and `dipole_grid`. `run_fortran` exposes the positional interfaces. Shell runners work from `examples`; their builds resolve the canonical files directly under `fortran`. Fortran `.in` files are supported directly. See [architecture and development direction](docs/architecture.md) and the [solver guide](examples/README.md). See [advanced data workflows](data/README.md) for terrestrial and Lunar Prospector cases. The [Reiner Gamma project](Projects/moon/README.md) compares lunar magnetic models at three altitudes.

Use `run_sphere_model(model, solver="gauss_legendre")` for the original volume method, or add `solver_options={"normalization": 2}` for Schmidt harmonics and `solver_options={"normalization": 3}` for fully normalized harmonics. Node orders and composite subdivisions are configurable, see the [Python modeling guide](docs/sphere.md). The [solver convergence script](diagnostics/README.md#solver-convergence) compares all five methods on matching grids at surface, orbital and far-field altitudes.

## Fit orbital measurements

```python
from pathlib import Path
from gravmagpy import load_lpmag_csv, fit_sources, save_fit, write_source_input

wake_dir = Path('/Users/danywaller/Projects/moon/lpmag_l1b_5s_avg/lp_mag_shadow_state')
observations = load_lpmag_csv(
    sorted(wake_dir.glob('ma*_nightside.csv')),
    latitude_range=(-27.5, -22.5), longitude_range=(-107.5, -102.5),
    altitude_range_km=(10, 130), wake_only=True, sigma_nt=1.0,
)
sources = [{
    'lat_deg': -25.0, 'lon_deg': -105.0,
    'lat_width_deg': 2.0, 'lon_width_deg': 2.0,
    'depth_top_km': 5.0, 'thickness_km': 5.0,
    'mx_a_m': 1.0, 'my_a_m': 1.0, 'mz_a_m': 1.0,
}]
bounds = [{
    'lat_deg': (-27, -23), 'lon_deg': (-107, -103),
    'depth_top_km': (1, 30),
    'mx_a_m': (-20, 20), 'my_a_m': (-20, 20), 'mz_a_m': (-20, 20),
}]
result = fit_sources(observations, sources, bounds, fit_background=True)
output_dir = wake_dir / 'output' / 'my_fit'
save_fit(result, observations, output_dir)
write_source_input(result['sources'], output_dir / 'sources.in')
```

Each observation retains its actual three-dimensional position and altitude. Omitted parameters stay fixed. Multiple source dictionaries fit multiple blocks together. `fit_background=True` fits one constant vector per file; supply `observations['groups']` for orbit/pass-specific offsets. The result reports convergence, residuals, bound activity, and Jacobian rank; the fitted geometry is conditional on the chosen source count, bounds, magnetization assumptions, and background model.

The runnable [real-data example](examples/lpmag/fit_wake.py) fits location, horizontal dimensions, depth, and magnetization, using the configured wake-data path above. The [synthetic example](examples/lpmag/synthetic_fit.py) generates a CSV with the same SEL column names at 20, 40, and 80 km and recovers a known source:

```bash
PYTHONPATH=src /Users/danywaller/code/venvs/gravmagpy/bin/python examples/lpmag/synthetic_fit.py
PYTHONPATH=src /Users/danywaller/code/venvs/gravmagpy/bin/python examples/lpmag/fit_wake.py
```

See the architecture's [LPMAG reference workflow](docs/architecture.md#lpmag-reference-workflow) for coordinate conventions, quality selection, uncertainties, priors, and practical limits, followed by the path to body-independent, multi-solver equivalent sources.

For geologic context maps, use `gravmagpy.maps.plot_equivalent_maps` to place the fitted equivalent field and source moments alongside GeoTIFF products. The [runnable map example](examples/lpmag/plot_equivalent_geotiffs.py) uses a local WAC mosaic and a 30 km magnetic-model map, [the mapping guide](docs/maps.md) explains CRS handling, spectral-map settings, and prediction at new altitudes. Install `.[maps]` for the optional Rasterio/Matplotlib dependencies.

## Tests and diagnostics

Run `python diagnostics/run.py` to preview the [solver diagnostics](diagnostics/README.md). Add `--run` to execute them. Package regression tests are in `tests/`.

Tests exercise the Fortran kernel against an independent point-dipole limit and the GravMagSphere surface-charge solver, quadrature convergence, magnetic cancellation, CSV handling, inversion, Python model/card compatibility, gravity and spectral calls, and equivalent-dipole fitting.

## Authors and acknowledgment

Primary author: [Dany Waller](https://danywaller.github.io), [dany.c.waller@gmail.com](mailto:dany.c.waller@gmail.com).

GravMag Sphere is based on legacy `sphere` program developed by Dr. Dhahanjay Ravat, modernized and modularized during his Fall 2018 EES-395 "Special Topics: Gravity and Magnetics" course at the University of Kentucky. Modifications are documented inline and output has been validated against last known working version of `sphere`.
