# Python modeling with GravMagSphere

The `gravmagpy` package is the Python frontend for GravMagSphere. The Fortran programs live directly in `fortran/` and support both executable/input-card workflows and a named, dictionary-based Python interface. Python handles model construction, validation, file translation, and result assembly. Fortran performs the forward calculations and equivalent-dipole fit.

## Blocks, polygons, and equivalent volume grids

```python
import numpy as np
from gravmagpy import block, polygon, equivalent_source_grid, sphere_model, run_sphere_model

sources = [
    block(latitude_deg=(6, 7), longitude_deg=(-61, -60), depth_km=(5, 10),
          magnetization_a_m=(1, -0.5, 0.2), name="western source"),
    polygon(vertices_lat_lon=[(7, -60), (8, -59), (7, -58)], depth_km=(3, 8),
            magnetization_a_m=(-1, 0.2, 0.5), name="eastern source"),
]
model = sphere_model(sources, latitude_deg=np.linspace(5, 9, 21),
                     longitude_deg=np.linspace(-62, -57, 26), altitude_km=40, radius_km=1737.4)
result = run_sphere_model(model, solver="direct_sum", solver_options={"refine_factor": 2})
bx, by, bz, btot = (result[key] for key in ("bx_nt", "by_nt", "bz_nt", "btot_nt"))
```

`block` and `polygon` return editable dictionaries, and `sphere_model` copies and validates them. Validation is repeated before export/execution, so edits to a model are checked. Models can also be serialized with the standard `json` module. Unknown source or solver-option keys are rejected to catch misspellings.

Latitude/longitude are degrees, east-positive. Positions, source depths, and reference radius use km. Depth bounds are `(top, bottom)` below the reference surface, not below the spacecraft. Magnetization is a uniform **planet-fixed Cartesian vector in A/m**, not a local north/east/down vector. For gravity, supply `density_kg_m3` instead of magnetization. Magnetic and gravity sources require separate models because their output units differ.

Observation axes must be increasing, uniformly spaced one-dimensional arrays. Use an unwrapped longitude axis for an antimeridian-crossing grid, for example `[179, 180, 181]`; do not repeat the same meridian at both ends of a global grid. Individual sources must avoid the poles and span less than 180 degrees longitude. Split larger regions into cells. Polygon vertices are ordered boundary coordinates, optionally with the first vertex repeated to close the polygon; use simple, non-self-intersecting footprints.

`equivalent_source_grid` generates finite-volume cells from edges:

```python
magnetization = np.zeros((1, 2, 3, 3))
magnetization[..., 0] = [1, -1, 1]
sources = equivalent_source_grid(
    latitude_edges_deg=[6, 7, 8], longitude_edges_deg=[-62, -61, -60, -59],
    depth_edges_km=[5, 10], magnetization_a_m=magnetization,
    mesh={"radial": 4, "latitude": 12, "longitude": 12},
)
```

Property arrays broadcast to `(ndepth, nlat, nlon, 3)` for magnetization or `(ndepth, nlat, nlon)` for density. A single vector/scalar gives a uniform layer. Cells are returned in depth-major, then latitude, then longitude order. This function constructs a source model, it does not infer the properties from observations. A finite-volume magnetization in A/m is distinct from a point-dipole moment in A-m².

## Solver controls and results

`run_sphere_model` generates input cards and executes the selected Fortran tool. No user-managed files are required. Pass `output_dir="output/my_model"` to retain `model.in` and `field.txt` for inspection or plotting.

`solver="direct_sum"` evaluates extended bodies through direct summation of numerical integration elements. Magnetic mode approximates the surface-charge integral with charges at top/bottom patch centers and side-wall triangle centroids. Gravity mode uses midpoint-volume quadrature with each cell represented by its mass at the midpoint. The mesh controls these integration points, the source model remains a finite block or polygonal body. The former `direct` selector is a supported alias.

Direct summation options: `refine_factor`, `source_nlat`, `source_nlon`, and `source_nr`. The last three default to zero, meaning the per-source `mesh` settings are used. Default mesh is `radial=4, latitude=16, longitude=16`; horizontal sampling is multiplied by `refine_factor`.

The direct_sum magnetic solver orients side-wall surface charges from the polygon winding in unwrapped longitude/latitude coordinates. This supports concave footprints in either vertex order, with optional repeated closing vertices. Horizontal and radial refinement still control integration accuracy.

Spectral options use the Fortran names: `lmax`, `refine_factor`, `ntheta_fit`, `nphi_fit`, `reg_lambda`, `reg_power`, `source_nlat`, `source_nlon`, `source_nr`, `auto_mode`, `joint_strength`, `edge_correction`, `hybrid_mode`, `hybrid_band_deg`, `complex_vertex_threshold`, and `hybrid_transition_deg`. Defaults match the executable. Set `auto_mode=0` to prevent its automatic parameter selection. Compiler/cache/timeout options can be passed through as keyword arguments.

`solver="spectral"` restores the original pre-Schmidt method from commit `9b7e7ef`: unnormalized associated Legendre functions (including the Condon–Shortley phase), a regular latitude/longitude fitting grid, and dense regularized normal equations. It retains the historical gravity mass term and local/hybrid controls. Its dense storage and unnormalized recurrence are intended for the original low-degree use; the high-degree results below apply to Gauss–Legendre option 2. Python reports `normalization="unnormalized"` and `spectral_algorithm="dense_regularized_least_squares"`.

`solver="gauss_legendre"` provides three explicit options, selected by `solver_options["normalization"]`:

| Option | Name | Calculation and controls |
|---|---|---|
| **1** (default) | `"unnormalized"` | Original nested volume quadrature; no spherical-harmonic normalization. Uses `radial_order`, `latitude_order`, `longitude_order`, `subdivisions`. |
| **2** | `"schmidt"` | Recent Schmidt semi-normalized Gauss–Legendre/Fourier solver for geomagnetism, including extended-range arithmetic, automatic selection, damping, gravity mass term, and local/hybrid corrections. Uses the harmonic controls listed above. |
| **3** | `"fully_normalized"` (also `"4pi"`) | Geodetic fully normalized version of option 2 for gravimetry, with the same harmonic controls. |

All three options support both magnetic and gravity inputs. The convention is chosen explicitly, not inferred from material type. Quadrature controls belong to option 1; harmonic controls belong to options 2 and 3. Unknown or incompatible controls are rejected.

```python
# Original non-normalized volume method, unchanged numerical calculation:
original = run_sphere_model(model, solver="gauss_legendre", solver_options={
    "normalization": 1, "radial_order": 8, "latitude_order": 16,
    "longitude_order": 16, "subdivisions": 2,
})
# All recent Schmidt work and controls:
geomagnetic = run_sphere_model(model, solver="gauss_legendre", solver_options={
    "normalization": 2, "lmax": 24, "auto_mode": 0,
    "edge_correction": 0, "hybrid_mode": 0,
})
# Fully normalized harmonic solver:
gravimetric = run_sphere_model(model, solver="gauss_legendre", solver_options={
    "normalization": 3, "lmax": 24, "auto_mode": 0,
    "edge_correction": 0, "hybrid_mode": 0,
})
```

Options 2 and 3 exclude the Condon–Shortley phase. Option 2 uses
`S_lm = sqrt((2-delta_m0)*(l-m)!/(l+m)!) * P_lm`, where `P_lm` here excludes the phase.
Option 3 uses `F_lm = sqrt(2*l+1) * S_lm`, the [geodetic 4pi convention](https://shtools.github.io/SHTOOLS/fortran-real-spherical-harmonics.html).
The same degree factor scales the colatitude derivatives and azimuthal quotients; the projection norm scales by `2*l+1`, and the fitted coefficients scale inversely. This is applied during analysis, filtering, correction synthesis and final point synthesis, rather than relabeling output. Corresponding coefficients represent the same physical field. Normalization alone does not remove harmonic truncation or source-mesh error.

The following native algorithm details apply to Gauss–Legendre options **2 and 3**.

The native Gauss–Legendre/Fourier solver samples at Gauss–Legendre colatitudes and equally spaced longitudes. It raises `ntheta_fit` to at least `lmax+1` and rounds `nphi_fit` upward to a power of two at least `2*lmax+1`. Automatic selection uses the highest candidate degree, `lmax+6`, to set these bounds. These are minimum transform counts for band-limited vector potentials. Actual source fields have power above the truncation, so increase the fitting grid independently to check aliasing.

For constant `joint_strength=j`, each real Schmidt vector basis function has squared norm `d_l = 4*pi*((l+1)**2+j*l*(l+1))/(2*l+1)`. Orthogonality makes the global coefficient projection diagonal. The raw coefficient is multiplied by `1/(1+reg_lambda*(l/lmax)**reg_power+floor/d_l)`, where `floor` is machine epsilon times the mean diagonal over all fitted coefficients. Automatic selection reuses one transform, evaluates 36 degree/damping/exponent combinations, and uses the trace of this diagonal filter as its effective degrees of freedom. The local edge-correction system remains a separate small dense solve.

The recurrence implements Fukushima-style extended-range arithmetic with double mantissas and integer exponents in radix `2**512`. It scales sectoral quotient seeds and carries the functions, colatitude derivatives, and azimuthal quotients together. Intermediate values below the ordinary floating-point range remain available to the recurrence even when their current contribution rounds to zero. This extends exponent range, not mantissa precision. The native radix-two Fourier transform and quadrature do not require an external FFT library.

For a fitting grid proportional to degree, the transform costs order `lmax**3` operations and `lmax**2` storage. Source-field sampling also costs the product of source count and grid size. Final arbitrary-point synthesis costs order `lmax**2` per point. OpenMP parallelizes latitude sampling and harmonic orders. Set `OMP_NUM_THREADS` to control the worker count. `GRAVMAG_SPECTRAL_MAX_MIB` limits estimated transform workspace, defaulting to 16384 MiB. It excludes source and observation storage and is a preflight estimate rather than an operating-system memory cap. Edge corrections require additional grid storage. `run_sphere_model` defaults to a 300-second subprocess timeout. Pass a larger `timeout` explicitly for expensive calculations. The high-degree benchmark uses `timeout=1800` within an outer 1800-second limit for the entire protocol at each degree. Pure high-degree runs can disable `auto_mode`, `edge_correction`, and `hybrid_mode` to isolate the spectral approximation. The integer indexing limit is degree 46339, including the automatic search, but this is not a tested accuracy or practical runtime limit.

For option 2, the historical [recorded high-degree protocol](../diagnostics/native_high_degree/README.md) completed through degree 10,000 with eight threads on an Apple M4 Max, taking 27.79 minutes for independent function checks, a full-bandwidth vector roundtrip, and both public source-field checks. Its peak individual-process RSS was 7.21 GiB. Degree 11200 reached the 30-minute limit after its transform and gravity checks. Practical costs also depend on source-element count, fitting-grid oversampling, output locations, and correction settings.

Python results record `spectral_algorithm="native_gauss_legendre_fourier"` and `harmonic_recurrence="fukushima_extended_range_radix_2_512"`. For compatibility, diagnostic timing keys `fit_assembly_s` and `linear_solve_s` now denote source sampling/Fourier analysis and Legendre projection/filtering. These are CPU times. Use an external wall timer for multithreaded performance. Independent validation uses SciPy, NumPy, analytical source fields, and arbitrary-precision Jacobi identities. Install the `validation` extra to run the harmonic tests.

Both the restored spectral method and normalized Gauss–Legendre methods include the degree-zero radial acceleration `-G * total_mass / radius**2`, using the signed sum of all discretized source masses. This coefficient is fixed before fitting degrees 1 through `lmax`, so regularization preserves the mass term. Source-mesh resolution controls the mass approximation. Magnetic fields retain zero degree-zero coefficient.

`solver="gauss_legendre", solver_options={"normalization": 1}` uses nested longitude, latitude and radius Gauss–Legendre volume integration. It supports magnetic and gravity blocks and simple concave polygons in double precision through `gravmag_sphere_gauss_legendre`. Options 2 and 3 use the normalized harmonic implementation in `gravmag_sphere_normalized.f90`; the separate `gravmag_sphere_spectral` executable uses the restored dense fit.

```python
result = run_sphere_model(model, solver="gauss_legendre", solver_options={
    "radial_order": 8, "latitude_order": 16, "longitude_order": 16,
    "subdivisions": 2,
})
```

The three orders default to zero, inheriting each source's `mesh` radial/latitude/longitude counts (card 3). Explicit orders are integers 1–256. `subdivisions` defaults to 1 and divides each integration interval into that many equal panels in every dimension; it accepts integers 1–256. Cost grows approximately as the product of the three orders times `subdivisions**3`, multiplied by the observation count and polygon longitude slabs. Increase orders or split intervals until the fields converge, particularly for shallow sources and surface observations.

Polygon edges are straight in unwrapped longitude/latitude coordinates. Integration splits at vertex longitudes and pairs all latitude crossings, avoiding a masked bounding-box raster. Simple polygons may be clockwise or counterclockwise, closed or open, and cross the longitude seam. Holes and self-intersecting footprints are outside the supported geometry. Sources must avoid the poles and span less than 180° longitude. The observation sphere must lie strictly above every source top (`altitude_km + depth_top_km > 0`); surface observations are supported for buried sources.

This restores the numerical method from `gravmag_sphere_brtp.f` at historical Git revision `71d13a1`, using computed roots/weights, modern SI properties and XYZ output. It does not reproduce the old single-precision program or its obsolete card conventions bit for bit. Cards 4 and 6 remain compatibility metadata. See the [solver convergence checks](../diagnostics/README.md#solver-convergence) for convergence, timing and spectral limitations.

Returned `field` has shape `(nlat, nlon, 3)` in the input grid order; `total` has shape `(nlat, nlon)`. Magnetic aliases are `bx_nt`, `by_nt`, `bz_nt`, `btot_nt`; gravity aliases are `gx_mgal`, `gy_mgal`, `gz_mgal`, `gtot_mgal`. Direct summation and Gauss–Legendre option 1 emit per-body contributions, summed as vectors before calculating total magnitude. Spectral and Gauss–Legendre options 2/3 already emit the collective model and are not multiplied by the source count. Gauss–Legendre results include `normalization` and `normalization_option`; harmonic modes also include `condon_shortley_phase=False`. `raw_output`, `stdout`, and `stderr` are available for diagnostics.

For magnetic plotting, retain outputs and call `gravmagpy.plotting.plot_fields(result['input_path'], result['output_path'])`. Figures default to the owning input directory's `figs/`; an explicit third `image_path` argument overrides it. `run_grid_model(input_path)` defaults numeric output to `output/<input-stem>.txt` for the direct_sum solver. See [output paths](output_paths.md).

## Input-card interoperability

```python
from gravmagpy import read_model_input, write_model_input, run_grid_model

model = read_model_input("sources.in", radius_km=1737.4)
model["sources"][0]["magnetization_a_m"] = [1, 0, 0]
write_model_input(model, "edited.in")
run_grid_model("edited.in", radius_km=1737.4)
```

Import/export preserves physical block/polygon geometry, titles, and compatibility values from cards 4 and 6. Magnetic amplitude/inclination/declination are converted to/from Cartesian magnetization, numerical equivalence rather than identical formatting is intended. Dictionary import requires a shared observation grid and the geometry/mesh constraints described above. Card workflows outside those dictionary constraints use `read_input`, `run_grid_model`, the executables, or shell runners directly.

## Fit an equivalent point-dipole model

```python
from gravmagpy import load_lpmag_csv, fit_equivalent_sources

observations = load_lpmag_csv(paths, latitude_range=(-27.5, -22.5),
                             longitude_range=(-107.5, -102.5), sigma_nt=1.0)
result = fit_equivalent_sources(
    observations, depth_km=10, spacing_deg=(1, 1), layers=1,
    padding_deg=(0.5, 0.5), regularization=0.0, output_dir="output/equivalent_fit",
)
```

This calls `gravmag_sphere_dipole_grid_fit`, fitting three Cartesian moments per grid point jointly to all observation altitudes. Grid coverage is determined from the observations plus latitude/longitude padding. `depth_km` locates the shallowest source layer below the reference surface; deeper layers use `layer_spacing_km`. Python translates this to the executable's depth-below-lowest-observation convention. `max_memory_mib` preflights the dense design and normal-equation arrays; coarse spacing is important for larger regions.

The returned `source_table` includes longitude, latitude, radius, surface depth, and `mx_am2`, `my_am2`, `mz_am2` moments in A m². `predictions` retains input observation order and, when available, file/row/time provenance. `predicted_nt`, `residual_nt`, `rmse_nt`, and `component_rmse_nt` are available as arrays/scalars. Optional output includes `dipoles.csv` and `predictions.csv`. Dipoles are not silently exported as finite-volume `.in` bodies: that conversion requires an explicit volume and magnetization assumption.

The Fortran fitter solves unweighted normal equations without background offsets. Nonuniform observation uncertainties are rejected. It does not use the nonlinear geometry optimizer's priors, background groups, robust losses, or bounds. Source depth/grid geometry remain fixed during this fit, this is an equivalent representation, not unique geological geometry.

### Damping convention

The Fortran diagonal penalty is

```text
(regularization + 1e-12) * max(mean(diag(transpose(g) @ g)), 1e-30)
```

Here `g` maps A m² moments to Tesla. The `1e-30` scale floor can dominate at orbital distances; consequently the executable's default `regularization=1e-4` can strongly suppress the modeled field. The Python wrapper defaults to **zero additional damping**, but the fixed `1e-12` term applies at that setting. This is not a promise of zero bias or exact recovery. Compare residuals and moment sizes across depths, spacings, and damping choices.

Try the [synthetic dipole inversion](../examples/README.md#recover-a-magnetic-dipole) to compare fitted moments with a known source.

Use `predict_equivalent_field` or `equivalent_field_grid` to evaluate fitted moments at new positions/altitudes. [GeoTIFF context mapping](maps.md) displays spectral/context panels with field contours and source locations; see `examples/lpmag/plot_equivalent_geotiffs.py`.
