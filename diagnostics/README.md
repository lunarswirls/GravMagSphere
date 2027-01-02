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

Use `--curvature` for the spherical block and tangent-plane prism comparison. Use `--plot-curvature archive` to plot the saved results or `--plot-curvature new` after a rerun.

[comparison.csv](analytical_validation/results/comparison.csv) contains 240 paired volume integrations. Coordinates are in km, gravity in mGal and magnetic field in nT. The volume ratio rescales planar source properties to match spherical mass or moment. The figure uses the spherical vector norm as denominator. The two change columns compare lower and higher quadrature orders separately for each geometry.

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

Use `--resolution` for the extended altitude and degree sweep. Use `--plot-resolution archive` to plot the saved results or `--plot-resolution new` after a rerun. The optional output directory applies to these modes too.

[errors.csv](solver_convergence/results/errors.csv) contains 303 Schmidt calculations. Each of three bodies has seven heights, seven degrees and two source resolutions. Mesh size n denotes n × n × (n/4) midpoint cells before footprint masking. Sampling 1 requests L+1 latitudes and 2L+1 longitudes, rounded up to a power of two in longitude. Nine extra calculations double both counts at 30 km. Relative errors use the composite volume reference. The maximum vector difference is in nT for the magnetic bodies and mGal for the triangle. A rerun also saves XYZ fields and references in NPZ files. The script uses POSIX spawn and wait4 on macOS or Linux to time each compiled solver process and record its peak resident memory. Single-run times include process startup and I/O. Other calculations ran concurrently, so use these times only as rough resource estimates.

[fine_grids.py](solver_convergence/fine_grids.py) evaluates all three bodies at seven heights and four degrees on the finer source mesh. A 25 by 25 grid contains the original 7 by 7 nodes, a 13 by 13 refinement, and both sets of cell centers. The [420 comparisons](solver_convergence/results/fine_grids.csv) give the relative vector norm, maximum vector residual in physical units, that maximum divided by the reference peak, and the change between composite rules.

[Independent calculations](analytical_validation/independent.py) require Harmonica 0.7.0 and Choclo 0.3.2. Their [results](analytical_validation/results/independent.csv) compare downward gravity in mGal, a separate surface-charge integral in nT, and convergence toward the analytical Cartesian magnetic prism. The last test holds magnetization fixed and uses the prism as reference. The curvature study instead preserves moment and uses the spherical solution as reference.

```sh
python -m pip install harmonica==0.7.0 choclo==0.3.2
python diagnostics/run.py --run independent
```

## Polygon convergence

- [Fixed limits and polygon](polygon_convergence/plot_fixed_polygon_compare.py) runs direct summation for the same rectangular source defined both ways. It saves component maps and errors. Use `--fixed FILE --polygon FILE` to plot existing single-body tables.
- [Boundary residuals](polygon_convergence/complexlarge_direct_vs_spectral_analysis.py) compares the large lunar polygon with spectral edge correction on and off. Hybrid evaluation is off. Use `--plots-only` to reuse the XYZ tables.
- [Vertex sweep](polygon_convergence/hybrid_vertex_sweep.py) compares hybrid evaluation off and forced on for regular and wavy polygons. The first vertex count meeting the error and timing criteria depends on the geometry and hardware.

See [magnetic coordinates](../docs/magnetic_coordinates.md) for the angle and component conventions.

## Harmonic validation

[coefficient_synthesis.py](harmonic_validation/coefficient_synthesis.py) compares radial, south and east components from identical Schmidt coefficients in gravmagpy and pyshtools at degrees 1, 12 and 48. The relative L2 tolerance is 1e-10.

[normalization_validation.py](harmonic_validation/normalization_validation.py) checks coefficient roundtrips and single-cell magnetic and gravity fields at degree 600 for spectral options 2 and 3. The [saved reference](harmonic_validation/reference_degree600.json) is separate from new results.

Use `--underflow` after the solver convergence resolution sweep to [audit the Schmidt projections](harmonic_validation/README.md). The audit compares the new fields with the saved arrays from that sweep.

## Performance

[benchmarks.py](performance/benchmarks.py) measures gravity forward runs, fixed-grid dipole solves and bounded density fits. [geometry_scaling.py](performance/geometry_scaling.py) measures bounded magnetic block fits. Both use fresh POSIX processes, three repetitions, median wall time in seconds and maximum resident memory in MiB. Compilation is excluded. Executable timing includes file I/O. Python times include kernel construction for density and fitting for both inversions. Peak memory includes the interpreter. Solver tolerances, work per parameter and numbers of observations differ between the inverse problems.

The [archived measurements](performance/results/) retain the three individual times, settings, process peaks and error measures. The direct sweep increases horizontal resolution at one radial layer. The separate accuracy sweep refines all dimensions. The position sweep uses 1,000 masses, order 8 or Schmidt degree 24 on 128 cells. These workloads have different errors. Reference fields for costs use radial order 6 and angular orders 12 and 16, checked for relative agreement within 1e-7. The OpenMP sweep uses only the spectral executable. Speedup is the one-thread median divided by the current median, and efficiency divides speedup by thread count.

Run the timings on an otherwise idle machine. The archived runs used a 16-core Apple M4 Max with 64 GiB of RAM, GNU Fortran 16.2.0 and macOS. Run the plotter without the flag to use the archive. The plotter also accepts a folder holding `forward.csv` and `inverse.csv`. The manuscript scaling figure uses the Kebnekaise run of 30 December 2026 (AMD EPYC 9754, GNU Fortran 14.2.0).

```sh
python diagnostics/performance/benchmarks.py
python diagnostics/performance/geometry_scaling.py
python diagnostics/performance/plot_benchmarks.py --new
```

[diagnostic_fortran.py](performance/diagnostic_fortran.py) benchmarks available compilers and sweeps spectral degrees 8 through 32. The sweep compares radial fields near and away from the polygon boundary. Both commands disable automatic degree selection, edge correction and hybrid evaluation and verify the degree used.

[scaling.py](performance/scaling.py) varies the number of source cells, observation points and harmonic degree separately. Timings include Python, file I/O and process startup after compilation. The default is three repeats.

## Native high degree

Use `python diagnostics/run.py --run native_high_degree` for the full resource-limited [Schmidt validation](native_high_degree/README.md). To select a single degree, pass it directly to the script. The historical results remain in `native_high_degree/` and new runs write to `native_high_degree/output/`.

```sh
python diagnostics/native_high_degree/native_high_degree.py 600
```

## Regional Ravat inversion

Run the synthetic recovery separately with `python diagnostics/ravat_l2resl1/run.py --demo --plot`. The [pipeline notebook](ravat_l2resl1/ravat_l2resl1_pipeline.ipynb) defaults to filtered wake data. Set `DEMO = True` for synthetic observations. See the [method guide](../docs/ravat.md).

## Reproduce the manuscript experiments

From the repository root, run the standard manuscript experiments including the timing and nested-grid sweeps. The external solver check above and the [lunar validation](../data/lp9hz_gradient/README.md#manuscript-validation) have separate dependencies and can be added as groups named `independent` and `lunar`.

```sh
python diagnostics/run.py --run manuscript
```

Omit `--run` to preview the commands. Append `native_high_degree` to include the full high-degree benchmark in the same invocation. That benchmark can take hours and uses a separate memory limit. The regular manuscript run includes the degree-600 checks and finite-source sweep through degree 1440.

The launcher runs the analytical, solver comparison, harmonic and Schmidt regression checks, then the resolution sweep, underflow audit, curvature comparison and magnetic ambiguity fits. It also runs the [20-trial gravity dike](../examples/README.md#recover-a-dipping-dike-from-gravity) and synthetic along-track recovery. The latter writes to `ravat_l2resl1/output/manuscript_synthetic/` to keep observed-data products separate. The manuscript is typeset separately.

The launcher prepends the checkout's `src/` to the child Python path. Unless overridden in the environment, it uses eight OpenMP threads for the manuscript calculations, four for the magnetic ambiguity experiment and one BLAS thread. If a calculation fails, its dependent plots and checks are skipped to avoid reading stale files. Independent steps continue and the launcher reports failures at the end.

These extended modes are separate from the five default groups. The resolution, curvature and magnetic ambiguity studies use the GravMagSphere kernels at commit `7ec784711881`. Each study keeps archived tables in its local `results/` folder. New results go to `output/`, with plots in `figures/` under the corresponding output directory. The [synthetic inversion example](../examples/README.md#magnetic-block-ambiguity) describes the magnetic ambiguity experiment.

Render the figures from archived tables without running any solvers.

```sh
export PYTHONPATH=src
python diagnostics/solver_convergence/gauss_legendre_compare.py --plot-resolution archive
python diagnostics/solver_convergence/gauss_legendre_compare.py --plot-comparison archive
python diagnostics/analytical_validation/analytical_fields.py --plot-curvature archive
python examples/synthetic_inversion.py --plot-ambiguity archive
```

To repeat just the three extended studies and underflow check individually, use the commands below. Replace `archive` with `new` in the plotting commands above to plot the rerun.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python diagnostics/solver_convergence/gauss_legendre_compare.py --resolution
python diagnostics/harmonic_validation/normalization_validation.py --underflow
python diagnostics/analytical_validation/analytical_fields.py --curvature
OMP_NUM_THREADS=4 python examples/synthetic_inversion.py --ambiguity
```

The reference run used macOS on Apple silicon, gfortran 16.2.0, Python 3.13.18, NumPy 2.5.4, SciPy 1.18.1, pandas 3.0.6 and Matplotlib 3.11.2.

## Separate survey study

Run the [Osborne background control](../examples/osborne/README.md#regional-background-control) independently with `python diagnostics/run.py --run osborne`. The geological models, survey samples and plotting code remain in the example directory.

## Manuscript figures

Each figure in the methodology manuscript has a generating script in this repository. The plotting commands read archived tables from the local `results/` or `output/` folders, which are not tracked by git. Rerun the compute step first where those tables are missing.

| Figure | Script | Command |
|---|---|---|
| `spherical_geometry` | [docs/figures/draw_spherical_geometry.py](../docs/figures/draw_spherical_geometry.py) | `python docs/figures/draw_spherical_geometry.py` (no inputs) |
| `scaling` | [performance/plot_benchmarks.py](performance/plot_benchmarks.py) | `python diagnostics/performance/plot_benchmarks.py` after `benchmarks.py` |
| `finite_resolution` | [solver_convergence/gauss_legendre_compare.py](solver_convergence/gauss_legendre_compare.py) | `--plot-resolution archive` after `--resolution` |
| `curvature` | [analytical_validation/analytical_fields.py](analytical_validation/analytical_fields.py) | `--plot-curvature archive` after `--curvature` |
| `gravity_dike_4000` | [examples/plot_gravity_dike.py](../examples/plot_gravity_dike.py) | after `examples/gravity_dike.py`; the script writes `gravity_dike.pdf` |
| `magnetic_ambiguity` | [examples/synthetic_inversion.py](../examples/synthetic_inversion.py) | `--plot-ambiguity archive` after `--ambiguity` |
| `reiner_gamma_inversion` | [data/lp9hz_gradient/plot_pass_validation.py](../data/lp9hz_gradient/plot_pass_validation.py) | after `validate_passes.py` and `nested_inversion.py` |
| `native_high_degree` (Figure S1) | [native_high_degree/plot_cluster_high_degree.py](native_high_degree/plot_cluster_high_degree.py) | reads the tracked `native_high_degree/cluster/` runs |
| `forward_comparison` (Figure S2) | [solver_convergence/gauss_legendre_compare.py](solver_convergence/gauss_legendre_compare.py) | `--plot-comparison archive` after the default comparison run |
| `synthetic_validation` (Figure S3) | [examples/synthetic_validation.py](../examples/synthetic_validation.py) | computes and plots in one step |
