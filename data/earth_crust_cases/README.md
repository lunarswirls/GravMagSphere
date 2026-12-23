# Earth crust cases

Each case has its own input, benchmark, analysis scripts and ignored
`output/` directory. Choose a case for its setup, results and references.

- [Bangui](bangui/README.md) models the magnetic anomaly with a magnetized disc.
- [Mayhew](mayhew/README.md) reconstructs the equivalent layer from Table 1.
- [Meyer](meyer/README.md) reconstructs the North and Central American blocks in Figure 1.

## Setup

Use the project Python environment with NumPy, pandas, SciPy, Matplotlib
and pyshtools. Install gfortran to build the solvers. If GMT and GSHHG are
available, plots include coastlines and borders. Each case lists the NOAA
coefficient files it needs and stores them under its own ignored `reference/`
directory. Mayhew also keeps its local scan review sheets there.

You can clear each case's `output/` directory between runs. Links to generated
plots and tables in the case guides work after running the corresponding scripts.

Run `python run_benchmark.py` from the chosen case directory to check the
native solver grid and calculate the field at the published altitude. The
script writes `summary.csv`, `comparison.png`, NumPy grids, the solver log
and the spectral table to that case's `output/`. The maps show the
crustal vector magnitude |B| on a logarithmic scale and the signed
total-field anomaly ΔF on a linear scale. Z is positive downward.
Check the colorbar on each map for its range. The summary tables give
the numerical extrema. Native XYZ arrays use latitude-major order with
longitude varying fastest.

## Regenerate inputs

The input decks are included. To rebuild them offline from the repository
root, run

```sh
python data/earth_crust_cases/generate_earth_crust_cases.py
```

The generator uses the source tables in the case directories and creates
their output folders. The Python analyses share numerical and plotting
helpers in [`gravmagpy.earth_crust`](../../src/gravmagpy/earth_crust/).
See the [output path conventions](../../docs/output_paths.md)
for standalone solver defaults.
