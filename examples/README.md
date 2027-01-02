# GravMagSphere Examples

Start with [python_models.py](python_models.py) to build six magnetic blocks and plot their field at 40 km. From the repository root, with the Python dependencies and gfortran installed, run

```bash
PYTHONPATH=src python examples/python_models.py
```

Open `examples/figs/python_models/field.png` to see the result. The input deck and numeric field are in `examples/output/python_models/`.

## Fit a solid or a layer of monopoles

[Equivalent magnetic sources](equivalent_sources/README.md) shows how to fit cuboids, cylinders, annular segments and bounded monopoles to synthetic or measured data.

## Recover a dipping dike from gravity

[gravity_dike.py](gravity_dike.py) fits 4,000 density contrasts to a synthetic gravity survey. The independent rectangular-prism observations, noise and survey split are generated locally. The complete [gravity inversion guide](../docs/gravity_inversion.md) describes the parameters and output files.

```bash
PYTHONPATH=src python examples/gravity_dike.py --trials 20
PYTHONPATH=src python examples/plot_gravity_dike.py
```

Results go to `examples/output/gravity_dike/`. Omit `--trials 20` for one realization. Plotting requires Matplotlib.

## Recover a magnetic dipole

[synthetic_inversion.py](synthetic_inversion.py) generates 100 noise-free measurements at 5 km altitude from a dipole 10 km below the surface. It fits the three moment components at each of nine fixed locations. No input files are needed.

```bash
PYTHONPATH=src python examples/synthetic_inversion.py
```

Look for the strongest fitted dipole at 0° latitude and 0° longitude. Compare its moment with the known value and check the root mean square field error. The depth is supplied to the solver. Try changing `altitude_km` to 30 and see how the recovered moment changes.

The survey, fitted dipoles and predicted fields are in `examples/output/synthetic_inversion/`. To fit the same survey with the [shell launcher](run_dipole_grid_fit.sh), run this from the repository root.

```bash
./examples/run_dipole_grid_fit.sh 1737.4 examples/output/synthetic_inversion/observations.csv "" "" 15 1 1 0 1 0 0 0
```

The shell solver measures depth from the lowest observation, so this run uses 15 km (5 km altitude plus 10 km burial). The two empty arguments select default CSV filenames.

## Magnetic block ambiguity

Use the optional finite-block experiment in [synthetic_inversion.py](synthetic_inversion.py) to compare fits with one and two training altitudes. The 80 km grid is reserved for prediction. Results and figures go to `examples/output/synthetic_inversion/`.

```sh
PYTHONPATH=src python examples/synthetic_inversion.py --plot-ambiguity archive
PYTHONPATH=src OMP_NUM_THREADS=4 python examples/synthetic_inversion.py --ambiguity
PYTHONPATH=src python examples/synthetic_inversion.py --plot-ambiguity new
```

[fits.csv](results/fits.csv) retains all 110 least-squares fits. Modes A through D successively fit five geometry parameters, add amplitude, replace amplitude with a free Cartesian vector, then add thickness. E uses D with track offsets and noise for seeds 41–50. The profile fixes successive thicknesses for seed 41. The top training height is 20 km for one grid and 40 km for two. Training RMSE uses the data supplied to the optimizer. Test RMSE uses the noise-free 80 km grid. Both pool all Cartesian components. For E select the smallest training RMSE per seed and survey among converged starts. The moment error uses the vector norm and exact spherical volume. Status is SciPy's least_squares termination code.

## Recover a magnetized block

[synthetic_validation.py](synthetic_validation.py) fits the position, widths and top depth of one magnetized block to noise-free vector fields at 20 and 40 km. It predicts the withheld 80 km grid. The parameters, samples, error metrics and figure go to `examples/output/synthetic_validation/`.

```sh
PYTHONPATH=src python examples/synthetic_validation.py
```

## Predict the Osborne airborne anomaly

[Osborne ironstones](osborne/README.md) compares a uniform extrusion with tapered magnetization along strike. Reevaluate the saved fits at 602 survey positions, inspect withheld flight lines and check mesh convergence.

## More examples

For a single block or polygon, see [lunar_examples](lunar_examples/README_orientation_multibody_examples.md). For larger source grids and spacecraft data, see [advanced workflows](../data/README.md). The [Ravat diagnostic](../diagnostics/ravat_l2resl1/run.py) includes a synthetic recovery test.

- Fortran solvers produce cartesian field components (`Fx Fy Fz`) on a lon/lat grid
- A Fortran converter rotates cartesian components (`Bx By Bz`) to spherical components (`Br Btheta Bphi`)
- Python scripts create 2D PNG maps and 3D Plotly HTML views

The `gravmagpy` package is the Python frontend for GravMagSphere. Reusable compilation/run functions are exposed by `gravmagpy.utils`, and the dictionary-based Python model interface is described in [the Python modeling guide](../docs/sphere.md).

## Directory layout

- `lunar_examples/` contains input cards (`*.in`) for the solver commands below.
- `<input-directory>/output`: numeric outputs (`*.txt`, `*.csv`)
- `<input-directory>/figs`: figures (`*.png`, `*.html`)

Solver convergence checks and benchmarks are in the top-level [diagnostics folder](../diagnostics/README.md). See [output path conventions](../docs/output_paths.md) for default filenames and explicit overrides.

## Build

```bash
cd examples
./build_gravmag_tools.sh
```

Build outputs:

- `./gravmag_sphere_direct_sum`
- `./gravmag_sphere_spectral`
- `./gravmag_sphere_gauss_legendre`
- `./gravmag_xyz_to_brtp`
- `./gravmag_sphere_dipole_grid_fit`

## Compiled executables

### 1) Direct summation solver (Fortran)

`gravmag_sphere_direct_sum` computes XYZ fields by summing magnetic surface charges or gravity point masses

```bash
./gravmag_sphere_direct_sum <radius_km> <input.in> [output_xyz.txt] [refine_factor] [source_nlat] [source_nlon] [source_nr]
```

Example:

```bash
./gravmag_sphere_direct_sum 1737.4 \
  lunar_examples/gravmag_sphere_1body_mag_fixedlim_inc90_dec0_base.in \
  lunar_examples/output/gravmag_sphere_1body_mag_fixedlim_inc90_dec0_base_xyz.txt \
  2 0 0 0
```

### 2) Spectral solver (Fortran)

`gravmag_sphere_spectral` uses unnormalized spherical harmonics with dense regularized least squares by default (option 1). Use `--normalization 2` for Schmidt semi-normalized harmonics or `--normalization 3` for fully normalized harmonics. All three methods support local edge corrections and hybrid evaluation.

```bash
./gravmag_sphere_spectral <radius_km> <input.in> [output_xyz.txt] \
  [lmax] [refine_factor] [ntheta_fit] [nphi_fit] [reg_lambda] [reg_power] \
  [source_nlat] [source_nlon] [source_nr] [auto_mode] [joint_strength] [edge_correction] \
  [hybrid_mode] [hybrid_band_deg] [complex_vertex_threshold] [hybrid_transition_deg] [--normalization 1|2|3]
```

Defaults:

- `auto_mode=1` (pilot sweep auto-selects `lmax/reg_lambda/reg_power`)
- `joint_strength=1.0` (joint Br/Btheta/Bphi fit)
- `edge_correction=1` (local edge RBF correction)
- `hybrid_mode=1` (auto: enable hybrid for complex or multi-body inputs)
- `hybrid_band_deg=1.5`
- `complex_vertex_threshold=12`
- `hybrid_transition_deg=0.75`

Example:

```bash
./gravmag_sphere_spectral 1737.4 \
  lunar_examples/gravmag_sphere_1body_mag_fixedlim_inc90_dec0_base.in \
  lunar_examples/output/gravmag_sphere_1body_mag_fixedlim_inc90_dec0_base_spectral_xyz.txt \
  24 2 72 144 0.2 4.0 0 0 0 1 1.0 1 1 1.5 12 0.75
```

### Spectral Flags and Use Cases

`gravmag_sphere_spectral`, `run_input_to_xyz.sh`, and `run_gravmag_sphere_spectral.sh` expose:

- `auto_mode` (`0|1`):
  - `1` auto-selects `(lmax, reg_lambda, reg_power)` from a pilot sweep.
  - `0` uses user-provided seed values directly.
- `joint_strength` (`>=0`):
  - weight for joint vector fit (`Br/Btheta/Bphi`) in coefficient solve.
  - `0` reduces to radial-only fit.
- `edge_correction` (`0|1`) and `--no-local-correction`:
  - enable/disable local edge RBF correction.
- `hybrid_mode` (`0|1|2`):
  - `0`: spectral-only evaluation.
  - `1`: auto hybrid (enabled when input is complex or multi-body).
  - `2`: force hybrid for all inputs.
- `hybrid_band_deg`:
  - distance from polygon edge where direct_sum kernel result dominates.
- `hybrid_transition_deg`:
  - blend width between direct_sum and spectral predictions.
- `complex_vertex_threshold`:
  - polygon vertex threshold used by complexity classifier in hybrid auto mode.

Typical use cases:

```bash
# simple body, spectral-only evaluation
./run_input_to_xyz.sh spectral 1737.4 lunar_examples/gravmag_sphere_1body_mag_fixedlim_inc90_dec0_base.in \
  lunar_examples/output/simple_spectral_only_xyz.txt \
  --auto-mode 0 --lmax 24 --reg-lambda 0.2 --reg-power 4 \
  --edge-correction 0 --hybrid-mode 0

# complex polygon with automatic selection, local correction, and hybrid evaluation
./run_input_to_xyz.sh spectral 1737.4 lunar_examples/gravmag_sphere_1body_mag_polygon_inc30_dec210_complexlarge.in \
  lunar_examples/output/complex_auto_hybrid_xyz.txt

# force hybrid and widen the direct_sum edge band
./run_input_to_xyz.sh spectral 1737.4 lunar_examples/gravmag_sphere_1body_mag_polygon_inc30_dec210_complexlarge.in \
  lunar_examples/output/complex_force_hybrid_xyz.txt \
  --hybrid-mode 2 --hybrid-band-deg 2.0 --hybrid-transition-deg 1.0

# collective fit for bodies sharing the card-2 grid
./run_input_to_xyz.sh spectral 1737.4 lunar_examples/gravmag_sphere_3body_mag_polygon_incmix_decmix.in \
  lunar_examples/output/multibody_collective_xyz.txt --auto-mode 1
```

### 3) Gauss–Legendre solver (Fortran)

`gravmag_sphere_gauss_legendre` integrates over the source volume. Here we use 8 radial nodes, 16 latitude nodes, 16 longitude nodes and 2 subdivisions. See the [Fortran argument reference](../fortran/README.md).

```bash
./gravmag_sphere_gauss_legendre 1737.4 lunar_examples/gravmag_sphere_1body_mag_fixedlim_inc90_dec0_base.in "" 8 16 16 2
```

### 4) XYZ -> spherical converter (Fortran)

`gravmag_xyz_to_brtp` converts XYZ components to `Br Btheta Bphi`

```bash
./gravmag_xyz_to_brtp <input_xyz.txt> [output_brtp.txt]
```

Example:

```bash
./gravmag_xyz_to_brtp \
  lunar_examples/output/gravmag_sphere_1body_mag_fixedlim_inc90_dec0_base_xyz.txt
```

Omitting an output argument uses the input-relative default. To supply later positional controls with a default output, pass `""` in the output slot. The converter writes the example above to `lunar_examples/output/gravmag_sphere_1body_mag_fixedlim_inc90_dec0_base_brtp.txt`.

## Batch shell scripts

Use `direct_sum`, `spectral` or `gauss_legendre` for the solver in both Bash and Python. The batch runners default to `spectral`. Use `--normalization 1`, `2` or `3` with `spectral` only.

### Single-step wrappers

1. `run_input_to_xyz.sh` (solver step)

```bash
./run_input_to_xyz.sh <solver> <R_sphere_km> <input.in> [xyz_output] \
  [refine_factor] [lmax] [ntheta_fit] [nphi_fit] [reg_lambda] [reg_power] \
  [source_nlat] [source_nlon] [source_nr] [auto_mode] [joint_strength] [edge_correction] \
  [hybrid_mode] [hybrid_band_deg] [complex_vertex_threshold] [hybrid_transition_deg] [--normalization 1|2|3] \
  [--lmax N] [--reg-lambda X] [--reg-power P] [--auto-mode 0|1] [--joint-strength X] \
  [--edge-correction 0|1] [--hybrid-mode 0|1|2] [--hybrid-band-deg X] \
  [--complex-vertex-threshold N] [--hybrid-transition-deg X] [--no-local-correction]
```

Examples:

```bash
./run_input_to_xyz.sh direct_sum 1737.4 \
  lunar_examples/gravmag_sphere_1body_grav_fixedlim_incna_decna.in

./run_input_to_xyz.sh spectral 1737.4 \
  lunar_examples/gravmag_sphere_1body_mag_fixedlim_inc90_dec0_base.in

./run_input_to_xyz.sh spectral 1737.4 \
  lunar_examples/gravmag_sphere_1body_mag_fixedlim_inc90_dec0_base.in \
  --lmax 30 --reg-lambda 0.1 --reg-power 4 --hybrid-mode 0 --no-local-correction
```

2. `run_xyz_to_brtp.sh` (conversion step)

```bash
./run_xyz_to_brtp.sh <input_xyz.txt> [output_brtp.txt]
```

### End-to-end wrappers

1. `run_gravmag_end_to_end.sh` (single case, direct_sum solver)

```bash
./run_gravmag_end_to_end.sh <R_sphere_km> <input.in> [xyz_out] [brtp_out] \
  [refine_factor] [source_nlat] [source_nlon] [source_nr]
```

2. `run_all_examples_end_to_end.sh` (all examples)

```bash
./run_all_examples_end_to_end.sh [solver] [R_sphere_km] [examples_dir] [output_dir] \
  [refine_factor] [lmax] [ntheta_fit] [nphi_fit] [reg_lambda] [reg_power] \
  [source_nlat] [source_nlon] [source_nr]
```

Example:

```bash
./run_all_examples_end_to_end.sh spectral 1737.4 lunar_examples --normalization 2
```

### Solver-specific wrappers

```bash
./run_gravmag_sphere_gauss_legendre.sh <R_sphere_km> <input.in> [xyz_output] [radial_order] [latitude_order] [longitude_order] [subdivisions]
./run_gravmag_sphere_direct_sum.sh <R_sphere_km> <input.in> [xyz_output] [refine] [source_nlat] [source_nlon] [source_nr]
./run_gravmag_sphere_spectral.sh <R_sphere_km> <input.in> [xyz_output] [lmax] [refine] [ntheta_fit] [nphi_fit] [reg_lambda] [reg_power] [source_nlat] [source_nlon] [source_nr] [auto_mode] [joint_strength] [edge_correction] [hybrid_mode] [hybrid_band_deg] [complex_vertex_threshold] [hybrid_transition_deg] [--normalization 1|2|3] [--lmax N] [--reg-lambda X] [--reg-power P] [--auto-mode 0|1] [--joint-strength X] [--edge-correction 0|1] [--hybrid-mode 0|1|2] [--hybrid-band-deg X] [--complex-vertex-threshold N] [--hybrid-transition-deg X] [--no-local-correction]
```

## Visualization scripts

### 2D maps for all examples

`run_all_examples_brtp.py` can run solver + converter + plotting in one Python workflow

```bash
/Users/danywaller/code/venvs/gravmagpy/bin/python run_all_examples_brtp.py \
  --solver spectral \
  --rsphere-km 1737.4 \
  --examples-dir lunar_examples
```

Outputs:

- numeric tables in `lunar_examples/output`
- PNG figures in `lunar_examples/figs` (`*_brtp_2x2.png`)

The default example directory is `lunar_examples`. Batch directory overrides are relative to the launcher directory unless absolute paths are supplied.

### 3D Plotly for one source case

```bash
/Users/danywaller/code/venvs/gravmagpy/bin/python plot_single_case_3d_plotly.py \
  lunar_examples/gravmag_sphere_1body_mag_polygon_inc30_dec210_complexlarge.in \
  lunar_examples/output/gravmag_sphere_1body_mag_polygon_inc30_dec210_complexlarge_brtp.txt \
  --sparse-step 8 --max-vectors 450 --vector-scale 0.06
```

Omitting the HTML argument writes `<input-stem>_3d.html` under the input directory's `figs/`. An explicit HTML path is relative to the caller's working directory unless absolute.

### Fixed-limit vs polygon comparison plot

Run `python diagnostics/polygon_convergence/plot_fixed_polygon_compare.py` from the repository root to generate both fields and compare them. See [polygon convergence](../diagnostics/README.md#polygon-convergence) to use existing tables.

### Helper API for custom plotting

Use `gravmag_plot_helpers.py` from scripts or notebook:

```python
from pathlib import Path
from gravmag_plot_helpers import plot_example

fig = plot_example(
  "gravmag_sphere_1body_mag_fixedlim_inc90_dec0_base",
  root_dir=Path("."),
  examples_dir="lunar_examples",
)
figs_dir = Path("lunar_examples/figs")
figs_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(figs_dir / "custom_example.png", dpi=250)
```

## Notebook

Open:

- `gravmag_examples_visualization.ipynb`

The notebook is organized as:

1. setup/import cell
2. one markdown explanation + one plotting cell per example
3. each plot cell renders Br/Btheta/Bphi/Btot for that case

Run with Jupyter from this directory:

```bash
/Users/danywaller/code/venvs/gravmagpy/bin/python -m jupyter notebook gravmag_examples_visualization.ipynb
```

## Typical workflow

```bash
# 1) build
./build_gravmag_tools.sh

# 2) run all lunar_examples (numeric output)
./run_all_examples_end_to_end.sh spectral

# 3) generate figures
/Users/danywaller/code/venvs/gravmagpy/bin/python run_all_examples_brtp.py --solver spectral
```
