# Gravity and magnetic field modeling in Fortran

GravMagSphere uses the input card format from the original `sphere` code written in Fortran 77.

Here we use a [magnetized block](../examples/lunar_examples/gravmag_sphere_1body_mag_fixedlim_inc90_dec0_base.in) centered at 0° latitude and 0° longitude on the Moon. The block extends from 1 to 5 km depth and has a uniform magnetization of 0.2 A/m in the +z direction. We calculate the magnetic field at the surface on a 0.1° grid.

## Input cards

Each body in the `.in` file has seven input cards. For multiple bodies, use the same observation grid on card 2.

| Card | Input | Values for the lunar block |
|---|---|---|
| 1 | Title | Description of the body |
| 2 | Starting latitude and longitude (°), spacing in each direction (°), altitude (km), number of points in each direction | `-5 -5 0.1 0.1 0 101 101` |
| 3 | Radial, latitude and longitude sampling, geometry flag | `2 16 16 1` |
| 4 | Integration parameters from `sphere` | `0.1 1.50 -2.0 2.0 0.080` |
| 5 | Field type, remanence flag, magnetization (A/m), inclination and declination (degrees) | `2 1 0.2 90 0` |
| 6 | Output and contour settings from `sphere` | `0 1 1 0 0` |
| 7 | Maximum and minimum latitude, maximum and minimum longitude, depth to the top and bottom (km) | `1 -1 1 -1 1 5` |

The last value on card 3 is `1` for fixed limits and `0` for a polygon. For a polygon, card 7 gives the number of vertices and depths to the top and bottom. Each following line gives the latitude and longitude of one vertex. See the [same block defined as a polygon](../examples/lunar_examples/gravmag_sphere_1body_mag_polygon_inc90_dec0_base.in).

For magnetics, inclination and declination describe the magnetization in the [body-fixed Cartesian frame](../docs/magnetic_coordinates.md). For gravity, use `1 0 density_contrast 0 0` on card 5 with density contrast in kg/m³. Keep cards 4 and 6 in both cases.

## Running the model

From the repository root, compile the programs with `gfortran` and OpenMP. The [build script](../examples/build_gravmag_tools.sh) compiles `gravmag_paths.f90` first for each program and writes the executables to `examples/`.

```bash
bash examples/build_gravmag_tools.sh
model=examples/lunar_examples/gravmag_sphere_1body_mag_fixedlim_inc90_dec0_base.in
./examples/gravmag_sphere_direct_sum 1737.4 "$model"
```

The first argument is the reference radius in km (1737.4 km for the Moon). The solvers write to [`output/`](../docs/output_paths.md) alongside the input file by default.

Each row gives the body number, longitude, latitude, X, Y and Z components and total field in nT for magnetics or mGal for gravity. Use `gravmag_xyz_to_brtp` to convert XYZ to radial, colatitudinal and eastward components.

| Solver | Calculation | Default output for `model.in` |
|---|---|---|
| `direct_sum` | Sum the fields from magnetic surface charges or point masses at cell centers | `output/model.txt` |
| `spectral` | Fit unnormalized, Schmidt semi-normalized or fully normalized spherical harmonics | `output/model_spectral.txt` |
| `gauss_legendre` | Integrate over the source volume by Gauss–Legendre quadrature | `output/model_quadrature.txt` |

For multiple bodies, `direct_sum` and `gauss_legendre` write the field for each body separately. Sum the components before calculating the total field magnitude. All three `spectral` options write the combined field once.

## Gauss–Legendre volume quadrature

For the same block, we use 8 radial nodes, 16 latitude nodes, 16 longitude nodes and 2 subdivisions in each direction.

```bash
./examples/gravmag_sphere_gauss_legendre 1737.4 "$model" "" 8 16 16 2
```

The empty quotes keep the default output filename. A zero for any node count uses the value on card 3. The executable defaults to 1 subdivision. The [generic shell runners](../examples/README.md#batch-shell-scripts) use `source_nr`, `source_nlat` and `source_nlon` for the node counts and `refine_factor` for subdivisions (default 2).

## Spherical harmonics

We use `spectral` for all three spherical harmonic methods. The default is option 1. Each option supports regularization, local edge correction and hybrid evaluation.

| Normalization | Method |
|---|---|
| 1 | Unnormalized spherical harmonic fit with dense regularized least squares |
| 2 | Schmidt semi-normalized spherical harmonics |
| 3 | Fully normalized spherical harmonics (4π) |

Here we calculate the field at degree 24 for each normalization. We turn off automatic selection, edge correction and hybrid evaluation and save each field separately.

```bash
out=examples/lunar_examples/output
for option in 1 2 3
do
  ./examples/gravmag_sphere_spectral 1737.4 "$model" "$out/spectral_$option.txt" \
    24 2 72 144 0.2 4 0 0 0 0 1 0 0 --normalization "$option"
done
```

Append `--normalization` and the option number after any [harmonic controls](../docs/sphere.md#solver-controls-and-results). The controls follow the output filename in this order.

```text
lmax refine_factor ntheta_fit nphi_fit reg_lambda reg_power
source_nlat source_nlon source_nr auto_mode joint_strength edge_correction
hybrid_mode hybrid_band_deg complex_vertex_threshold hybrid_transition_deg
```

Set `GRAVMAG_DIAGNOSTICS=1` to print timing and sampling information. For volume quadrature this includes the integrated volume in m³. For normalized harmonics, `GRAVMAG_SPECTRAL_MAX_MIB` limits the transform workspace. The [high-degree tests](../diagnostics/native_high_degree/README.md) use spectral option 2.

## Using the Fortran programs from Python

[`gravmagpy`](../docs/sphere.md) writes the input cards for you when you call `run_sphere_model`. Use `run_grid_model` if you already have an `.in` file. `build_fortran` and `run_fortran` let you compile and run individual programs.

For the [gravity inversion](../docs/gravity_inversion.md), `gravity_kernel` in [orbital.f90](orbital.f90) integrates the downward attraction of unit-density spherical blocks at each station. The kernel supports stations on the mesh surface through a change of integration variables at the contact point.

For spacecraft observations, `predict_field` and `fit_sources` use [orbital.f90](orbital.f90) to calculate the magnetic field at each measurement location. `fit_equivalent_sources` calls `gravmag_sphere_dipole_grid_fit` to fit dipole moments on a fixed grid. `predict_equivalent_field` uses `dipole_field` in `orbital.f90` to evaluate the fitted model.

The [regional L2resL1 inversion](../docs/ravat.md) uses `monopole_kernel` in `orbital.f90` to calculate the XYZ field in nT from equivalent charges in nT km². We handle the coordinate rotations, difference covariance, iterative reweighting and regularization of the radial field at the surface in Python.
