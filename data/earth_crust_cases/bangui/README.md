# Bangui magnetic anomaly

The 10 A/m disc predicts a minimum of **−13.90 nT at 375 km**, 36.8% weaker in
magnitude than the −22 nT Magsat value reported by
[Taylor (2004), p. 1](https://ntrs.nasa.gov/api/citations/20040081281/downloads/20040081281.pdf#page=1).
Replacing midpoint dipoles with finite cells changes the minimum by only
0.022 nT. The discrepancy persists after numerical convergence.

## Check against Magsat

In the [finite-volume maps](output/finite_volume/bangui_comparison.png),
white circles mark the minima. The dotted lines show the 19°E meridian
used for the profiles below the maps.

The [Magsat check](output/finite_volume/magsat_check.csv) compares the two
unfitted predictions with Taylor's minimum. The finite-volume result is
8.10 nT above that minimum and occurs at 4.75°N, 19°E. At the reported
anomaly center (6°N, 18°E), the model gives −12.48 nT. The observed minimum
and the reported center describe different properties of the map.

The calculated peak-to-trough range is 16.84 nT. [Girdler et al. (1992)](https://doi.org/10.1016/0040-1951(92)90139-W)
report a 28 nT amplitude at Magsat altitudes. The comparison uses Taylor's
signed minimum at a specified altitude to avoid assuming an amplitude convention.
The fitted runs use that same minimum for calibration and cannot independently
verify it.

## Reproduce the comparison

Follow the [shared setup](../README.md), then run these commands from
`data/earth_crust_cases/bangui/`. Download the IGRF-14 coefficients once.

```sh
mkdir -p reference
curl -fsSL https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf14coeffs.txt -o reference/igrf14coeffs.txt
python run_benchmark.py
python bangui_finite_volume.py
```

The benchmark writes [baseline maps](output/comparison.png) and
[summary statistics](output/summary.csv) under `output/`. The finite-volume
script reads [`bangui_equivalent_dipoles.in`](bangui_equivalent_dipoles.in) directly.
It writes `scenarios.csv`, `checks.csv`, gridded fields in `maps.npz`,
`bangui_comparison.png`, its PDF version and `bangui_fitted_induction.in`
under `bangui/output/finite_volume/`. The standalone solver's temporary
per-source output is removed after summation.

## Model and observables

The generator approximates the disc described by
[Girdler, Taylor & Frawley (1992)](https://doi.org/10.1016/0040-1951(92)90139-W).
It selects 163 half-degree cells with centres within 400 km of 4.37°N, 18.56°E.
Each spans depths 3–7.5 km with magnetization 10 A/m at local inclination
+25° down and declination 18° west, converted to a fixed Cartesian vector
per cell. The grid has 7,209 points spaced 0.25° apart on a 6,371.2 km sphere.

At the input grid's **4 km altitude**, the default hybrid and midpoint models
both peak at 21,582 nT in crustal vector magnitude. Resolving each cell's
volume reduces this near-source peak to 1,023 nT. Raising the near, middle
and far quadrature orders from (28, 8, 4) to (36, 10, 5) changes the vector
field by at most 0.011 nT.

At **375 km**, the comparison uses the signed total-intensity anomaly
ΔF = |B₀ + Bcrust| − |B₀|. We sum Cartesian source vectors, rotate the sum to
the local spherical basis and use the 1980.0 definitive main field from
IGRF-14 for B₀. The minimum alone is compared with Magsat. The 28 nT amplitude
reported by Girdler et al. is a different benchmark.

| Model at 375 km | Minimum ΔF (nT) | Peak to trough (nT) |
|---|---:|---:|
| Midpoint dipoles | −13.925 | 16.878 |
| Finite cells, order 3 | −13.903 | 16.845 |
| Smooth circular boundary | −13.841 | 16.806 |
| Single Cartesian magnetization vector | −14.509 | 17.588 |
| Added induction, χ = 0.63 SI | −30.606 | 41.266 |
| Fitted induction, χ = 0.324885 SI | −22.000 | 28.049 |
| Fitted strength, 15.825 A/m | −22.000 | 26.656 |
| Fitted thickness, 7.158 km | −22.000 | 26.638 |

Increasing the 3D Gauss–Legendre order from 3 to 5 changes the original
375 km vectors by less than 8 × 10⁻⁸ nT. Even varying the common local
magnetization direction at 10 A/m cannot lower ΔF below −15.354 nT on this
grid. This bound follows from projecting the crustal response onto the main
field direction and minimizing that linear projection over all directions.

## What the fit establishes

[Ravat et al. (2002)](https://www.sciencedirect.com/science/article/abs/pii/S026437070100059X)
motivate testing an induced component alongside remanence. The χ = 0.63
test borrows only the susceptibility from
[Kis et al. (2021)](https://vibgyorpublishers.org/content/ijme/fulltext.php?aid=ijme-7-036).
We add χB₀/μ₀ at each cell centre, extrapolating the main field to 5.25 km
depth and neglecting self-demagnetization. Fitting χ to the Magsat minimum
adds an average 8.77 A/m. Its minimum occurs at 3.75°N, 19°E, compared with
4.75°N, 19°E for the original model.

The exported induction fit runs through the standalone Fortran
`gauss_legendre` solver with 3 × 3 × 3 nodes per cell. Across the grid,
summed vectors agree with the order-5 orbital calculation within
1.35 × 10⁻⁷ nT and ΔF within 1.12 × 10⁻⁷ nT.

Each fitted row adjusts one parameter independently to match the same
minimum. This single value cannot identify a unique source or validate
the full anomaly map. At 350 km the induction fit predicts −24.16 nT,
well short of the −40 nT Cosmos 49 value reported by Taylor. Both tests
use the same 1980 background and do not reproduce the satellite tracks
or processing of either mission.

## Standalone spectral solver

From the repository root, run

```sh
./examples/build_gravmag_tools.sh
./examples/gravmag_sphere_spectral 6371.2 data/earth_crust_cases/bangui/bangui_equivalent_dipoles.in "" 20 1 21 41 0.05 4 1 1 1 0
```
