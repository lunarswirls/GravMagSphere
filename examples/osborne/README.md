# Osborne ironstones

Run from the GravMagSphere repository root with the usual Fortran compiler and Python dependencies. Plotting also uses Matplotlib.

```bash
PYTHONPATH=src python examples/osborne/osborne.py
PYTHONPATH=src python examples/osborne/plot_osborne.py
```

The example evaluates nine saved solutions using the spherical volume kernel. It writes scores.csv, profiles.csv and the two versions of Figure 4 to examples/osborne/output. Both commands accept the same optional --out directory. For a convergence check, run the first command with --refinement 2 --out /tmp/osborne-fine or --order 10 --out /tmp/osborne-order10.

## Regional background control

Run `PYTHONPATH=src python examples/osborne/osborne.py --background-only` to write `output/control.csv` without evaluating the geological models. The same `--out` option applies.

[control.csv](results/control.csv) gives the regional-only RMSEs in nT using the [Osborne survey subset](samples.csv). The script fits an unpenalized plane and 81 penalized Gaussian coefficients independently within each training split. Single-line and alternating-split scores pool squared errors over withheld samples. The gap covers lines 5675–5677.

## Interpretation

The five even traverses supplied the fit. The six odd traverses are withheld. Every model uses the same four section polygons, the same observation positions and the same regional plane basis. Magnetization is represented by a central vector per domain. For a taper width w, the sum of three nested prisms of lengths (1 − w)L, L and (1 + w)L, each with a third of that vector, is equivalent to the weighted, disjoint cells in strike_intervals. The integral of relative magnetization over distance normalized by L equals one. This construction keeps the local section fixed while varying how much the ends contribute.

- benchmark is the independent reconstruction of the original uniform extrusion. Its training and withheld RMSEs are 259.83 and 647.85 nT.
- In the remaining labels, the digit after w is ten times the width. The number after r multiplies the magnetization components in A/m in the augmented least-squares residual, in nT per A/m. Each fit used the lowest converged training objective from four initial geometries. The w0_r0 result illustrates the sensitivity to initialization.
- w4_r0 gives 255.23 and 459.02 nT. It is the fixed taper in Figure 4. It was explored using this survey. Training-line cross-validation on the even lines selects w6_r10, with 493.53 nT withheld. The smallest odd-line error should not be used to select the model for another survey.
- The example replays the even-line fits. Full refits, reversed and single-line splits, and selection diagnostics are in the companion Osborne taper validation files.

## Inputs and coordinates

samples.csv contains 602 rows from 11 archive line indices, 5671 through 5681. The column index identifies the original P1029 point. E and N are local WGS84 offsets in metres about 22.095° S, 140.571° E. The easting limit is ±1,400 m. The first point in easting order and every sixth point thereafter are retained on each line. altitude is measured clearance in metres above an assumed locally flat ground. tmi is the observed leveled anomaly in nT.

section.csv contains 109 digitized vertices in metres, grouped in polygon order. Depth is positive down. models.json stores across-strike offset, along-strike center and length in metres, four triples of across-strike, along-strike and upward magnetization in A/m, then the regional intercept in nT and east and north slopes in nT/km. Strike is −40°. The inducing field is 50,000 nT at inclination −56° and declination 6°. The field magnitude is computed after vector summation. The reference sphere has radius 6,371 km, 20 m below the ground.

## Attribution

The measured fields and clearances are a matched, cropped and subsampled derivative of [Uieda (2022), Osborne Mine airborne total-field magnetic anomaly v1](https://doi.org/10.5281/zenodo.5882209) and [Geoscience Australia, P1029 AWAGS levelled magnetic line data](https://pid.geoscience.gov.au/dataset/ga/142419). © Commonwealth of Australia (Geoscience Australia) and Geological Survey of Queensland. The data are used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The section coordinates were recovered from the manuscript digitization of Figure 6b in [Fournier et al. (2016)](https://doi.org/10.1190/segam2016-13871310.1), based on [Anderson and Logan (1992)](https://doi.org/10.1071/EG992001). The fitted magnetic vectors are effective model parameters.
