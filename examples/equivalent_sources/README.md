# Fit equivalent magnetic sources

Run the following commands from the GravMagSphere root. The solid and monopole
models use native GravMagSphere kernels and require gfortran. The examples create synthetic surveys unless given files.

```sh
python -m pip install -e '.[solids,plot]'
python examples/equivalent_sources/fit.py cuboid --plot
python examples/equivalent_sources/fit.py cylinder --density 800 --plot
python examples/equivalent_sources/fit.py segment --scene
python examples/equivalent_sources/fit.py monopoles --plot
```

By default, each run writes into `examples/equivalent_sources/output/<shape>/`.
Use a fresh `--output` directory to retain previous fits. Each run writes
`predictions.csv` and reports the component RMSE in nT. The optional plot
compares observed and predicted field magnitudes and the magnitude of the
vector residual. A solid's `--scene` shows the source, station relief and
illustrative field lines in local coordinates. For stations at several
heights the 2D plot combines heights, so use the CSV to separate them.

## Fit a solid to your own data

Supply a CSV with `lat_deg,lon_deg,altitude_km,br_nt,btheta_nt,bphi_nt`.
Use planetocentric latitude, east longitude and altitude above `--radius-km`
(default 1737.4). Components are outward, southward and eastward. Start
with the synthetic run's `config.json`, change the initial source and
parameter bounds, and choose a different output directory.

```sh
python examples/equivalent_sources/fit.py cylinder --input survey.csv \
  --config cylinder.json --output results/cylinder --density 800 --plot
```

The configuration contains `initial`, `bounds` and optional `weights`.
Only parameters with a lower and upper bound are fitted. For example, this
fits vertical magnetization and top depth to Br alone.

```json
{
  "initial": {
    "shape": "cylinder", "lat_deg": 0, "lon_deg": 0,
    "depth_top_km": 3, "height_km": 2, "diameter_km": 6,
    "me_a_m": 1, "mn_a_m": -2, "mu_a_m": 1
  },
  "bounds": {"mu_a_m": [-10, 10], "depth_top_km": [1, 8]},
  "weights": [1, 0, 0]
}
```

The magnetization is uniform in the local east, north, up frame (A/m).
The source axis is radial at its latitude and longitude. Top depth refers
to the top plane at the axis, measured inward from the reference sphere.
The solids have flat faces, so choose bounds keeping the entire body below
the survey. Field projection uses a separate spherical basis at each station.
Weights multiply squared component residuals in Br, Bθ, Bφ order. The default
fits all three equally. The old weighted cuboid case uses [1.5, 1.1, 1.1].

| Shape | Dimensions in addition to height_km |
| --- | --- |
| cuboid | east_km, north_km |
| cylinder | diameter_km |
| segment | inner_km, width_km, start_deg, span_deg |

Segment width is outer minus inner radius. Angles increase from east toward
north. The fitted parameters are written to `fit.json`. The native solid solver
integrates the vertical sides analytically in height and uses adaptive
Gauss–Legendre integration around the footprint. A full cylinder corresponds
to a segment with zero inner radius and a 360° span. Avoid observations on
the material boundary, where the magnetic field can be discontinuous. For cylinders and segments, `--density` adds a
post-fit downward gravity prediction in mGal for a density contrast in kg/m³.
Gravity does not enter the magnetic objective. Check convergence with the
`order` argument of `cylinder_gravity` for close observations.

### PySHTOOLS input

Pass your own magnetic coefficients in nT and optional shape coefficients
in metres of absolute radius to `harmonic_survey`. The following example
uses in-memory PySHTOOLS objects and the same JSON configuration.

```python
import json
from pathlib import Path
import numpy as np
from gravmagpy.solid_sources import harmonic_survey, fit_solid

lon, lat = np.meshgrid(np.linspace(-.3, .3, 25), np.linspace(-.3, .3, 25))
config = json.loads(Path("cylinder.json").read_text())
xyz, field = harmonic_survey(magnetic, lat, lon, shape=topography, radius_km=1737.4)
result = fit_solid(xyz, field, radius_km=1737.4, **config)
```

## Stack orbital data and fit bounded monopoles

```sh
python examples/equivalent_sources/fit.py monopoles --input data/*_wake.csv \
  --region -107.5 -27.5 -102.5 -22.5 --spacing-km 5 --depth-km 30 \
  --bins 0.25 0.25 5 --min-count 2 --weight-by-count --damping 0.0001 \
  --charge-bounds -10000 10000 --output results/monopoles --plot
```

Supply preselected CSVs with X_SEL, Y_SEL, Z_SEL in km and Bx_SEL, By_SEL,
Bz_SEL in nT. The command applies no additional wake filter. Region order
is west, south, east, north in degrees with longitudes in [-180, 180].
The three bin widths are longitude, latitude and altitude. Positions and
fields are averaged within each voxel. Count weighting multiplies residuals
by the square root of the number of observations. The source grid uses
approximately equal horizontal spacing on the reference sphere.

The fit minimizes the squared weighted vector residual plus damping squared
times the squared distance to `--reference` (default zero). Bounds and
reference use equivalent charge in nT km², following `gravmagpy.ravat`.
Damping has units km⁻². The old volume-scaled magnetization bounds and
regularization values have different units and must be retuned. Output
includes the selected samples in `observations.csv`, the voxel means with
predictions, and fitted charges in `monopoles.csv`.
