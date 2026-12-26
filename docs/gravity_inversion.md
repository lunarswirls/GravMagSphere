# Gravity inversion on a spherical mesh

The in-process Fortran kernel returns the contribution of every block to the **downward radial acceleration** at each station. The Python solver estimates bounded density contrasts. The same kernel can be reused for several fits, for withheld stations, and for noise trials. The observation grid need not be regular.

## Minimal example

From a checkout with the dependencies and gfortran installed, use the package on the Python path.

```python
import numpy as np
from gravmagpy import gravity_kernel, fit_density, predict_gravity, spherical_to_cartesian

# A two-cell mesh and five surface stations on a sphere of radius 1737.4 km.
xyz = spherical_to_cartesian(0., [-.3, -.15, 0., .15, .3], 1737.4)
kernel = gravity_kernel(xyz, [-.1, .1], [-.3, 0., .3], [2., 6.], quadrature_order=12)
signal = predict_gravity(kernel, [300., -100.])
use = np.array([True, True, False, True, True])
fit = fit_density(kernel[use], signal[use], sigma_mgal=.01, regularization=.0001,
                  bounds_kg_m3=(-500., 500.))
if not fit['converged']:
    raise RuntimeError('Check the iteration limit and scaling')
print(fit['density_kg_m3'])
print(predict_gravity(kernel[~use], fit['density_kg_m3']))
```

## Coordinates and units

- Supply station positions as an array of shape (n, 3) in body-fixed Cartesian kilometers. Positive values of the data point inward. Project gravity vectors onto the local downward unit vector before fitting. Remove the reference field and any regional signal appropriate to the experiment.
- Use increasing latitude and longitude edges in degrees and depth edges in km below the radius. Unwrap longitudes for a mesh crossing the antimeridian. The kernel shape is (station, depth, latitude, longitude), in the same cell order as `equivalent_source_grid`. One entry has units mGal per kg/m³.
- All station radii must be at least the radius of the shallowest cell top. For a station on the top face, the gravity kernel splits the cell at the station and applies a Duffy transformation to each subcell. The separate regular-grid executable still requires positive clearance. Check integration order for small clearances, extreme aspect ratios and locations near poles or cell boundaries.
- The dense sensitivity array costs 8 bytes per station-cell pair, about 14.1 MB for 441 stations and 4,000 cells. Allow additional storage for scaling, working arrays and subsets. For planetary-scale inversions this representation can exceed available memory.

## Objective and stopping

`fit_density` minimizes the sum of squared residuals divided by their individual variances, plus the squared regularization parameter times a penalty. With density contrast rho, reference model r and positive weights w, set q = w (rho − r). The penalty is the squared norm of q plus the sum of squared first differences of q along each mesh axis, each multiplied by the square of the corresponding smoothness parameter. No difference crosses a mesh boundary. This discrete penalty acts in cell-index space. For uniform cells, use the desired smoothing length divided by cell spacing for each axis.

`bounds_kg_m3` defaults to (0, infinity). Supply negative lower bounds to fit mass deficits. Equal finite bounds fix selected cells. Bounds, weights, starting values and references broadcast to the cell shape. Supply a layer vector as `weights[:, None, None]`. `sigma_mgal` is a positive scalar or one standard deviation per observation. Scaling the weights or data errors changes the appropriate regularization parameter.

The solver scales the columns by the square root of the Hessian diagonal and uses accelerated projected gradients with adaptive restart. A row-sum bound supplies a conservative step. `relative_gradient` is the projected step norm divided by its initial value. Inspect `converged` and `iterations` before using a solution. `chi2` is the sum of squared standardized residuals, `penalty` includes the squared regularization parameter, and `rmse_mgal` is unweighted. Residuals are predicted minus observed.

## Dipping dike

[Run the example](../examples/gravity_dike.py) to reproduce an adaptation of [Li and Oldenburg (1998), Figures 1, 2 and 6](https://doi.org/10.1190/1.1444302). The input uses seven 50 m layers, a 250 m horizontal width read from Figure 1, 300 m strike length, 45° west dip and a density contrast of 1,000 kg/m³. The synthetic observations use the independent Cartesian prism formula and the Figure 2 noise prescription. The inversion receives neither the dike outline nor its density. All 4,000 contrasts on a 20 × 20 × 10 mesh are free and nonnegative.

The example matches the weighted misfit to the number of fitting stations within 0.2% by geometric bisection over [0.001, 0.1]. The depth weight is 41.8/(z + 16.8) with center depth z in meters. Uniform weighting sets all weights to one. The dimensionless first-difference coefficient is 1/(50 √0.0005). These conventions absorb a common scale into the regularization parameter. The noise draws, spherical blocks, projected gradient solver, comparison with uniform weighting and alternate-line tests are specific to this implementation.

- `density.npz` contains the input, full and split density arrays and mesh edges. Array order is depth, northing, easting.
- `stations.csv` contains the clean, noisy and predicted gravity at all 441 stations. For split predictions only, rows with training equal to zero were withheld.
- `metrics.json` records the noise seed, misfit, mass, center depths, numerical checks and solver diagnostics. Mass uses exact spherical cell volumes.
- `noise_trials.csv` records independent trials when requested. Each trial repeats the damping selection on training stations alone.

The recovered density distribution is nonunique. The mass and depth of the peak are useful diagnostics of sensitivity to the regularization. Near-surface cells are particularly sensitive to weak depth weighting.

### Numerical references

- [Duffy (1982), quadrature for vertex singularities](https://doi.org/10.1137/0719090)
- [O’Donoghue and Candès (2015), adaptive restart](https://doi.org/10.1007/s10208-013-9150-3)
