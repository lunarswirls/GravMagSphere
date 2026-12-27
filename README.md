<p align="center"><img src="docs/avatars/gravmagsphere_social_preview.png" width="800" alt="GravMagSphere — gravity and magnetic modeling on a sphere with Python and Fortran"></p>

# GravMagSphere

[How to cite GravMagSphere](citation.cff) · [License](LICENSE)

GravMagSphere lets you explore gravity and magnetism on Earth, the Moon, or a spherical world of your own. Start with a single buried block or build an entire layer of crust in Python with `gravmagpy`. Change the depth, density, or magnetization of the rocks and see how the signal changes at the surface or in orbit.

The Fortran solvers predict gravity and magnetic fields across a map or along the path of an aircraft or spacecraft. You can also work backward from observations to estimate which rock properties and shapes could explain the measurements. Many different models can explain the same gravity or magnetic measurements. Occam’s inversion, introduced by [Constable et al. (1987)](https://doi.org/10.1190/1.1442303), seeks the smoothest model that fits the data within their estimated uncertainties.

## What would you like to investigate?

- **[Follow the magnetic stripes on the seafloor](data/seafloor_spreading_cases/README.md)**. Start with alternating bands of magnetized crust. Offset them along a transform fault and see where the pattern breaks.
- **[Find a buried dike with gravity](docs/gravity_inversion.md#dipping-dike)**. Hide a tilted sheet of dense rock in a synthetic survey, add noise, and see how much of its shape you can recover from the surface.
- **[Predict the next flight line](examples/osborne/README.md)**. Two models of the Osborne ironstones fit the same airborne survey lines almost equally well. Which one better predicts the lines left out of the fit?
- **[Fly over a lunar swirl](data/lp9hz_gradient/README.md)**. Follow 224 Lunar Prospector passes over Reiner Gamma and explore how changes in the magnetic field along each orbit help map the crust below. This case uses external mission data.

## Installation

Start with Python 3.13+ and `gfortran`. Activate a virtual environment and install GravMagSphere with plotting support from the repository root.

```bash
python -m pip install -e '.[plot]'
```

The first model run compiles and caches the Fortran solver. For GeoTIFF maps, use `.[maps]` in place of `.[plot]`.

## Explore further

The [examples](examples/README.md) are a good place to start experimenting. The [modeling guide](docs/sphere.md) covers source geometry and field calculations, and the [mapping guide](docs/maps.md) shows how to compare predictions with geologic imagery.

For a closer look at the numerical methods, explore the [solver comparisons](diagnostics/README.md#solver-convergence), [manuscript experiments and figures](diagnostics/README.md#reproduce-the-manuscript-experiments), and [high-degree benchmark](diagnostics/native_high_degree/README.md).

## Authors and acknowledgment

Primary author: [Dany Waller](https://danywaller.github.io), [dany.c.waller@gmail.com](mailto:dany.c.waller@gmail.com).

GravMag Sphere is based on legacy `sphere` program developed by Dr. Dhananjay Ravat, modernized and modularized during his Fall 2018 EES-395 "Special Topics: Gravity and Magnetics" course at the University of Kentucky. Modifications are documented inline and output has been validated against last known working version of `sphere`.
