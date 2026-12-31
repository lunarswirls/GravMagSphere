# Magnetic source geometries against Magpylib

These tests compare external magnetic fields for three uniformly magnetized solids.
They exercise two GravMagSphere Fortran forward models. The geometry builders live
only in this test folder.

* **Spherical blocks** use `predict_field` with order 10 quadrature. A single block
  represents the cuboid. For curved footprints, 96 longitude strips span the
  north-south limits of the solid at each strip midpoint. Horizontal distances
  become angles at the mid-depth radius. The spherical top and bottom faces
  and the stepped boundaries introduce geometric differences from Magpylib.
* **Cartesian quadrature** uses `predict_equivalent_field` with dipole moments
  M dV at Gauss–Legendre nodes inside the same flat solid as Magpylib.
  The cuboid uses 12 nodes per axis. The other solids use 12 radial, 36 azimuthal
  and 12 vertical nodes, including the cylindrical volume factor. This comparison
  isolates the field calculation from the spherical approximation.

## Setup

From the repository root with Python 3.13+ and gfortran installed, run

```sh
python -m pip install -e '.[plot]' 'magpylib>=5,<6'
python -m unittest discover -s tests/magpylib_geometries -v
python tests/magpylib_geometries/compare.py
```

The tests skip when Magpylib is absent. The last command regenerates
[the measurements](comparison.csv) and [the maps](radial_fields.png).

## Cases

The reference sphere has radius 1,737.4 km. The source axis passes through
latitude 0°, longitude 0°. All solids extend from 4 to 6 km below the tangent
plane. The cuboid measures 6 km east by 4 km north. The cylinder has radius
3 km. The annular segment spans radii 1–3 km and azimuths 0–90° from east
toward north. The segment origin is the cylinder axis.

Magnetization is (0, 0, 1) or (1, −2, 3) A/m in fixed east, north, up axes.
Each case uses identical 13 × 13 observation grids from −8 to +8 km along
both horizontal axes at heights 2 and 12 km above the plane. Both fields
are projected at each observer onto outward Br, southward Bθ and eastward Bφ.

## Results with Magpylib 5.2.2

The table gives the largest relative L2 error over the four combinations
of height and magnetization per shape. Each error is the norm of the
difference across all stations and components divided by the corresponding
Magpylib field norm. Values here are fractions.

| Shape | Spherical blocks | Cartesian quadrature |
| --- | ---: | ---: |
| Cuboid | 2.548e-4 | 1.320e-10 |
| Cylinder | 1.838e-4 | 1.322e-10 |
| Cylinder segment | 3.211e-4 | 1.167e-7 |

The regression limits are 1e-3 for blocks and 1e-6 for Cartesian quadrature.
For the two curved footprints, the test also checks that increasing the
strip count from 24 to 96 reduces overall error. The CSV includes the maximum
absolute component error and component-wise RMSE in nT. These results apply
to the tested scales, depths and observation distances.

![Oblique magnetization at 2 km height. The first two columns show Br in nT with matching scales per row. The last shows the signed difference in pT.](radial_fields.png)
