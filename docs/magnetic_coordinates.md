# GravMag Sphere coordinates and magnetic physics

## Body-fixed Cartesian frame

Grid solvers use the same Cartesian frame.

```text
x = r cos(latitude) cos(longitude)
y = r cos(latitude) sin(longitude)
z = r sin(latitude)
```

The +x axis intersects latitude/longitude zero, +y intersects the equator at 90 degrees east, and +z points north. Lunar examples use the SEL frame.

Card 5 maps amplitude and global angles to uniform Cartesian magnetization.

```text
mx = amplitude cos(inclination) cos(declination)
my = amplitude cos(inclination) sin(declination)
mz = amplitude sin(inclination)
```

Inclination is elevation above the global xy plane toward +z. Declination is azimuth from +x toward +y. These are not local geophysical angles. A local north/east/down direction must be rotated into the body-fixed frame before constructing Card 5 or a Python magnetization vector.

The implementations are in [the direct solver](../fortran/gravmag_sphere_direct_sum.f90) and [the spectral solver](../fortran/gravmag_sphere_spectral.f90). The [LPMAG reference workflow](architecture.md#lpmag-reference-workflow) describes the matching observation-frame requirements.

## Source kernels

### Direct magnetic solver

The direct solver constructs equivalent surface charges for a uniformly magnetized volume.

```text
q = (magnetization · outward_normal) d_area
d_field = mu0 / (4 pi) * q * displacement / |displacement|^3
```

Top, bottom, and side elements contribute to the field. Side-wall normals are oriented outward using polygon winding, including along concave edges. Kernel implementation is in [gravmag_sphere_physics.f90](../fortran/gravmag_sphere_physics.f90), with source construction in the direct executable.

### Spectral magnetic solver

The spectral workflow samples volume dipoles with moment `magnetization * d_volume`, then fits spherical-harmonic coefficients.

```text
field = mu0 / (4 pi) *
        (3 (moment · displacement) displacement / |displacement|^5
         - moment / |displacement|^3)
```

Finite source sampling, harmonic truncation, joint-component fitting, regularization, local correction, and hybrid settings all affect its agreement with direct surface-charge calculations. Neither solver is an exact reference solely by virtue of its formulation.

### Spherical components

`Br` points radially outward, `Btheta` points toward increasing colatitude (south), and `Bphi` points east. [The converter](../fortran/gravmag_xyz_to_brtp.f90) rotates XYZ tables into this basis. Vector components are summed before calculating total magnitude.

## Orientation checks

At an inclination of 90 degrees the magnetization points along +z for any declination. At zero inclination, declinations of 0 and 90 degrees give +x and +y. Check the signed components before comparing field magnitudes. Reversing the vertex order should preserve the field.

See [polygon convergence](../diagnostics/README.md#polygon-convergence) for the comparison with a block of the same dimensions.
