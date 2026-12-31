"""Compare GravMagSphere's spherical blocks and Cartesian volume quadrature with Magpylib."""

import unittest

import numpy as np
from numpy.polynomial.legendre import leggauss

from gravmagpy import predict_equivalent_field, predict_field
from gravmagpy.ravat import spherical_basis
from gravmagpy.solid_sources import predict_solid

try:
    import magpylib as magpy
except ModuleNotFoundError as exc:
    if exc.name != "magpylib":
        raise
    magpy = None


RADIUS = 1737.4  # km
DEPTH = 5.0     # centre below the tangent plane, km
HEIGHT = 2.0    # km
OUTER = 3.0     # km
INNER = 1.0     # km, segment only
WIDTH = 4.0     # km, cuboid north-south
SHAPES = ("Cuboid", "Cylinder", "CylinderSegment")
MAGNETIZATIONS = {"vertical": (0., 0., 1.), "oblique": (1., -2., 3.)}  # east, north, up in A/m
AXIS = np.linspace(-8., 8., 13)
ALTITUDES = (2., 12.)
# At the equator and prime meridian, planet-fixed (X,Y,Z) = (up,east,north).
UP, NORTH, EAST = np.meshgrid(ALTITUDES, AXIS, AXIS, indexing="ij")
STATIONS = np.column_stack((RADIUS + UP.ravel(), EAST.ravel(), NORTH.ravel()))
BASIS = spherical_basis(STATIONS)


def reference(shape, magnetization):
    """Magpylib uses metres, A/m and tesla in the fixed local ENU frame."""
    dimensions = {
        "Cuboid": (2*OUTER*1000, WIDTH*1000, HEIGHT*1000),
        "Cylinder": (2*OUTER*1000, HEIGHT*1000),
        "CylinderSegment": (INNER*1000, OUTER*1000, HEIGHT*1000, 0., 90.),
    }
    source = getattr(magpy.magnet, shape)(magnetization=magnetization,
                                         dimension=dimensions[shape], position=(0., 0., -DEPTH*1000))
    enu = (STATIONS - [RADIUS, 0., 0.])[:, [1, 2, 0]]
    return source.getB(enu*1000)[:, [2, 0, 1]] * 1e9


def rule(a, b, order):
    nodes, weights = leggauss(order)
    return (a+b)/2 + nodes*(b-a)/2, weights*(b-a)/2


def cartesian_field(shape, magnetization, order):
    """Integrate M dV over the exact flat solid with GravMagSphere's native dipole solver."""
    if shape == "Cuboid":
        axes = [rule(-OUTER, OUTER, order), rule(-WIDTH/2, WIDTH/2, order)]
    else:
        inner, angle = (0., 2*np.pi) if shape == "Cylinder" else (INNER, np.pi/2)
        axes = [rule(inner, OUTER, order), rule(0., angle, 3*order)]
    axes.append(rule(-HEIGHT/2, HEIGHT/2, order))
    a, b, z = [v.ravel() for v in np.meshgrid(*(x for x, _ in axes), indexing="ij")]
    volume = np.prod(np.meshgrid(*(w for _, w in axes), indexing="ij"), axis=0).ravel()
    if shape == "Cuboid":
        east, north = a, b
    else:
        east, north = a*np.cos(b), a*np.sin(b)
        volume *= a  # polar Jacobian
    up = RADIUS - DEPTH + z
    horizontal = np.hypot(up, east)
    me, mn, mu = magnetization
    volume *= 1e9  # km^3 to m^3
    table = dict(lat_deg=np.rad2deg(np.arctan2(north, horizontal)),
                 lon_deg=np.rad2deg(np.arctan2(east, up)), radius_m=1000*np.hypot(horizontal, north),
                 mx_am2=mu*volume, my_am2=me*volume, mz_am2=mn*volume)
    return predict_equivalent_field(STATIONS, {"source_table": table}, radius_km=RADIUS)


def spherical_field(shape, magnetization, strips):
    """Approximate the footprint on the mid-depth sphere with longitude strips."""
    me, mn, mu = magnetization
    deg_per_km = np.rad2deg(1/(RADIUS-DEPTH))
    if shape == "Cuboid":
        edges = [-OUTER, OUTER]
    elif shape == "Cylinder":
        edges = np.linspace(-OUTER, OUTER, strips+1)
    else:
        edges = np.linspace(0., OUTER, strips+1)
    sources = []
    for left, right in zip(edges[:-1], edges[1:]):
        x = (left+right)/2
        if shape == "Cuboid":
            low, high = -WIDTH/2, WIDTH/2
        else:
            high = np.sqrt(OUTER**2-x**2)
            low = -high if shape == "Cylinder" else np.sqrt(max(INNER**2-x**2, 0.))
        sources.append(dict(lat_deg=(low+high)/2*deg_per_km, lon_deg=x*deg_per_km,
                            lat_width_deg=(high-low)*deg_per_km, lon_width_deg=(right-left)*deg_per_km,
                            depth_top_km=DEPTH-HEIGHT/2, thickness_km=HEIGHT,
                            mx_a_m=mu, my_a_m=me, mz_a_m=mn))
    return predict_field(STATIONS, sources, radius_km=RADIUS, quadrature_order=10)


def components(field):
    """Return Br outward, Btheta south, Bphi east at each observer, in nT."""
    return np.einsum("nij,nj->ni", BASIS, field).reshape(*UP.shape, 3)


def errors(actual, expected):
    delta = actual - expected
    return np.linalg.norm(delta)/np.linalg.norm(expected), np.max(np.abs(delta))


@unittest.skipIf(magpy is None, "Install magpylib>=5,<6 for geometry comparisons")
class TestGeometries(unittest.TestCase):
    def test_native_solids(self):
        configs = {
            "Cuboid": dict(shape="cuboid", east_km=2*OUTER, north_km=WIDTH),
            "Cylinder": dict(shape="cylinder", diameter_km=2*OUTER),
            "CylinderSegment": dict(shape="segment", inner_km=INNER, width_km=OUTER-INNER,
                                    start_deg=0., span_deg=90.),
        }
        for shape, dimensions in configs.items():
            for name, magnetization in MAGNETIZATIONS.items():
                with self.subTest(shape=shape, magnetization=name):
                    me, mn, mu = magnetization
                    source = dict(lat_deg=0., lon_deg=0., depth_top_km=DEPTH-HEIGHT/2, height_km=HEIGHT,
                                  me_a_m=me, mn_a_m=mn, mu_a_m=mu, **dimensions)
                    actual = predict_solid(STATIONS, source, radius_km=RADIUS).reshape(*UP.shape, 3)
                    np.testing.assert_allclose(actual, components(reference(shape, magnetization)),
                                               rtol=1e-6, atol=1e-6)

    def test_forward_fields(self):
        for shape in SHAPES:
            for name, magnetization in MAGNETIZATIONS.items():
                with self.subTest(shape=shape, magnetization=name):
                    expected = components(reference(shape, magnetization))
                    flat = components(cartesian_field(shape, magnetization, 12))
                    curved = components(spherical_field(shape, magnetization, 96))
                    if shape != "Cuboid":
                        coarse = components(spherical_field(shape, magnetization, 24))
                        self.assertLess(errors(curved, expected)[0], errors(coarse, expected)[0])
                    for i, altitude in enumerate(ALTITUDES):
                        with self.subTest(altitude_km=altitude):
                            self.assertTrue(np.isfinite(expected[i]).all())
                            self.assertLess(errors(flat[i], expected[i])[0], 1e-6)
                            self.assertLess(errors(curved[i], expected[i])[0], 0.001)


if __name__ == "__main__":
    unittest.main()
