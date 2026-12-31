"""Small offline regression cases for equivalent-source workflows."""

import importlib.util
import unittest

import numpy as np
import pandas as pd

from gravmagpy import spherical_to_cartesian
from gravmagpy.ravat import monopole_kernel
from gravmagpy.solid_sources import cylinder_gravity, fit_solid, harmonic_survey, predict_solid
from gravmagpy.stacked_monopoles import fit_stacked_monopoles, stack_observations


class SolidTests(unittest.TestCase):
    def test_fit_all_geometries(self):
        lat, lon = np.meshgrid(np.linspace(-26, -25, 5), np.linspace(254, 255, 5))
        xyz = spherical_to_cartesian(lat.ravel(), lon.ravel(), 1740.)
        for shape, dimensions in [
            ("cuboid", dict(east_km=5., north_km=3.)),
            ("cylinder", dict(diameter_km=5.)),
            ("segment", dict(inner_km=.5, width_km=2., start_deg=30., span_deg=110.)),
        ]:
            with self.subTest(shape=shape):
                source = dict(shape=shape, lat_deg=-25.5, lon_deg=254.5, height_km=1., depth_top_km=3.,
                              me_a_m=1., mn_a_m=-2., mu_a_m=3., **dimensions)
                field = predict_solid(xyz, source)
                initial = dict(source, mu_a_m=2., depth_top_km=4.)
                fit = fit_solid(xyz, field, initial, {"mu_a_m": (1., 5.), "depth_top_km": (1., 6.)},
                                weights=(1, 0, 0))
                self.assertTrue(fit["success"])
                self.assertAlmostEqual(fit["source"]["depth_top_km"], 3., places=5)
                np.testing.assert_allclose(fit["brtp_nt"], field, atol=1e-6)

    def test_segment_axis_at_nonzero_longitude(self):
        from gravmagpy.solid_sources import local_field_nt
        source = dict(shape="segment", lat_deg=-25.5, lon_deg=254.5, depth_top_km=3., height_km=1.,
                      me_a_m=1., mn_a_m=-2., mu_a_m=3., inner_km=.5, width_km=2.,
                      start_deg=30., span_deg=110.)
        xyz = spherical_to_cartesian([-25.5], [254.5], 1740.)
        east, north, up = local_field_nt([[0., 0., 6100.]], source)[0]
        np.testing.assert_allclose(predict_solid(xyz, source)[0], [up, -north, east], atol=1e-6)

    def test_full_segment_and_cylinder(self):
        from gravmagpy.solid_sources import local_field_nt
        from scipy.constants import mu_0

        body = dict(height_km=2., me_a_m=0., mn_a_m=0., mu_a_m=1.)
        full = dict(body, shape="cylinder", diameter_km=6.)
        part = dict(body, shape="segment", inner_km=0., width_km=3., start_deg=53., span_deg=360.)
        stations = [[0., 0., 0.], [0., 0., 1500.], [2999., 0., 1002.], [1250., -3700., 50.]]
        field = local_field_nt(stations, full)
        np.testing.assert_allclose(local_field_nt(stations, part), field, atol=1e-7)
        z = np.array([0., 1500.])
        axial = lambda h: h / np.hypot(h, 3000.)
        expected = mu_0*1e9/2 * (axial(z+1000.) - axial(z-1000.))
        np.testing.assert_allclose(field[:2, 2], expected, rtol=1e-10)

    def test_southward_theta(self):
        source = dict(shape="cylinder", lat_deg=0., lon_deg=0., depth_top_km=2., height_km=2.,
                      me_a_m=0., mn_a_m=1., mu_a_m=0., diameter_km=3.)
        # Above a horizontal north-pointing magnet the field points south.
        br, theta, phi = predict_solid([[1739., 0., 0.]], source)[0]
        self.assertGreater(theta, 0.)
        np.testing.assert_allclose([br, phi], 0., atol=1e-12)

    def test_gravity_on_axis(self):
        station = [[1739.4, 0., 0.]]
        body = dict(lat_deg=0., lon_deg=0., depth_top_km=4., height_km=2.)

        def axial(radius):
            return 2*np.pi*6.67430e-6*800*(2000+np.hypot(6000, radius)-np.hypot(8000, radius))

        full = dict(body, shape="cylinder", diameter_km=6.)
        part = dict(body, shape="segment", inner_km=1., width_km=2., start_deg=45., span_deg=90.)
        np.testing.assert_allclose(cylinder_gravity(station, full, 800.), axial(3000), rtol=1e-10)
        np.testing.assert_allclose(cylinder_gravity(station, part, 800.),
                                   (axial(3000)-axial(1000))/4, rtol=1e-10)

    @unittest.skipUnless(importlib.util.find_spec("pyshtools"), "requires PySHTOOLS")
    def test_harmonic_survey(self):
        import pyshtools as pysh
        model = pysh.SHMagCoeffs.from_zeros(3, r0=1.e6, units="nT")
        model.coeffs[0, 1, 0] = 100.
        surface = pysh.SHCoeffs.from_zeros(3)
        surface.coeffs[0, 0, 0] = 1.e6
        xyz, field = harmonic_survey(model, [0.], [0.], radius_km=1000., shape=surface)
        np.testing.assert_allclose(xyz, [[1000., 0., 0.]])
        np.testing.assert_allclose(field, [[0., 100., 0.]], atol=1e-10)


class MonopoleTests(unittest.TestCase):
    def test_stack_and_invert(self):
        table = pd.DataFrame(dict(lat_deg=[0., 0., 1.], lon_deg=[179.99, -179.99, 179.],
                                  altitude_km=[10., 10., 20.]))
        xyz = spherical_to_cartesian(table.lat_deg, table.lon_deg, 1737.4+table.altitude_km)
        table[["x_km", "y_km", "z_km"]] = xyz
        table[["bx_nt", "by_nt", "bz_nt"]] = 0.
        stack = stack_observations(table, min_count=2, west_deg=179.)
        self.assertEqual(len(stack), 1)
        self.assertAlmostEqual(stack.lon_deg.iloc[0], 180.)
        grid = dict(source_xyz_km=np.array([[-1727.4, 0., 0.]]), table=pd.DataFrame({"lat_deg": [0.]}))
        stations = stack[["x_km", "y_km", "z_km"]].to_numpy()
        stack[["bx_nt", "by_nt", "bz_nt"]] = monopole_kernel(stations, grid["source_xyz_km"]) @ [100.]
        fit = fit_stacked_monopoles(stack, grid, bounds=(0., 200.), weight_by_count=True)
        self.assertAlmostEqual(fit["sources"].charge_nt_km2.iloc[0], 100.)
        limited = fit_stacked_monopoles(stack, grid, bounds=(0., 50.), damping=1e-5)
        self.assertAlmostEqual(limited["sources"].charge_nt_km2.iloc[0], 50., places=5)
