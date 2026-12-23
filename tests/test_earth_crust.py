"""Small analytical checks for the Earth crust helpers without external data."""
import unittest
from unittest.mock import patch

import numpy as np

from gravmagpy.earth_crust import EARTH_RADIUS_KM, anomaly, magnetic_dipoles, sources


class RadialField:
    def expand(self, *, lat, lon, r):
        return np.tile([30000., 0., 0.], (len(r), 1))


class EarthCrustTests(unittest.TestCase):
    def test_surface_card_with_signed_contrast(self):
        cards = [{"geometry": [1, -1, 2, -2, 0, 40], "property": [2, 1, -0.5, 0, 0]}]
        moments, blocks = sources(cards, radius_km=EARTH_RADIUS_KM + 20)
        radius = EARTH_RADIUS_KM * 1000
        volume = radius**2 * np.deg2rad(2) * np.deg2rad(4) * 40000
        self.assertEqual(moments.radius_m[0], radius)
        self.assertEqual(blocks.depth_top_km[0], -20)
        np.testing.assert_allclose(moments.loc[0, ["mx_am2", "my_am2", "mz_am2"]], [-.5*volume, 0, 0])

    def test_induction_and_fixed_contrast(self):
        for induced, expected in [(True, 6), (False, 10)]:
            table = magnetic_dipoles(RadialField(), np.array([90.]), np.array([0.]),
                                     np.array([5.]), np.array([5.]), np.array([2.]), induced=induced)
            np.testing.assert_allclose(table.loc[0, ["mx_am2", "my_am2", "mz_am2"]],
                                       [0, expected, 0], atol=1e-12)

    @patch("gravmagpy.earth_crust.fields.build_fortran", return_value="unused")
    @patch("gravmagpy.earth_crust.fields.predict_equivalent_field")
    def test_cutoff_and_downward_sign(self, predict, build):
        # At the equator and zero longitude, +x is outward and +y is east.
        predict.side_effect = lambda xyz, table, **kw: np.tile([3., 4., 0.], (len(xyz), 1))
        cards = [{"geometry": [1, -1, 71, 69, 0, 10], "property": [2, 1, 1, 0, 0]}]
        table, _ = sources(cards)
        grid = anomaly(RadialField(), [0., -1.], [0.], 450., table, cutoff_deg=70.)
        np.testing.assert_allclose(grid["z_down"], [[-3., 0.]])
        np.testing.assert_allclose(grid["delta_f"], [[np.hypot(30003., 4.)-30000., 0.]])
        with self.assertRaises(ValueError):
            anomaly(RadialField(), [0.], [0.], 450., table, cutoff_deg=-1)
