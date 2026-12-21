"""Regression checks for the shared Reiner Gamma plotting geometry."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from Projects.moon.reiner_gamma_chaffee_2025_test import model as chaffee
from Projects.moon.reiner_gamma_hemingway_garrick_bethell_2012_test import model as hemingway
from Projects.moon.reiner_gamma_common import HEIGHTS, LATITUDE, LONGITUDE
from Projects.moon.reiner_gamma_plots import field_grid, iso_height, source_geometry, spherical, trace_lines
from gravmagpy import run_fortran


class ReinerPlots(unittest.TestCase):
    def test_grid_and_physical_sources(self):
        for h in HEIGHTS:
            for builder, count, outlines in ((chaffee, 4, 4), (hemingway, 55, 0)):
                model = builder.build_model(latitude_deg=LATITUDE, longitude_deg=LONGITUDE, altitude_km=h)
                centers, _, edges = source_geometry(model)
                self.assertEqual(len(centers), count)
                self.assertEqual(len(edges), outlines)
                points = np.vstack([centers, *edges])
                self.assertTrue(np.all((points >= [4, -62.5]) & (points <= [11, -55.5])))
                self.assertEqual(model["grid"]["altitude_km"], h)

    def test_projection_matches_converter(self):
        with tempfile.TemporaryDirectory() as directory:
            src, dst = Path(directory)/"xyz.txt", Path(directory)/"brtp.txt"
            src.write_text("# body_id lon_deg lat_deg Bx_nT By_nT Bz_nT Btot_nT\n"
                           "1 -59 7.5 3 -4 12 13\n")
            run_fortran("xyz_to_brtp", [src, dst])
            actual = spherical(np.array([3, -4, 12]), 7.5, -59)
            np.testing.assert_allclose(actual, np.loadtxt(dst)[3:6], rtol=1e-6)
            self.assertAlmostEqual(np.linalg.norm(actual), 13)

    def test_grid_order_and_registration(self):
        model = hemingway.build_model(latitude_deg=[6, 7], longitude_deg=[-60, -59])
        table = np.array([[-60, 6, 1, 0, 0], [-60, 7, 2, 0, 0],
                          [-59, 6, 3, 0, 0], [-59, 7, 4, 0, 0]])
        fields = field_grid(model, table[::-1])
        np.testing.assert_equal(fields["Btot"], [[1, 3], [2, 4]])
        table[0] = table[1]
        with self.assertRaises(ValueError):
            field_grid(model, table)

    def test_upper_crossing_and_traces(self):
        magnitude = np.array([[[60, 30]], [[40, 20]], [[80, 10]], [[40, 5]]])
        np.testing.assert_allclose(iso_height([0, 1, 2, 3], magnitude), [[2.75, np.nan]])
        fields = dict(lon=np.arange(-1, 2), lat=np.arange(-1, 2), Br=np.eye(3))
        volume = np.broadcast_to([1., 0, 0], (2, 3, 3, 3))
        lines = trace_lines([0, 2], fields, volume)
        self.assertTrue(any(np.allclose(line[:, 1:], 0) and line[-1, 0] > 1.5 for line in lines))
