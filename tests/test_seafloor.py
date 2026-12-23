"""Magnetic field tables used by the St. Paul case plots."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from data.seafloor_spreading_cases.sichler_a1 import TABLE, cell_matrix, direction
from gravmagpy import read_input
from gravmagpy.plotting import read_and_sum_output


class SichlerReferenceTests(unittest.TestCase):
    def test_reference_deck(self):
        cases = Path(__file__).resolve().parents[1] / "data" / "seafloor_spreading_cases"
        card, = read_input(cases / "st_paul_reference_body.in")
        vertices = np.radians(card["polygon_lat_lon"]) * 6371.2
        np.testing.assert_allclose(np.ptp(vertices, axis=0), [4, 10], atol=1e-8)
        self.assertEqual(card["geometry"], [5, 1, 2])
        self.assertEqual(card["property"][:3], [2, 1, 10])
        inc, dec = np.radians(card["property"][3:])
        xyz = [np.cos(inc)*np.cos(dec), np.cos(inc)*np.sin(dec), np.sin(inc)]
        np.testing.assert_allclose(xyz, direction(TABLE), atol=1e-10)

    def test_signed_prism_field(self):
        # Independent rectangular-prism corner solution at 1 km spacing.
        for thickness, offset, expected in [
            (1, .5, [-1124.061919, 735.924321]),
            (.5, 0, [-653.615809, 510.709041]),
        ]:
            with self.subTest(thickness=thickness):
                matrix, x, y = cell_matrix(thickness, offset, TABLE)
                magnetized = (abs(x - 20) <= 5) & (abs(y - 10) <= 2)
                field = matrix @ (10 * magnetized.ravel())
                np.testing.assert_allclose([field.min(), field.max()], expected, rtol=0, atol=1e-5)


class SeafloorPlotTests(unittest.TestCase):
    def test_sum_vectors_before_computing_magnitude(self):
        headers = (
            "# body_id lon_deg lat_deg Bx_nT By_nT Bz_nT Btot_nT",
            "# solver=gauss_legendre\n# body_id lon_deg lat_deg bx_nT by_nT bz_nT btot_nT",
        )
        with TemporaryDirectory() as work:
            path = Path(work) / "field.txt"
            for header in headers:
                with self.subTest(header=header):
                    path.write_text(header + "\n1 0 0 3 0 0 3\n2 0 0 0 4 0 4\n")
                    data = read_and_sum_output(path)
                    self.assertEqual(data["unit"], "nT")
                    self.assertEqual(data["btot"].tolist(), [5.0])

    def test_reject_gravity_table(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "gravity.txt"
            path.write_text("# body_id lon_deg lat_deg gx gy gz gtot\n1 0 0 3 0 0 3\n")
            with self.assertRaisesRegex(ValueError, "Bx/By/Bz"):
                read_and_sum_output(path)
