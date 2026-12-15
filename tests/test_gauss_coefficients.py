"""Gauss-coefficient (.cof) evaluator: Schmidt functions, B = -grad V, dipole limit, file reading, term reuse."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
from scipy.special import factorial, lpmv

from gravmagpy import (dipole_gauss_coefficients, gauss_angular_terms, gauss_field_from_terms, gauss_potential,
                       predict_dipole_grid_field, predict_gauss_field, read_gauss_coefficients, schmidt_legendre,
                       spherical_to_cartesian)

A = 1737.4


def random_coefficients(nmax, seed=0):
    rng = np.random.default_rng(seed)
    n = np.arange(nmax + 1)[:, None]
    g = rng.normal(size=(nmax + 1, nmax + 1)) / (n + 1) ** 1.5
    h = rng.normal(size=(nmax + 1, nmax + 1)) / (n + 1) ** 1.5
    mask = np.tril(np.ones((nmax + 1, nmax + 1), bool))
    g, h = np.where(mask, g, 0), np.where(mask, h, 0)
    g[0], h[0], h[:, 0] = 0, 0, 0
    return {"g": g, "h": h, "nmax": nmax, "radius_km": A}


class GaussCoefficientTests(unittest.TestCase):
    def test_schmidt_matches_scipy(self):
        theta = np.deg2rad(np.linspace(3, 177, 59))
        for n, m, p, dp in schmidt_legendre(theta, 30):
            norm = 1.0 if m == 0 else np.sqrt(2 * factorial(n - m) / factorial(n + m))
            reference = (-1) ** m * lpmv(m, n, np.cos(theta)) * norm       # lpmv carries (-1)^m
            np.testing.assert_allclose(p, reference, atol=1e-12)
            eps = 1e-6
            ref_dp = (-1) ** m * norm * (lpmv(m, n, np.cos(theta + eps)) - lpmv(m, n, np.cos(theta - eps))) / (2 * eps)
            np.testing.assert_allclose(dp, ref_dp, atol=1e-6 * max(1, np.abs(ref_dp).max()))

    def test_schmidt_normalisation_integral(self):
        x, w = np.polynomial.legendre.leggauss(200)
        theta = np.arccos(x)
        for n, m, p, _ in schmidt_legendre(theta, 60):
            # Schmidt semi-normalisation: integral of (P_n^m cos m phi)^2 over the sphere = 4 pi / (2n + 1),
            # i.e. integral of P^2 over x = cos theta in [-1, 1] = 2 (2 - delta_m0) / (2n + 1)
            self.assertAlmostEqual((w * p * p).sum(), 2 * (2 - (m == 0)) / (2 * n + 1), places=11)

    def test_degree_one_is_a_centred_dipole(self):
        # V = mu0/(4 pi) m.r / r^3 with m = (4 pi / mu0) a^3 (g11, h11, g10): B = (3 (m.rhat) rhat - m) mu0/(4 pi r^3)
        coefficients = {"g": np.array([[0, 0], [3.1, -1.7]]), "h": np.array([[0, 0], [0, 2.4]]), "nmax": 1,
                        "radius_km": A}
        moment = A ** 3 * np.array([-1.7, 2.4, 3.1])              # in units where mu0/(4 pi) = 1, nT km^3
        xyz = spherical_to_cartesian(np.array([-60, -5, 20, 75]), np.array([10, 120, 250, 330]),
                                     np.array([1740, 1800, 2500, 5000]))
        r = np.linalg.norm(xyz, axis=1, keepdims=True)
        expected = (3 * (xyz @ moment)[:, None] * xyz / r ** 2 - moment) / r ** 3
        np.testing.assert_allclose(predict_gauss_field(xyz, coefficients)["xyz_nt"], expected, rtol=1e-12)

    def test_field_is_minus_gradient_of_potential(self):
        coefficients = random_coefficients(40)
        xyz = spherical_to_cartesian(np.array([-40, 7.4, 33]), np.array([15, 301.7, 200]),
                                     np.array([1747.4, 1760, 1900]))
        field = predict_gauss_field(xyz, coefficients)["xyz_nt"]
        step = 1e-4
        gradient = np.stack([(gauss_potential(xyz + step * e, coefficients) - gauss_potential(xyz - step * e, coefficients))
                             / (2 * step) for e in np.eye(3)], axis=1)
        np.testing.assert_allclose(field, -gradient, rtol=1e-6, atol=1e-9 * np.abs(field).max())

    def test_terms_reuse_matches_direct_evaluation(self):
        coefficients = random_coefficients(25, seed=3)
        lat, lon = np.meshgrid(np.linspace(1, 14, 7), np.linspace(296, 308, 5), indexing="ij")
        terms = gauss_angular_terms(coefficients, lat, lon)
        for radius, factor, nmax in ((1750.0, 1.0, None), (1790.0, 2.5, 12)):
            local = gauss_field_from_terms(terms, radius, reference_radius_km=A, factor=factor, nmax=nmax)
            direct = predict_gauss_field(spherical_to_cartesian(lat.ravel(), lon.ravel(), radius), coefficients,
                                         factor=factor, nmax=nmax)["rtp_nt"]
            np.testing.assert_allclose(local.reshape(-1, 3), direct, rtol=1e-12, atol=1e-14)
        band = sum(gauss_field_from_terms(terms, 1760.0, reference_radius_km=A, nmin=a, nmax=b)
                   for a, b in ((1, 10), (11, 25)))
        np.testing.assert_allclose(band, gauss_field_from_terms(terms, 1760.0, reference_radius_km=A), rtol=1e-12)

    def test_workers_give_identical_terms(self):
        coefficients = random_coefficients(20, seed=5)
        lat, lon = np.linspace(-50, 50, 40), np.linspace(0, 350, 40)
        one = gauss_angular_terms(coefficients, lat, lon)
        two = gauss_angular_terms(coefficients, lat, lon, workers=2)
        for name in ("radial", "theta", "phi"):
            np.testing.assert_array_equal(one[name], two[name])

    def test_read_cof_header_truncation_and_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.cof"
            path.write_text("Some model description\nMagnetic potential at radius 1737.4 km\n"
                            "1737.4   0.0012  1738.1   2  2\n"
                            "1 0 -0.5 0.0\n1 1 0.25 0.75\n2 0 0.1 0.0\n2 1 0.2 -0.3\n2 2 0.4 0.5\n")
            full = read_gauss_coefficients(path)
            self.assertEqual(full["nmax"], 2)
            self.assertEqual(full["radius_km"], 1737.4)
            self.assertEqual(full["g"][2, 2], 0.4)
            self.assertEqual(full["h"][1, 1], 0.75)
            truncated = read_gauss_coefficients(path, nmax=1, radius_km=1737.1)
            self.assertEqual(truncated["g"].shape, (2, 2))
            self.assertEqual(truncated["radius_km"], 1737.1)
            bare = Path(tmp) / "bare.cof"
            bare.write_text("   1   0      0.00869246      0.00000000\n   1   1      0.00626985     -0.00531020\n")
            self.assertIsNone(read_gauss_coefficients(bare)["radius_km"])
            with self.assertRaises(ValueError):
                predict_gauss_field(np.array([[1800.0, 0, 0]]), read_gauss_coefficients(bare))

    def test_dipole_coefficients_degree_one_of_a_centred_dipole(self):
        # a dipole at (almost) the centre: only degree 1, g10 = mu0/(4 pi) m_z / a^3 etc.
        moment = np.array([[2.0e15, -1.0e15, 3.0e15]])
        c = dipole_gauss_coefficients(np.array([[1e-9, 2e-9, 3e-9]]), moment, 3, radius_km=A)
        np.testing.assert_allclose([c["g"][1, 0], c["g"][1, 1], c["h"][1, 1]], 1e-7 * moment[0, [2, 0, 1]] / A ** 3,
                                   rtol=1e-9)
        self.assertLess(np.abs(c["g"][2:]).max() + np.abs(c["h"][2:]).max(), 1e-10 * np.abs(c["g"][1]).max())   # offset ~2e-12 a

    def test_dipole_coefficients_reproduce_the_dipole_kernel(self):
        rng = np.random.default_rng(7)
        lat, lon = rng.uniform(-30, 30, 12), rng.uniform(0, 360, 12)
        sources = spherical_to_cartesian(lat, lon, A - rng.uniform(5, 60, 12))
        moments = rng.normal(size=(12, 3)) * 1e12
        coefficients = dipole_gauss_coefficients(sources, moments, 120, radius_km=A)
        # far enough that (|r0| / r)^120 < 1e-9: the truncated series equals the point-dipole field
        xyz = spherical_to_cartesian(rng.uniform(-60, 60, 25), rng.uniform(0, 360, 25), 2.3 * A)
        direct = predict_dipole_grid_field(xyz, {"source_xyz_km": sources, "moments": moments})["xyz_nt"]
        np.testing.assert_allclose(predict_gauss_field(xyz, coefficients)["xyz_nt"], direct,
                                   rtol=1e-8, atol=1e-10 * np.abs(direct).max())
        # closer in, the error falls with degree
        near = spherical_to_cartesian(lat[:5] + 0.3, lon[:5] - 0.2, A + 40)
        exact = predict_dipole_grid_field(near, {"source_xyz_km": sources, "moments": moments})["xyz_nt"]
        errors = [np.abs(predict_gauss_field(near, dipole_gauss_coefficients(sources, moments, n))["xyz_nt"] - exact).max()
                  for n in (100, 200, 400)]
        self.assertTrue(errors[0] > errors[1] > errors[2], errors)
        self.assertLess(errors[2], 1e-3 * np.abs(exact).max())

    def test_degree_weights(self):
        coefficients = random_coefficients(30, seed=11)
        lat, lon = np.meshgrid(np.linspace(2, 12, 6), np.linspace(297, 307, 5), indexing="ij")
        terms = gauss_angular_terms(coefficients, lat, lon)
        plain = gauss_field_from_terms(terms, 1760.0, reference_radius_km=A)
        np.testing.assert_allclose(gauss_field_from_terms(terms, 1760.0, reference_radius_km=A, weights=np.ones(31)), plain,
                                   rtol=1e-14)
        cut = (np.arange(31) <= 12).astype(float)
        np.testing.assert_allclose(gauss_field_from_terms(terms, 1760.0, reference_radius_km=A, weights=cut),
                                   gauss_field_from_terms(terms, 1760.0, reference_radius_km=A, nmax=12), rtol=1e-14)
        with self.assertRaises(ValueError):
            gauss_field_from_terms(terms, 1760.0, reference_radius_km=A, weights=np.ones(30))

    def test_deeper_dipoles_are_a_degree_taper(self):
        # moving every source radially from r_s to r_s' multiplies g_nm, h_nm by (r_s'/r_s)^(n-1) exactly
        rng = np.random.default_rng(3)
        lat, lon = rng.uniform(-20, 20, 8), rng.uniform(0, 360, 8)
        r_s, r_deep = A - 5.0, A - 15.0
        moments = rng.normal(size=(8, 3)) * 1e12
        shallow = dipole_gauss_coefficients(spherical_to_cartesian(lat, lon, r_s), moments, 150, radius_km=A)
        deep = dipole_gauss_coefficients(spherical_to_cartesian(lat, lon, r_deep), moments, 150, radius_km=A)
        w = (r_deep / r_s) ** (np.arange(151) - 1.0)
        np.testing.assert_allclose(deep["g"], shallow["g"] * w[:, None], rtol=1e-10, atol=1e-14 * np.abs(shallow["g"]).max())
        np.testing.assert_allclose(deep["h"], shallow["h"] * w[:, None], rtol=1e-10, atol=1e-14 * np.abs(shallow["h"]).max())
        xyz = spherical_to_cartesian(rng.uniform(-40, 40, 10), rng.uniform(0, 360, 10), 2.5 * A)
        np.testing.assert_allclose(predict_gauss_field(xyz, shallow, weights=w)["xyz_nt"], predict_gauss_field(xyz, deep)["xyz_nt"],
                                   rtol=1e-9)

    def test_poles_are_rejected(self):
        with self.assertRaises(ValueError):
            predict_gauss_field(np.array([[0, 0, 1800.0]]), random_coefficients(3))


if __name__ == "__main__":
    unittest.main()
