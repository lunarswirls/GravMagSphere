"""Regression tests for the radial kernel, bounds, and coupled density penalty."""

import unittest
import numpy as np
from scipy.optimize import lsq_linear

from gravmagpy import (equivalent_source_grid, fit_density, gravity_kernel, predict_gravity,
                       run_sphere_model, sphere_model, spherical_to_cartesian)


class GravityTests(unittest.TestCase):
    def test_signed_field_and_order(self):
        edges = ([3., 3.2, 3.5], [179.6, 179.85, 180.1], [1., 3., 7.])
        rho = np.arange(8).reshape(2, 2, 2)*120.-480.
        sources = equivalent_source_grid(*edges, density_kg_m3=rho)
        lat, lon = [3., 3.25], [-180.2, -179.9]
        model = sphere_model(sources, latitude_deg=lat, longitude_deg=lon, altitude_km=25.)
        q = dict(latitude_order=10, longitude_order=10, radial_order=10)
        values = run_sphere_model(model, solver="gauss_legendre", solver_options=q)["field"]
        xyz = spherical_to_cartesian(*np.meshgrid(lat, lon, indexing="ij"), 1762.4).reshape(-1, 3)
        kernel = gravity_kernel(xyz, *edges, quadrature_order=10)
        self.assertEqual(kernel.shape, (4, 2, 2, 2))
        ref = -(xyz*values.reshape(-1, 3)).sum(axis=1)/1762.4
        np.testing.assert_allclose(predict_gravity(kernel, rho), ref, rtol=2e-8, atol=1e-10)
        self.assertTrue(np.all(predict_gravity(kernel, -100.) < 0))

    def test_station_on_cell_face_edge_and_corner(self):
        # A face-center station becomes a corner after the grid is subdivided.
        r = 6371.
        xyz = spherical_to_cartesian([0., 0., .0002], [0., .0002, .0002], r)
        def response(e, order):
            g = gravity_kernel(xyz, e, e, [0., .04], radius_km=r, quadrature_order=order)
            return predict_gravity(g, 1000.)
        e = [-.0002, .0002]
        whole = response(e, 14)
        split = response([-.0002, 0., .0002], 14)
        self.assertTrue(whole[0] > whole[1] > whole[2] > 0)
        np.testing.assert_allclose(whole, split, atol=2e-9)
        np.testing.assert_allclose(response(e, 8), whole, rtol=1e-5)

    def test_bounds_and_weighted_differences(self):
        rng = np.random.default_rng(42)
        shape = (2, 2, 3)
        g = rng.uniform(0., .005, (9, *shape))
        sigma = np.linspace(.1, .6, 9)
        w = np.array([1., .4])[:, None, None]
        reference = rng.uniform(-20., 20., shape)
        obs = rng.normal(0., 2., len(g))
        lengths = [2., .7, .3]
        reg = .012
        # Independently stack each finite-difference operator for a small dense solve.
        basis = np.eye(12).reshape(*shape, 12)*w[..., None]
        ops = [basis] + [s*np.diff(basis, axis=i) for i, s in enumerate(lengths)]
        penalty = reg*np.vstack([r.reshape(-1, 12) for r in ops])
        a = np.vstack([g.reshape(len(g), -1)/sigma[:, None], penalty])
        b = np.r_[obs/sigma, penalty @ reference.ravel()]
        expected = lsq_linear(a, b, bounds=(-50., 70.), tol=1e-13)
        out = fit_density(g, obs, sigma_mgal=sigma, weights=w, reference_kg_m3=reference,
                          smoothness=lengths, regularization=reg, bounds_kg_m3=(-50., 70.),
                          tolerance=1e-11)
        self.assertTrue(out['converged'])
        np.testing.assert_allclose(out['density_kg_m3'].ravel(), expected.x, atol=1e-6)
        np.testing.assert_allclose(out['chi2']+out['penalty'], 2*expected.cost)
        np.testing.assert_allclose(out['residual_mgal'], out['predicted_mgal']-obs)

    def test_fixed_cells_zero_and_iteration_limit(self):
        g = np.eye(3).reshape(3, 1, 1, 3)
        out = fit_density(g, [-1., 5., 8.], regularization=0, bounds_kg_m3=(0, [10, 0, 9]))
        np.testing.assert_allclose(out['density_kg_m3'].ravel(), [0., 0., 8.])
        self.assertTrue(fit_density(g, np.zeros(3), regularization=0)['converged'])
        self.assertFalse(fit_density(g+.1, [1., 3., 1.], regularization=.1,
                                     max_iterations=1)['converged'])

    def test_invalid_inputs(self):
        edges = ([0., 1.], [0., 1.], [0., 5.])
        for xyz in ([[1700., 0., 0.]], [[np.nan, 0., 0.]], []):
            with self.assertRaises(ValueError):
                gravity_kernel(xyz, *edges)
        for kw in [dict(sigma_mgal=0), dict(smoothness=-1), dict(weights=np.nan),
                   dict(bounds_kg_m3=(2., 1.)), dict(tolerance=0), dict(regularization=-1)]:
            with self.assertRaises(ValueError):
                fit_density(np.ones((2, 1, 1, 1)), [1., 2.], **{'regularization': .1, **kw})

    def test_dike_prediction_on_intervening_lines(self):
        # Exercise the public API at the published mesh size without using the
        # input outline as a mask. Damping is fixed at the training discrepancy fit.
        import importlib.util
        from pathlib import Path
        path = Path(__file__).resolve().parents[1]/'examples'/'gravity_dike.py'
        spec = importlib.util.spec_from_file_location('dike', path)
        example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(example)
        truth, clean, data, sigma = example.synthetic(20261225)
        g = example.sensitivities(6)
        self.assertEqual(g.shape, (441, 10, 20, 20))
        self.assertLess(example.rms(predict_gravity(g, truth)-clean), 3e-5)
        train = example.NORTH.ravel() % 100 == 0
        w = 41.8/(np.arange(10)*50+41.8)
        out = fit_density(g[train], data[train], sigma_mgal=sigma[train], weights=w[:, None, None],
                          smoothness=np.sqrt(.8), regularization=.013156507723, tolerance=1e-8)
        self.assertTrue(out['converged'])
        self.assertTrue(np.all(out['density_kg_m3'] >= 0))
        error = predict_gravity(g[~train], out['density_kg_m3'])-data[~train]
        self.assertAlmostEqual(example.rms(error), .04613, places=4)
