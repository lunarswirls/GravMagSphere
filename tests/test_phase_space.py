"""Gabor atom frame, dual/primal equivalence, IRLS monotonicity and a synthetic CV fit."""
import unittest

import numpy as np

from gravmagpy import build_fortran
from gravmagpy.gradient_dipole import NormalEquations, prepare_multialtitude_data, sphere_dipole_grid
from gravmagpy.phase_space import (build_atoms, evaluate_atoms, fit_phase_space, scale_energy, scale_tau, solve_dual,
                                   solve_sparse, tangent_coordinates)
from gravmagpy.ravat import spherical_basis

from test_gradient_dipole import synthetic_passes


class PhaseSpaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = build_fortran("orbital")
        cls.grid = sphere_dipole_grid((300.5, 4.5, 303.5, 9.5), spacing_km=15, depth_km=5)

    def test_atoms_are_unit_norm_oriented_packets(self):
        phi, table = build_atoms(self.grid, wavelengths_km=(150.0, 60.0))
        self.assertEqual(phi.shape, (3 * len(self.grid["source_xyz_km"]), len(table)))
        np.testing.assert_allclose(np.linalg.norm(phi, axis=0), 1.0, rtol=1e-12)
        self.assertEqual(set(table.kind), {"gaussian", "cos", "sin"})
        self.assertEqual(set(table.component), {"r", "theta", "phi"})
        # a radial Gaussian atom only has radial moments and no sign changes
        index = table.index[(table.kind == "gaussian") & (table.component == "r")][0]
        moments = phi[:, index].reshape(-1, 3)
        local = np.einsum("nci,ni->nc", spherical_basis(self.grid["source_xyz_km"]), moments)
        np.testing.assert_allclose(local[:, 1:], 0, atol=1e-12)
        self.assertTrue(np.all(local[:, 0] >= -1e-15))
        # an east-oriented cosine atom oscillates east-west, not north-south
        east, north, *_ = tangent_coordinates(self.grid)
        row = table[(table.kind == "cos") & (table.orientation_deg == 0) & (table.component == "r")
                    & (table.wavelength_km == 60.0)]
        index = row.index[np.argmin(np.hypot(row.east_km, row.north_km))]
        pattern = np.einsum("nci,ni->nc", spherical_basis(self.grid["source_xyz_km"]),
                            phi[:, index].reshape(-1, 3))[:, 0]
        centre = row.loc[index]
        near = np.abs(north - centre.north_km) < 8
        line = pattern[near][np.argsort(east[near])]
        self.assertGreater(np.sum(np.diff(np.sign(line[np.abs(line) > 1e-3])) != 0), 1)

    def test_dual_solution_equals_primal(self):
        rng = np.random.default_rng(1)
        p, a = 12, 30
        half = rng.normal(size=(p, p))
        matrix = half @ half.T
        rhs = rng.normal(size=p)
        phi = rng.normal(size=(p, a))
        variances = rng.uniform(0.1, 2.0, a)
        model, c = solve_dual(matrix, rhs, phi, variances)
        primal = np.linalg.solve(phi.T @ matrix @ phi + np.diag(1 / variances), phi.T @ rhs)
        np.testing.assert_allclose(c, primal, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(model, phi @ primal, rtol=1e-8, atol=1e-10)
        tau = np.sqrt(variances)
        _, _, history = solve_sparse(matrix, rhs, phi, tau, 0.5, 0.05, initial=c, iterations=15, tolerance=0)
        self.assertTrue(np.all(np.diff(history.objective) <= 1e-9 * np.abs(history.objective).max()))

    def test_synthetic_cross_validated_fit(self):
        true_grid = sphere_dipole_grid((301.5, 6.0, 302.5, 8.0), spacing_km=12, depth_km=8)
        moments = np.random.default_rng(3).normal(0, 2e12, (len(true_grid["source_xyz_km"]), 3))
        obs = synthetic_passes(true_grid, moments, altitudes=(18, 35, 90), library=self.library)
        data = prepare_multialtitude_data(obs, band_edges_km=(0, 25, 60, 120), n_folds=3)
        system = NormalEquations(data, self.grid, library=self.library, chunk_samples=300)
        weights = {"band": np.ones(3), "type": np.array([0.01, 1.0]), "component": np.ones(3),
                   "alpha_l2": 1e-3, "alpha_crosstrack": 0.0}
        phi, table = build_atoms(self.grid, wavelengths_km=(150.0, 60.0, 35.0))
        tau = scale_tau(table, 1.0, 0.0)
        metrics = evaluate_atoms(system, weights, phi, tau)
        self.assertTrue(np.isfinite(metrics["vector_rmse_nt"]))
        result = fit_phase_space(system, weights, phi, table, tau0_grid=(0.3, 3.0), beta_grid=(0.0, 1.0),
                                 strength_factors=(1.0,), epsilon_factors=(0.3,), iterations=4)
        history = result["history"]
        self.assertEqual(len(history), 5)
        # A worse sparse candidate stays optional unless the caller explicitly requests it.
        completed = history.to_dict("records")
        completed[-1]["cost_nt"] = history.cost_nt.max() + 1
        settings = dict(tau0_grid=(0.3, 3.0), beta_grid=(0.0, 1.0), strength_factors=(1.0,),
                        epsilon_factors=(0.3,), iterations=4, completed=completed)
        normal = fit_phase_space(system, weights, phi, table, **settings)
        self.assertFalse(normal["used_sparse"])
        sparse = fit_phase_space(system, weights, phi, table, sparse_only=True, **settings)
        self.assertTrue(sparse["used_sparse"])
        self.assertFalse(sparse["sparse_history"].empty)
        np.testing.assert_allclose(sparse["model"], phi @ sparse["coefficients"], atol=1e-8)
        best = history["cost_nt"].min()
        signal = np.sqrt(np.mean(data["vector_nt"][data["band"] == 0] ** 2))
        self.assertLess(best, 0.5 * signal)
        np.testing.assert_allclose(result["model"], phi @ result["coefficients"], rtol=1e-6,
                                   atol=1e-9 * np.abs(result["model"]).max())
        summary, share = scale_energy(result["atoms"])
        self.assertTrue(0 < share <= 1)
        self.assertEqual(set(summary.index), {150.0, 60.0, 35.0})


if __name__ == "__main__":
    unittest.main()
