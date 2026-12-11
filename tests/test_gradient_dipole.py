"""Kernel physics, normal-equation algebra, CV bookkeeping and synthetic recovery."""
import ctypes
import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from gravmagpy import build_fortran, spherical_to_cartesian
from gravmagpy.forward import load_dipole_backend
from gravmagpy.gradient_dipole import (MOMENT_UNIT_AM2, TEST_FOLD, NormalEquations, crosstrack_operator, dipole_kernel,
                                       local_dipole_kernel,
                                       prepare_multialtitude_data, sphere_dipole_grid, search_weights,
                                       fit_multialtitude_dipoles, predict_dipole_grid_field, save_multialtitude_fit,
                                       surface_maps)
from gravmagpy.ravat import spherical_basis

RADIUS = 1737.4


def synthetic_passes(true_grid, true_moments, *, altitudes, library, noise=0.05, offsets=0.3, seed=1,
                     lon_range=(300.6, 303.4), lat_range=(4.6, 9.4), passes_per_altitude=8):
    """Meridional 1 s passes at fixed altitudes with noise and per-pass constant offsets."""
    rng = np.random.default_rng(seed)
    rows, xyz_all, field_all = [], [], []
    pass_id, t0 = 0, 0
    for altitude in altitudes:
        for lon in np.linspace(*lon_range, passes_per_altitude):
            lat = np.arange(lat_range[0], lat_range[1], 0.03)
            xyz = spherical_to_cartesian(lat, np.full_like(lat, lon), RADIUS + altitude)
            field = np.einsum("ncp,p->nc", dipole_kernel(xyz, true_grid["source_xyz_km"], library=library),
                              true_moments.ravel() / MOMENT_UNIT_AM2)
            field += rng.normal(0, noise, field.shape) + rng.normal(0, offsets, 3)
            seconds = t0 + np.arange(len(lat))
            rows.append(pd.DataFrame({"tt2000_ns": (seconds * 1e9).astype(np.int64), "pass_id": pass_id,
                                      "brms_nt": 0.1}))
            xyz_all.append(xyz)
            field_all.append(field)
            pass_id += 1
            t0 += 7000
    table = pd.concat(rows, ignore_index=True)
    return {"xyz_km": np.vstack(xyz_all), "field_nt": np.vstack(field_all), "sigma_nt": 1.0,
            "radius_km": RADIUS, "table": table, "track_ids": table["pass_id"].to_numpy()}


class GradientDipoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = build_fortran("orbital")
        cls.true_grid = sphere_dipole_grid((301.5, 6.0, 302.5, 8.0), spacing_km=12, depth_km=8)
        rng = np.random.default_rng(3)
        cls.true_moments = rng.normal(0, 2e12, (len(cls.true_grid["source_xyz_km"]), 3))

    def test_kernel_matches_potential_gradient_and_existing_dipole_field(self):
        xyz = np.array([[1760., 10., 20.], [1750., -30., 4.]])
        sources = np.array([[1720., 0., 0.], [1710., -15., 10.]])
        moments = np.array([[1e12, -2e12, 3e12], [-5e11, 1e12, 2e12]])
        kernel = dipole_kernel(xyz, sources, library=self.library)
        actual = np.einsum("ncp,p->nc", kernel, moments.ravel() / MOMENT_UNIT_AM2)

        def potential(points):  # nT km for B in nT with positions in km: B = -grad V
            d = (points[:, None, :] - sources[None]) * 1000
            r = np.linalg.norm(d, axis=2)
            return 100 * np.sum(np.einsum("nsi,si->ns", d, moments) / r**3, axis=1)
        expected = np.empty_like(actual)
        for j in range(3):
            step = np.eye(3)[j] * 1e-4
            expected[:, j] = -(potential(xyz + step) - potential(xyz - step)) / (2e-4 * 1000)
        np.testing.assert_allclose(actual, expected, rtol=1e-6)
        backend = load_dipole_backend(self.library)
        field = np.zeros_like(xyz)
        status = ctypes.c_int()
        backend.dipole_field(len(xyz), len(sources), np.ascontiguousarray(xyz), np.ascontiguousarray(sources),
                             np.ascontiguousarray(moments), field, ctypes.byref(status))
        np.testing.assert_allclose(actual, field, rtol=1e-12)
        with self.assertRaises(ValueError):
            dipole_kernel(sources, sources, library=self.library)

    def test_grid_geometry(self):
        grid = sphere_dipole_grid((300, 4, 305, 10), spacing_km=10, depth_km=5)
        radii = np.linalg.norm(grid["source_xyz_km"], axis=1)
        np.testing.assert_allclose(radii, RADIUS - 5)
        np.testing.assert_allclose(np.linalg.norm(grid["surface_xyz_km"], axis=1), RADIUS)
        self.assertAlmostEqual(grid["area_weights"].sum(), 1.0)
        rows = grid["table"].groupby("lat_deg").size()
        self.assertTrue(18 <= len(rows) <= 20)  # 6 deg at 10 km spacing

    def observations(self, altitudes=(18, 35, 90)):
        return synthetic_passes(self.true_grid, self.true_moments, altitudes=altitudes, library=self.library)

    def test_normal_equations_match_dense_least_squares_and_fold_subtraction(self):
        obs = self.observations()
        data = prepare_multialtitude_data(obs, band_edges_km=(0, 25, 60, 120), n_folds=3, lag_s=5,
                                          external_field="none")
        grid = sphere_dipole_grid((301, 5.5, 303, 8.5), spacing_km=25, depth_km=5)
        system = NormalEquations(data, grid, library=self.library, chunk_samples=200)
        weights = {"band": np.array([1.0, 0.5, 2.0]), "type": np.array([0.3, 1.0]),
                   "component": np.array([1.0, 2.0, 0.5]), "alpha_l2": 0.05, "alpha_crosstrack": 0.3}
        for fold in (None, 1):
            matrix, rhs = system.assemble(weights, fold)
            model = system.solve_l2(system.with_constraints(matrix, weights), rhs, weights["alpha_l2"])
            kernel = local_dipole_kernel(data["xyz_km"], grid["source_xyz_km"], library=self.library)
            left, right = data["pairs"].T
            blocks, targets = [], []
            train_sample = np.ones(len(kernel), bool) if fold is None else data["sample_fold"] != fold
            train_pair = np.ones(len(left), bool) if fold is None else data["pair_fold"] != fold
            # row counts always come from all data (see group_weights)
            for kind, rows, obs_values, band, train, var in (
                    (0, kernel, data["vector_nt"], data["band"], train_sample, data["variance_nt2"]),
                    (1, kernel[right] - kernel[left], data["difference_nt"], data["pair_band"], train_pair,
                     data["difference_variance_nt2"])):
                for b in range(3):
                    for c in range(3):
                        count = np.sum(band == b)
                        selected = (band == b) & train
                        w = weights["band"][b] * weights["type"][kind] * weights["component"][c] / count
                        scale = np.sqrt(w / var[selected, c])
                        blocks.append(rows[selected, c] * scale[:, None])
                        targets.append(obs_values[selected, c] * scale)
            surface = weights["alpha_l2"] * np.sqrt(grid["area_weights"])[:, None] * system.radial
            crosstrack = weights["alpha_crosstrack"] * np.sqrt(system.crosstrack_weights)[:, None] * system.crosstrack_rows
            dense = np.linalg.lstsq(np.vstack(blocks + [surface, crosstrack]),
                                    np.concatenate(targets + [np.zeros(len(surface) + len(crosstrack))]), rcond=None)[0]
            np.testing.assert_allclose(model, dense, rtol=1e-6, atol=1e-8 * np.abs(dense).max())

    def test_low_rank_folds_equal_stored_fold_matrices(self):
        obs = self.observations()
        rng = np.random.default_rng(4)
        data = prepare_multialtitude_data(obs, band_edges_km=(0, 25, 60, 120), n_folds=3, lag_s=5,
                                          quality=rng.uniform(0, 1, len(obs["xyz_km"])), quality_classes=2,
                                          test_fraction=0.25, seed=2)
        grid = sphere_dipole_grid((301, 5.5, 303, 8.5), spacing_km=25, depth_km=5)
        dense = NormalEquations(data, grid, library=self.library, chunk_samples=200)
        low = NormalEquations(data, grid, library=self.library, chunk_samples=200, low_rank_folds=True)
        self.assertTrue(all(entry[0].ndim == 2 and entry[0].shape[1] == dense.nparam for entry in low.folds.values()))
        weights = {"band": np.array([1.0, 0.5, 2.0]), "type": np.array([0.3, 1.0]),
                   "component": np.array([1.0, 2.0, 0.5]), "alpha_l2": 0.05, "alpha_crosstrack": 0.3,
                   "quality": np.array([1.0, 0.2])}
        for fold in (None, 0, 2):
            a, ra = dense.assemble(weights, fold)
            b, rb = low.assemble(weights, fold)
            np.testing.assert_allclose(b, a, rtol=0, atol=1e-12 * np.abs(a).max())
            np.testing.assert_allclose(rb, ra, rtol=0, atol=1e-12 * np.abs(ra).max())
        first, second = dense.evaluate(weights), low.evaluate(weights)
        for key in first:
            np.testing.assert_allclose(second[key], first[key], rtol=1e-9)

    def test_external_projection_equals_joint_nuisance_fit_and_cost_ignores_imf(self):
        obs = self.observations()
        grid = sphere_dipole_grid((301, 5.5, 303, 8.5), spacing_km=25, depth_km=5)
        weights = {"band": np.array([1.0, 0.5, 2.0]), "type": np.array([1.0, 0.0]),
                   "component": np.ones(3), "alpha_l2": 0.05}
        self.assertEqual(prepare_multialtitude_data(obs, band_edges_km=(0, 25, 60, 120), n_folds=3)["external_field"],
                         "linear")
        for mode in ("uniform", "linear"):
            with self.subTest(mode=mode):
                data = prepare_multialtitude_data(obs, band_edges_km=(0, 25, 60, 120), n_folds=3, external_field=mode)
                system = NormalEquations(data, grid, library=self.library, chunk_samples=200)
                matrix, rhs = system.assemble(weights)
                model = system.solve_l2(matrix, rhs, weights["alpha_l2"])
                # explicit joint fit: dipoles plus a uniform planet-fixed field (and drift) per pass
                kernel = local_dipole_kernel(data["xyz_km"], grid["source_xyz_km"], library=self.library)
                basis = spherical_basis(data["xyz_km"])
                passes = np.unique(data["pass_id"])
                q = 3 if mode == "uniform" else 6
                nuisance = np.zeros((len(kernel), 3, q * len(passes)))
                for k, pass_id in enumerate(passes):
                    rows = data["pass_id"] == pass_id
                    block = [basis[rows]]
                    if mode == "linear":
                        tau = data["seconds"][rows] - data["seconds"][rows].mean()
                        block.append(basis[rows] * tau[:, None, None])
                    nuisance[rows, :, q * k:q * k + q] = np.concatenate(block, axis=2)
                design = np.concatenate((kernel, nuisance), axis=2)
                row_weight = np.sqrt(weights["band"][data["band"]] / np.bincount(data["band"])[data["band"]])
                rows = (design * row_weight[:, None, None]).reshape(-1, design.shape[2])
                target = (data["vector_nt"] * row_weight[:, None]).ravel()
                penalty = np.zeros((len(system.radial), design.shape[2]))
                penalty[:, :kernel.shape[2]] = weights["alpha_l2"] * np.sqrt(grid["area_weights"])[:, None] * system.radial
                joint = np.linalg.lstsq(np.vstack((rows, penalty)), np.r_[target, np.zeros(len(penalty))], rcond=None)[0]
                np.testing.assert_allclose(model, joint[:kernel.shape[2]], rtol=1e-6, atol=1e-8 * np.abs(joint).max())
                # adding arbitrary uniform fields per pass (IMF) leaves the fit and CV cost unchanged
                rng = np.random.default_rng(4)
                offsets = rng.normal(0, 5, (obs["table"]["pass_id"].max() + 1, 3))
                shifted = dict(obs, field_nt=obs["field_nt"] + offsets[obs["table"]["pass_id"].to_numpy()])
                other = NormalEquations(prepare_multialtitude_data(shifted, band_edges_km=(0, 25, 60, 120), n_folds=3,
                                                                   external_field=mode),
                                        grid, library=self.library, chunk_samples=200)
                first, second = system.evaluate(weights), other.evaluate(weights)
                self.assertAlmostEqual(first["vector_rmse_nt"], second["vector_rmse_nt"], places=8)

    def test_crosstrack_operator_and_penalty_reduce_east_west_roughness(self):
        grid = sphere_dipole_grid((301, 5.5, 303, 8.5), spacing_km=20, depth_km=5)
        rows, weights = crosstrack_operator(grid, library=self.library)
        self.assertAlmostEqual(weights.sum(), 1.0)
        # explicit check on one latitude row: field difference of east-west neighbours over distance
        table = grid["table"]
        first = np.flatnonzero(table.lat_deg == table.lat_deg.iloc[0])[:2]
        model = np.random.default_rng(5).normal(size=3 * len(table))
        points = spherical_to_cartesian(table.lat_deg.iloc[first], table.lon_deg.iloc[first], RADIUS)
        field = np.einsum("ncp,p->nc", local_dipole_kernel(points, grid["source_xyz_km"], library=self.library), model)
        distance = np.deg2rad(table.lon_deg.iloc[first[1]] - table.lon_deg.iloc[first[0]]) * RADIUS * np.cos(
            np.deg2rad(table.lat_deg.iloc[0]))
        np.testing.assert_allclose(rows[:3] @ model, (field[1] - field[0]) / distance, rtol=1e-10)
        # stronger cross-track damping lowers the model's east-west roughness
        obs = self.observations()
        data = prepare_multialtitude_data(obs, band_edges_km=(0, 25, 60, 120), n_folds=3)
        system = NormalEquations(data, grid, library=self.library, chunk_samples=200)
        roughness = []
        for alpha in (0.0, 1.0, 30.0):
            weights = {"band": np.ones(3), "type": np.array([0.01, 1.0]), "component": np.ones(3),
                       "alpha_l2": 1e-3, "alpha_crosstrack": alpha}
            matrix, rhs = system.assemble(weights)
            model = system.solve_l2(system.with_constraints(matrix, weights), rhs, weights["alpha_l2"])
            roughness.append(model @ system.crosstrack @ model)
        self.assertGreater(roughness[0], roughness[1])
        self.assertGreater(roughness[1], roughness[2])

    def test_untouched_test_passes_and_curvature_operator_and_fixed_search(self):
        obs = self.observations()
        data = prepare_multialtitude_data(obs, band_edges_km=(0, 25, 60, 120), n_folds=3, test_fraction=0.25, seed=1)
        test_passes = np.unique(data["pass_id"][data["sample_fold"] == TEST_FOLD])
        self.assertEqual(len(test_passes), data["n_test_passes"])
        self.assertGreater(len(test_passes), 0)
        grid = sphere_dipole_grid((301, 5.5, 303, 8.5), spacing_km=25, depth_km=5)
        system = NormalEquations(data, grid, library=self.library, chunk_samples=200)
        remap = lambda folds: np.where(folds == TEST_FOLD, 0, folds)  # noqa: E731 - test rows into fold 0
        reference = NormalEquations(dict(data, sample_fold=remap(data["sample_fold"]), pair_fold=remap(data["pair_fold"])),
                                    grid, library=self.library, chunk_samples=200)
        # training totals exclude every test row; folds never contain them
        test_rows = sum(entry[3] for key, entry in reference.folds.items() if key[0] == 0) - sum(
            entry[3] for key, entry in system.folds.items() if key[0] == 0)
        self.assertEqual(sum(e[3] for e in reference.total.values()) - sum(e[3] for e in system.total.values()),
                         test_rows)
        weights = {"band": np.ones(3), "type": np.array([0.1, 1.0]), "component": np.ones(3), "alpha_l2": 1e-3,
                   "alpha_crosstrack": 0.1}
        matrix, rhs = system.assemble(weights)
        model = system.solve_l2(system.with_constraints(matrix, weights), rhs, weights["alpha_l2"])
        self.assertTrue(np.isfinite(system.test_score(model)["vector_rmse_nt"]))
        # curvature rows equal explicit second differences and vanish for a linear east-west field
        rows, _ = crosstrack_operator(grid, order=2, library=self.library)
        table = grid["table"]
        first = np.flatnonzero(table.lat_deg == table.lat_deg.iloc[0])[:3]
        moments = np.random.default_rng(6).normal(size=3 * len(table))
        points = spherical_to_cartesian(table.lat_deg.iloc[first], table.lon_deg.iloc[first], RADIUS)
        field = np.einsum("ncp,p->nc", local_dipole_kernel(points, grid["source_xyz_km"], library=self.library), moments)
        step = np.deg2rad(table.lon_deg.iloc[first[1]] - table.lon_deg.iloc[first[0]]) * RADIUS * np.cos(
            np.deg2rad(table.lat_deg.iloc[0]))
        np.testing.assert_allclose(rows[:3] @ moments, (field[2] - 2 * field[1] + field[0]) / step**2, rtol=1e-8)
        # fixed parameters stay fixed; only the free ones vary
        search = search_weights(system, n_initial=3, n_refine=4, fixed={"log10_band1_weight": 0.5,
                                                                        "log10_vector_weight": -2.0},
                                start={"log10_alpha_l2": -3.0})
        history = search["history"]
        self.assertTrue(np.all(history["log10_band1_weight"] == 0.5))
        self.assertAlmostEqual(search["weights"]["band"][1], 10**0.5)
        self.assertAlmostEqual(history.iloc[1]["log10_alpha_l2"], -3.0)
        self.assertEqual((history.stage == "explore").sum(), 5)

    def test_spline_theta_external_field_leaves_model_unchanged(self):
        from gravmagpy.gradient_dipole import _time_splines
        obs = self.observations()
        grid = sphere_dipole_grid((301, 5.5, 303, 8.5), spacing_km=25, depth_km=5)
        weights = {"band": np.ones(3), "type": np.array([0.3, 1.0]), "component": np.ones(3), "alpha_l2": 1e-2,
                   "alpha_crosstrack": 0.05}
        rng = np.random.default_rng(8)
        shifted = dict(obs, field_nt=obs["field_nt"].copy())
        seconds = obs["table"]["tt2000_ns"].to_numpy() / 1e9
        basis = spherical_basis(obs["xyz_km"])
        for pass_id in np.unique(obs["table"]["pass_id"]):
            rows = np.flatnonzero(obs["table"]["pass_id"].to_numpy() == pass_id)
            splines = _time_splines(seconds[rows], 60.0)
            theta = splines @ rng.normal(0, 3, splines.shape[1])  # nT, along-track external variation
            shifted["field_nt"][rows] += basis[rows, 1, :] * theta[:, None]
        models = {}
        for name, observations in (("clean", obs), ("with external theta", shifted)):
            for mode in ("linear", "spline_theta"):
                data = prepare_multialtitude_data(observations, band_edges_km=(0, 25, 60, 120), n_folds=3,
                                                  external_field=mode, external_knot_s=60.0)
                self.assertEqual(data["score_external"], "linear")
                system = NormalEquations(data, grid, library=self.library, chunk_samples=200)
                matrix, rhs = system.assemble(weights)
                models[(name, mode)] = system.solve_l2(system.with_constraints(matrix, weights), rhs, weights["alpha_l2"])
        scale = np.abs(models[("clean", "spline_theta")]).max()
        np.testing.assert_allclose(models[("with external theta", "spline_theta")], models[("clean", "spline_theta")],
                                   atol=1e-7 * scale)
        change_linear = np.abs(models[("with external theta", "linear")] - models[("clean", "linear")]).max()
        self.assertGreater(change_linear, 1e-3 * scale)

    def test_quality_classes_and_stratified_split(self):
        obs = self.observations()
        rng = np.random.default_rng(9)
        metric = rng.uniform(0, 1, len(obs["xyz_km"]))
        per_pass = rng.uniform(0, 10, obs["table"]["pass_id"].max() + 1)
        strat = per_pass[obs["table"]["pass_id"].to_numpy()]
        # external_field="none": with a per-pass projection, masking rows would also change the projection
        data = prepare_multialtitude_data(obs, band_edges_km=(0, 25, 60, 120), n_folds=3, quality=metric,
                                          quality_classes=2, stratify=strat, test_fraction=0.25, seed=3,
                                          external_field="none")
        for b in np.unique(data["band"]):
            counts = np.bincount(data["quality_class"][data["band"] == b], minlength=2)
            self.assertLessEqual(abs(counts[0] - counts[1]), 2)
        left, right = data["pairs"].T
        np.testing.assert_array_equal(data["pair_quality_class"],
                                      np.maximum(data["quality_class"][left], data["quality_class"][right]))
        # one test pass per block of passes sorted by the stratification value
        candidates = np.unique(data["pass_id"][(data["sample_fold"] >= 0) | (data["sample_fold"] == TEST_FOLD)])
        ordered = candidates[np.argsort(per_pass[candidates], kind="stable")]
        test = set(np.unique(data["pass_id"][data["sample_fold"] == TEST_FOLD]))
        for block in np.array_split(ordered, data["n_test_passes"]):
            self.assertEqual(len(test & set(block)), 1)
        # a near-zero class weight equals dropping that class from the vector and gradient rows
        grid = sphere_dipole_grid((301, 5.5, 303, 8.5), spacing_km=25, depth_km=5)
        system = NormalEquations(data, grid, library=self.library, chunk_samples=200)
        weights = {"band": np.ones(3), "type": np.array([0.2, 1.0]), "component": np.ones(3), "alpha_l2": 1e-2,
                   "alpha_crosstrack": 0.0, "quality": np.array([1.0, 1e-12])}
        matrix, rhs = system.assemble(weights)
        model = system.solve_l2(matrix, rhs, weights["alpha_l2"])
        keep_v = np.repeat((data["quality_class"] == 0)[:, None], 3, axis=1)
        keep_p = np.repeat((data["pair_quality_class"] == 0)[:, None], 3, axis=1)
        reduced = NormalEquations(data, grid, library=self.library, chunk_samples=200, vector_mask=keep_v,
                                  pair_mask=keep_p)
        matrix_r, rhs_r = reduced.assemble(dict(weights, quality=np.array([1.0, 1.0])))
        np.testing.assert_allclose(model, reduced.solve_l2(matrix_r, rhs_r, weights["alpha_l2"]), rtol=1e-5,
                                   atol=1e-8 * np.abs(model).max())

    def test_pass_quality_flags_nonlinear_external_variation(self):
        from gravmagpy.gradient_dipole import pass_quality
        obs = self.observations()
        shifted = dict(obs, field_nt=obs["field_nt"].copy())
        passes = obs["table"]["pass_id"].to_numpy()
        rows = np.flatnonzero(passes == 3)  # a low-altitude pass
        t = np.linspace(0, 1, len(rows))
        basis = spherical_basis(obs["xyz_km"][rows])
        shifted["field_nt"][rows] += basis[:, 1, :] * (4 * np.sin(3 * np.pi * t))[:, None]  # nonlinear in time
        data = prepare_multialtitude_data(shifted, band_edges_km=(0, 25, 60, 120), n_folds=3)
        truth = np.einsum("ncp,p->nc", local_dipole_kernel(data["xyz_km"], self.true_grid["source_xyz_km"],
                                                           library=self.library),
                          self.true_moments.ravel() / MOMENT_UNIT_AM2)
        quality = pass_quality(data, truth)
        self.assertEqual(set(quality.loc[quality.flagged, "pass_id"]), {3})
        self.assertGreater(quality.set_index("pass_id").loc[3, "nonlinear_Btheta_nt"], 1.0)

    def test_fold_override_and_score_mask_keep_an_earlier_split(self):
        obs = self.observations()
        first = prepare_multialtitude_data(obs, band_edges_km=(0, 25, 60, 120), n_folds=3, test_fraction=0.25, seed=5)
        # map the earlier per-sample folds back to input order through tt2000 and add an unassigned pass
        fold_by_time = dict(zip(first["table"]["tt2000_ns"], first["sample_fold"]))
        times = obs["table"]["tt2000_ns"].to_numpy()
        override = np.array([fold_by_time.get(t, np.nan) for t in times], float)
        override[obs["table"]["pass_id"].to_numpy() == 0] = np.nan  # pass 0 becomes training only
        scored = obs["table"]["pass_id"].to_numpy() != 1              # pass 1 is never scored
        second = prepare_multialtitude_data(obs, band_edges_km=(0, 25, 60, 120), n_folds=3, fold_override=override,
                                            score_mask=scored)
        expected = np.where(second["pass_id"] == 0, -1,
                            np.array([fold_by_time[t] for t in second["table"]["tt2000_ns"]]))
        np.testing.assert_array_equal(second["sample_fold"], expected)
        self.assertEqual(second["n_test_passes"], len(np.unique(first["pass_id"][first["sample_fold"] == TEST_FOLD])))
        self.assertFalse(second["evaluate"][second["pass_id"] == 1].any())
        self.assertFalse(second["evaluate"][second["pass_id"] == 0].any())

    def test_holdout_passes_are_whole_and_lowest_band(self):
        obs = self.observations()
        data = prepare_multialtitude_data(obs, band_edges_km=(0, 25, 60, 120), n_folds=4, seed=2)
        scored = np.unique(data["pass_id"][data["evaluate"]])
        self.assertTrue(np.all(data["altitude_km"][data["evaluate"]] < 25))
        for pass_id in scored:
            folds = np.unique(data["sample_fold"][data["pass_id"] == pass_id])
            self.assertEqual(len(folds), 1)
        self.assertEqual(set(data["sample_fold"][data["band"] > 0]), {-1})
        pairs = data["pairs"]
        np.testing.assert_array_equal(data["pass_id"][pairs[:, 0]], data["pass_id"][pairs[:, 1]])
        np.testing.assert_allclose(data["seconds"][pairs[:, 1]] - data["seconds"][pairs[:, 0]], 5)

    def test_weight_search_and_end_to_end_recovery(self):
        obs = self.observations()
        solution = fit_multialtitude_dipoles(
            obs, bounds=(300.5, 4.5, 303.5, 9.5), spacing_km=14, depth_km=6, band_edges_km=(0, 25, 60, 120),
            n_folds=4, n_initial=8, n_refine=12, alpha_l1_grid=(0.0, 1.0), library=self.library)
        history = solution["search"]["history"]
        neutral = history.iloc[0]["cost_nt"]
        self.assertLessEqual(history["cost_nt"].min(), neutral)
        signal = np.sqrt(np.mean(solution["data"]["vector_nt"][solution["data"]["band"] == 0]**2))
        best = solution["search"]["best"]["vector_rmse_nt"]
        self.assertLess(best, 0.25 * signal)
        metrics = solution["band_metrics"].query("data == 'vector'")
        # field strength grows toward low altitude in both observation and model
        by_band = metrics.groupby("band")[["observed_rms_nt", "predicted_rms_nt"]].mean()
        self.assertTrue(by_band["observed_rms_nt"].is_monotonic_decreasing)
        self.assertTrue(by_band["predicted_rms_nt"].is_monotonic_decreasing)
        with tempfile.TemporaryDirectory() as directory:
            maps = surface_maps(solution, altitudes_km=(0.0, 18.0), shape=(9, 11), library=self.library)
            summary = save_multialtitude_fit(solution, directory, maps=maps)
            self.assertEqual(summary["n_parameters"], 3 * len(solution["grid"]["source_xyz_km"]))
            with np.load(Path(directory) / "solution.npz") as saved:
                xyz = spherical_to_cartesian([7.0], [302.0], RADIUS + 18)
                again = predict_dipole_grid_field(xyz, saved, library=self.library)
            direct = predict_dipole_grid_field(xyz, solution, library=self.library)
            np.testing.assert_allclose(again["rtp_nt"], direct["rtp_nt"])
            self.assertTrue((Path(directory) / "search_history.csv").exists())


if __name__ == "__main__":
    unittest.main()
