"""Regression tests for the publication experiments, without the mission data."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data/lp9hz_gradient"))
import validate_passes as v
import nested_inversion as nested
from gravmagpy.gradient_dipole import NormalEquations
from gravmagpy.phase_space import solve_dual
from gravmagpy import spherical_to_cartesian


class PublicationTests(unittest.TestCase):
    def test_radial_profile_of_axial_dipole(self):
        radial = spherical_to_cartesian([v.TARGET_LAT], [v.TARGET_LON], 1.)[0]
        grid = dict(radius_km=1737.4, source_xyz_km=1732.4*radial[None, :])
        profile = v.target_profile(grid, radial, -2*radial)
        # Axial field in nT for a moment of 10^12 A m^2, distance in km.
        axial = 2e5/(profile.altitude_km + 5)**3
        np.testing.assert_allclose(profile.grid_br_nt, axial)
        np.testing.assert_allclose(profile.atoms_br_nt, -2*axial)
        np.testing.assert_allclose(profile.atoms_total_nt, 2*axial)
        np.testing.assert_allclose(profile.grid_bphi_nt, 0, atol=1e-8)

    def test_fragmented_overflight_is_one_scoring_unit(self):
        # Two short pieces qualify only when their samples are counted together.
        ids = np.repeat(np.arange(6), [15, 17, 35, 35, 35, 35])
        sec = np.arange(len(ids)) + np.choose(ids, [0, 100, 7200, 14400, 21600, 28800])
        t = pd.DataFrame(dict(pass_id=ids, tt2000_ns=sec*10**9, lon_deg=ids, altitude_km=18))
        t = t.sample(frac=1, random_state=5).reset_index(drop=True)
        fold = v.partition(t).copy()
        np.testing.assert_array_equal(fold, np.maximum(t.pass_id - 1, 0))
        xyz = spherical_to_cartesian(1+t.pass_id/40, t.lon_deg, 1755.4)
        obs = dict(xyz_km=xyz, field_nt=np.ones_like(xyz), table=t)
        d = v.fold_data(obs, fold)
        self.assertEqual(len(np.unique(d["overflight_id"])), 5)
        self.assertEqual(len(np.unique(d["pass_id"])), 6)
        left, right = d["pairs"].T
        np.testing.assert_array_equal(d["pass_id"][left], d["pass_id"][right])
        fold[t.pass_id == 0] = -1
        with self.assertRaisesRegex(ValueError, "overflight crosses folds"):
            v.fold_data(obs, fold)
        fold[t.pass_id == 0] = 2
        with self.assertRaisesRegex(ValueError, "overflight crosses folds"):
            v.fold_data(obs, fold)

    def test_outer_fold_cannot_affect_inner_scores_or_solution(self):
        # Each qualifying pass straddles the height cutoff. The last pass is
        # entirely training-only, including its pairs.
        passes = np.repeat(np.arange(11), 40)
        seconds = np.tile(np.arange(40), 11)
        h = np.where((passes == 10) | (seconds >= 32), 35, 18)
        # Split the first overflight after six samples. Its short fragment
        # must also be withheld, despite failing eligibility on its own.
        fragment = (passes == 0) & (seconds >= 6)
        segments = np.where(passes == 0, fragment.astype(int), passes + 1)
        t = pd.DataFrame(dict(pass_id=segments, tt2000_ns=(passes*7200+seconds+90*fragment)*10**9,
                              lon_deg=1+passes/10, altitude_km=h))
        xyz = spherical_to_cartesian(1+seconds/40, t.lon_deg, h+1737.4)
        y = np.random.default_rng(42).normal(size=xyz.shape)
        fold = v.partition(t)
        np.testing.assert_array_equal(fold[::40], [0,1,2,3,4,0,1,2,3,4,-1])
        grid = v.sphere_dipole_grid((1, 1, 2, 2), spacing_km=10)
        frame = nested.AtomFrame(grid)

        def fit(field):
            obs = dict(xyz_km=xyz, field_nt=field, table=t)
            d = v.fold_data(obs, fold)
            with TemporaryDirectory() as tmp, patch.object(nested.Experiment, "log"):
                dest = Path(tmp)
                exp = nested.Experiment(obs, fold, d, grid, dest)
                score = exp.scores[0]
                self.assertEqual(score.errors(None)["size"].tolist(), [32, 32])
                self.assertEqual(score.errors(None, diff=True)["size"].tolist(), [22, 27])
                for ex in [(0, f) for f in (1, 2, 3, 4)] + [(0,)]:
                    exp.pilot(ex, budget=(2, 1))
                    drift = pd.read_csv(dest / (nested.tag(ex) + "_drift.csv"))
                    self.assertEqual(set(drift.pass_id), set(segments[~np.isin(fold, ex)]))
                m, atoms, params = exp.fit((0,), frame, budget=(2, 1), iterations=2)
                record = {path.name: pd.read_csv(path).drop(columns="seconds", errors="ignore")
                          for path in dest.glob("*.csv")}
                return record, m, atoms, params, score.errors(m)["mean"].sum()

        before = fit(y)
        y[fold == 0] *= 10000
        after = fit(y)
        for key in before[0]:
            pd.testing.assert_frame_equal(before[0][key], after[0][key], check_exact=True)
        for k in (1, 2):
            np.testing.assert_array_equal(before[k], after[k])
        self.assertEqual(before[3], after[3])
        self.assertGreater(after[4], before[4]*100)

    def test_packed_equations_match_dense_historical_solver(self):
        passes = np.repeat(np.arange(6), 40)
        t = pd.DataFrame(dict(pass_id=passes, tt2000_ns=np.arange(len(passes))*10**9,
                              lon_deg=1+passes/10, altitude_km=18))
        xyz = spherical_to_cartesian(1+np.arange(len(t))%40/40, t.lon_deg, 1755.4)
        obs = dict(xyz_km=xyz, field_nt=np.random.default_rng(42).normal(size=xyz.shape), table=t)
        d = nested.training_data(obs, passes, (0,), pd.Series(range(5), index=range(1, 6)))
        grid = v.sphere_dipole_grid((1, 1, 2, 2), spacing_km=10)
        weights = dict(band=[1, 1, 1, 1], type=[.1, 1], component=[1, .7, .2], quality=[1, .5, .3],
                       alpha_l2=0.01, alpha_crosstrack=0.05)
        packed = nested.TrainingEquations(d, grid, chunk_samples=64).pack()
        dense = NormalEquations(d, grid, chunk_samples=64)
        a, b = dense.assemble(weights)
        x, y = packed.assemble(weights)
        np.testing.assert_allclose(x, a, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(y, b, rtol=1e-10, atol=1e-12)
        frame = nested.AtomFrame(grid)
        var = np.linspace(.1, 2, len(frame.table))
        np.testing.assert_allclose(frame.covariance(var), (frame.phi*var) @ frame.phi.T, atol=1e-12)
        for u, w in zip(solve_dual(a, b, frame.phi, var),
                        solve_dual(x, y, frame.phi, var, covariance_fn=frame.covariance)):
            np.testing.assert_allclose(u, w, atol=1e-9)

    def test_nested_observation_grids(self):
        results = ROOT / "diagnostics/solver_convergence/results"
        t = pd.read_csv(results / "fine_grids.csv")
        self.assertEqual(len(t), 3*7*4*5)
        self.assertTrue((t.groupby(["height_km", "case", "degree"]).side.nunique() == 5).all())
        self.assertLess(t.reference_change.max(), 1e-6)
        original = pd.read_csv(results / "errors.csv").query("mesh == 16 and sampling == 1")
        comparison = t.query("side == 7").merge(original, on=["case", "height_km", "degree"])
        self.assertEqual(len(comparison), 84)
        np.testing.assert_allclose(comparison.relative_l2_x, comparison.relative_l2_y, atol=1e-12)

    def test_repeated_timings(self):
        results = ROOT / "diagnostics/performance/results"
        for filename in ("inverse", "geometry", "forward"):
            t = pd.read_csv(results / (filename+".csv"))
            np.testing.assert_allclose(t.median_s, t[["t1_s", "t2_s", "t3_s"]].median(axis=1))
            self.assertTrue((t.peak_mib > 0).all())
        scaling = t.query("sweep == 'threads'")
        self.assertEqual(scaling.threads.tolist(), [1, 2, 4, 8, 16])
        np.testing.assert_allclose(scaling.efficiency, scaling.speedup/scaling.threads)
        np.testing.assert_allclose(scaling.speedup, scaling.median_s.iloc[0]/scaling.median_s)
