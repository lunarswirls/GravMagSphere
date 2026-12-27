"""Regression tests for the publication experiments, without the mission data."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data/lp9hz_gradient"))
import validate_passes as v
from gravmagpy import spherical_to_cartesian


class PublicationTests(unittest.TestCase):
    def test_outer_fold_cannot_affect_inner_scores_or_solution(self):
        # Each qualifying pass straddles the height cutoff. The last pass is
        # entirely training-only, including its pairs.
        passes = np.repeat(np.arange(11), 40)
        seconds = np.tile(np.arange(40), 11)
        h = np.where((passes == 10) | (seconds >= 32), 35, 18)
        t = pd.DataFrame(dict(pass_id=passes, tt2000_ns=(passes*100+seconds)*10**9,
                              lon_deg=1+passes/10, altitude_km=h))
        xyz = spherical_to_cartesian(1+seconds/40, t.lon_deg, h+1737.4)
        y = np.random.default_rng(42).normal(size=xyz.shape)
        fold = v.partition(t)
        np.testing.assert_array_equal(fold[::40], [0,1,2,3,4,0,1,2,3,4,-1])
        grid = v.sphere_dipole_grid((1, 1, 2, 2), spacing_km=15)

        def fit(field):
            d = v.fold_data(dict(xyz_km=xyz, field_nt=field, table=t), fold)
            system = v.NormalEquations(d, grid, component_groups=False)
            self.assertEqual(len(system.eval_vector[0][0]), 64)
            self.assertEqual(len(system.eval_gradient[0][0]), 54)
            scores = [v.select(system, (0, f))[f] for f in (1, 2, 3, 4)]
            ratio, alpha = v.CANDIDATES[np.argmin(np.mean(scores, axis=0))]
            matrix, rhs = v.equations(v.training(system, [0]), ratio)
            m = v.fit_grid(system, matrix, rhs, alpha)
            return scores, m, v.errors(system, 0, m)["mean"].sum()

        before = fit(y)
        y[fold == 0] *= 10000
        after = fit(y)
        np.testing.assert_array_equal(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertGreater(after[2], before[2]*100)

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
