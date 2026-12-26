"""Geometry and moment conservation in the Osborne finite-strike example."""
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

path = Path(__file__).resolve().parents[1] / "examples" / "osborne" / "osborne.py"
spec = importlib.util.spec_from_file_location("osborne", path)
osborne = importlib.util.module_from_spec(spec)
spec.loader.exec_module(osborne)


class OsborneTests(unittest.TestCase):
    def test_background_control_matches_saved_splits(self):
        samples = pd.read_csv(osborne.HERE / "samples.csv")
        expected = pd.read_csv(osborne.HERE / "results/control.csv")
        actual = osborne.background_control(samples)
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-10)

    def test_strike_weights(self):
        for w in (0, .2, .4, .6, .75):
            for refinement in (1, 2):
                cells = list(osborne.strike_intervals(w, refinement))
                y, dy, weight = np.asarray(cells).T
                np.testing.assert_allclose(y[:-1] + dy[:-1]/2, y[1:] - dy[1:]/2, atol=1e-14)
                np.testing.assert_allclose(weight, weight[::-1])
                self.assertAlmostEqual(dy.sum(), 1 + w)
                self.assertAlmostEqual(dy @ weight, 1)
                self.assertAlmostEqual((dy * y) @ weight, 0)
                for center, value in zip(y, weight):
                    lengths = np.array([1-w, 1, 1+w])
                    self.assertAlmostEqual(value, np.mean(2*abs(center) < lengths))

    def test_invalid_geometry(self):
        for args in [(-.1, 1), (1, 1), (.2, 0), (.6, 1.5)]:
            with self.assertRaises(ValueError):
                list(osborne.strike_intervals(*args))

    def test_reference_discretization(self):
        sec = pd.read_csv(osborne.HERE / "section.csv")
        models = json.loads((osborne.HERE / "models.json").read_text())
        for label, expected in [("benchmark", 4248), ("w4_r0", 4956), ("w6_r10", 5664)]:
            m = models[label]
            blocks = list(osborne.bodies(sec, m["parameters"], m["width"]))
            self.assertEqual(len(blocks), expected)
            self.assertTrue(all(b["thickness_km"] > 0 for b in blocks))


if __name__ == "__main__":
    unittest.main()
