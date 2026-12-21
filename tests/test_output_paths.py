"""input-relative numeric and figure destinations across python, bash, and fortran"""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from gravmagpy import block, run_fortran, run_grid_model, run_sphere_model, sphere_model, write_model_input
from gravmagpy.utils import artifact_path, build_fortran, input_directory


class output_path_tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="gravmagpy-paths-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.case_dir = self.root / "case with spaces ' $literal"
        self.case_dir.mkdir()
        self.cwd = self.root / "unrelated working directory"
        self.cwd.mkdir()
        self.repo = Path(__file__).resolve().parents[1]
        self.model = sphere_model([block([6, 7], [-60, -59], [2, 8], magnetization_a_m=[1, 2, 3])],
                                  latitude_deg=[6, 7], longitude_deg=[-60, -59], altitude_km=40)
        self.input_path = write_model_input(self.model, self.case_dir / "small.in")

    def run_command(self, command):
        environment = dict(os.environ, MPLCONFIGDIR=os.environ.get("MPLCONFIGDIR", str(self.root / "matplotlib")),
                           PYTHONPATH=str(self.repo / "src"))
        run = subprocess.run(list(map(str, command)), cwd=self.cwd, env=environment,
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertNotIn("ERROR:", run.stdout + run.stderr)
        return run

    def make_csv(self):
        directory = self.root / "csv inputs"
        directory.mkdir(exist_ok=True)
        path = directory / "observations.csv"
        pd.DataFrame({"latitude_deg": [6, 7], "longitude_deg": [-60, -59], "altitude_km": [30, 40],
                      "bx_nt": [1, 2], "by_nt": [2, 3], "bz_nt": [3, 4]}).to_csv(path, index=False)
        return path

    def make_launchers(self):
        directory = self.root / "launchers"
        directory.mkdir()
        scripts = self.repo / "examples"
        for name in ("run_gravmag_sphere_direct_sum.sh", "run_gravmag_sphere_spectral.sh", "run_gravmag_sphere_gauss_legendre.sh",
                     "run_input_to_xyz.sh", "run_xyz_to_brtp.sh", "run_gravmag_end_to_end.sh",
                     "run_all_examples_end_to_end.sh", "run_all_examples_brtp.py", "run_dipole_grid_fit.sh"):
            shutil.copy2(scripts / name, directory / name)
        shutil.copy2(self.repo / "tests/fixtures/skip_build.sh", directory / "build_gravmag_tools.sh")
        (directory / "build_gravmag_tools.sh").chmod(0o755)
        for name, target in (("gravmag_sphere_direct_sum", "direct_sum"), ("gravmag_sphere_spectral", "spectral"),
                             ("gravmag_sphere_gauss_legendre", "gauss_legendre"),
                             ("gravmag_xyz_to_brtp", "xyz_to_brtp"),
                             ("gravmag_sphere_dipole_grid_fit", "dipole_grid")):
            (directory / name).symlink_to(build_fortran(target))
        return directory

    def test_artifact_paths_and_derived_inputs(self):
        self.assertEqual(artifact_path(self.input_path), self.case_dir / "output/small.txt")
        self.assertEqual(artifact_path(self.input_path, kind="figs", suffix=".png"), self.case_dir / "figs/small.png")
        self.assertEqual(input_directory(self.case_dir / "output/run/dipoles.csv"), self.case_dir)
        self.assertEqual(input_directory(self.case_dir / "figs/old.png"), self.case_dir)
        self.assertFalse((self.case_dir / "output").exists())
        with self.assertRaises(ValueError):
            artifact_path(self.input_path, name="../escape.txt")

    def test_direct_sum_in_cards_and_shell(self):
        scripts = self.make_launchers()
        expected = np.loadtxt(run_grid_model(self.input_path, solver="direct_sum", options=(1,))["output_path"])
        output = self.root / "direct_sum.txt"
        self.run_command(["bash", scripts / "run_input_to_xyz.sh", "direct_sum", 1737.4,
                          self.input_path, output, "--refine-factor", 1])
        np.testing.assert_array_equal(np.loadtxt(output), expected)

    def test_removed_selectors_are_rejected_before_execution(self):
        scripts = self.root / "launchers"
        scripts.mkdir()
        for name in ("run_input_to_xyz.sh", "run_all_examples_end_to_end.sh", "run_all_examples_brtp.py"):
            shutil.copy2(self.repo / "examples" / name, scripts / name)
        environment = dict(os.environ, PYTHONPATH=str(self.repo / "src"))
        for solver in ("direct", "gauss", "point_source"):
            with self.subTest(solver=solver):
                with self.assertRaises(ValueError):
                    build_fortran(solver)
                with self.assertRaises(ValueError):
                    run_fortran(solver, [])
                with self.assertRaises(ValueError):
                    run_grid_model(self.input_path, solver=solver)
                with self.assertRaises(ValueError):
                    run_sphere_model(self.model, solver=solver)
            for command in (
                    ["bash", scripts / "run_input_to_xyz.sh", solver, 1737.4, self.input_path],
                    ["bash", scripts / "run_all_examples_end_to_end.sh", solver, 1737.4, self.case_dir],
                    [sys.executable, scripts / "run_all_examples_brtp.py", "--solver", solver,
                     "--examples-dir", self.case_dir]):
                with self.subTest(command=command):
                    result = subprocess.run(list(map(str, command)), cwd=self.cwd, env=environment,
                                            capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    for name in ("direct_sum", "spectral", "gauss_legendre"):
                        self.assertIn(name, result.stderr)
        self.assertFalse((self.case_dir / "output").exists())
        self.assertFalse((self.case_dir / "figs").exists())

    def test_fortran_direct_sum_spectral_conversion_and_explicit_paths(self):
        direct_sum = build_fortran("direct_sum")
        self.run_command([direct_sum, 1737.4, self.input_path])
        output = self.case_dir / "output/small.txt"
        self.assertTrue(output.is_file())
        explicit = self.root / "custom numeric" / "chosen.txt"
        self.run_command([direct_sum, 1737.4, self.input_path, explicit])
        np.testing.assert_allclose(np.loadtxt(output), np.loadtxt(explicit))
        self.run_command([build_fortran("xyz_to_brtp"), output])
        self.assertTrue((self.case_dir / "output/small_brtp.txt").is_file())
        spectral = build_fortran("spectral")
        self.run_command([spectral, 1737.4, self.input_path, "", 3, 1, 8, 16, 0.2, 4, 0, 0, 0, 0, 0, 0, 0])
        self.assertTrue((self.case_dir / "output/small_spectral.txt").is_file())
        self.assertFalse((self.case_dir / "output/output").exists())
        self.assertFalse((self.cwd / "output").exists())

    def test_fortran_csv_defaults_use_first_input(self):
        path = self.make_csv()
        other = self.root / "second.csv"
        shutil.copy2(path, other)
        executable = build_fortran("dipole_grid")
        self.run_command([executable, 1737.4, f"{path},{other}"])
        for suffix in ("_dipole_fit_predictions.csv", "_dipole_fit_dipoles.csv"):
            self.assertTrue(artifact_path(path, suffix=suffix).is_file())
        self.assertFalse((self.root / "output").exists())

    def test_quadrature_fortran_and_shell_launchers(self):
        scripts = self.make_launchers()
        self.run_command([build_fortran("gauss_legendre"), 1737.4, self.input_path])
        expected = np.loadtxt(self.case_dir / "output/small_quadrature.txt")
        explicit = self.root / "quadrature output" / "chosen.txt"
        self.run_command(["bash", scripts / "run_gravmag_sphere_gauss_legendre.sh", 1737.4, self.input_path, explicit])
        np.testing.assert_allclose(np.loadtxt(explicit), expected)
        self.run_command(["bash", scripts / "run_input_to_xyz.sh", "gauss_legendre", 1737.4, self.input_path,
                          explicit, "--refine-factor", 1])
        np.testing.assert_allclose(np.loadtxt(explicit), expected)
        self.run_command(["bash", scripts / "run_all_examples_end_to_end.sh", "gauss_legendre", 1737.4, self.case_dir])
        self.assertTrue((self.case_dir / "output/small_brtp.txt").is_file())

    def test_spectral_normalization_across_launchers(self):
        scripts = self.make_launchers()
        output = self.case_dir / "output"
        for number in (1, 2, 3):
            with self.subTest(normalization=number):
                flag = ["--normalization", number]
                expected = run_sphere_model(self.model, solver="spectral",
                                            solver_options={"normalization": number, "lmax": 4,
                                                            "ntheta_fit": 12, "nphi_fit": 24})
                controls = ["--lmax", 4, "--ntheta-fit", 12, "--nphi-fit", 24]
                for command in (["bash", scripts / "run_gravmag_sphere_spectral.sh"],
                                ["bash", scripts / "run_input_to_xyz.sh", "spectral"]):
                    path = self.root / "chosen.txt"
                    self.run_command([*command, 1737.4, self.input_path, path, *controls, *flag])
                    self.assertIn(f"# normalization_option={number}", path.read_text())
                    np.testing.assert_allclose(np.loadtxt(path), expected["raw_output"])
        self.run_command(["bash", scripts / "run_all_examples_end_to_end.sh", "spectral",
                          1737.4, self.case_dir, "", 2, 4, 12, 24, "--normalization", 2])
        for suffix in ("xyz", "brtp"):
            self.assertIn("# normalization_option=2", (output / f"small_{suffix}.txt").read_text())
        self.run_command([build_fortran("spectral"), 1737.4, self.input_path, "--normalization", 3])
        self.assertIn("# normalization_option=3", (output / "small_spectral.txt").read_text())

    def test_volume_launchers_reject_normalization(self):
        scripts = self.make_launchers()
        for command in (
                ["bash", scripts / "run_gravmag_sphere_gauss_legendre.sh", 1737.4, self.input_path],
                ["bash", scripts / "run_input_to_xyz.sh", "gauss_legendre", 1737.4, self.input_path],
                ["bash", scripts / "run_all_examples_end_to_end.sh", "gauss_legendre", 1737.4, self.case_dir],
                [sys.executable, scripts / "run_all_examples_brtp.py", "--solver", "gauss_legendre"]):
            with self.subTest(command=command):
                run = subprocess.run([*map(str, command), "--normalization", "2"], cwd=self.cwd,
                                     env=dict(os.environ, PYTHONPATH=str(self.repo / "src")),
                                     capture_output=True, text=True, timeout=30)
                self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
                self.assertIn("spectral", run.stderr)
        self.assertFalse((self.case_dir / "output").exists())

    def test_synthetic_inversion_example(self):
        script = self.case_dir / "synthetic_inversion.py"
        shutil.copy2(self.repo / "examples" / script.name, script)
        self.run_command([sys.executable, script])
        output = self.case_dir / "output" / "synthetic_inversion"
        survey = pd.read_csv(output / "observations.csv")
        predictions = pd.read_csv(output / "predictions.csv")
        sources = pd.read_csv(output / "dipoles.csv")
        self.assertEqual(len(survey), 100)
        self.assertEqual(len(sources), 9)
        moments = sources[["mx_am2", "my_am2", "mz_am2"]].to_numpy()
        peak = np.linalg.norm(moments, axis=1).argmax()
        np.testing.assert_allclose(sources.loc[peak, ["lat_deg", "lon_deg"]], [0, 0], atol=1e-8)
        np.testing.assert_allclose(moments[peak], [1e12, -2e12, 3e12], rtol=0.001)
        observed = survey[["bx_nt", "by_nt", "bz_nt"]].to_numpy()
        fitted = predictions[["bx_pred_nt", "by_pred_nt", "bz_pred_nt"]].to_numpy()
        self.assertLess(np.sqrt(np.mean((observed - fitted)**2)), 0.01)

    def test_shell_single_case_launchers_and_overrides(self):
        scripts = self.make_launchers()
        output = self.case_dir / "output"
        for name in ("run_gravmag_sphere_direct_sum.sh", "run_gravmag_end_to_end.sh"):
            self.run_command(["bash", scripts / name, 1737.4, self.input_path])
        self.run_command(["bash", scripts / "run_input_to_xyz.sh", "direct_sum", 1737.4, self.input_path])
        self.run_command(["bash", scripts / "run_gravmag_sphere_spectral.sh", 1737.4, self.input_path,
                          "", 3, 1, 8, 16, 0.2, 4, 0, 0, 0, 0, 0, 0, 0])
        self.run_command(["bash", scripts / "run_xyz_to_brtp.sh", output / "small_xyz.txt"])
        for name in ("small_xyz.txt", "small_brtp.txt", "small_spectral.txt"):
            self.assertTrue((output / name).is_file())
        explicit = self.root / "explicit" / "chosen.txt"
        self.run_command(["bash", scripts / "run_input_to_xyz.sh", "direct_sum", 1737.4, self.input_path, explicit])
        self.assertTrue(explicit.is_file())
        path = self.make_csv()
        self.run_command(["bash", scripts / "run_dipole_grid_fit.sh", 1737.4, path])
        self.assertTrue(artifact_path(path, suffix="_dipole_fit_dipoles.csv").is_file())
        # either optional csv destination can be supplied independently
        self.run_command(["bash", scripts / "run_dipole_grid_fit.sh", 1737.4, path, "", explicit])
        self.assertFalse((scripts / "output").exists())
        nested = output / "nested run"
        nested.mkdir()
        shutil.copy2(output / "small_xyz.txt", nested / "nested_xyz.txt")
        self.run_command(["bash", scripts / "run_xyz_to_brtp.sh", nested / "nested_xyz.txt"])
        self.assertTrue((output / "nested_brtp.txt").is_file())
        self.assertFalse((nested / "output").exists())

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is optional")
    def test_python_grid_and_figure_defaults(self):
        from gravmagpy.plotting import plot_fields
        output = run_grid_model(self.input_path, options=(1,))["output_path"]
        self.assertEqual(output, self.case_dir / "output/small.txt")
        figure = plot_fields(self.input_path, output)
        self.assertEqual(figure, self.case_dir / "figs/small_bxyz.png")
        explicit = self.root / "chosen.png"
        self.assertEqual(plot_fields(self.input_path, output, explicit), explicit)
        run = self.run_command([sys.executable, self.repo / "data/seafloor_spreading_cases/plot_bxyz.py",
                                self.input_path, output])
        self.assertIn(str(figure), run.stdout)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is optional")
    def test_batch_launchers_use_input_directory(self):
        scripts = self.make_launchers()
        self.run_command(["bash", scripts / "run_all_examples_end_to_end.sh", "direct_sum", 1737.4, self.case_dir])
        self.run_command([sys.executable, scripts / "run_all_examples_brtp.py", "--solver", "direct_sum",
                          "--examples-dir", self.case_dir, "--refine-factor", 1])
        self.assertTrue((self.case_dir / "output/small_xyz.txt").is_file())
        self.assertTrue((self.case_dir / "figs/small_brtp_2x2.png").is_file())
        self.assertFalse((scripts / "output").exists())
        self.assertFalse((scripts / "figs").exists())
        self.run_command([sys.executable, scripts / "run_all_examples_brtp.py", "--solver", "direct_sum",
                          "--examples-dir", self.case_dir, "--output-dir", "custom_output", "--figs-dir", "custom_figs"])
        self.assertTrue((scripts / "custom_output/small_xyz.txt").is_file())
        self.assertTrue((scripts / "custom_figs/small_brtp_2x2.png").is_file())
        self.run_command([sys.executable, scripts / "run_all_examples_brtp.py", "--solver", "spectral",
                          "--examples-dir", self.case_dir, "--normalization", 3, "--lmax", 4,
                          "--ntheta-fit", 12, "--nphi-fit", 24])
        self.assertIn("# normalization_option=3", (self.case_dir / "output/small_brtp.txt").read_text())
        self.run_command([sys.executable, scripts / "run_all_examples_brtp.py", "--solver", "gauss_legendre",
                          "--examples-dir", self.case_dir, "--refine-factor", 1])
        np.testing.assert_allclose(np.loadtxt(self.case_dir / "output/small_xyz.txt"),
                                   np.loadtxt(run_grid_model(self.input_path, solver="gauss_legendre")["output_path"]))

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is optional")
    def test_observation_save_and_plot_defaults(self):
        from gravmagpy import save_fit
        from gravmagpy.plotting import plot_fit
        path = self.make_csv()
        field = np.zeros((2, 3))
        observations = {"table": pd.DataFrame({"source_file": [str(path), str(path)]}),
                        "xyz_km": np.array([[1767.4, 0, 0], [1768.4, 0, 0]]), "field_nt": field}
        result = {"sources": [], "radius_km": 1737.4, "success": True, "rmse_nt": 0.0,
                  **{f"{key}_nt": field for key in ("predicted", "crustal", "background", "residual")}}
        directory = save_fit(result, observations)
        self.assertEqual(directory, path.parent / "output")
        self.assertTrue((directory / "predictions.csv").is_file())
        self.assertEqual(plot_fit(observations, result), path.parent / "figs/observations_fit.png")
        with self.assertRaises(ValueError):
            save_fit(result, {key: value for key, value in observations.items() if key != "table"})

    @unittest.skipUnless(importlib.util.find_spec("rasterio") and importlib.util.find_spec("matplotlib"),
                         "map dependencies are optional")
    def test_saved_equivalent_map_uses_sibling_figs(self):
        from gravmagpy.maps import plot_equivalent_maps
        source_path = self.case_dir / "output/run/dipoles.csv"
        source_path.parent.mkdir(parents=True)
        pd.DataFrame({"lat_deg": [0], "lon_deg": [0], "radius_m": [1727400],
                      "mx_am2": [1e10], "my_am2": [0], "mz_am2": [0]}).to_csv(source_path, index=False)
        figure = plot_equivalent_maps(source_path, [], bounds=(-2, -2, 2, 2), shape=(4, 4), dpi=60)
        self.assertEqual(figure, self.case_dir / "figs/dipoles_context_30km.png")
        self.assertTrue(figure.is_file())
