"""Check diagnostic entry points and solver settings without running a solver."""

import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = ROOT / "diagnostics"


class DiagnosticsLayoutTests(unittest.TestCase):
    def test_preview_resolves_scripts_without_execution(self):
        runner = runpy.run_path(str(DIAGNOSTICS / "run.py"))
        with patch.object(sys, "argv", ["run.py"]), patch("subprocess.run") as execute, patch("builtins.print"):
            runner["main"]()
            execute.assert_not_called()
        for group, commands in runner["GROUPS"].items():
            for script, *_ in commands:
                self.assertTrue((DIAGNOSTICS / group / script).is_file(), script)

    def test_selected_group_continues_after_failure_and_reports_it(self):
        runner = runpy.run_path(str(DIAGNOSTICS / "run.py"))
        with patch.object(sys, "argv", ["run.py", "--run", "harmonic_validation"]), \
                patch("subprocess.run") as execute, patch("builtins.print"):
            execute.return_value.returncode = 1
            with self.assertRaisesRegex(SystemExit, "coefficient_synthesis.py"):
                runner["main"]()
            self.assertEqual(execute.call_count, 2)
            for call in execute.call_args_list:
                self.assertEqual(call.kwargs["cwd"], ROOT)
                self.assertIn("harmonic_validation", call.args[0][1])

    def test_entrypoint_help_outside_repository(self):
        runner = runpy.run_path(str(DIAGNOSTICS / "run.py"))
        scripts = [DIAGNOSTICS / "run.py", DIAGNOSTICS / "native_high_degree/native_high_degree.py",
                   DIAGNOSTICS / "native_high_degree/cluster_high_degree.py",
                   DIAGNOSTICS / "ravat_l2resl1/run.py"]
        scripts.extend(DIAGNOSTICS / group / name for group, jobs in runner["GROUPS"].items()
                       for name, *_ in jobs)
        with tempfile.TemporaryDirectory() as directory:
            environment = dict(os.environ, MPLCONFIGDIR=directory)
            environment.pop("PYTHONPATH", None)
            for script in sorted(set(scripts)):
                with self.subTest(script=script):
                    result = subprocess.run([sys.executable, str(script), "--help"], cwd=directory,
                                            env=environment, capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("usage:", result.stdout.lower())

    def test_degree_sweep_disables_automatic_adjustment(self):
        benchmark = runpy.run_path(str(DIAGNOSTICS / "performance/diagnostic_fortran.py"))
        args = benchmark["build_parser"]().parse_args(["lmax-sweep"])
        self.assertTrue((ROOT / args.example).is_file())
        options = benchmark["spectral_options"](args, 16)
        self.assertEqual(options[0], "16")
        self.assertEqual(options[9:], ["0", "1.0", "0", "0"])
        diag = benchmark["parse_diag_lines"]("DIAG|spectral|meta|lmax_used=16")
        benchmark["check_degree"](diag, 16)
        with self.assertRaises(RuntimeError):
            benchmark["check_degree"](diag, 24)

    def test_current_spectral_timings_and_header(self):
        with patch.object(sys, "path", sys.path.copy()):
            sys.path.insert(0, str(DIAGNOSTICS / "polygon_convergence"))
            sweep = runpy.run_path(str(DIAGNOSTICS / "polygon_convergence/hybrid_vertex_sweep.py"))
        with tempfile.TemporaryDirectory() as directory:
            xyz = Path(directory) / "field.txt"
            xyz.write_text("# lmax=18 reg_lambda= 2.00000E-01 reg_power= 4.000\n"
                           "# hybrid_mode=2 input_complex=F hybrid_active=1 hybrid_band_deg= 1.500 "
                           "hybrid_transition_deg= 0.750 hybrid_cells=73\n")
            meta = sweep["parse_header_and_diag"](xyz, "DIAG|spectral|time|body_total_s= 1.25\n"
                                                       "DIAG|spectral|time|hybrid_direct_eval_s= 0.25")
        self.assertEqual((meta["lmax_used"], meta["hybrid_cells"]), (18, 73))
        self.assertEqual((meta["diag_total_s"], meta["diag_hybrid_s"]), (1.25, 0.25))

    def test_component_names_follow_converter_metadata(self):
        plot = runpy.run_path(str(DIAGNOSTICS / "polygon_convergence/plot_fixed_polygon_compare.py"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "field.txt"
            path.write_text("# converted from cartesian xyz to spherical br,btheta,bphi\n"
                            "# body_id lon_deg[-180,180) lat_deg Br_nT Btheta_nT Bphi_nT Btot_nT\n")
            self.assertEqual(plot["_parse_header"](path)[3:], ["Br_nT", "Btheta_nT", "Bphi_nT", "Btot_nT"])

    def test_grid_matches_single_precision_but_rejects_missing_points(self):
        tables = runpy.run_path(str(DIAGNOSTICS / "polygon_convergence/field_tables.py"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "xyz.txt"
            path.write_text("1 0 0 1 0 0 1\n2 0 0 -1 0 0 1\n1 0.100006 0 0 1 0 1\n")
            reference = tables["load_xyz_aggregate"](path)
            self.assertEqual(reference["btot"].tolist(), [0., 1.])
            path.write_text("1 0 0 0 0 0 0\n1 0.1 0 0 1 0 1\n")
            tables["align_maps"](reference, tables["load_xyz_aggregate"](path))
            path.write_text("1 0 0 0 0 0 0\n")
            with self.assertRaises(ValueError):
                tables["align_maps"](reference, tables["load_xyz_aggregate"](path))

    def test_magnetic_source_card_uses_global_angles(self):
        from gravmagpy import block, read_input, sphere_model, write_model_input

        for direction, angles in [([1, 0, 0], (0, 0)), ([0, 1, 0], (0, 90)), ([0, 0, 1], (90, 0))]:
            source = block([-1, 1], [-1, 1], [1, 5], magnetization_a_m=direction)
            model = sphere_model([source], latitude_deg=[0], longitude_deg=[0])
            with tempfile.TemporaryDirectory() as directory:
                path = write_model_input(model, Path(directory) / "model.in")
                self.assertEqual(tuple(read_input(path)[0]["property"][-2:]), angles)
