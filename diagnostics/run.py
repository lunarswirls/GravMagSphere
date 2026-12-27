"""Preview or run diagnostics. With no groups, use the five standard solver checks."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "analytical_validation": [("analytical_fields.py",)],
    "solver_convergence": [("gauss_legendre_compare.py",)],
    "polygon_convergence": [("plot_fixed_polygon_compare.py",),
                            ("complexlarge_direct_vs_spectral_analysis.py",),
                            ("hybrid_vertex_sweep.py",)],
    "harmonic_validation": [("coefficient_synthesis.py",), ("normalization_validation.py",)],
    "performance": [("diagnostic_fortran.py", "benchmark"),
                    ("diagnostic_fortran.py", "lmax-sweep"), ("scaling.py",)],
}


def standard_commands(group):
    for filename, *options in GROUPS[group]:
        yield (f"diagnostics/{group}/{filename}", *options)


# List first-paper commands explicitly so follow-up studies added to GROUPS stay separate.
# Each batch starts with a producer. Its remaining commands need that run's output.
ANALYTICAL = "diagnostics/analytical_validation/analytical_fields.py"
COMPARISON = "diagnostics/solver_convergence/gauss_legendre_compare.py"
NORMALIZATION = "diagnostics/harmonic_validation/normalization_validation.py"
SYNTHETIC = "examples/synthetic_inversion.py"
MANUSCRIPT = [
    [("diagnostics/performance/benchmarks.py",), ("diagnostics/performance/plot_benchmarks.py", "--new")],
    [("diagnostics/performance/geometry_scaling.py",)],
    [("diagnostics/solver_convergence/fine_grids.py",)],
    [(ANALYTICAL,)],
    [(COMPARISON,)],
    [("diagnostics/harmonic_validation/coefficient_synthesis.py",)],
    [(NORMALIZATION,)],
    [("-m", "unittest", "discover", "-s", "tests", "-p", "test_schmidt.py")],
    [(COMPARISON, "--resolution"), (NORMALIZATION, "--underflow"),
     (COMPARISON, "--plot-resolution", "new")],
    [(ANALYTICAL, "--curvature"), (ANALYTICAL, "--plot-curvature", "new")],
    [(SYNTHETIC, "--ambiguity"), (SYNTHETIC, "--plot-ambiguity", "new")],
    [("examples/gravity_dike.py", "--trials", "20"), ("examples/plot_gravity_dike.py",)],
    [("diagnostics/ravat_l2resl1/run.py", "--demo", "--plot", "--output",
      "diagnostics/ravat_l2resl1/output/manuscript_synthetic")],
]
EXTRA_GROUPS = {
    "manuscript": MANUSCRIPT,
    "osborne": [[("examples/osborne/osborne.py", "--background-only")]],
    "independent": [[("diagnostics/analytical_validation/independent.py",)]],
    "lunar": [[("data/lp9hz_gradient/validate_passes.py",), ("data/lp9hz_gradient/plot_pass_validation.py",)]],
    "native_high_degree": [[("diagnostics/native_high_degree/native_high_degree.py",)]],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = [*GROUPS, *EXTRA_GROUPS]
    parser.add_argument("groups", nargs="*", help="Select from " + ", ".join(choices))
    parser.add_argument("--run", action="store_true", help="Execute the commands in order")
    args = parser.parse_args()
    unknown = set(args.groups).difference(choices)
    if unknown:
        parser.error("Unknown group " + ", ".join(sorted(unknown)))
    if not args.run:
        print("Preview only. Add --run to execute.")
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("MPLCONFIGDIR", str(ROOT / "diagnostics/.mplconfig"))
    failures = []
    for group in args.groups or GROUPS:
        if group in EXTRA_GROUPS:
            batches = EXTRA_GROUPS[group]
        else:
            batches = [[command] for command in standard_commands(group)]
        for batch in batches:
            for index, options in enumerate(batch):
                command = [sys.executable, *options]
                print(shlex.join(command), flush=True)
                if not args.run:
                    continue
                child = env.copy()
                if group == "manuscript":
                    child["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
                    child.setdefault("VECLIB_MAXIMUM_THREADS", "1")
                    child.setdefault("OMP_NUM_THREADS", "4" if options[0] == SYNTHETIC else "8")
                elif group != "native_high_degree":
                    child.setdefault("OMP_NUM_THREADS", "1")
                if subprocess.run(command, cwd=ROOT, env=child).returncode:
                    failures.append(shlex.join(command))
                    if index == 0:
                        for skipped in batch[1:]:
                            print("Skipped after failed prerequisite:", shlex.join(skipped), flush=True)
                        break
    if failures:
        raise SystemExit("Failed diagnostics\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
