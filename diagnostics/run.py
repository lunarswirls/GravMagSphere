"""Preview or run selected diagnostics. With no groups, use the standard solver checks."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="*", help="Select from " + ", ".join(GROUPS))
    parser.add_argument("--run", action="store_true", help="Execute the commands in order")
    args = parser.parse_args()
    unknown = set(args.groups) - GROUPS.keys()
    if unknown:
        parser.error("Unknown group " + ", ".join(sorted(unknown)))
    if not args.run:
        print("Preview only. Add --run to execute.")
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("MPLCONFIGDIR", str(ROOT / "diagnostics/.mplconfig"))
    failures = []
    for group in args.groups or GROUPS:
        for filename, *options in GROUPS[group]:
            script = Path("diagnostics") / group / filename
            command = [sys.executable, str(script), *options]
            print(shlex.join(command), flush=True)
            if args.run and subprocess.run(command, cwd=ROOT, env=env).returncode:
                failures.append(shlex.join(command))
    if failures:
        raise SystemExit("Failed diagnostics\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
