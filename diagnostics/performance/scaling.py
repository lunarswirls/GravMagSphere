"""Measure elapsed time as the number of sources, observation points or harmonic degree changes."""

import argparse
import csv
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from gravmagpy import build_fortran, equivalent_source_grid, run_sphere_model, sphere_model
from diagnostic_fortran import parse_diag_lines


def settings():
    # Change one quantity at a time around four source cells, 225 points and degree 12.
    for cells, points in ((1, 15), (2, 15), (4, 15), (2, 7), (2, 31)):
        yield cells, points, 12
    for degree in (6, 18, 24):
        yield 2, 15, degree


def measure(repeats):
    for cells, points, degree in settings():
        edges = np.linspace(-1, 1, cells + 1)
        sources = equivalent_source_grid(latitude_edges_deg=edges, longitude_edges_deg=edges,
                                         depth_edges_km=[2, 8], magnetization_a_m=[1, -2, 3],
                                         mesh=dict(radial=2, latitude=4, longitude=4))
        axis = np.linspace(-3, 3, points)
        model = sphere_model(sources, latitude_deg=axis, longitude_deg=axis, altitude_km=30)
        harmonic = dict(lmax=degree, ntheta_fit=52, nphi_fit=104, refine_factor=1,
                        auto_mode=0, edge_correction=0, hybrid_mode=0, reg_lambda=0)
        methods = [("spectral", harmonic), ("spectral", dict(harmonic, normalization=2)),
                   ("spectral", dict(harmonic, normalization=3))]
        if degree == 12:
            methods.extend([("direct_sum", dict(refine_factor=1)),
                            ("gauss_legendre", dict(radial_order=6, latitude_order=8, longitude_order=8))])
        for solver, options in methods:
            timings = []
            for _ in range(repeats):
                start = perf_counter()
                result = run_sphere_model(model, solver=solver, solver_options=options)
                timings.append(perf_counter() - start)
                if "lmax" in options:
                    meta = parse_diag_lines(result["stdout"])[solver]["meta"]
                    if meta.get("lmax_used") != degree:
                        raise RuntimeError(f"{solver} did not use degree {degree}")
            yield dict(solver=solver, normalization=result.get("normalization_option"),
                       sources=len(sources), observations=points**2, degree=options.get("lmax"),
                       repeats=repeats, omp_threads=os.environ["OMP_NUM_THREADS"],
                       median_wall_s=statistics.median(timings), min_wall_s=min(timings))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ["GRAVMAG_DIAGNOSTICS"] = "1"
    for solver in ("direct_sum", "spectral", "gauss_legendre"):
        build_fortran(solver)
    output = Path(__file__).resolve().parent / "output/scaling.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        for index, row in enumerate(measure(args.repeats)):
            if index == 0:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
    print(output)
