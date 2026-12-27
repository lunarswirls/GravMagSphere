"""One-factor forward and inverse timing series. Run on an otherwise idle POSIX host."""
import csv
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from time import perf_counter

import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "solver_convergence"))
import gauss_legendre_compare as g
from gravmagpy import gravity_kernel, fit_density, spherical_to_cartesian

R = 1737.4
OUT = HERE / "output"
REPEATS = 3


def execute(args, work, threads=1):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE")
    args = list(map(str, args))
    log = work / "run.log"
    actions = [(os.POSIX_SPAWN_OPEN, 1, str(log), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)]
    start = perf_counter()
    pid = os.posix_spawn(args[0], args, env, file_actions=actions)
    _, status, usage = os.wait4(pid, 0)
    elapsed = perf_counter() - start
    message = log.read_text()
    if status or "ERROR" in message:
        raise RuntimeError((args, status, message))
    return elapsed, usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024), message


def series():
    # Only direct summation uses all element/observation pairs in this series.
    sizes = [(10, 10), (25, 40), (100, 100), (250, 400), (1000, 1000)]
    for i, j in sizes:
        yield "sources", "direct_sum", 10, 10, (i, j, 1), 1
    for i, j in sizes[:-1]:
        yield "positions", "direct_sum", i, j, (25, 40, 1), 1
        yield "positions", "gauss_legendre", i, j, 8, 1
        yield "positions", "spectral", i, j, (24, 8), 8
    for q in (4, 8, 16, 32, 64):
        yield "order", "gauss_legendre", 25, 25, q, 1
    for n in (4, 8, 16, 32, 64):
        yield "mesh", "direct_sum", 25, 25, (n, n, n//4), 1
    for degree in (24, 48, 96, 180, 360, 720):
        yield "degree", "spectral", 25, 25, (degree, 16), 8
    for threads in (1, 2, 4, 8, 16):
        yield "threads", "spectral", 25, 25, (360, 8), threads


def forward(work, exe):
    cache = {}
    single = None
    for sweep, method, i, j, control, threads in series():
        model = g.sphere_model([g.block([6, 8], [-60, -58], [2, 8], density_kg_m3=400)],
            radius_km=R, altitude_km=30, latitude_deg=np.linspace(5.5, 8.5, i), longitude_deg=np.linspace(-60.5, -57.5, j))
        card, out = work/"source.in", work/"field.txt"
        g.write_model_input(model, card)
        if method == "direct_sum":
            x, y, z = control
            opts = dict(refine_factor=1, source_nlat=x, source_nlon=y, source_nr=z)
            size = elements = x*y*z
        elif method == "gauss_legendre":
            opts = dict(radial_order=control, latitude_order=control, longitude_order=control)
            size, elements = control, control**3
        else:
            size, mesh = control
            opts = g.spectral_options(size, mesh, 1)
            elements = mesh**3//4
        args = [exe[method], R, card, out, *g._solver_arguments(method, opts)]
        if (i, j) not in cache:
            # At 30 km a single panel is sufficient. Verify at two resolutions.
            refs = [g.run_sphere_model(model, solver="gauss_legendre", solver_options=dict(
                radial_order=6, latitude_order=q, longitude_order=q))["field"].reshape(-1, 3) for q in (12, 16)]
            if not g.rel(*refs) < 1e-7:
                raise ValueError("Reference check failed")
            cache[i, j] = refs[1]
        times, peaks, errors = [], [], []
        for rep in range(REPEATS):
            dt, rss, msg = execute(args, work, threads)
            if method == "direct_sum":
                assert int(re.search(r"grav masses\):\s*(\d+)", msg)[1]) == elements
            if method == "spectral":
                assert int(re.search(r"Cumulative source elements:\s*(\d+)", msg)[1]) == elements
            field = np.loadtxt(out, usecols=(3, 4, 5))
            assert field.shape == (i*j, 3) and np.isfinite(field).all()
            errors.append(g.rel(field, cache[i, j]))
            times.append(dt)
            peaks.append(rss)
        wall = np.median(times)
        speed = efficiency = ""
        if sweep == "threads":
            if threads == 1:
                single = wall
            speed = single/wall
            efficiency = speed/threads
        yield [sweep, method, size, elements, i*j, threads, *times, wall, max(peaks),
               i*j/wall, max(errors), speed, efficiency]


def density_worker(n, side):
    # Fresh Python interpreter for peak RSS. Time kernel construction and fit separately.
    lib = g.build_fortran("orbital")
    axis = np.linspace(-1, 1, side)
    p, l = np.meshgrid(axis, axis)
    xyz = spherical_to_cartesian(p.ravel(), l.ravel(), R+10)
    edges = np.linspace(-1, 1, n+1)
    data = np.exp(-5*(p**2+l**2)).ravel()
    start = perf_counter()
    kernel = gravity_kernel(xyz, edges, edges, [2, 5, 8], quadrature_order=4, library=lib)
    middle = perf_counter()
    result = fit_density(kernel, data, regularization=0.005, tolerance=1e-5, max_iterations=2000)
    end = perf_counter()
    if not result["converged"]:
        raise RuntimeError("Density solve failed to converge")
    print(json.dumps([middle-start, end-middle, result["iterations"], result["rmse_mgal"]]))


def inverse(work, exe):
    for method, sizes in [("dipole_grid", [(5, 10), (8, 16), (12, 24), (16, 32), (20, 40)]),
                          ("density", [(5, 10), (10, 20), (20, 30), (30, 40), (45, 50)])]:
        for n, side in sizes:
            if method == "dipole_grid":
                axis = np.linspace(-1, 1, side)
                p, l = (a.ravel() for a in np.meshgrid(axis, axis))
                f = np.exp(-5*(p*p+l*l))
                inp, pred, dip = [work / name for name in ("obs.csv", "pred.csv", "dip.csv")]
                np.savetxt(inp, np.column_stack((p, l, np.full_like(p, R+10), f, p*f, l*f)),
                    delimiter=",", header="latitude_deg,longitude_deg,radius_m,bx_nt,by_nt,bz_nt", comments="",
                    fmt=["%.12g", "%.12g", "%.12ge3", "%.12g", "%.12g", "%.12g"])
                step = 2/(n-1.1)
                args = [exe, R, inp, pred, dip, 15, step, step, 0.001, 1, 5, 0, 0, 768]
                unknowns = 3*n*n
            else:
                args = [sys.executable, Path(__file__).resolve(), "--density", n, side]
                unknowns = 2*n*n
            times, peaks, stages = [], [], []
            for rep in range(REPEATS):
                dt, rss, msg = execute(args, work)
                if method == "density":
                    kernel, fit, iterations, residual = json.loads(msg)
                    dt = kernel + fit
                    stages.append([kernel, fit])
                else:
                    assert len(dip.read_text().splitlines()) == n*n+1
                    assert len(pred.read_text().splitlines()) == side**2+1
                    iterations = ""
                    residual = np.sqrt(np.mean(np.square([float(re.search(f"RMSE B{c} .nT.: +([0-9.]+)",msg)[1])
                                                        for c in "xyz"])))
                times.append(dt)
                peaks.append(rss)
            k, t = np.median(stages, axis=0) if stages else ("", "")
            yield [method, unknowns, side**2, *times, np.median(times), max(peaks), k, t, iterations, residual]


def record(name, columns, rows):
    with (OUT/name).open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns.split())
        for row in rows:
            print(*row, flush=True)
            writer.writerow(row)
            stream.flush()


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    exe = {s: g.build_fortran(s) for s in ("direct_sum", "gauss_legendre", "spectral", "dipole_grid", "orbital")}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if "--inverse-only" not in sys.argv:
            record("forward.csv", "sweep method setting elements positions threads t1_s t2_s t3_s median_s peak_mib "
                   "positions_per_s relative_l2 speedup efficiency", forward(work, exe))
        if "--forward-only" not in sys.argv:
            record("inverse.csv", "method unknowns positions t1_s t2_s t3_s median_s peak_mib kernel_s fit_s "
                   "iterations rmse_per_component", inverse(work, exe["dipole_grid"]))


if __name__ == "__main__":
    if "--density" in sys.argv:
        density_worker(*map(int, sys.argv[2:]))
    else:
        main()
