"""Instrument the bounded block fit independently of synthetic data generation."""
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter
import numpy as np
from benchmarks import execute, record, OUT, REPEATS, HERE
from gravmagpy import fit_sources
sys.path.insert(0, str(HERE.parents[1] / "examples"))
from synthetic_inversion import R, keys, truth, bounds, starts, forward, xyz, library


def worker(n, stride):
    x = xyz[::stride]
    data = dict(xyz_km=x, field_nt=forward(x, truth, n=6), radius_km=R)
    initial = dict(zip(keys, truth))
    initial.update(zip(keys[:n], starts[0, :n]))
    limits = dict(zip(keys[:n], bounds.T[:n]))
    lib = library()
    start = perf_counter()
    result = fit_sources(data, [initial], [limits], library=lib)
    elapsed = perf_counter() - start
    if not result["success"]:
        raise RuntimeError(result["message"])
    print(json.dumps([elapsed, result["nfev"], result["rmse_nt"]]))


def series(work):
    for n, stride in [(5, 1), (8, 1), (9, 9), (9, 3), (9, 1)]:
        times, peaks = [], []
        for _ in range(REPEATS):
            _, peak, msg = execute([sys.executable, Path(__file__).resolve(), n, stride], work)
            dt, nfev, rmse = json.loads(msg)
            times.append(dt)
            peaks.append(peak)
        yield [n, len(xyz[::stride]), *times, np.median(times), max(peaks), nfev, rmse]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(*map(int, sys.argv[1:]))
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory() as tmp:
            record("geometry.csv", "unknowns positions t1_s t2_s t3_s median_s peak_mib nfev rmse_nt", series(Path(tmp)))
