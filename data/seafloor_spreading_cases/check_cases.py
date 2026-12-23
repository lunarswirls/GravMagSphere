"""Rerun the St. Paul models and check direct sums against volume quadrature."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from plot_bxyz import TITLES, plot_case
from gravmagpy import read_input, run_grid_model

HERE = Path(__file__).resolve().parent
RADIUS_KM = 6371.2
# Allow for the direct solver's grid precision and finite subdivision error.
DIRECT_TOLERANCE_NT = 2.0


def load_vectors(path, cards):
    """Check every body grid before summing its Cartesian field in card order."""
    y0, x0, dy, dx, _, ny, nx = cards[0]["grid"]
    lon, lat = np.meshgrid(x0 + np.arange(int(nx)) * dx, y0 + np.arange(int(ny)) * dy)
    data = np.loadtxt(path)
    if data.shape != (len(cards) * lat.size, 7) or not np.isfinite(data).all():
        raise ValueError(f"{path}: incomplete or nonfinite output")
    data = data.reshape(len(cards), lat.size, 7)
    for i, body in enumerate(data, 1):
        np.testing.assert_array_equal(body[:, 0], i)
        # Direct sums write single-precision longitude after wrapping at 180°.
        np.testing.assert_allclose(body[:, 1], lon.ravel(), rtol=0, atol=1e-5)
        np.testing.assert_allclose(body[:, 2], lat.ravel(), rtol=0, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(body[:, 3:6], axis=1), body[:, 6],
                                   rtol=3e-7, atol=1e-8)
    return data[:, :, 3:6].reshape(len(cards), int(ny), int(nx), 3)


def check(stem):
    path = HERE / (stem + ".in")
    cards = read_input(path)
    with TemporaryDirectory() as work:
        def solve(solver, options, dest):
            result = run_grid_model(path, dest, radius_km=RADIUS_KM, solver=solver, options=options)
            return load_vectors(result["output_path"], cards)

        # The shallow A1a body needs finer integration along its 10 km side.
        reference = stem == "st_paul_reference_body"
        low, high = ((6, 32, 80, 1), (8, 40, 104, 1)) if reference else (
            (5, 32, 32, 1), (6, 40, 40, 1))
        direct = solve("direct_sum", (2,), Path(work) / "direct.txt")
        coarse = solve("gauss_legendre", low, Path(work) / "coarse.txt")
        output = HERE / "output" / (stem + "_quadrature.txt")
        fine = solve("gauss_legendre", high, output)

    total = fine.sum(axis=0)
    magnitude = np.linalg.norm(total, axis=-1)
    change = np.linalg.norm(total - coarse.sum(axis=0), axis=-1)
    error = np.linalg.norm(total - direct.sum(axis=0), axis=-1)
    if change.max() > 1e-5:
        raise ValueError(f"{stem}: unconverged volume integral, change {change.max():g} nT")
    if stem == "st_paul_symmetric_stripes":
        np.testing.assert_allclose(magnitude, magnitude[:, ::-1], atol=1e-7, rtol=0)
    rows = []
    for card, ref, test in zip(cards, fine, direct):
        difference = np.linalg.norm(ref - test, axis=-1).max()
        rows.append(dict(body=card["title"], peak_nt=np.linalg.norm(ref, axis=-1).max(),
                         direct_max_difference_nt=difference))
    pd.DataFrame(rows).to_csv(output.with_name(stem + "_bodies.csv"), index=False)
    worst = max(rows, key=lambda row: row["direct_max_difference_nt"])
    if worst["direct_max_difference_nt"] > DIRECT_TOLERANCE_NT:
        raise ValueError(f"{worst['body']}: direct sum differs by {worst['direct_max_difference_nt']:g} nT")
    if error.max() > DIRECT_TOLERANCE_NT:
        raise ValueError(f"{stem}: summed direct field differs by {error.max():g} nT")
    plot_case(path, output)
    if reference:
        from sichler_a1 import reproduce
        reproduce(total, cards[0], HERE)
    return dict(case=stem, bodies=len(cards), points=magnitude.size, peak_nt=magnitude.max(),
                quadrature_max_change_nt=change.max(), direct_rms_difference_nt=np.sqrt(np.mean(error**2)),
                direct_max_difference_nt=error.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=TITLES, help="input stem (default all three)")
    case = parser.parse_args().case
    for name in ([case] if case else TITLES):
        result = check(name)
        pd.DataFrame([result]).to_csv(HERE / "output" / (name + "_summary.csv"), index=False)
        print(name, f"peak {result['peak_nt']:.3f} nT", flush=True)
