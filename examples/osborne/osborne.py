"""Reevaluate the finite Osborne ironstones on a sphere with measured clearance."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gravmagpy import predict_field, spherical_to_cartesian

HERE = Path(__file__).resolve().parent
RADIUS = 6_371_000.0  # metres
GROUND = 20.0  # metres above the reference sphere
DEG = np.rad2deg(1.0 / RADIUS)


def strike_intervals(width, refinement=1):
    """Return along-strike centres, widths and relative magnetizations in units of L.

    The superposition of three nested prisms is written as disjoint intervals.
    For a nonzero taper, the ends of every prism coincide with interval edges.
    """
    if not 0 <= width < 1:
        raise ValueError("The fractional taper width must be in [0, 1).")
    if not isinstance(refinement, int) or refinement < 1:
        raise ValueError("Use a positive integer refinement.")
    lengths = np.array([1 - width, 1.0, 1 + width])
    edges = np.unique(np.r_[-lengths, lengths]) / 2
    for a, b in zip(edges, edges[1:]):
        count = max(1, int(np.ceil((b - a) * (20 if width else 24) - 1e-10))) * refinement
        size = (b - a) / count
        weight = np.mean(np.abs(a + b) < lengths)
        for i in range(count):
            yield a + (i + 0.5) * size, size, weight


def columns(poly, domain, refinement):
    """Midpoint slices exact in area for each piecewise linear polygon."""
    x = poly[:, 0]
    ticks = np.arange(0, x.max(), 12.5 / refinement)
    edges = np.unique(np.r_[x, ticks[ticks > x.min()]])
    # Match the 177-column reference mesh by bisecting two wide cells.
    if refinement == 1 and domain in (1, 2):
        i = np.argmax(np.diff(edges))
        edges = np.sort(np.r_[edges, (edges[i] + edges[i + 1]) / 2])
    area = 0.0
    for a, b in zip(edges, edges[1:]):
        m = (a + b) / 2
        depths = sorted(
            z1 + (m - x1) * (z2 - z1) / (x2 - x1)
            for (x1, z1), (x2, z2) in zip(poly, np.roll(poly, -1, axis=0))
            if min(x1, x2) < m < max(x1, x2)
        )
        if len(depths) % 2:
            raise ValueError("Incomplete polygon crossing")
        for top, bottom in zip(depths[::2], depths[1::2]):
            area += (b - a) * (bottom - top)
            yield m, b - a, top, bottom
    target = abs(poly[:, 1] @ (np.roll(x, -1) - np.roll(x, 1))) / 2
    np.testing.assert_allclose(area, target, rtol=1e-10)


def bodies(section, params, width, refinement=1):
    """Rotate cross-strike, along-strike and up to global Y, Z and X at the origin."""
    across, along, length = params[:3]
    moments = np.asarray(params[3:15]).reshape(4, 3)
    cells = list(strike_intervals(width, refinement))
    for domain, group in section.groupby("domain"):
        poly = group[["x_m", "depth_m"]].to_numpy()
        mx, my, mz = moments[domain - 1]
        for x, dx, top, bottom in columns(poly, domain, refinement):
            for y, dy, weight in cells:
                yield dict(
                    lat_deg=(along + length * y) * DEG,
                    lon_deg=(across + x) * DEG,
                    lat_width_deg=dy * length * DEG,
                    lon_width_deg=dx * DEG,
                    depth_top_km=(top - GROUND) / 1000,
                    thickness_km=(bottom - top) / 1000,
                    mx_a_m=mz * weight, my_a_m=mx * weight, mz_a_m=my * weight,
                )


def evaluate(samples, section, params, width, refinement=1, order=6):
    """Predict the scalar anomaly by taking the norm after vector summation."""
    az = np.deg2rad(-40.0)
    inc, dec = np.deg2rad([-56.0, 6.0])
    east, north, alt = samples[["E", "N", "altitude"]].to_numpy().T
    x = east * np.cos(az) - north * np.sin(az)
    y = east * np.sin(az) + north * np.cos(az)
    xyz = spherical_to_cartesian(y * DEG, x * DEG, (RADIUS + GROUND + alt) / 1000)
    sources = list(bodies(section, params, width, refinement))
    field = predict_field(xyz, sources, radius_km=RADIUS / 1000, quadrature_order=order)
    background = 50000 * np.array([
        -np.sin(inc), np.cos(inc) * np.sin(dec - az), np.cos(inc) * np.cos(dec - az)
    ])
    plane = params[-3] + (params[-2] * east + params[-1] * north) / 1000
    total = np.linalg.norm(field + background, axis=1) - np.linalg.norm(background)
    return total + plane, len(sources)


def background_control(data):
    """Refit a plane and 81 penalized Gaussian functions on each training split."""
    xy = data[["E", "N"]].to_numpy() / 1000
    centers = np.mgrid[-2:2.1:0.5, -2:2.1:0.5].reshape(2, -1).T
    distance2 = np.sum((xy[:, None] - centers)**2, axis=2)
    basis = np.exp(-2 * distance2) / np.sqrt(np.pi)
    design = np.column_stack((np.ones(len(data)), xy, basis))
    penalty = np.eye(design.shape[1])[3:]
    target = data.tmi.to_numpy()
    lines = data.line.to_numpy()

    def residual(test):
        matrix = np.vstack((design[~test], penalty))
        rhs = np.r_[target[~test], np.zeros(len(penalty))]
        beta = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
        return design[test] @ beta - target[test]

    odd = residual(lines % 2 == 1)
    even = residual(lines % 2 == 0)
    errors = dict(odd=odd, even=even, pooled=np.r_[odd, even],
                  single=np.concatenate([residual(lines == k) for k in np.unique(lines)]),
                  gap=residual(abs(lines - 5676) <= 1))
    return pd.DataFrame([(name, len(e), np.sqrt(np.mean(e**2))) for name, e in errors.items()],
                        columns=["split", "samples", "rmse_nt"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "output")
    parser.add_argument("--refinement", type=int, default=1)
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--background-only", action="store_true", help="Fit the regional background without geological sources")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    samples = pd.read_csv(HERE / "samples.csv")
    if args.background_only:
        control = background_control(samples)
        control.to_csv(args.out / "control.csv", index=False)
        print(control.to_string(index=False))
        return
    section = pd.read_csv(HERE / "section.csv")
    models = json.loads((HERE / "models.json").read_text())
    train = samples.line % 2 == 0
    scores = []
    for label, model in models.items():
        values, count = evaluate(samples, section, model["parameters"], model["width"],
                                 args.refinement, args.order)
        samples[label] = values
        error = values - samples.tmi
        scores.append(dict(model=label, blocks=count, train_nt=np.mean(error[train]**2)**0.5,
                           withheld_nt=np.mean(error[~train]**2)**0.5))
    scores = pd.DataFrame(scores)
    print(scores.to_string(index=False))
    scores.to_csv(args.out / "scores.csv", index=False)
    samples.to_csv(args.out / "profiles.csv", index=False)


if __name__ == "__main__":
    main()
