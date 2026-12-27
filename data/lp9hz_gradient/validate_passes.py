"""Nested whole-pass validation. No pilot solutions, quality tables or cached weights."""
from itertools import combinations, product
from pathlib import Path
import sys
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from gravmagpy import load_regional_9hz_dataset, surface_maps
from gravmagpy.gradient_dipole import (MOMENT_UNIT_AM2, NormalEquations,
    prepare_multialtitude_data, sphere_dipole_grid)
from gravmagpy.phase_space import build_atoms, scale_tau, solve_dual, solve_sparse

REGIONS = {"Reiner Gamma": ("reiner_gamma_crosstrack", (296, 1, 308, 14)),
           "Abel": ("abel_full", (81, -41, 95, -27)),
           "Rima Sirsalis": ("rima_sirsalis_full", (296, -17, 309, -3))}
OUT = HERE / "output" / "nested"
FOLDS = tuple(range(5))
CANDIDATES = list(product((0.01, 0.1, 1.), (0.001, 0.01, 0.1)))


def partition(table):
    """Geometry only. Break longitude ties by pass ID."""
    low = table.altitude_km.between(0, 25, inclusive="left")
    counts = low.groupby(table.pass_id).agg(["sum", "size"])
    eligible = counts.index[(counts["sum"] >= 30) & (2 * counts["sum"] >= counts["size"])]
    lon = table.loc[low].groupby("pass_id").lon_deg.median().loc[eligible].sort_values(kind="stable")
    if len(lon) < len(FOLDS):
        raise ValueError("Too few qualifying passes")
    return table.pass_id.map(dict(zip(lon.index, np.arange(len(lon)) % len(FOLDS)))).fillna(-1).to_numpy(int)


def training(system, exclude):
    # The extra bucket holds the training-only passes. Sum disjoint blocks so
    # even floating-point roundoff of excluded targets cannot affect a solve.
    blocks = []
    for kind in (0, 1):
        a, b = np.zeros_like(system.regularization), np.zeros(system.nparam)
        for group in range(kind, 2 * system.nbands, 2):
            rows = [entry for (fold, g), entry in system.folds.items() if g == group and fold not in exclude]
            if rows:
                count = sum(row[3] for row in rows)
                for matrix, rhs, _, _ in rows:
                    a += matrix / count
                    b += rhs / count
        blocks.append((a, b))
    return blocks


def equations(blocks, ratio):
    (av, bv), (ag, bg) = blocks
    return ag + ratio * av, bg + ratio * bv


def fit_grid(system, a, b, alpha):
    return system.solve_l2(a + alpha**2 * system.crosstrack, b, alpha)


def errors(system, fold, model, diff=False):
    idx, rows, y = (system.eval_gradient if diff else system.eval_vector)[fold]
    passes = system.data["pass_id"][system.data["pairs"][idx, 0] if diff else idx]
    r = y if model is None else y - np.einsum("icp,p->ic", rows, model)
    return pd.Series(np.mean(r**2, axis=1)).groupby(passes).agg(["size", "mean"])


def select(system, excluded):
    blocks = training(system, excluded)
    scores = {f: [] for f in excluded}
    for ratio, alpha in CANDIDATES:
        m = fit_grid(system, *equations(blocks, ratio), alpha)
        for f in excluded:
            scores[f].append(errors(system, f, m)["mean"].mean())
    return scores


def fold_data(obs, fold):
    d = prepare_multialtitude_data(obs, fold_override=fold)
    if not np.all(d["sample_fold"][d["pairs"]] == d["pair_fold"][:, None]):
        raise ValueError("A pair crosses folds")
    # Preserve the evaluation masks. Store the always-training rows separately.
    d["n_folds"] = len(FOLDS) + 1
    for key in ("sample_fold", "pair_fold"):
        d[key][d[key] == -1] = len(FOLDS)
    return d


def validate(name):
    folder, bounds = REGIONS[name]
    path = HERE / "output" / folder / "dataset_9hz.csv"
    obs = load_regional_9hz_dataset(path)
    t = obs["table"]
    if not json.loads(path.with_suffix(".json").read_text())["options"]["wake"] or (
            "in_wake" in t and not t.in_wake.all()):
        raise ValueError("Expected wake-only observations")
    fold = partition(t)
    dest = OUT / folder
    dest.mkdir(parents=True, exist_ok=True)
    t.assign(fold=fold).groupby("pass_id").agg(fold=("fold", "first"), samples=("fold", "size"),
        longitude=("lon_deg", "median")).to_csv(dest / "split.csv")
    d = fold_data(obs, fold)
    grid = sphere_dipole_grid(bounds, spacing_km=15, depth_km=5)
    print(name, len(t), len(grid["source_xyz_km"]), t.loc[fold >= 0].pass_id.nunique(), flush=True)
    system = NormalEquations(d, grid, component_groups=False, chunk_samples=1400)
    print("Accumulated", flush=True)
    # A model excluding (i,j) may validate on j within outer fold i and vice versa.
    cv = {ex: select(system, ex) for ex in combinations(FOLDS, 2)}
    phi, atoms = build_atoms(grid)
    tau = scale_tau(atoms, 1., -1.)
    scores, params, single = [], [], {}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for test in (*FOLDS, None):
        inner = [f for f in FOLDS if f != test]
        validation = [single[f] if test is None else cv[tuple(sorted((test, f)))][f] for f in inner]
        ratio, alpha = CANDIDATES[np.argmin(np.mean(validation, axis=0))]
        if test is not None:
            single[test] = select(system, (test,))[test]  # only for the all-pass map
        a, b = equations(training(system, [test]), ratio)
        m = fit_grid(system, a, b, alpha)
        _, initial = solve_dual(a, b, phi, tau**2)
        unit = np.sqrt(np.mean((initial / tau)**2))
        sparse, _, history = solve_sparse(a, b, phi, tau, 4 * unit, 0.05 * unit, initial=initial)
        print(name, test, ratio, alpha, len(history), flush=True)
        params.append(dict(test=test, ratio=ratio, alpha=alpha, unit=unit, iterations=len(history),
                           sources=len(m)//3, sha256=digest))
        if test is None:
            break
        for diff in (False, True):
            for label, model in (("background", None), ("grid", m), ("sparse", sparse)):
                e = errors(system, test, model, diff)
                scores.append(e.rename_axis("pass_id").reset_index().assign(
                    fold=test, kind="difference" if diff else "vector", model=label, region=name))
    pd.concat(scores).to_csv(dest / "errors.csv", index=False)
    pd.DataFrame(params).to_csv(dest / "parameters.csv", index=False)
    shape = ((bounds[3]-bounds[1])*10+1, (bounds[2]-bounds[0])*10+1)
    maps = surface_maps(dict(grid=grid, source_xyz_km=grid["source_xyz_km"],
        moments=sparse.reshape(-1, 3)*MOMENT_UNIT_AM2), bounds=bounds, shape=shape, altitudes_km=(20,))
    tracks = t.loc[(fold >= 0) & (t.altitude_km < 25)]
    np.savez(dest / "map.npz", tracks=tracks[["lon_deg", "lat_deg", "pass_id"]].to_numpy(), **maps)


if __name__ == "__main__":
    for region in sys.argv[1:] or REGIONS:
        validate(region)
