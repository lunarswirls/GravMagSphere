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
from gravmagpy import load_regional_9hz_dataset, spherical_to_cartesian, surface_maps
from gravmagpy.gradient_dipole import (MOMENT_UNIT_AM2, NormalEquations,
    predict_local, prepare_multialtitude_data, sphere_dipole_grid)
from gravmagpy.phase_space import build_atoms, scale_tau, solve_dual, solve_sparse

MANUSCRIPT_REGION = "Reiner Gamma"
# Nominal Lunar Vertex target in degrees north and east.
TARGET_LAT, TARGET_LON = 7.585, 301.275
REGIONS = {"Reiner Gamma": ("reiner_gamma_crosstrack", (296, 1, 308, 14)),
           "Abel": ("abel_full", (81, -41, 95, -27)),
           "Rima Sirsalis": ("rima_sirsalis_full", (296, -17, 309, -3))}
OUT = HERE / "output" / "nested"
FOLDS = tuple(range(5))
CANDIDATES = list(product((0.01, 0.1, 1.), (0.001, 0.01, 0.1)))


def overflight_ids(table):
    """Group fragments of a regional crossing without bridging gaps in the data.

    Regional gaps in these three surveys are at most 185 s within a crossing
    and at least 6374 s between crossings. Keep pass_id for segment operations.
    """
    times = table.tt2000_ns.sort_values(kind="stable")
    flights = times.diff().gt(3600 * 10**9).cumsum().reindex(table.index)
    if flights.groupby(table.pass_id).nunique().gt(1).any():
        raise ValueError("A continuous segment spans multiple overflights")
    return flights


def partition(table):
    """Apply eligibility and longitude ranking to complete overflights."""
    flights = overflight_ids(table)
    low = table.altitude_km.between(0, 25, inclusive="left")
    counts = low.groupby(flights).agg(["sum", "size"])
    eligible = counts.index[(counts["sum"] >= 30) & (2 * counts["sum"] >= counts["size"])]
    lon = table.lon_deg[low].groupby(flights[low]).median().loc[eligible].sort_values(kind="stable")
    if len(lon) < len(FOLDS):
        raise ValueError("Too few qualifying passes")
    return flights.map(dict(zip(lon.index, np.arange(len(lon)) % len(FOLDS)))).fillna(-1).to_numpy(int)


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
    passes = system.data["overflight_id"][system.data["pairs"][idx, 0] if diff else idx]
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
    # prepare_multialtitude_data sorts by segment and time before making pairs.
    flights = overflight_ids(d["table"])
    if pd.Series(d["sample_fold"]).groupby(flights).nunique().gt(1).any():
        raise ValueError("An overflight crosses folds or includes training-only fragments")
    d["overflight_id"] = flights.to_numpy()
    if not np.all(d["sample_fold"][d["pairs"]] == d["pair_fold"][:, None]):
        raise ValueError("A pair crosses folds")
    # Preserve the evaluation masks. Store the always-training rows separately.
    d["n_folds"] = len(FOLDS) + 1
    for key in ("sample_fold", "pair_fold"):
        d[key][d[key] == -1] = len(FOLDS)
    return d


def target_profile(grid, dense, sparse):
    """Sample both all-pass solutions along a radius through the nominal target."""
    altitude = np.linspace(0, 30, 301)
    lat = np.full_like(altitude, TARGET_LAT)
    lon = np.full_like(altitude, TARGET_LON)
    xyz = spherical_to_cartesian(lat, lon, grid["radius_km"] + altitude)
    result = pd.DataFrame(dict(altitude_km=altitude, latitude_deg=lat, longitude_deg=lon))
    for label, model in (("grid", dense), ("sparse", sparse)):
        field = predict_local(xyz, grid, model)
        for component, values in zip(("br", "btheta", "bphi"), field.T):
            result[f"{label}_{component}_nt"] = values
        result[f"{label}_total_nt"] = np.linalg.norm(field, axis=1)
    return result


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
    d = fold_data(obs, fold)
    split = t.assign(overflight_id=overflight_ids(t), fold=fold)
    split.groupby("pass_id").agg(overflight_id=("overflight_id", "first"), fold=("fold", "first"),
        samples=("fold", "size"), longitude=("lon_deg", "median")).to_csv(dest / "split.csv")
    grid = sphere_dipole_grid(bounds, spacing_km=15, depth_km=5)
    print(name, len(t), len(grid["source_xyz_km"]), split.loc[fold >= 0].overflight_id.nunique(), flush=True)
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
                scores.append(e.rename_axis("overflight_id").reset_index().assign(
                    fold=test, kind="difference" if diff else "vector", model=label, region=name))
    pd.concat(scores).to_csv(dest / "errors.csv", index=False)
    pd.DataFrame(params).to_csv(dest / "parameters.csv", index=False)
    shape = ((bounds[3]-bounds[1])*10+1, (bounds[2]-bounds[0])*10+1)
    maps = surface_maps(dict(grid=grid, source_xyz_km=grid["source_xyz_km"],
        moments=sparse.reshape(-1, 3)*MOMENT_UNIT_AM2), bounds=bounds, shape=shape, altitudes_km=(20,))
    tracks = t.loc[(fold >= 0) & (t.altitude_km < 25)]
    np.savez(dest / "map.npz", tracks=tracks[["lon_deg", "lat_deg", "pass_id"]].to_numpy(),
             minimum_altitude_km=t.altitude_km.min(), **maps)
    if name == MANUSCRIPT_REGION:
        np.savez(dest / "all_pass_moments.npz", source_xyz_km=grid["source_xyz_km"],
                 grid_am2=m.reshape(-1, 3)*MOMENT_UNIT_AM2,
                 sparse_am2=sparse.reshape(-1, 3)*MOMENT_UNIT_AM2)
        target_profile(grid, m, sparse).to_csv(dest / "target_profile.csv", index=False)


if __name__ == "__main__":
    for region in sys.argv[1:] or (MANUSCRIPT_REGION,):
        validate(region)
