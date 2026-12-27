"""Nested overflight validation of the historical drift-weighted dipole and Gabor models."""
import argparse
from itertools import combinations
from pathlib import Path
import sys
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from gravmagpy import load_regional_9hz_dataset, spherical_to_cartesian, surface_maps
from gravmagpy.gradient_dipole import (MOMENT_UNIT_AM2, predict_local, prepare_multialtitude_data,
                                       sphere_dipole_grid)
from nested_inversion import AtomFrame, Experiment, tag

MANUSCRIPT_REGION = "Reiner Gamma"
# Nominal Lunar Vertex target in degrees north and east.
TARGET_LAT, TARGET_LON = 7.585, 301.275
REGIONS = {"Reiner Gamma": ("reiner_gamma_crosstrack", (296, 1, 308, 14)),
           "Abel": ("abel_full", (81, -41, 95, -27)),
           "Rima Sirsalis": ("rima_sirsalis_full", (296, -17, 309, -3))}
OUT = HERE / "output" / "nested_weighted"
FOLDS = tuple(range(5))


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


def fold_data(obs, fold):
    d = prepare_multialtitude_data(obs, fold_override=fold)
    # prepare_multialtitude_data sorts by segment and time before making pairs.
    flights = overflight_ids(d["table"])
    if pd.Series(d["sample_fold"]).groupby(flights).nunique().gt(1).any():
        raise ValueError("An overflight crosses folds or includes training-only fragments")
    d["overflight_id"] = flights.to_numpy()
    if not np.all(d["sample_fold"][d["pairs"]] == d["pair_fold"][:, None]):
        raise ValueError("A pair crosses folds")
    return d


def target_profile(grid, dense, atoms):
    """Sample both all-pass solutions along a radius through the nominal target."""
    altitude = np.linspace(0, 30, 301)
    lat = np.full_like(altitude, TARGET_LAT)
    lon = np.full_like(altitude, TARGET_LON)
    xyz = spherical_to_cartesian(lat, lon, grid["radius_km"] + altitude)
    result = pd.DataFrame(dict(altitude_km=altitude, latitude_deg=lat, longitude_deg=lon))
    for label, model in (("grid", dense), ("atoms", atoms)):
        field = predict_local(xyz, grid, model)
        for component, values in zip(("br", "btheta", "bphi"), field.T):
            result[f"{label}_{component}_nt"] = values
        result[f"{label}_total_nt"] = np.linalg.norm(field, axis=1)
    return result


def validate(name, resume=False):
    folder, bounds = REGIONS[name]
    path = HERE / "output" / folder / "dataset_9hz.csv"
    obs = load_regional_9hz_dataset(path)
    t = obs["table"]
    if not json.loads(path.with_suffix(".json").read_text())["options"]["wake"] or (
            "in_wake" in t and not t.in_wake.all()):
        raise ValueError("Expected wake-only observations")
    fold = partition(t)
    dest = OUT / folder
    search = dest / "search"
    search.mkdir(parents=True, exist_ok=True)
    inputs = [path, path.with_suffix(".json"), Path(__file__), HERE / "nested_inversion.py",
              *(HERE.parents[1] / "src/gravmagpy" / f for f in ("gradient_dipole.py", "phase_space.py", "lp9hz.py"))]
    fingerprint = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}
    manifest = dest / "inputs.json"
    if resume and (not manifest.exists() or json.loads(manifest.read_text()) != fingerprint):
        raise ValueError("Cannot resume after an input or solver change")
    if not resume:
        # Invalidate old checkpoints before creating a new search.
        (search / "completed.json").write_text("[]")
        manifest.write_text(json.dumps(fingerprint, indent=2))
    checkpoints = search / "completed.json"
    done = json.loads(checkpoints.read_text())

    def mark(key):
        done.append(key)
        tmp = checkpoints.with_suffix(".tmp")
        tmp.write_text(json.dumps(done))
        tmp.replace(checkpoints)

    d = fold_data(obs, fold)
    split = t.assign(overflight_id=overflight_ids(t), fold=fold)
    split.groupby("pass_id").agg(overflight_id=("overflight_id", "first"), fold=("fold", "first"),
        samples=("fold", "size"), longitude=("lon_deg", "median")).to_csv(dest / "split.csv")
    grid = sphere_dipole_grid(bounds, spacing_km=10, depth_km=5)
    print(name, len(t), len(grid["source_xyz_km"]), split.loc[fold >= 0].overflight_id.nunique(), flush=True)
    experiment = Experiment(obs, fold, d, grid, search, FOLDS)
    # A pilot is shared only when the entire set of training observations is identical.
    for count in (2, 1, 0):
        for ex in combinations(FOLDS, count):
            key = tag(ex) + "_drift"
            if key not in done:
                experiment.pilot(ex)
                mark(key)
    frame = AtomFrame(grid)
    scores, params = [], []
    for test in (*FOLDS, None):
        ex = () if test is None else (test,)
        key = tag(ex) + "_fit"
        checkpoint = search / f"{key}.npz"
        if key in done:
            with np.load(checkpoint) as cache:
                m, atoms = cache["grid"], cache["atoms"]
                selected = json.loads(cache["settings"].item())
        else:
            m, atoms, selected = experiment.fit(ex, frame)
            np.savez(checkpoint, grid=m, atoms=atoms, settings=json.dumps(selected))
            mark(key)
        params.append(dict(test=test, sources=len(m)//3, sha256=fingerprint[path.name], **selected))
        if test is None:
            break
        for diff in (False, True):
            for label, model in (("background", None), ("grid", m), ("atoms", atoms)):
                e = experiment.scores[test].errors(model, diff)
                scores.append(e.assign(fold=test, kind="difference" if diff else "vector", model=label, region=name))
    pd.concat(scores).to_csv(dest / "errors.csv", index=False)
    pd.DataFrame(params).to_csv(dest / "parameters.csv", index=False)
    shape = ((bounds[3]-bounds[1])*10+1, (bounds[2]-bounds[0])*10+1)
    maps = surface_maps(dict(grid=grid, source_xyz_km=grid["source_xyz_km"],
        moments=atoms.reshape(-1, 3)*MOMENT_UNIT_AM2), bounds=bounds, shape=shape, altitudes_km=(20,))
    tracks = t.loc[(fold >= 0) & (t.altitude_km < 25)]
    np.savez(dest / "map.npz", tracks=tracks[["lon_deg", "lat_deg", "pass_id"]].to_numpy(),
             minimum_altitude_km=t.altitude_km.min(), **maps)
    if name == MANUSCRIPT_REGION:
        np.savez(dest / "all_pass_moments.npz", source_xyz_km=grid["source_xyz_km"],
                 grid_am2=m.reshape(-1, 3)*MOMENT_UNIT_AM2,
                 atoms_am2=atoms.reshape(-1, 3)*MOMENT_UNIT_AM2)
        target_profile(grid, m, atoms).to_csv(dest / "target_profile.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regions", nargs="*")
    parser.add_argument("--resume", action="store_true", help="reuse completed splits from the same run")
    args = parser.parse_args()
    for region in args.regions or (MANUSCRIPT_REGION,):
        validate(region, resume=args.resume)
