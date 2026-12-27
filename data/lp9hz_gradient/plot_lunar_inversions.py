"""Reproduce the historical exploratory table and maps from saved run_full.py outputs.

For the manuscript use validate_passes.py followed by plot_pass_validation.py.

Each *_full directory needs its summary, pass drifts, both solutions, and
dataset_9hz.csv and its JSON metadata. For Reiner Gamma these two files
may also be in reiner_gamma_crosstrack.
The test uses the saved model before the all-pass refit. Only maps use the refit.
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from gravmagpy import load_regional_9hz_dataset, surface_maps
from gravmagpy.gradient_dipole import (TEST_FOLD, predict_dipole_grid_field,
                                       prepare_multialtitude_data, project_external)

REGIONS = ("Reiner Gamma", "Abel", "Rima Sirsalis")


def rms(values):
    return float(np.sqrt(np.mean(values ** 2)))


def evaluate(root, region):
    path = root / (region.lower().replace(" ", "_") + "_full")
    summary = json.loads((path / "summary.json").read_text())
    dataset = path / "dataset_9hz.csv"
    if region == "Reiner Gamma" and not dataset.exists():
        dataset = root / "reiner_gamma_crosstrack" / dataset.name
    obs = load_regional_9hz_dataset(dataset)
    drift = pd.read_csv(path / "pass_drift.csv", index_col="pass_id").iloc[:, 0]
    stratify = obs["table"].pass_id.map(drift).to_numpy()
    wake_only = json.loads(dataset.with_suffix(".json").read_text())["options"]["wake"]
    if "in_wake" in obs["table"]:
        wake_only = wake_only and obs["table"].in_wake.all()
    if not np.isfinite(stratify).all() or not wake_only:
        raise ValueError(f"{region}: verify wake selection and pass drift coverage")
    data = prepare_multialtitude_data(obs, stratify=stratify, seed=0, test_fraction=0.2)
    mask = (data["sample_fold"] == TEST_FOLD) & data["evaluate"]
    ids = np.flatnonzero(mask)
    tracks = data["table"].iloc[ids]
    test = summary["test"]
    np.testing.assert_equal([len(obs["table"]), obs["table"].pass_id.nunique(), tracks.pass_id.nunique()],
                            [summary["data"]["samples"], summary["data"]["passes"], test["passes"]])
    with np.load(path / "solution_without_test.npz") as solution:
        prediction = predict_dipole_grid_field(data["xyz_km"][ids], solution)["rtp_nt"]
    observed = data["vector_nt"][ids]
    residual = observed - prediction
    background = rms(project_external(observed, data, ids))
    sparse = rms(project_external(residual, data, ids))
    pairs = data["pairs"][(data["pair_fold"] == TEST_FOLD) & data["evaluate_pair"]]
    left, right = np.searchsorted(ids, pairs).T
    np.testing.assert_array_equal(ids[[left, right]].T, pairs)
    difference = rms(residual[right] - residual[left])
    np.testing.assert_allclose([sparse, difference], [test["atoms"]["vector_rmse_nt"],
                                                     test["atoms"]["gradient_rmse_nt"]], atol=1e-6)

    bounds = summary["data"]["bounds"]
    west, south, east, north = bounds
    shape = (round(10 * (north - south)) + 1, round(10 * (east - west)) + 1)
    with np.load(path / "solution.npz") as solution:
        maps = surface_maps(dict(solution, grid={"radius_km": data["radius_km"]}),
                            bounds=bounds, shape=shape, altitudes_km=(20,))
    field = maps["total_20km"]
    i, j = np.unravel_index(field.argmax(), field.shape)
    # Great-circle distance between the ground track and the mapped maximum.
    lat = np.deg2rad(tracks.lat_deg)
    peak_lat = np.deg2rad(maps["lat_deg"][i])
    dlon = np.deg2rad(tracks.lon_deg - maps["lon_deg"][j])
    hav = np.sin((lat - peak_lat) / 2)**2 + np.cos(lat) * np.cos(peak_lat) * np.sin(dlon / 2)**2
    distance = 2 * data["radius_km"] * np.arcsin(np.sqrt(hav))
    row = dict(region=region, nearest_test_km=distance.min(), passes=obs["table"].pass_id.nunique(), test_passes=tracks.pass_id.nunique(),
               test_samples=len(ids), background_nt=background, grid_nt=test["dipoles"]["vector_rmse_nt"],
               sparse_nt=sparse, grid_difference_nt=test["dipoles"]["gradient_rmse_nt"],
               sparse_difference_nt=difference, peak_20km_nt=field[i, j],
               peak_lon_deg=maps["lon_deg"][j], peak_lat_deg=maps["lat_deg"][i])
    return row, maps, tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "output")
    parser.add_argument("--output", type=Path, default=HERE / "output" / "lunar_inversions")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    panels = [evaluate(args.root, region) for region in REGIONS]
    # Match the map heights while preserving the local geographic aspect ratios.
    widths = [(np.ptp(m["lon_deg"]) + 2) * np.cos(np.deg2rad(m["lat_deg"].mean()))
              / (np.ptp(m["lat_deg"]) + 2) for _, m, _ in panels]
    fig, axes = plt.subplots(1, len(REGIONS), figsize=(8.6, 4.1), layout="constrained",
                             gridspec_kw={"width_ratios": widths})
    rows = []
    for label, (row, maps, tracks), ax in zip("abc", panels, axes):
        region = row["region"]
        rows.append(row)
        lon, lat = maps["lon_deg"], maps["lat_deg"]
        if maps["total_20km"].max() > 45:
            raise ValueError(f"{region}: field exceeds the shared color limit")
        # Observations include a one-degree margin beyond the source domain.
        # Keep the field inside the domain and show all scored pass segments.
        ax.set_facecolor("#e6eaef")
        mesh = ax.pcolormesh(lon, lat, maps["total_20km"], shading="nearest",
                             cmap="inferno", norm=PowerNorm(0.5, vmin=0, vmax=45), rasterized=True)
        for _, group in tracks.groupby("pass_id"):
            ax.scatter(group.lon_deg, group.lat_deg, s=1.0, color="#006c80", lw=0, rasterized=True)
            ax.scatter(group.lon_deg, group.lat_deg, s=0.48, color="#76faff", lw=0, rasterized=True)
        ax.set(xlim=(lon[0] - 1, lon[-1] + 1), ylim=(lat[0] - 1, lat[-1] + 1))
        ax.set_aspect(1 / np.cos(np.deg2rad(lat.mean())))
        ax.set_title(f"({label})  {region}", loc="left", fontsize=11, weight="bold")
        ax.tick_params(labelsize=9)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
    axes[1].set_xlabel("Longitude (°E)", fontsize=11)
    fig.supylabel("Latitude (°N)", fontsize=11)
    bar = fig.colorbar(mesh, ax=axes, orientation="horizontal", shrink=0.80,
                       aspect=36, pad=0.045, ticks=[0, 1, 3, 5, 10, 15, 20, 30, 45])
    bar.set_label("Modeled field magnitude at 20 km (nT)")
    results = pd.DataFrame(rows)
    print(results.to_string(index=False))
    results.to_csv(args.output / "lunar_inversions.csv", index=False)
    for ext in ("pdf", "png"):
        fig.savefig(args.output / f"lunar_inversions.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
