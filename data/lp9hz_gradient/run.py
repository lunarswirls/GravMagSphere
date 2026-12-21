#!/usr/bin/env python3
"""Whole-mission 9 Hz LP MAG -> multi-altitude gradient dipole inversion with weight search.

Step 1 (cached): scan every pseudocalibrated 9 Hz day, spin-average, rotate to
SEL and keep nightside samples in the padded region. Step 2: fit gridded
dipoles to along-track differences and vectors at all altitudes, searching
band/type/component weights and damping by cross-validated RMSE on held-out
lowest-altitude passes. See docs/lp9hz_gradient.md.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from gravmagpy import (build_regional_9hz_dataset, load_regional_9hz_dataset, fit_multialtitude_dipoles,
                       save_multialtitude_fit, surface_maps)
from gravmagpy.gradient_dipole import striping_index

MOONBROOM_KERNELS = Path.home() / "Documents/code/moonbroom/spice_kernels"


def default_kernels():
    return [MOONBROOM_KERNELS / "naif0012.tls", MOONBROOM_KERNELS / "de440s.bsp",
            *sorted(MOONBROOM_KERNELS.glob("lp_ask_*.bsp")), ROOT / "data/spice_kernels/pck00010.tpc"]


def args_external(solution):
    return solution["data"].get("external_field", "none") != "none"


def plot(solution, maps, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = Path(directory)
    lon, lat = maps["lon_deg"], maps["lat_deg"]
    lon = np.where(lon < lon[0], lon + 360, lon)
    for key in [k for k in maps if k.startswith("rtp_")]:
        altitude = key[4:]
        fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), constrained_layout=True)
        panels = [(maps[key][..., c], name, "RdBu_r") for c, name in enumerate(("Br", "Btheta", "Bphi"))]
        panels.append((maps[f"total_{altitude}"], "|B|", "viridis"))
        for ax, (values, name, cmap) in zip(axes, panels):
            limit = np.nanpercentile(np.abs(values), 99)
            mesh = ax.pcolormesh(lon, lat, values, cmap=cmap, shading="auto",
                                 vmin=0 if name == "|B|" else -limit, vmax=limit)
            ax.set_title(f"{name} at {altitude}")
            ax.set_xlabel("longitude (deg E)")
            ax.set_aspect("equal")
            fig.colorbar(mesh, ax=ax, label="nT")
        axes[0].set_ylabel("latitude (deg N)")
        fig.savefig(directory / f"map_{altitude}.png", dpi=140)
        plt.close(fig)
    history = solution["search"]["history"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    axes[0].plot(np.arange(1, len(history) + 1), history["cost_nt"], ".", label="evaluation")
    axes[0].plot(np.arange(1, len(history) + 1), history["cost_nt"].cummin(), "-", label="best so far")
    axes[0].set_xlabel("weighting scheme evaluated")
    axes[0].set_ylabel("CV RMSE, held-out lowest passes (nT)")
    axes[0].legend()
    kind = "vector_external_removed" if args_external(solution) else "vector"
    metrics = solution["band_metrics"].query("data == @kind")
    for component, group in metrics.groupby("component"):
        axes[1].plot(group["median_altitude_km"], group["observed_rms_nt"], "o-", label=f"observed {component}")
        axes[1].plot(group["median_altitude_km"], group["predicted_rms_nt"], "x--", label=f"model {component}")
    axes[1].set_xlabel("altitude (km)")
    axes[1].set_ylabel("RMS field (nT)")
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=7)
    axes[1].set_title(f"field strength vs altitude ({kind}, final fit)")
    fig.savefig(directory / "search_and_altitude.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", default="/Volumes/T9/moon/lp_mager_pseudocal/data/mag_9hz_pcal")
    parser.add_argument("--attitude-dir", default=str(Path.home() / "Projects/moon/LP_mag/sc_info/attitude/DATA"))
    parser.add_argument("--kernels", nargs="*", default=None, help="SPICE kernels (LSK, DE, lp_ask SPKs, PCK)")
    parser.add_argument("--data-bounds", nargs=4, type=float, default=(296, 1, 308, 14), metavar=("W", "S", "E", "N"))
    parser.add_argument("--source-bounds", nargs=4, type=float, default=None, metavar=("W", "S", "E", "N"),
                        help="dipole grid bounds (default: data bounds)")
    parser.add_argument("--start", default=None)
    parser.add_argument("--stop", default=None)
    parser.add_argument("--cadence-s", type=float, default=1.0)
    parser.add_argument("--altitude-range", nargs=2, type=float, default=(0, 250))
    parser.add_argument("--no-wake", action="store_true", help="keep dayside samples (not recommended)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--build-only", action="store_true", help="build (or rebuild) the dataset and stop")
    parser.add_argument("--spacing-km", type=float, default=10.0)
    parser.add_argument("--depth-km", type=float, default=5.0)
    parser.add_argument("--band-edges", nargs="+", type=float, default=(0, 25, 60, 100, 250))
    parser.add_argument("--lag-s", type=float, default=5.0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-brms-nt", type=float, default=None)
    parser.add_argument("--no-component-weights", action="store_true")
    parser.add_argument("--vector-weight", type=float, default=None,
                        help="fix the vector/gradient weight instead of searching it (0 = gradients only)")
    parser.add_argument("--external", choices=("linear", "uniform", "none"), default="linear",
                        help="per-pass external (IMF/lobe) field removed from vectors and the CV cost: "
                             "uniform plus linear time drift (default), uniform only, or none")
    parser.add_argument("--crosstrack", default="search",
                        help="east-west (cross-track) roughness penalty: 'search' (default), 'off', or a fixed alpha")
    parser.add_argument("--crosstrack-altitude", type=float, default=0.0,
                        help="altitude (km) at which the cross-track roughness is evaluated")
    parser.add_argument("--crosstrack-order", type=int, choices=(1, 2), default=1,
                        help="1: east-west gradient, 2: east-west curvature")
    parser.add_argument("--test-fraction", type=float, default=0.0,
                        help="share of lowest-band passes kept as an untouched test set (never searched)")
    parser.add_argument("--cost", choices=("vector", "gradient", "mean"), default="vector")
    parser.add_argument("--n-initial", type=int, default=32)
    parser.add_argument("--n-refine", type=int, default=60)
    parser.add_argument("--alpha-l1", nargs="+", type=float, default=(0.0, 0.3, 1.0, 3.0, 10.0))
    parser.add_argument("--sigma-nt", type=float, default=1.0)
    parser.add_argument("--memory-mib", type=float, default=24576)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "output/reiner_gamma"))
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / "dataset_9hz.csv"
    if args.rebuild or not dataset.exists():
        started = time.perf_counter()
        kernels = args.kernels or default_kernels()
        observations = build_regional_9hz_dataset(
            args.archive, dataset, bounds=args.data_bounds, attitude_dir=args.attitude_dir, kernels=kernels,
            start=args.start, stop=args.stop, workers=args.workers, sigma_nt=args.sigma_nt,
            cadence_s=args.cadence_s, altitude_range_km=tuple(args.altitude_range), wake=not args.no_wake)
        print(f"built {dataset} ({len(observations['table'])} samples) in {time.perf_counter() - started:.1f} s", flush=True)
    else:
        observations = load_regional_9hz_dataset(dataset, sigma_nt=args.sigma_nt)
        print(f"using cached {dataset} ({len(observations['table'])} samples)", flush=True)
    if args.build_only:
        return

    progress_path = output / "search_progress.csv"
    progress_path.unlink(missing_ok=True)

    def progress(count, row):
        import pandas as pd
        pd.DataFrame([{k: v for k, v in row.items() if k != "fold_vector_rmse_nt"}]).to_csv(
            progress_path, mode="a", header=count == 1, index=False)
        print(f"  [{row['stage']} {count:3d}] cost {row['cost_nt']:.4f} nT "
              f"(Br {row['vector_rmse_Br_nt']:.3f} Bt {row['vector_rmse_Btheta_nt']:.3f} "
              f"Bp {row['vector_rmse_Bphi_nt']:.3f}; grad {row['gradient_rmse_nt']:.3f}) {row['seconds']:.1f}s", flush=True)

    started = time.perf_counter()
    solution = fit_multialtitude_dipoles(
        observations, bounds=args.source_bounds or args.data_bounds, spacing_km=args.spacing_km, depth_km=args.depth_km,
        band_edges_km=tuple(args.band_edges), lag_s=args.lag_s, n_folds=args.folds, max_brms_nt=args.max_brms_nt,
        component_groups=not args.no_component_weights, n_initial=args.n_initial, n_refine=args.n_refine,
        vector_weight=args.vector_weight, cost=args.cost, alpha_l1_grid=tuple(args.alpha_l1), seed=args.seed,
        max_memory_mib=args.memory_mib, progress=progress, external_field=args.external,
        crosstrack={"search": True, "off": False}.get(args.crosstrack) if args.crosstrack in ("search", "off")
        else float(args.crosstrack), crosstrack_altitude_km=args.crosstrack_altitude,
        crosstrack_order=args.crosstrack_order, test_fraction=args.test_fraction)
    low = float(np.median(solution["data"]["altitude_km"][solution["data"]["band"] == solution["data"]["holdout_band"]]))
    maps = surface_maps(solution, bounds=args.data_bounds, altitudes_km=(0.0, round(low, 1)))
    stripes = {key[4:]: {"all": striping_index(maps, key[4:]),
                         "background": striping_index(maps, key[4:], background_quantile=0.5)}
               for key in maps if key.startswith("rtp_")}
    summary = save_multialtitude_fit(solution, output, maps=maps, metadata={
        "args": vars(args), "dataset": str(dataset),
        "striping_index_ew_over_ns": stripes})
    print("striping index (E-W / N-S RMS gradient):", json.dumps(stripes, default=float))
    print(json.dumps({k: summary[k] for k in ("weights", "cv_best_l2", "cv_l1", "test_metrics", "n_evaluations",
                                              "timings_s")},
                     indent=2, default=float))
    print(solution["band_metrics"].round(3).to_string(index=False))
    print(f"total fit time {time.perf_counter() - started:.1f} s; outputs in {output}")
    if args.plot:
        plot(solution, maps, output)


if __name__ == "__main__":
    main()
