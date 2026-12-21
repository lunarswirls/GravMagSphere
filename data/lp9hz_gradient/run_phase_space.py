#!/usr/bin/env python3
"""Adopted model: sparse phase-space (position-wavenumber atom) inversion.

Runs on the same data and folds as a dipole-grid run.

Reads a finished run_*.py output (fit.json + dataset_9hz.csv), rebuilds the
identical screened system, re-scores that run's dipole model on the same folds,
then searches the Gabor-atom priors (stage A Gaussian per scale, stage B sparse)
by cross-validated RMSE on held-out lowest-altitude passes.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from gravmagpy import load_regional_9hz_dataset, save_multialtitude_fit, surface_maps  # noqa: E402
from gravmagpy.gradient_dipole import (MOMENT_UNIT_AM2, TEST_FOLD, band_metrics, build_system,  # noqa: E402
                                       pass_quality, predict_local, striping_index)
from gravmagpy.phase_space import build_atoms, fit_phase_space, scale_energy  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", default=str(Path(__file__).resolve().parent / "output/reiner_gamma_crosstrack"),
                        help="finished dipole-grid run providing data, settings and data weights")
    parser.add_argument("--wavelengths", nargs="+", type=float, default=(200.0, 100.0, 50.0, 30.0))
    parser.add_argument("--orientations", type=int, default=4)
    # defaults narrowed by the Reiner Gamma searches (wide grid: tau0 1e-2..1e2, beta -1..2,
    # strength x0.25..x16); the optimum was tau0 ~ 3, beta -1.5..-0.5, strength x4, eps x0.05
    parser.add_argument("--tau0", nargs="+", type=float, default=(1.0, 3.1623, 10.0))
    parser.add_argument("--beta", nargs="+", type=float, default=(-1.5, -1.0, -0.5))
    parser.add_argument("--strength-factors", nargs="+", type=float, default=(2.0, 4.0, 8.0))
    parser.add_argument("--epsilon-factors", nargs="+", type=float, default=(0.05,))
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--dipole-penalties", action="store_true",
                        help="keep the reference run's alpha_l2 and cross-track penalties in addition to the atom prior")
    parser.add_argument("--external", choices=("linear", "uniform", "spline_theta", "spline", "none"), default=None,
                        help="per-pass external-field model (default: the reference run's)")
    parser.add_argument("--external-knot", type=float, default=60.0, help="spline knot spacing in seconds")
    parser.add_argument("--pass-metrics", default=str(Path(__file__).resolve().parent / "output/exclude_disturbed/pass_metrics.csv"),
                        help="per-pass table with pass_id and drift (from exclude_disturbed.py)")
    parser.add_argument("--stratify-by", choices=("drift", "none"), default="drift",
                        help="stratify the test split and CV folds by this per-pass value")
    parser.add_argument("--quality-weights", nargs="+", type=float, default=(1.0, 0.426, 0.170),
                        help="weights of per-pass drift classes, quiet to disturbed (default: re-searched for the "
                             "atom model by search_drift_classes.py); pass a single 1 for no quality weighting")
    parser.add_argument("--test-fraction", type=float, default=0.2,
                        help="share of lowest-band passes kept as an untouched test set; hyperparameters are "
                             "chosen by CV without them and the final model is scored on them once")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "output/reiner_gamma_atoms_adopted"))
    args = parser.parse_args()
    reference = Path(args.reference)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    fit = json.loads((reference / "fit.json").read_text())
    settings = fit["metadata"]["args"]
    w = fit["weights"]
    weights = {"band": np.array(w["band"]), "type": np.array(w["type_vector_gradient"]),
               "component": np.array(w["component_Br_Btheta_Bphi"]), "alpha_l2": w["alpha_l2"],
               "alpha_crosstrack": w.get("alpha_crosstrack", 0.0)}
    observations = load_regional_9hz_dataset(reference / "dataset_9hz.csv", sigma_nt=settings["sigma_nt"])
    started = time.perf_counter()
    drift = None
    if args.stratify_by == "drift" or args.quality_weights:
        metrics = pd.read_csv(args.pass_metrics).set_index("pass_id")["drift"]
        drift = metrics.reindex(observations["table"]["pass_id"].to_numpy()).to_numpy()
    quality_classes = len(args.quality_weights) if args.quality_weights and len(args.quality_weights) > 1 else 1
    data, grid, system, screening, timings = build_system(
        observations, bounds=fit["source_bounds"], spacing_km=fit["spacing_km"], depth_km=fit["depth_km"],
        band_edges_km=tuple(fit["band_edges_km"]), lag_s=fit["lag_s"], n_folds=fit["n_folds"],
        holdout_band=fit["holdout_band"], max_brms_nt=settings["max_brms_nt"],
        component_groups=not settings["no_component_weights"], vector_weight=settings["vector_weight"],
        seed=settings["seed"], max_memory_mib=max(settings["memory_mib"], 40960),
        external_field=args.external or fit["external_field"], external_knot_s=args.external_knot,
        test_fraction=args.test_fraction, stratify=drift if args.stratify_by == "drift" else None,
        quality=drift if quality_classes > 1 else None, quality_classes=quality_classes)
    if quality_classes > 1:
        weights["quality"] = np.asarray(args.quality_weights, float)
    print(f"system rebuilt in {time.perf_counter() - started:.0f} s", flush=True)
    baseline = system.evaluate(weights)
    print(f"dipole-grid baseline (same folds): CV {baseline['vector_rmse_nt']:.4f} nT "
          f"(Br {baseline['vector_rmse_Br_nt']:.3f} Bt {baseline['vector_rmse_Btheta_nt']:.3f} "
          f"Bp {baseline['vector_rmse_Bphi_nt']:.3f})", flush=True)
    phi, table = build_atoms(grid, wavelengths_km=tuple(args.wavelengths), orientations=args.orientations)
    print(f"{len(table)} atoms over {len(grid['source_xyz_km'])} dipoles "
          f"({phi.nbytes / 1024**2:.0f} MiB frame)", flush=True)

    def progress(row):
        label = (f"A tau0={row['tau0']:.3g} beta={row['beta']:+.1f}" if row["stage"] == "A"
                 else f"B strength x{row['strength_factor']:g} eps x{row['epsilon_factor']:g}")
        print(f"  [{label}] CV {row['cost_nt']:.4f} nT (Br {row['vector_rmse_Br_nt']:.3f} "
              f"Bt {row['vector_rmse_Btheta_nt']:.3f} Bp {row['vector_rmse_Bphi_nt']:.3f}) {row['seconds']:.0f}s", flush=True)

    started = time.perf_counter()
    result = fit_phase_space(system, weights, phi, table, tau0_grid=args.tau0, beta_grid=args.beta,
                             strength_factors=args.strength_factors, epsilon_factors=args.epsilon_factors,
                             iterations=args.iterations, dipole_penalties=args.dipole_penalties, progress=progress)
    elapsed = time.perf_counter() - started
    model = result["model"]
    test = dipole_test = None
    if data.get("n_test_passes"):
        # both models are fitted on the training passes only (the test passes never enter assemble)
        test = system.test_score(model)
        matrix, rhs = system.assemble(weights)
        dipole_model = system.solve_l2(system.with_constraints(matrix, weights), rhs, weights["alpha_l2"])
        dipole_test = system.test_score(dipole_model)
        print(f"TEST ({data['n_test_passes']} passes): atoms {test['vector_rmse_nt']:.4f} nT "
              f"(Br {test['vector_rmse_Br_nt']:.3f} Bt {test['vector_rmse_Btheta_nt']:.3f} Bp {test['vector_rmse_Bphi_nt']:.3f}); "
              f"reference dipole weights {dipole_test['vector_rmse_nt']:.4f} nT (Br {dipole_test['vector_rmse_Br_nt']:.3f} "
              f"Bt {dipole_test['vector_rmse_Btheta_nt']:.3f} Bp {dipole_test['vector_rmse_Bphi_nt']:.3f})", flush=True)
    solution = {"grid": grid, "source_xyz_km": grid["source_xyz_km"], "moments": model.reshape(-1, 3) * MOMENT_UNIT_AM2}
    low = float(np.median(data["altitude_km"][data["band"] == data["holdout_band"]]))
    maps = surface_maps(solution, bounds=tuple(settings["data_bounds"]), altitudes_km=(0.0, round(low, 1)))
    stripes = {key[4:]: {"all": striping_index(maps, key[4:]),
                         "background": striping_index(maps, key[4:], background_quantile=0.5)}
               for key in maps if key.startswith("rtp_")}
    prediction = predict_local(data["xyz_km"], grid, model)
    metrics = band_metrics(data, prediction)
    quality = pass_quality(data, prediction)
    quality.to_csv(output / "pass_quality.csv", index=False)
    flagged = set(quality.loc[quality["flagged"], "pass_id"])
    test_by_flag = None
    if data.get("n_test_passes"):
        test_passes = set(np.unique(data["pass_id"][data["sample_fold"] == TEST_FOLD]))
        test_by_flag = {}
        for name, passes in (("quiet", test_passes - flagged), ("flagged", test_passes & flagged)):
            if passes:
                score = system.test_score(model, passes=passes)
                test_by_flag[name] = dict(passes=len(passes),
                                          **{k: v for k, v in score.items() if k != "fold_vector_rmse_nt"})
    energy, share = scale_energy(result["atoms"])
    result["history"].to_csv(output / "phase_space_history.csv", index=False)
    result["atoms"].to_csv(output / "atoms.csv", index=False)
    metrics.to_csv(output / "band_metrics.csv", index=False)
    energy.to_csv(output / "scale_energy.csv")
    np.savez_compressed(output / "solution.npz", source_xyz_km=grid["source_xyz_km"], moments=solution["moments"],
                        coefficients=result["coefficients"])
    np.savez_compressed(output / "maps.npz", **maps)
    best_a, best_b = result["best_stage_a"], result["best_stage_b"]
    chosen = best_b if result["used_sparse"] else best_a
    summary = {
        "reference_run": str(reference), "n_atoms": int(len(table)),
        "external_field": data["external_field"], "external_knot_s": data["external_knot_s"],
        "score_external": data["score_external"], "wavelengths_km": list(args.wavelengths),
        "orientations": args.orientations, "dipole_penalties": args.dipole_penalties,
        "dipole_baseline_cv": {k: v for k, v in baseline.items() if k.endswith("_nt") and k != "fold_vector_rmse_nt"},
        "stage_a_best": {k: float(best_a[k]) for k in ("tau0", "beta", "cost_nt", "vector_rmse_Br_nt",
                                                       "vector_rmse_Btheta_nt", "vector_rmse_Bphi_nt", "gradient_rmse_nt")},
        "stage_b_best": None if best_b is None else {k: float(best_b[k]) for k in (
            "strength_factor", "epsilon_factor", "cost_nt", "vector_rmse_Br_nt", "vector_rmse_Btheta_nt",
            "vector_rmse_Bphi_nt", "gradient_rmse_nt")},
        "used_sparse": result["used_sparse"], "selected_cv_nt": float(chosen["cost_nt"]),
        "atoms_holding_90pct_energy": share, "striping_index": stripes, "search_seconds": elapsed,
        "n_test_passes": int(data.get("n_test_passes", 0)), "stratified": bool(data.get("stratified")),
        "quality_weights": None if not args.quality_weights else list(args.quality_weights),
        "flagged_passes": int(len(flagged)), "test_by_flag": test_by_flag,
        "test_atoms": None if test is None else {k: v for k, v in test.items() if k != "fold_vector_rmse_nt"},
        "test_reference_dipole": None if dipole_test is None else {
            k: v for k, v in dipole_test.items() if k != "fold_vector_rmse_nt"}}
    (output / "fit_phase_space.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps({k: summary[k] for k in ("dipole_baseline_cv", "stage_a_best", "stage_b_best", "used_sparse",
                                              "test_atoms", "test_reference_dipole", "flagged_passes", "test_by_flag",
                                              "atoms_holding_90pct_energy", "striping_index")}, indent=2, default=float))
    print("coefficient energy by wavelength and kind:\n", energy.round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lon, lat = maps["lon_deg"], maps["lat_deg"]
    lon = np.where(lon < lon[0], lon + 360, lon)
    for key in [k for k in maps if k.startswith("rtp_")]:
        altitude = key[4:]
        fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), constrained_layout=True)
        panels = [(maps[key][..., c], name, "RdBu_r") for c, name in enumerate(("Br", "Btheta", "Bphi"))]
        panels.append((maps[f"total_{altitude}"], "|B|", "viridis"))
        for ax, (values, name, cmap) in zip(axes, panels):
            limit = np.nanpercentile(np.abs(values), 99)
            mesh = ax.pcolormesh(lon, lat, values, cmap=cmap, shading="auto", vmin=0 if name == "|B|" else -limit, vmax=limit)
            ax.set_title(f"{name} at {altitude} (phase-space atoms)")
            ax.set_aspect("equal")
            fig.colorbar(mesh, ax=ax, label="nT")
        fig.savefig(output / f"map_{altitude}.png", dpi=140)
        plt.close(fig)
    atoms = result["atoms"].assign(energy=lambda t: t.coefficient**2)
    scales = sorted(atoms.wavelength_km.unique(), reverse=True)
    fig, axes = plt.subplots(1, len(scales), figsize=(4.3 * len(scales), 4.2), constrained_layout=True)
    for ax, wavelength in zip(np.atleast_1d(axes), scales):
        cell = atoms[atoms.wavelength_km == wavelength].groupby(["lon_deg", "lat_deg"], as_index=False)["energy"].sum()
        cell["lon_deg"] = np.where(cell.lon_deg < lon[0] - 1, cell.lon_deg + 360, cell.lon_deg)
        sc = ax.scatter(cell.lon_deg, cell.lat_deg, c=np.sqrt(cell.energy), s=12 + 4000 / wavelength, cmap="magma_r",
                        marker="s")
        ax.set_title(f"{wavelength:g} km atoms: sqrt(energy)")
        ax.set_xlim(lon[0], lon[-1])
        ax.set_ylim(lat[0], lat[-1])
        ax.set_aspect("equal")
        fig.colorbar(sc, ax=ax)
    fig.savefig(output / "phase_space_energy.png", dpi=140)
    plt.close(fig)
    print(f"outputs in {output}")


if __name__ == "__main__":
    main()
