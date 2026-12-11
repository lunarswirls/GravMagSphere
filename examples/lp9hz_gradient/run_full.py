#!/usr/bin/env python3
"""Full adopted Reiner Gamma pipeline, end to end, nightside (wake) passes only.

1. Wake-only 9 Hz regional dataset (cached; --rebuild rescans the archive).
2. Preliminary dipole fit (quick weight search) -> per-pass IMF drift.
3. Drift-stratified split (untouched test passes) with three drift classes.
4. Full dipole weight search: bands, vector/gradient, components, drift-class
   weights, alpha_l2 and the cross-track penalty.
5. Sparse phase-space atoms with those data weights: tau0 x beta grid, then the
   sparse stage; selection by CV only.
6. Test scores (overall, quiet, flagged) of the model fitted without the test passes.
7. Final refit with every pass (same hyperparameters) for the delivered maps.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
from gravmagpy import build_regional_9hz_dataset, load_regional_9hz_dataset, surface_maps  # noqa: E402
from gravmagpy.gradient_dipole import (COMPONENTS, MOMENT_UNIT_AM2, TEST_FOLD, band_metrics, build_system,  # noqa: E402
                                       sphere_dipole_grid,
                                       estimate_external_fields, pass_quality, predict_local, search_weights,
                                       striping_index)
from gravmagpy.phase_space import build_atoms, fit_phase_space, scale_energy, scale_tau, solve_dual, solve_sparse  # noqa: E402


def log_factory(path):
    def log(message):
        print(message, flush=True)
        with path.open("a") as stream:
            stream.write(message + "\n")
    return log


def drop_fold(record):
    return {k: v for k, v in record.items() if k != "fold_vector_rmse_nt"}


def plot(output, maps, history, metrics, atoms):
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
            ax.set_title(f"{name} at {altitude}")
            ax.set_xlabel("longitude (deg E)")
            ax.set_aspect("equal")
            fig.colorbar(mesh, ax=ax, label="nT")
        axes[0].set_ylabel("latitude (deg N)")
        fig.savefig(output / f"map_{altitude}.png", dpi=140)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    axes[0].plot(np.arange(1, len(history) + 1), history["cost_nt"], ".", label="evaluation")
    axes[0].plot(np.arange(1, len(history) + 1), history["cost_nt"].cummin(), "-", label="best so far")
    axes[0].set_xlabel("dipole weighting scheme evaluated")
    axes[0].set_ylabel("CV RMSE, held-out lowest passes (nT)")
    axes[0].set_ylim(top=min(history["cost_nt"].max(), 3 * history["cost_nt"].min()))
    axes[0].legend()
    sel = metrics.query("data == 'vector_external_removed'")
    for component, group in sel.groupby("component"):
        axes[1].plot(group["median_altitude_km"], group["observed_rms_nt"], "o-", label=f"observed {component}")
        axes[1].plot(group["median_altitude_km"], group["predicted_rms_nt"], "x--", label=f"model {component}")
    axes[1].set_xlabel("altitude (km)")
    axes[1].set_ylabel("RMS field, IMF removed (nT)")
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=7)
    fig.savefig(output / "search_and_altitude.png", dpi=140)
    plt.close(fig)
    energy = atoms.assign(energy=atoms.coefficient**2)
    scales = sorted(energy.wavelength_km.unique(), reverse=True)
    fig, axes = plt.subplots(1, len(scales), figsize=(4.3 * len(scales), 4.2), constrained_layout=True)
    for ax, wavelength in zip(np.atleast_1d(axes), scales):
        cell = energy[energy.wavelength_km == wavelength].groupby(["lon_deg", "lat_deg"], as_index=False)["energy"].sum()
        sc = ax.scatter(np.where(cell.lon_deg < lon[0] - 1, cell.lon_deg + 360, cell.lon_deg), cell.lat_deg,
                        c=np.sqrt(cell.energy), s=12 + 4000 / wavelength, cmap="magma_r", marker="s")
        ax.set_title(f"{wavelength:g} km atoms: sqrt(energy)")
        ax.set_xlim(lon[0], lon[-1])
        ax.set_ylim(lat[0], lat[-1])
        ax.set_aspect("equal")
        fig.colorbar(sc, ax=ax)
    fig.savefig(output / "phase_space_energy.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=str(HERE / "output/reiner_gamma_crosstrack/dataset_9hz.csv"),
                        help="wake-only regional dataset (built if missing or with --rebuild)")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--archive", default="/Volumes/T9/moon/lp_mager_pseudocal/data/mag_9hz_pcal")
    parser.add_argument("--attitude-dir", default=str(Path.home() / "Projects/moon/LP_mag/sc_info/attitude/DATA"))
    parser.add_argument("--data-bounds", nargs=4, type=float, default=(296, 1, 308, 14))
    parser.add_argument("--spacing-km", type=float, default=10.0)
    parser.add_argument("--depth-km", type=float, default=5.0)
    parser.add_argument("--band-edges", nargs="+", type=float, default=(0, 25, 60, 100, 250))
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--drift-classes", type=int, default=3)
    parser.add_argument("--prelim-initial", type=int, default=16)
    parser.add_argument("--prelim-refine", type=int, default=20)
    parser.add_argument("--n-initial", type=int, default=32)
    parser.add_argument("--n-refine", type=int, default=60)
    parser.add_argument("--tau0", nargs="+", type=float, default=(1.0, 3.1623, 10.0))
    parser.add_argument("--beta", nargs="+", type=float, default=(-1.5, -1.0, -0.5))
    parser.add_argument("--strength-factors", nargs="+", type=float, default=(2.0, 4.0, 8.0))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory-mib", type=float, default=46080)
    parser.add_argument("--low-rank-folds", action="store_true",
                        help="store CV folds as whitened rows, not matrices (exact; for large regions)")
    parser.add_argument("--resume-final", action="store_true",
                        help="skip stages 2-6 and redo the final refit from the saved state.json")
    parser.add_argument("--output", default=str(HERE / "output/reiner_gamma_full"))
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    log = log_factory(output / "run.log")
    t_start = time.perf_counter()

    # 1. dataset
    dataset = Path(args.dataset)
    if args.rebuild or not dataset.exists():
        from run import default_kernels
        dataset = output / "dataset_9hz.csv"
        build_regional_9hz_dataset(args.archive, dataset, bounds=args.data_bounds, attitude_dir=args.attitude_dir,
                                   kernels=default_kernels(), workers=8, wake=True)
    observations = load_regional_9hz_dataset(dataset)
    table = observations["table"]
    if "in_wake" in table and not table["in_wake"].all():
        raise ValueError("this pipeline is nightside-only: the dataset contains non-wake samples")
    log(f"[1] dataset {dataset}: {len(table)} samples, {table.pass_id.nunique()} wake passes, "
        f"{table.altitude_km.min():.1f}-{table.altitude_km.max():.1f} km")
    common = dict(bounds=args.data_bounds, spacing_km=args.spacing_km, depth_km=args.depth_km,
                  band_edges_km=tuple(args.band_edges), seed=args.seed, max_memory_mib=args.memory_mib,
                  external_field="linear", test_fraction=args.test_fraction, low_rank_folds=args.low_rank_folds)

    state_path = output / "state.json"
    if args.resume_final:
        state = json.loads(state_path.read_text())
        drift = pd.read_csv(output / "pass_drift.csv", index_col=0).iloc[:, 0].reindex(
            table["pass_id"].to_numpy()).to_numpy()
        weights = {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in state["weights"].items()}
        best_a = pd.Series(state["stage_a"])
        strength, typical = state["strength"], state["typical"]
        grid = sphere_dipole_grid(args.data_bounds, spacing_km=args.spacing_km, depth_km=args.depth_km)
        phi, atoms = build_atoms(grid, wavelengths_km=(200.0, 100.0, 50.0, 30.0), orientations=4)
        search_history = pd.read_csv(output / "dipole_search_history.csv")
        test, dipole_test, by_flag, chosen_cost, cv_dipoles, n_test = (
            state["test"], state["dipole_test"], state["by_flag"], state["chosen_cv"], state["cv_dipoles"],
            state["n_test"])
        log("[resume] loaded state.json; redoing the final refit")
    else:
        (drift, weights, best_a, strength, typical, phi, atoms, search_history, test, dipole_test, by_flag,
         chosen_cost, cv_dipoles, n_test) = stages_2_to_6(args, observations, table, common, log, output)
        state_path.write_text(json.dumps(dict(
            weights={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in weights.items()},
            stage_a={k: float(best_a[k]) for k in ("tau0", "beta", "cost_nt")}, strength=strength, typical=typical,
            test=test, dipole_test=dipole_test, by_flag=by_flag, chosen_cv=chosen_cost, cv_dipoles=cv_dipoles,
            n_test=n_test), indent=2, default=float) + "\n")
    final_stage(args, observations, common, drift, weights, best_a, strength, typical, phi, atoms, search_history,
                test, dipole_test, by_flag, chosen_cost, cv_dipoles, n_test, dataset, table, output, log, t_start)


def stages_2_to_6(args, observations, table, common, log, output):
    # 2. preliminary dipole fit -> per-pass drift
    t0 = time.perf_counter()
    data, grid, system, _, _ = build_system(observations, **common)
    prelim = search_weights(system, n_initial=args.prelim_initial, n_refine=args.prelim_refine, seed=args.seed)
    matrix, rhs = system.assemble(prelim["weights"])
    model = system.solve_l2(system.with_constraints(matrix, prelim["weights"]), rhs, prelim["weights"]["alpha_l2"])
    external = estimate_external_fields(data, predict_local(data["xyz_km"], grid, model))
    drift_by_pass = pd.Series(np.linalg.norm(external[["dbx_ext_nt_per_100s", "dby_ext_nt_per_100s",
                                                       "dbz_ext_nt_per_100s"]].to_numpy(), axis=1),
                              index=external["pass_id"])
    drift_by_pass.rename("drift_nt_per_100s").to_csv(output / "pass_drift.csv")
    drift = drift_by_pass.reindex(table["pass_id"].to_numpy()).to_numpy()
    log(f"[2] preliminary dipole fit: CV {prelim['best']['cost_nt']:.4f} nT; per-pass drift median "
        f"{drift_by_pass.median():.2f} nT/100 s [{time.perf_counter() - t0:.0f}s]")
    del system

    # 3-4. stratified split, drift classes, full dipole weight search
    t0 = time.perf_counter()
    data, grid, system, screening, _ = build_system(observations, stratify=drift, quality=drift,
                                                    quality_classes=args.drift_classes, **common)
    screening.to_csv(output / "screening.csv", index=False)
    search = search_weights(system, n_initial=args.n_initial, n_refine=args.n_refine, seed=args.seed)
    search["history"].to_csv(output / "dipole_search_history.csv", index=False)
    weights = search["weights"]
    best = search["best"]
    log(f"[3-4] drift-stratified split ({data['n_test_passes']} test passes); dipole search {len(search['history'])} "
        f"evaluations: CV {best['cost_nt']:.4f} nT (Br {best['vector_rmse_Br_nt']:.3f} Bt {best['vector_rmse_Btheta_nt']:.3f} "
        f"Bp {best['vector_rmse_Bphi_nt']:.3f}); band {np.round(weights['band'], 3).tolist()}, vector "
        f"{weights['type'][0]:.3g}, components {np.round(weights['component'], 3).tolist()}, drift classes "
        f"{np.round(weights['quality'], 3).tolist()}, alpha_l2 {weights['alpha_l2']:.3g}, alpha_ct "
        f"{weights['alpha_crosstrack']:.3g} [{time.perf_counter() - t0:.0f}s]")
    matrix, rhs = system.assemble(weights)
    dipole_model = system.solve_l2(system.with_constraints(matrix, weights), rhs, weights["alpha_l2"])
    dipole_test = system.test_score(dipole_model)

    # 5. sparse phase-space atoms
    t0 = time.perf_counter()
    phi, atoms = build_atoms(grid, wavelengths_km=(200.0, 100.0, 50.0, 30.0), orientations=4)
    result = fit_phase_space(system, weights, phi, atoms, tau0_grid=args.tau0, beta_grid=args.beta,
                             strength_factors=tuple(args.strength_factors), epsilon_factors=(0.05,),
                             progress=lambda row: log(f"    atoms {row['stage']}: CV {row['cost_nt']:.4f}"))
    result["history"].to_csv(output / "atom_search_history.csv", index=False)
    chosen = result["best_stage_b"] if result["used_sparse"] else result["best_stage_a"]
    best_a = result["best_stage_a"]
    strength = float(chosen["strength_factor"]) if result["used_sparse"] else None
    log(f"[5] atoms: stage A tau0 {best_a['tau0']:.3g} beta {best_a['beta']:+.1f} CV {best_a['cost_nt']:.4f}; selected "
        f"{'sparse x%g' % strength if strength else 'stage A'} CV {chosen['cost_nt']:.4f} [{time.perf_counter() - t0:.0f}s]")

    # 6. test scores (model fitted without the test passes)
    model = result["model"]
    test = system.test_score(model)
    prediction = predict_local(data["xyz_km"], grid, model)
    quality = pass_quality(data, prediction)
    flagged = set(quality.loc[quality.flagged, "pass_id"])
    test_passes = set(np.unique(data["pass_id"][data["sample_fold"] == TEST_FOLD]))
    by_flag = {name: drop_fold(system.test_score(model, passes=p)) | {"passes": len(p)}
               for name, p in (("quiet", test_passes - flagged), ("flagged", test_passes & flagged)) if p}
    log(f"[6] TEST atoms {test['vector_rmse_nt']:.4f} nT (Br {test['vector_rmse_Br_nt']:.3f} Bt {test['vector_rmse_Btheta_nt']:.3f} "
        f"Bp {test['vector_rmse_Bphi_nt']:.3f}); dipoles {dipole_test['vector_rmse_nt']:.4f}; quiet "
        f"{by_flag.get('quiet', {}).get('vector_rmse_nt', np.nan):.4f} ({len(test_passes - flagged)} passes), flagged "
        f"{by_flag.get('flagged', {}).get('vector_rmse_nt', np.nan):.4f} ({len(test_passes & flagged)})")
    tested_moments = model.reshape(-1, 3) * MOMENT_UNIT_AM2
    np.savez_compressed(output / "solution_without_test.npz", source_xyz_km=grid["source_xyz_km"], moments=tested_moments,
                        coefficients=result["coefficients"])
    cv_dipoles = {k: float(best[k]) for k in best.index if k.endswith("_nt") and k not in ("cost_nt", "fold_vector_rmse_nt")}
    return (drift, weights, best_a, strength, result["typical_normalized_amplitude"], phi, atoms, search["history"],
            drop_fold(test), drop_fold(dipole_test), by_flag, float(chosen["cost_nt"]), cv_dipoles,
            int(data["n_test_passes"]))


def final_stage(args, observations, common, drift, weights, best_a, strength, typical, phi, atoms, search_history,
                test, dipole_test, by_flag, chosen_cost, cv_dipoles, n_test, dataset, table, output, log, t_start):
    # 7. final refit with every pass, same hyperparameters
    t0 = time.perf_counter()
    data_all, grid_all, system_all, _, _ = build_system(observations, quality=drift, quality_classes=args.drift_classes,
                                                        **dict(common, test_fraction=0.0))
    matrix, rhs = system_all.assemble(weights)
    tau = scale_tau(atoms, best_a["tau0"], best_a["beta"])
    final, coefficients = solve_dual(matrix, rhs, phi, tau**2)
    if strength:
        final, coefficients, _ = solve_sparse(matrix, rhs, phi, tau, strength * typical, 0.05 * typical,
                                              initial=coefficients, iterations=30)
    prediction_all = predict_local(data_all["xyz_km"], grid_all, final)
    solution = {"grid": grid_all, "source_xyz_km": grid_all["source_xyz_km"],
                "moments": final.reshape(-1, 3) * MOMENT_UNIT_AM2}
    low = round(float(np.median(data_all["altitude_km"][data_all["band"] == data_all["holdout_band"]])), 1)
    maps = surface_maps(solution, bounds=args.data_bounds, altitudes_km=(0.0, low))
    stripes = {key[4:]: {"all": striping_index(maps, key[4:]),
                         "background": striping_index(maps, key[4:], background_quantile=0.5)}
               for key in maps if key.startswith("rtp_")}
    metrics = band_metrics(data_all, prediction_all)
    quality_all = pass_quality(data_all, prediction_all)
    external_all = estimate_external_fields(data_all, prediction_all)
    atoms_out = atoms.assign(coefficient=coefficients, tau=tau)
    energy, share = scale_energy(atoms_out)
    log(f"[7] final refit with all {len(np.unique(data_all['pass_id']))} passes "
        f"[{time.perf_counter() - t0:.0f}s]; peak |B| at {low:g} km {maps[f'total_{low:g}km'].max():.1f} nT")

    # outputs
    np.savez_compressed(output / "solution.npz", source_xyz_km=grid_all["source_xyz_km"], moments=solution["moments"],
                        coefficients=coefficients)
    np.savez_compressed(output / "maps.npz", **maps)
    metrics.to_csv(output / "band_metrics.csv", index=False)
    quality_all.to_csv(output / "pass_quality.csv", index=False)
    external_all.to_csv(output / "external_fields.csv", index=False)
    atoms_out.to_csv(output / "atoms.csv", index=False)
    table_out = data_all["table"][["utc", "tt2000_ns", "pass_id", "lat_deg", "lon_deg"]].copy()
    table_out["altitude_km"] = data_all["altitude_km"]
    table_out["pass_flagged"] = np.isin(data_all["pass_id"], list(set(quality_all.loc[quality_all.flagged, "pass_id"])))
    for c, component in enumerate(COMPONENTS):
        table_out[f"observed_{component}_nt"] = data_all["vector_nt"][:, c]
        table_out[f"predicted_{component}_nt"] = prediction_all[:, c]
    table_out.to_csv(output / "predictions.csv", index=False)
    summary = {
        "data": {"dataset": str(dataset), "samples": int(len(table)), "passes": int(table.pass_id.nunique()),
                 "environment": "wake/nightside only", "bounds": list(args.data_bounds)},
        "grid": {"spacing_km": args.spacing_km, "depth_km": args.depth_km, "dipoles": int(len(grid_all["source_xyz_km"])),
                 "atoms": int(len(atoms))},
        "weights": {"band": weights["band"].tolist(), "vector_vs_gradient": float(weights["type"][0]),
                    "component_Br_Btheta_Bphi": weights["component"].tolist(),
                    "drift_classes_quiet_to_disturbed": weights["quality"].tolist(),
                    "alpha_l2": weights["alpha_l2"], "alpha_crosstrack": weights["alpha_crosstrack"]},
        "atom_prior": {"tau0": float(best_a["tau0"]), "beta": float(best_a["beta"]), "sparse_strength_factor": strength},
        "cv": {"dipoles": cv_dipoles, "atoms_selected_nt": chosen_cost},
        "test": {"passes": n_test, "atoms": test, "dipoles": dipole_test, "atoms_by_flag": by_flag},
        "final_all_passes": {"striping_index": stripes, "peak_total_nt": {k[6:]: float(maps[k].max()) for k in maps
                                                                          if k.startswith("total_")},
                             "flagged_passes": int(quality_all.flagged.sum()),
                             "short_passes": int((quality_all.status == "short").sum()),
                             "atoms_holding_90pct_energy": share},
        "runtime_s": time.perf_counter() - t_start}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    plot(output, maps, search_history, metrics, atoms_out)
    log(f"done in {summary['runtime_s'] / 60:.1f} min; outputs in {output}")


if __name__ == "__main__":
    main()
