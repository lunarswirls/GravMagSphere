#!/usr/bin/env python3
"""Historical Reiner Gamma pipeline for nightside (wake) passes.

The preliminary drift fit sees all passes. Use validate_passes.py for validation.

1. Wake-only 9 Hz regional dataset (cached; --rebuild rescans the archive).
2. Preliminary dipole fit (quick weight search) -> per-pass IMF drift.
3. Drift-stratified split (exploratory test passes) with three drift classes.
4. Full dipole weight search: bands, vector/gradient, components, drift-class
   weights, alpha_l2 and the cross-track penalty.
5. Sparse phase-space atoms with those data weights: tau0 x beta grid, then the
   sparse stage; selection by CV only.
6. Test scores (overall, quiet, flagged) of the model fitted without the test passes.
7. Final refit with every pass (same hyperparameters) for the delivered maps.

Restartable: a rerun with the same --output and settings resumes from the last checkpoint (pass_drift.csv after
stage 2, stage34.json after 3-4, atom_rows.jsonl after every stage-5 evaluation, stage5.npz/json after 5,
state.json after 6, final_model.npz after the stage-7 solve). config.json guards against mixing settings;
--fresh ignores the checkpoints. Runs from before the checkpoints resume from dipole_search_history.csv and the
'atoms' CV lines of run.log.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
from gravmagpy import build_regional_9hz_dataset, load_regional_9hz_dataset, surface_maps  # noqa: E402
from gravmagpy.gradient_dipole import (COMPONENTS, MOMENT_UNIT_AM2, TEST_FOLD, _weights_from_vector,  # noqa: E402
                                       band_metrics, build_system, sphere_dipole_grid,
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


def plot(output, maps, history, metrics, atoms, *, overlay=None, map_title=None):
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
            label = "surface (30 km FWHM)" if altitude == "0km_smoothed" else altitude
            ax.set_title(f"{name} at {label}")
            ax.set_xlabel("longitude (deg E)")
            ax.set_aspect("equal")
            if overlay is not None:
                overlay(ax)
            fig.colorbar(mesh, ax=ax, label="nT")
        axes[0].set_ylabel("latitude (deg N)")
        if map_title:
            suffix = "   •   Raw surface diagnostic, susceptible to grid artifacts" if altitude == "0km" else ""
            fig.suptitle(map_title + suffix)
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
    if atoms is not None:
        plot_phase_space_energy(output, lon, lat, atoms, overlay=overlay, map_title=map_title)


def plot_phase_space_energy(output, lon, lat, atoms, *, overlay=None, map_title=None):
    import matplotlib.pyplot as plt

    energy = atoms.assign(energy=atoms.coefficient**2)
    scales = sorted(energy.wavelength_km.unique(), reverse=True)
    fig, axes = plt.subplots(1, len(scales), figsize=(5 * len(scales), 4.2), constrained_layout=True)
    for ax, wavelength in zip(np.atleast_1d(axes), scales):
        band = energy[energy.wavelength_km == wavelength]
        spacing = np.median(np.diff(np.unique(band.east_km)))
        cell = band.groupby(["lon_deg", "lat_deg"], as_index=False)["energy"].sum()
        sc = ax.scatter(np.where(cell.lon_deg < lon[0] - 1, cell.lon_deg + 360, cell.lon_deg), cell.lat_deg,
                        c=np.sqrt(cell.energy), s=12 + 4000 / wavelength, cmap="magma_r", marker="s")
        ax.set_title(f"{spacing:g} km spacing · λ = {wavelength:g} km")
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_xlim(lon[0], lon[-1])
        ax.set_ylim(lat[0], lat[-1])
        ax.set_aspect("equal")
        if overlay is not None:
            overlay(ax)
        cax = ax.inset_axes([1.04, 0, 0.05, 1])
        fig.colorbar(sc, cax=cax, label=r"$\sqrt{\mathrm{energy}}$")
    if map_title:
        fig.suptitle(map_title)
    fig.savefig(output / "phase_space_energy.png", dpi=140)
    plt.close(fig)


CONFIG_KEYS = ("data_bounds", "spacing_km", "depth_km", "band_edges", "test_fraction", "drift_classes", "prelim_initial",
               "prelim_refine", "n_initial", "n_refine", "tau0", "beta", "strength_factors", "seed", "low_rank_folds")
EPSILON_FACTORS = (0.05,)
ATOM_WAVELENGTHS_KM = (200.0, 100.0, 50.0, 30.0)


def to_json(value):
    if isinstance(value, dict):
        return {k: to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [to_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else float(value)
    return value


def write_json(path, value):
    """Atomic write (a run killed mid-write leaves the previous file)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(to_json(value), indent=2) + "\n")
    tmp.replace(path)


def weights_from_json(record):
    return {k: (np.asarray(v, float) if isinstance(v, list) else v) for k, v in record.items()}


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
    parser.add_argument("--sparse-only", action="store_true",
                        help="select the lowest-CV sparse candidate even if the Gaussian prior scores better")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory-mib", type=float, default=46080)
    parser.add_argument("--low-rank-folds", action="store_true",
                        help="store CV folds as whitened rows, not matrices (exact; for large regions)")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore checkpoints in --output and recompute every stage (they are overwritten)")
    parser.add_argument("--resume-final", action="store_true",
                        help="(kept for old job scripts; resuming from checkpoints is now automatic)")
    parser.add_argument("--output", default=str(HERE / "output/reiner_gamma_full"))
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    log = log_factory(output / "run.log")
    t_start = time.perf_counter()

    # restart safety: checkpoints are only reused for the same settings
    config = {k: to_json(getattr(args, k)) for k in CONFIG_KEYS}
    config["sparse_only"] = args.sparse_only
    config_path = output / "config.json"
    resume = not args.fresh
    if resume and config_path.exists():
        saved = json.loads(config_path.read_text())
        saved.setdefault("sparse_only", False)
        changed = {k: (saved.get(k), v) for k, v in config.items() if saved.get(k) != v}
        if changed:
            raise SystemExit(f"{output} holds checkpoints of a run with other settings {changed}; "
                             f"use another --output or --fresh")
    elif resume and any((output / f).exists() for f in ("pass_drift.csv", "dipole_search_history.csv", "state.json")):
        log(f"[resume] {output} has checkpoints but no config.json: assuming they were made with these settings")
    if resume and not (output / "stage5.json").exists():
        recover_atom_rows(args, output, log)            # before this run adds its own [3-4] line to run.log
    write_json(config_path, config)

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
    if resume and state_path.exists():
        state = json.loads(state_path.read_text())
        drift = pd.read_csv(output / "pass_drift.csv", index_col=0).iloc[:, 0].reindex(
            table["pass_id"].to_numpy()).to_numpy()
        weights = weights_from_json(state["weights"])
        best_a = pd.Series(state["stage_a"])
        strength, typical = state["strength"], state["typical"]
        grid = sphere_dipole_grid(args.data_bounds, spacing_km=args.spacing_km, depth_km=args.depth_km)
        phi, atoms = build_atoms(grid, wavelengths_km=ATOM_WAVELENGTHS_KM, orientations=4)
        search_history = pd.read_csv(output / "dipole_search_history.csv")
        test, dipole_test, by_flag, chosen_cost, cv_dipoles, n_test = (
            state["test"], state["dipole_test"], state["by_flag"], state["chosen_cv"], state["cv_dipoles"],
            state["n_test"])
        log("[resume] stages 2-6 from state.json")
    else:
        (drift, weights, best_a, strength, typical, phi, atoms, search_history, test, dipole_test, by_flag,
         chosen_cost, cv_dipoles, n_test) = stages_2_to_6(args, observations, table, common, log, output, resume)
        write_json(state_path, dict(
            weights=weights, stage_a={k: float(best_a[k]) for k in ("tau0", "beta", "cost_nt")}, strength=strength,
            typical=typical, test=test, dipole_test=dipole_test, by_flag=by_flag, chosen_cv=chosen_cost,
            cv_dipoles=cv_dipoles, n_test=n_test))
    final_stage(args, observations, common, drift, weights, best_a, strength, typical, phi, atoms, search_history,
                test, dipole_test, by_flag, chosen_cost, cv_dipoles, n_test, dataset, table, output, log, t_start,
                resume)


def recover_atom_rows(args, output, log):
    """Stage-5 evaluations of an interrupted run: atom_rows.jsonl (written per evaluation), else
    atom_search_history.csv, else the 'atoms A/B: CV' lines of run.log after its last [3-4] line (runs from
    before the per-evaluation checkpoints; CV to 4 decimals, grid order beta x tau0 then strength x epsilon)."""
    rows_path = output / "atom_rows.jsonl"
    if rows_path.exists():
        return [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()], "atom_rows.jsonl"
    if (output / "atom_search_history.csv").exists():
        history = pd.read_csv(output / "atom_search_history.csv")
        rows = [{k: v for k, v in r.items() if not (isinstance(v, float) and np.isnan(v))}
                for r in history.to_dict("records")]
    else:
        lines = (output / "run.log").read_text().splitlines() if (output / "run.log").exists() else []
        start = max((i for i, line in enumerate(lines) if line.startswith("[3-4]")), default=None)
        found = []
        if start is not None:
            for line in lines[start + 1:]:
                m = re.fullmatch(r"\s+atoms ([AB]): CV ([0-9.]+)", line)
                if not m:
                    break
                found.append((m.group(1), float(m.group(2))))
        grid_a = [(tau0, beta) for beta in args.beta for tau0 in args.tau0]
        grid_b = [(f, e) for f in args.strength_factors for e in EPSILON_FACTORS]
        rows = [dict(stage="A", tau0=t, beta=b, cost_nt=c, vector_rmse_nt=c, recovered="run.log")
                for (t, b), (_, c) in zip(grid_a, [x for x in found if x[0] == "A"])]
        cost_b = [c for stage, c in found if stage == "B"]
        if cost_b and len(rows) == len(grid_a):
            best = min(rows, key=lambda r: r["cost_nt"])
            rows += [dict(stage="B", tau0=best["tau0"], beta=best["beta"], strength_factor=f, epsilon_factor=e,
                          cost_nt=c, vector_rmse_nt=c, recovered="run.log") for (f, e), c in zip(grid_b, cost_b)]
    if rows:
        with rows_path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(to_json(row)) + "\n")
        return rows, "atom_search_history.csv" if (output / "atom_search_history.csv").exists() else "run.log"
    return [], None


def dipole_stages(args, observations, table, common, log, output, resume):
    """Estimate pass drift, tune the gridded dipoles and score the held-out passes."""
    # 2. preliminary dipole fit -> per-pass drift (checkpoint: pass_drift.csv)
    drift_path = output / "pass_drift.csv"
    if resume and drift_path.exists():
        drift_by_pass = pd.read_csv(drift_path, index_col=0).iloc[:, 0]
        log(f"[resume] [2] per-pass drift from pass_drift.csv ({len(drift_by_pass)} passes)")
    else:
        t0 = time.perf_counter()
        data, grid, system, _, _ = build_system(observations, **common)
        prelim = search_weights(system, n_initial=args.prelim_initial, n_refine=args.prelim_refine, seed=args.seed)
        matrix, rhs = system.assemble(prelim["weights"])
        model = system.solve_l2(system.with_constraints(matrix, prelim["weights"]), rhs, prelim["weights"]["alpha_l2"])
        external = estimate_external_fields(data, predict_local(data["xyz_km"], grid, model))
        drift_by_pass = pd.Series(np.linalg.norm(external[["dbx_ext_nt_per_100s", "dby_ext_nt_per_100s",
                                                           "dbz_ext_nt_per_100s"]].to_numpy(), axis=1),
                                  index=external["pass_id"])
        tmp = output / "pass_drift.csv.tmp"
        drift_by_pass.rename("drift_nt_per_100s").to_csv(tmp)
        tmp.replace(drift_path)
        log(f"[2] preliminary dipole fit: CV {prelim['best']['cost_nt']:.4f} nT; per-pass drift median "
            f"{drift_by_pass.median():.2f} nT/100 s [{time.perf_counter() - t0:.0f}s]")
        del system, data, grid, matrix, rhs
    drift = drift_by_pass.reindex(table["pass_id"].to_numpy()).to_numpy()

    # 3-4. stratified split, drift classes, full dipole weight search (checkpoint: stage34.json)
    t0 = time.perf_counter()
    data, grid, system, screening, timings = build_system(observations, stratify=drift, quality=drift,
                                                          quality_classes=args.drift_classes, **common)
    stage34_path = output / "stage34.json"
    history_path = output / "dipole_search_history.csv"
    if resume and stage34_path.exists():
        stage34 = json.loads(stage34_path.read_text())
        weights, best = weights_from_json(stage34["weights"]), pd.Series(stage34["best"])
        search_history = pd.read_csv(history_path)
        dipole_test = stage34["dipole_test"]
        log(f"[resume] [3-4] weights and dipole test score from stage34.json (system rebuilt "
            f"[{time.perf_counter() - t0:.0f}s])")
    else:
        if resume and history_path.exists():
            # finished search of a run from before stage34.json: the best row's parameters give the weights
            search_history = pd.read_csv(history_path)
            names = [c for c in search_history.columns if c.startswith("log10_")]
            best = search_history.loc[search_history["cost_nt"].idxmin()]
            weights = _weights_from_vector([best[n] for n in names], names, system.nbands, nquality=system.nquality)
            source = f"from dipole_search_history.csv ({len(search_history)} evaluations, system rebuilt " \
                     f"[{time.perf_counter() - t0:.0f}s])"
        else:
            screening.to_csv(output / "screening.csv", index=False)
            search = search_weights(system, n_initial=args.n_initial, n_refine=args.n_refine, seed=args.seed)
            search_history, weights, best = search["history"], search["weights"], search["best"]
            search_history.to_csv(history_path, index=False)
            source = f"{len(search_history)} evaluations [{time.perf_counter() - t0:.0f}s]"
        log(f"[3-4] drift-stratified split ({data['n_test_passes']} test passes); dipole search {source}: CV "
            f"{best['cost_nt']:.4f} nT (Br {best['vector_rmse_Br_nt']:.3f} Bt {best['vector_rmse_Btheta_nt']:.3f} "
            f"Bp {best['vector_rmse_Bphi_nt']:.3f}); band {np.round(weights['band'], 3).tolist()}, vector "
            f"{weights['type'][0]:.3g}, components {np.round(weights['component'], 3).tolist()}, drift classes "
            f"{np.round(weights['quality'], 3).tolist()}, alpha_l2 {weights['alpha_l2']:.3g}, alpha_ct "
            f"{weights['alpha_crosstrack']:.3g}")
        matrix, rhs = system.assemble(weights)
        dipole_model = system.solve_l2(system.with_constraints(matrix, weights), rhs, weights["alpha_l2"])
        dipole_test = drop_fold(system.test_score(dipole_model))
        del matrix, rhs, dipole_model
        write_json(stage34_path, dict(weights=weights, best=drop_fold(best.to_dict()), dipole_test=dipole_test))

    return data, grid, system, drift, weights, best, search_history, dipole_test


def stages_2_to_6(args, observations, table, common, log, output, resume):
    data, grid, system, drift, weights, best, search_history, dipole_test = dipole_stages(
        args, observations, table, common, log, output, resume)
    # 5. sparse phase-space atoms (checkpoints: atom_rows.jsonl per evaluation, stage5.npz + stage5.json)
    t0 = time.perf_counter()
    phi, atoms = build_atoms(grid, wavelengths_km=ATOM_WAVELENGTHS_KM, orientations=4)
    stage5_path, stage5_npz = output / "stage5.json", output / "stage5.npz"
    if resume and stage5_path.exists() and stage5_npz.exists():
        stage5 = json.loads(stage5_path.read_text())
        with np.load(stage5_npz) as f:
            model, coefficients = f["model"], f["coefficients"]
        best_a, chosen = pd.Series(stage5["best_stage_a"]), pd.Series(stage5["chosen"])
        strength, typical = stage5["strength"], stage5["typical"]
        log(f"[resume] [5] atom model from stage5.npz (stage A tau0 {best_a['tau0']:.3g} beta {best_a['beta']:+.1f}; "
            f"selected {'sparse x%g' % strength if strength else 'stage A'} CV {chosen['cost_nt']:.4f})")
    else:
        completed, source = recover_atom_rows(args, output, log) if resume else ([], None)
        if completed:
            log(f"[resume] [5] {len(completed)} atom evaluations from {source}: "
                + ", ".join(f"{r['stage']} {r['cost_nt']:.4f}" for r in completed))
        rows_path = output / "atom_rows.jsonl"
        if not resume or not completed:
            rows_path.write_text("")

        def progress(row):
            with rows_path.open("a") as stream:
                stream.write(json.dumps(to_json(row)) + "\n")
            log(f"    atoms {row['stage']}: CV {row['cost_nt']:.4f}")

        result = fit_phase_space(system, weights, phi, atoms, tau0_grid=args.tau0, beta_grid=args.beta,
                                 strength_factors=tuple(args.strength_factors), epsilon_factors=EPSILON_FACTORS,
                                 progress=progress, completed=completed, sparse_only=args.sparse_only)
        result["history"].to_csv(output / "atom_search_history.csv", index=False)
        chosen = result["best_stage_b"] if result["used_sparse"] else result["best_stage_a"]
        best_a = result["best_stage_a"]
        strength = float(chosen["strength_factor"]) if result["used_sparse"] else None
        typical = result["typical_normalized_amplitude"]
        model, coefficients = result["model"], result["coefficients"]
        tmp = output / "stage5.tmp.npz"
        np.savez(tmp, model=model, coefficients=coefficients)
        tmp.replace(stage5_npz)
        write_json(stage5_path, dict(best_stage_a=drop_fold(best_a.to_dict()), chosen=drop_fold(chosen.to_dict()),
                                     strength=strength, typical=typical))
        log(f"[5] atoms: stage A tau0 {best_a['tau0']:.3g} beta {best_a['beta']:+.1f} CV {best_a['cost_nt']:.4f}; "
            f"selected {'sparse x%g' % strength if strength else 'stage A'} CV {chosen['cost_nt']:.4f} "
            f"[{time.perf_counter() - t0:.0f}s]")

    # 6. test scores (model fitted without the test passes)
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
                        coefficients=coefficients)
    cv_dipoles = {k: float(best[k]) for k in best.index if k.endswith("_nt") and k not in ("cost_nt", "fold_vector_rmse_nt")}
    return (drift, weights, best_a, strength, typical, phi, atoms, search_history,
            drop_fold(test), drop_fold(dipole_test), by_flag, float(chosen["cost_nt"]), cv_dipoles,
            int(data["n_test_passes"]))


def final_stage(args, observations, common, drift, weights, best_a, strength, typical, phi, atoms, search_history,
                test, dipole_test, by_flag, chosen_cost, cv_dipoles, n_test, dataset, table, output, log, t_start,
                resume=False):
    # 7. final refit with every pass, same hyperparameters (checkpoint: final_model.npz)
    t0 = time.perf_counter()
    data_all, grid_all, system_all, _, _ = build_system(observations, quality=drift, quality_classes=args.drift_classes,
                                                        **dict(common, test_fraction=0.0))
    tau = scale_tau(atoms, best_a["tau0"], best_a["beta"])
    final_path = output / "final_model.npz"
    if resume and final_path.exists():
        with np.load(final_path) as f:
            final, coefficients = f["model"], f["coefficients"]
        log("[resume] [7] final model from final_model.npz")
    else:
        matrix, rhs = system_all.assemble(weights)
        final, coefficients = solve_dual(matrix, rhs, phi, tau**2)
        if strength:
            final, coefficients, _ = solve_sparse(matrix, rhs, phi, tau, strength * typical, 0.05 * typical,
                                                  initial=coefficients, iterations=30)
        del matrix, rhs
        tmp = output / "final_model.tmp.npz"
        np.savez(tmp, model=final, coefficients=coefficients)
        tmp.replace(final_path)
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
        "atom_prior": {"tau0": float(best_a["tau0"]), "beta": float(best_a["beta"]), "sparse_strength_factor": strength,
                       "sparse_only": args.sparse_only},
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
