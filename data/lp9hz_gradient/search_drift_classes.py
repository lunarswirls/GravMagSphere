#!/usr/bin/env python3
"""Re-search drift classes (number, boundaries) and their weights for the adopted sparse-atom model.

1. Per-pass IMF drift is recomputed from the adopted atom model, which was
   fitted without the test passes.
2. For K = 2, 3, 4 quantile classes of that drift, the class weights are
   searched by CV with the atom prior's stage A (Gaussian, fixed tau0/beta from
   the adopted model): neutral + Latin hypercube + Nelder-Mead.
3. The best (K, weights) by CV gets the sparse stage-B search and a final fit,
   scored once on the untouched test passes (overall, quiet and flagged).

The test split and folds stay those of the adopted model (stratified by the
earlier drift values) so the scores are directly comparable.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gravmagpy import load_regional_9hz_dataset, predict_dipole_grid_field  # noqa: E402
from gravmagpy.gradient_dipole import (COMPONENTS, MOMENT_UNIT_AM2, TEST_FOLD, build_system,  # noqa: E402
                                       estimate_external_fields, pass_quality, predict_local,
                                       prepare_multialtitude_data)
from gravmagpy.phase_space import build_atoms, evaluate_atoms, fit_phase_space, scale_tau  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adopted", default=str(HERE / "output/reiner_gamma_atoms_drift"))
    parser.add_argument("--reference", default=str(HERE / "output/reiner_gamma_crosstrack"))
    parser.add_argument("--old-metrics", default=str(HERE / "output/exclude_disturbed/pass_metrics.csv"))
    parser.add_argument("--classes", nargs="+", type=int, default=(2, 3, 4))
    parser.add_argument("--n-initial", type=int, default=10)
    parser.add_argument("--n-refine", type=int, default=20)
    parser.add_argument("--weight-range", nargs=2, type=float, default=(-2.0, 1.0))
    parser.add_argument("--strength-factors", nargs="+", type=float, default=(1.0, 2.0, 4.0))
    parser.add_argument("--output", default=str(HERE / "output/reiner_gamma_atoms_drift_search"))
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    adopted = json.loads((Path(args.adopted) / "fit_phase_space.json").read_text())
    reference = Path(args.reference)
    fit = json.loads((reference / "fit.json").read_text())
    settings = fit["metadata"]["args"]
    w = fit["weights"]
    base_weights = {"band": np.array(w["band"]), "type": np.array(w["type_vector_gradient"]),
                    "component": np.array(w["component_Br_Btheta_Bphi"]), "alpha_l2": w["alpha_l2"],
                    "alpha_crosstrack": w.get("alpha_crosstrack", 0.0)}
    tau0, beta = adopted["stage_a_best"]["tau0"], adopted["stage_a_best"]["beta"]
    observations = load_regional_9hz_dataset(reference / "dataset_9hz.csv", sigma_nt=settings["sigma_nt"])
    pass_of_sample = observations["table"]["pass_id"].to_numpy()
    old = pd.read_csv(args.old_metrics).set_index("pass_id")["drift"]
    old_drift = old.reindex(pass_of_sample).to_numpy()
    common = dict(bounds=fit["source_bounds"], spacing_km=fit["spacing_km"], depth_km=fit["depth_km"],
                  band_edges_km=tuple(fit["band_edges_km"]), lag_s=fit["lag_s"], n_folds=fit["n_folds"],
                  holdout_band=fit["holdout_band"], max_brms_nt=settings["max_brms_nt"],
                  component_groups=not settings["no_component_weights"], vector_weight=settings["vector_weight"],
                  seed=settings["seed"], max_memory_mib=46080, external_field="linear", test_fraction=0.2,
                  stratify=old_drift)

    # 1. fresh drift from the adopted atom model (fitted without the test passes)
    data0 = prepare_multialtitude_data(observations, band_edges_km=common["band_edges_km"], lag_s=common["lag_s"],
                                       n_folds=common["n_folds"], holdout_band=common["holdout_band"],
                                       seed=common["seed"], test_fraction=0.2, stratify=old_drift)
    with np.load(Path(args.adopted) / "solution.npz") as saved:
        solution0 = {"source_xyz_km": saved["source_xyz_km"], "moments": saved["moments"]}
    prediction0 = predict_dipole_grid_field(data0["xyz_km"], solution0)["rtp_nt"]
    external = estimate_external_fields(data0, prediction0)
    new = pd.Series(np.linalg.norm(external[["dbx_ext_nt_per_100s", "dby_ext_nt_per_100s",
                                             "dbz_ext_nt_per_100s"]].to_numpy(), axis=1), index=external["pass_id"])
    comparison = pd.DataFrame({"old_drift": old, "new_drift": new}).dropna()
    comparison.to_csv(output / "drift_values.csv")
    print(f"fresh drift vs earlier: Spearman {comparison.corr(method='spearman').iloc[0, 1]:.3f}, "
          f"median {comparison.new_drift.median():.2f} vs {comparison.old_drift.median():.2f} nT per 100 s", flush=True)
    drift = new.reindex(pass_of_sample).to_numpy()

    rows, best = [], None
    phi = table = None
    for classes in args.classes:
        started = time.perf_counter()
        data, grid, system, _, _ = build_system(observations, quality=drift, quality_classes=classes, **common)
        if phi is None:
            phi, table = build_atoms(grid, wavelengths_km=tuple(adopted["wavelengths_km"]),
                                     orientations=adopted["orientations"])
            tau = scale_tau(table, tau0, beta)
        # class boundaries actually used: quantiles of per-sample drift within each altitude band
        sample_drift = drift[np.isin(pass_of_sample, data["pass_id"])]
        ordered_drift = pd.Series(drift, index=pass_of_sample).groupby(level=0).first()
        per_band_cuts = {int(b): np.quantile(ordered_drift.reindex(data["pass_id"][data["band"] == b]).to_numpy(),
                                             np.arange(1, classes) / classes).round(3).tolist()
                         for b in np.unique(data["band"])}
        del sample_drift
        print(f"K={classes}: system built [{time.perf_counter() - started:.0f}s]; per-band drift cuts {per_band_cuts}",
              flush=True)
        lower, upper = args.weight_range

        def score(x):
            weights = dict(base_weights, quality=np.r_[1.0, 10 ** np.clip(np.asarray(x), lower, upper)])
            metrics = evaluate_atoms(system, weights, phi, tau)
            rows.append(dict(classes=classes, weights=" / ".join(f"{v:.3g}" for v in weights["quality"]),
                             cost_nt=metrics["vector_rmse_nt"], **{f"cv_{c}": metrics[f"vector_rmse_{c}_nt"]
                                                                  for c in COMPONENTS}))
            pd.DataFrame(rows).to_csv(output / "class_weight_search.csv", index=False)
            return metrics["vector_rmse_nt"]

        dims = classes - 1
        candidates = np.vstack((np.zeros(dims), qmc.scale(qmc.LatinHypercube(d=dims, seed=classes).random(args.n_initial),
                                                         [lower] * dims, [upper] * dims)))
        values = [score(x) for x in candidates]
        x0 = candidates[int(np.argmin(values))]
        result = minimize(score, x0, method="Nelder-Mead", bounds=[(lower, upper)] * dims,
                          options={"maxfev": args.n_refine, "xatol": 0.02, "fatol": 1e-4})
        x = result.x if result.fun <= min(values) else x0
        cost = min(result.fun, min(values))
        weights = np.r_[1.0, 10 ** np.clip(x, lower, upper)]
        print(f"  K={classes}: best CV (stage A) {cost:.4f} nT, weights {' / '.join(f'{v:.3g}' for v in weights)} "
              f"(neutral {values[0]:.4f}) [{time.perf_counter() - started:.0f}s]", flush=True)
        if best is None or cost < best["cost"]:
            if best is not None:
                del best["system"]
            best = dict(classes=classes, weights=weights, cost=cost, system=system, data=data, grid=grid,
                        cuts=per_band_cuts)
        else:
            del system

    # 3. sparse stage and final fit for the best configuration
    system, data, grid = best["system"], best["data"], best["grid"]
    weights = dict(base_weights, quality=best["weights"])
    print(f"best: K={best['classes']} weights {best['weights'].round(3).tolist()}; sparse stage follows", flush=True)
    result = fit_phase_space(system, weights, phi, table, tau0_grid=(tau0,), beta_grid=(beta,),
                             strength_factors=tuple(args.strength_factors), epsilon_factors=(0.05,))
    model = result["model"]
    test = system.test_score(model)
    prediction = predict_local(data["xyz_km"], grid, model)
    quality = pass_quality(data, prediction)
    quality.to_csv(output / "pass_quality.csv", index=False)
    flagged = set(quality.loc[quality["flagged"], "pass_id"])
    test_passes = set(np.unique(data["pass_id"][data["sample_fold"] == TEST_FOLD]))
    by_flag = {}
    for name, passes in (("quiet", test_passes - flagged), ("flagged", test_passes & flagged)):
        if passes:
            score = system.test_score(model, passes=passes)
            by_flag[name] = dict(passes=len(passes), **{k: v for k, v in score.items() if k != "fold_vector_rmse_nt"})
    np.savez_compressed(output / "solution.npz", source_xyz_km=grid["source_xyz_km"],
                        moments=model.reshape(-1, 3) * MOMENT_UNIT_AM2, coefficients=result["coefficients"])
    result["history"].to_csv(output / "phase_space_history.csv", index=False)
    chosen = result["best_stage_b"] if result["used_sparse"] else result["best_stage_a"]
    summary = {"classes": best["classes"], "class_weights": best["weights"].tolist(), "per_band_drift_cuts": best["cuts"],
               "stage_a_cv_nt": best["cost"], "selected_cv_nt": float(chosen["cost_nt"]),
               "used_sparse": result["used_sparse"],
               "strength_factor": None if not result["used_sparse"] else float(chosen["strength_factor"]),
               "tau0": tau0, "beta": beta,
               "test": {k: v for k, v in test.items() if k != "fold_vector_rmse_nt"}, "test_by_flag": by_flag,
               "flagged_passes": len(flagged), "adopted_test_nt": adopted["test_atoms"]["vector_rmse_nt"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
