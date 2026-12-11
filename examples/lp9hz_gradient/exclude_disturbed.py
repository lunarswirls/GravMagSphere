#!/usr/bin/env python3
"""Identify disturbed passes and test excluding them from training.

Per-pass disturbance metrics (none uses held-out errors):
  drift      |d(external)/dt| of the constant + drift field fitted to the reference
             model's residual for the pass (nT per 100 s)
  nonlinear  RMS of the reference-model residual after removing the pass's own
             constant + drift field, Btheta and all components (external
             variation a straight line cannot capture)
  ace        |std| of the ACE field (propagated to the Moon) during the pass

The top 10/20/30% of passes by a metric are excluded from *training*; every
configuration is still scored on all held-out passes (fixed scoring), and the
test score is also split into excluded-type (flagged) and quiet test passes.
Test and folds are stratified by drift, as in quality_weighting.py.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
from gravmagpy import load_regional_9hz_dataset  # noqa: E402
from gravmagpy.gradient_dipole import (COMPONENTS, MOMENT_UNIT_AM2, TEST_FOLD, NormalEquations,  # noqa: E402
                                       build_system, estimate_external_fields, predict_local,
                                       prepare_multialtitude_data, project_external, search_weights,
                                       sphere_dipole_grid)
from refine_crosstrack import log_weights  # noqa: E402

reference = HERE / "output/refine_crosstrack/final"
dataset = HERE / "output/quality/dataset_9hz.csv"
ace_table = HERE / "output/reiner_gamma_imf_linear/external_vs_ace.csv"
output = HERE / "output/exclude_disturbed"
output.mkdir(parents=True, exist_ok=True)
fit = json.loads((reference / "fit.json").read_text())
settings = fit["metadata"]["args"]
w = fit["weights"]
reference_weights = {"band": np.array(w["band"]), "type": np.array(w["type_vector_gradient"]),
                     "component": np.array(w["component_Br_Btheta_Bphi"]), "alpha_l2": w["alpha_l2"],
                     "alpha_crosstrack": w.get("alpha_crosstrack", 0.0)}
observations = load_regional_9hz_dataset(dataset, sigma_nt=settings["sigma_nt"])
pass_of_sample = observations["table"]["pass_id"].to_numpy()

# ---- per-pass metrics from the reference model
data0 = prepare_multialtitude_data(observations, band_edges_km=tuple(fit["band_edges_km"]), n_folds=2)
grid0 = sphere_dipole_grid(fit["source_bounds"], spacing_km=fit["spacing_km"], depth_km=fit["depth_km"])
with np.load(reference / "solution.npz") as saved:
    model0 = saved["moments"].ravel() / MOMENT_UNIT_AM2
prediction0 = predict_local(data0["xyz_km"], grid0, model0)
external = estimate_external_fields(data0, prediction0)
metrics = pd.DataFrame({"pass_id": external["pass_id"], "median_altitude_km": external["median_altitude_km"],
                        "drift": np.linalg.norm(external[["dbx_ext_nt_per_100s", "dby_ext_nt_per_100s",
                                                          "dbz_ext_nt_per_100s"]].to_numpy(), axis=1)})
residual = project_external(data0["vector_nt"] - prediction0, data0, np.arange(len(prediction0)))
frame = pd.DataFrame(residual, columns=COMPONENTS).assign(pass_id=data0["pass_id"])
nonlinear = frame.groupby("pass_id").agg(nonlinear_Btheta=("Btheta", lambda v: float(np.sqrt(np.mean(v**2)))))
nonlinear["nonlinear_all"] = frame.groupby("pass_id")[list(COMPONENTS)].apply(
    lambda g: float(np.sqrt(np.mean(g.to_numpy() ** 2))))
metrics = metrics.merge(nonlinear.reset_index(), on="pass_id")
ace = pd.read_csv(ace_table)
ace["ace"] = np.sqrt(ace[["ace_std_bx", "ace_std_by", "ace_std_bz"]].pow(2).sum(axis=1, min_count=3))
metrics = metrics.merge(ace[["pass_id", "ace"]], on="pass_id", how="left")
metrics.to_csv(output / "pass_metrics.csv", index=False)
held_out = pd.read_csv(HERE / "output/diagnose_btheta/per_pass_btheta.csv")
check = held_out.merge(metrics, on="pass_id")
print("Spearman correlation of each metric with per-pass held-out error (earlier split; 53 low passes):")
for name in ("drift", "nonlinear_Btheta", "nonlinear_all", "ace"):
    ok = check[name].notna()
    print(f"  {name:17s} " + "  ".join(
        f"{c} {spearmanr(check.loc[ok, name], check.loc[ok, f'rms_{c}'])[0]:+.2f}" for c in COMPONENTS))

drift_of_sample = metrics.set_index("pass_id")["drift"].reindex(pass_of_sample).to_numpy()
data, grid, base_system, _, _ = build_system(
    observations, bounds=fit["source_bounds"], spacing_km=fit["spacing_km"], depth_km=fit["depth_km"],
    band_edges_km=tuple(fit["band_edges_km"]), lag_s=fit["lag_s"], n_folds=fit["n_folds"],
    holdout_band=fit["holdout_band"], max_brms_nt=settings["max_brms_nt"],
    component_groups=not settings["no_component_weights"], vector_weight=settings["vector_weight"],
    seed=settings["seed"], max_memory_mib=40960, external_field="linear",
    crosstrack_altitude_km=fit["crosstrack_config"]["altitude_km"],
    crosstrack_order=fit["crosstrack_config"]["order"], test_fraction=0.2, stratify=drift_of_sample)
base = log_weights(reference_weights, base_system.nbands, data["holdout_band"])
fixed = {k: v for k, v in base.items() if k not in ("log10_alpha_l2", "log10_alpha_crosstrack")}
start = {k: base[k] for k in ("log10_alpha_l2", "log10_alpha_crosstrack")}
test_passes = np.unique(data["pass_id"][data["sample_fold"] == TEST_FOLD])

configurations = [("none", None, 0.0)] + [(f"{m} top {int(q * 100)}%", m, q)
                                         for m in ("drift", "nonlinear_Btheta", "nonlinear_all")
                                         for q in (0.1, 0.2, 0.3)] + [("ace top 20%", "ace", 0.2)]
rows = []
for label, metric, share in configurations:
    started = time.perf_counter()
    if metric is None:
        excluded = np.array([], dtype=metrics["pass_id"].dtype)
        system = base_system
    else:
        values = metrics.dropna(subset=[metric])
        excluded = values.loc[values[metric] >= values[metric].quantile(1 - share), "pass_id"].to_numpy()
        drop = np.isin(data["pass_id"], excluded)
        left = data["pairs"][:, 0]
        system = NormalEquations(data, grid, component_groups=base_system.component_groups, max_memory_mib=40960,
                                 vector_mask=base_system.vector_mask & ~drop[:, None],
                                 pair_mask=base_system.pair_mask & ~drop[left][:, None],
                                 crosstrack_altitude_km=fit["crosstrack_config"]["altitude_km"],
                                 crosstrack_order=fit["crosstrack_config"]["order"])
    search = search_weights(system, n_initial=10, n_refine=20, fixed=fixed, start=start)
    weights, best = search["weights"], search["best"]
    matrix, rhs = system.assemble(weights)
    model = system.solve_l2(system.with_constraints(matrix, weights), rhs, weights["alpha_l2"])
    test = system.test_score(model)
    ids, kernel_rows, observed = system.eval_vector[TEST_FOLD]
    res = pd.DataFrame(np.einsum("ncp,p->nc", kernel_rows, model) - observed, columns=COMPONENTS)
    flagged = np.isin(data["pass_id"][ids], excluded)
    split = {}
    for name, mask in (("flagged", flagged), ("quiet", ~flagged)):
        split.update({f"test_{name}_{c}": float(np.sqrt(np.mean(res.loc[mask, c] ** 2))) if mask.any() else np.nan
                      for c in COMPONENTS})
        split[f"test_{name}_passes"] = int(len(np.unique(data["pass_id"][ids][mask])))
    row = dict(config=label, excluded_passes=int(len(excluded)), cv_nt=float(best["cost_nt"]),
               test_nt=test["vector_rmse_nt"], **{f"test_{c}": test[f"vector_rmse_{c}_nt"] for c in COMPONENTS},
               test_gradient_nt=test["gradient_rmse_nt"], **split, seconds=time.perf_counter() - started)
    rows.append(row)
    pd.DataFrame(rows).to_csv(output / "exclusion.csv", index=False)
    print(f"{label:24s} excl {row['excluded_passes']:3d} | CV {row['cv_nt']:.4f} | test {row['test_nt']:.4f} "
          f"(Br {row['test_Br']:.3f} Bt {row['test_Btheta']:.3f} Bp {row['test_Bphi']:.3f}) grad {row['test_gradient_nt']:.4f}"
          f" | quiet test passes ({split['test_quiet_passes']}) Bt {split['test_quiet_Btheta']:.3f} "
          f"Br {split['test_quiet_Br']:.3f} [{row['seconds']:.0f}s]", flush=True)
    if system is not base_system:
        del system
