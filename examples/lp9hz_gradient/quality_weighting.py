#!/usr/bin/env python3
"""Down-weight disturbed data: quality-class weights by within-spin Brms or by per-pass IMF drift.

The test split and CV folds are stratified by per-pass IMF drift (from the
reference model's residuals), so disturbed passes are spread evenly. Each
configuration searches its quality-class weights plus alpha_l2 and
alpha_crosstrack, with the reference band/type/component weights fixed, and is
scored by CV and on the untouched test passes (overall and by drift tercile).
"""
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
from gravmagpy import load_regional_9hz_dataset  # noqa: E402
from gravmagpy.gradient_dipole import (COMPONENTS, MOMENT_UNIT_AM2, TEST_FOLD, build_system,  # noqa: E402
                                       estimate_external_fields, predict_local, prepare_multialtitude_data,
                                       search_weights, sphere_dipole_grid)
from refine_crosstrack import log_weights  # noqa: E402

reference = HERE / "output/refine_crosstrack/final"
dataset = HERE / "output/quality/dataset_9hz.csv"
output = HERE / "output/quality"
fit = json.loads((reference / "fit.json").read_text())
settings = fit["metadata"]["args"]
w = fit["weights"]
reference_weights = {"band": np.array(w["band"]), "type": np.array(w["type_vector_gradient"]),
                     "component": np.array(w["component_Br_Btheta_Bphi"]), "alpha_l2": w["alpha_l2"],
                     "alpha_crosstrack": w.get("alpha_crosstrack", 0.0)}
observations = load_regional_9hz_dataset(dataset, sigma_nt=settings["sigma_nt"])
pass_of_sample = observations["table"]["pass_id"].to_numpy()

# per-pass IMF drift from the reference model's residuals (constant + drift fit per pass)
data0 = prepare_multialtitude_data(observations, band_edges_km=tuple(fit["band_edges_km"]), n_folds=2)
grid0 = sphere_dipole_grid(fit["source_bounds"], spacing_km=fit["spacing_km"], depth_km=fit["depth_km"])
with np.load(reference / "solution.npz") as saved:
    model0 = saved["moments"].ravel() / MOMENT_UNIT_AM2
external = estimate_external_fields(data0, predict_local(data0["xyz_km"], grid0, model0))
drift_by_pass = dict(zip(external["pass_id"], np.linalg.norm(
    external[["dbx_ext_nt_per_100s", "dby_ext_nt_per_100s", "dbz_ext_nt_per_100s"]].to_numpy(), axis=1)))
drift = np.array([drift_by_pass[p] for p in pass_of_sample])
brms = observations["table"]["brms_detrended_nt"].to_numpy()

configurations = [("A: no quality weighting", None, 1),
                  ("B: detrended within-spin Brms, 3 classes", brms, 3),
                  ("C: per-pass IMF drift, 3 classes", drift, 3)]
rows, strata_rows = [], []
for label, metric, classes in configurations:
    started = time.perf_counter()
    data, grid, system, _, _ = build_system(
        observations, bounds=fit["source_bounds"], spacing_km=fit["spacing_km"], depth_km=fit["depth_km"],
        band_edges_km=tuple(fit["band_edges_km"]), lag_s=fit["lag_s"], n_folds=fit["n_folds"],
        holdout_band=fit["holdout_band"], max_brms_nt=settings["max_brms_nt"],
        component_groups=not settings["no_component_weights"], vector_weight=settings["vector_weight"],
        seed=settings["seed"], max_memory_mib=40960, external_field="linear",
        crosstrack_altitude_km=fit["crosstrack_config"]["altitude_km"],
        crosstrack_order=fit["crosstrack_config"]["order"], test_fraction=0.2,
        quality=metric, quality_classes=classes, stratify=drift)
    base = log_weights(reference_weights, system.nbands, data["holdout_band"])
    fixed = {k: v for k, v in base.items() if k not in ("log10_alpha_l2", "log10_alpha_crosstrack")}
    search = search_weights(system, n_initial=12, n_refine=25, fixed=fixed,
                            start={k: base[k] for k in ("log10_alpha_l2", "log10_alpha_crosstrack")})
    weights, best = search["weights"], search["best"]
    matrix, rhs = system.assemble(weights)
    model = system.solve_l2(system.with_constraints(matrix, weights), rhs, weights["alpha_l2"])
    test = system.test_score(model)
    ids, kernel_rows, observed = system.eval_vector[TEST_FOLD]
    residual = pd.DataFrame(np.einsum("ncp,p->nc", kernel_rows, model) - observed, columns=COMPONENTS)
    residual["drift"] = [drift_by_pass[p] for p in data["pass_id"][ids]]
    residual["pass_id"] = data["pass_id"][ids]
    cuts = np.quantile(list({p: drift_by_pass[p] for p in residual.pass_id}.values()), [1 / 3, 2 / 3])
    residual["drift_tercile"] = np.searchsorted(cuts, residual["drift"], side="right")
    for tercile, group in residual.groupby("drift_tercile"):
        strata_rows.append(dict(config=label, drift_tercile=["low", "mid", "high"][tercile], passes=group.pass_id.nunique(),
                                **{f"test_{c}": float(np.sqrt(np.mean(group[c] ** 2))) for c in COMPONENTS}))
    row = dict(config=label, cv_nt=float(best["cost_nt"]), cv_Btheta=float(best["vector_rmse_Btheta_nt"]),
               test_nt=test["vector_rmse_nt"], **{f"test_{c}": test[f"vector_rmse_{c}_nt"] for c in COMPONENTS},
               test_gradient_nt=test["gradient_rmse_nt"],
               quality_weights=" / ".join(f"{q:.3g}" for q in weights["quality"]),
               alpha_l2=weights["alpha_l2"], alpha_crosstrack=weights["alpha_crosstrack"],
               seconds=time.perf_counter() - started)
    rows.append(row)
    print(f"{label:45s} CV {row['cv_nt']:.4f} (Bt {row['cv_Btheta']:.3f}) | test {row['test_nt']:.4f} "
          f"(Br {row['test_Br']:.3f} Bt {row['test_Btheta']:.3f} Bp {row['test_Bphi']:.3f}) | grad {row['test_gradient_nt']:.4f}"
          f" | class weights {row['quality_weights']} [{row['seconds']:.0f}s]", flush=True)
    pd.DataFrame(rows).to_csv(output / "quality_weighting.csv", index=False)
    pd.DataFrame(strata_rows).to_csv(output / "quality_weighting_by_drift.csv", index=False)
    del system, data
print("\ntest RMSE by drift tercile of the test passes (nT):")
print(pd.DataFrame(strata_rows).round(3).to_string(index=False))
