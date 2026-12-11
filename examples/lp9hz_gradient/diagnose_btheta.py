#!/usr/bin/env python3
"""Is the held-out Btheta error driven by IMF differences between neighbouring passes?

1. For each lowest-band pass, its held-out (CV fold or test) residual per
   component, scored with the fixed constant + drift removal.
2. Per-pass external-field descriptors from the training fit (constant + drift,
   SEL): |IMF|, drift rate, and contrast with the neighbouring orbits of the
   same visit (successive orbits are adjacent tracks about 1 degree apart):
   |e_k - (e_{k-1} + e_{k+1}) / 2|.
3. Spearman correlations of per-pass residual RMS (Btheta; Br as control)
   with those descriptors.
4. Leak test: refit with the per-pass drift also projected out of the 5 s
   gradient rows (project_gradient_drift) and compare CV and test scores.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gravmagpy import load_regional_9hz_dataset  # noqa: E402
from gravmagpy.gradient_dipole import (COMPONENTS, TEST_FOLD, build_system, estimate_external_fields,  # noqa: E402
                                       predict_local)

reference = HERE / "output/refine_crosstrack/final"
output = HERE / "output/diagnose_btheta"
output.mkdir(parents=True, exist_ok=True)
fit = json.loads((reference / "fit.json").read_text())
settings = fit["metadata"]["args"]
w = fit["weights"]
weights = {"band": np.array(w["band"]), "type": np.array(w["type_vector_gradient"]),
           "component": np.array(w["component_Br_Btheta_Bphi"]), "alpha_l2": w["alpha_l2"],
           "alpha_crosstrack": w.get("alpha_crosstrack", 0.0)}
observations = load_regional_9hz_dataset(reference / "dataset_9hz.csv", sigma_nt=settings["sigma_nt"])


def system_for(project_gradient_drift):
    return build_system(observations, bounds=fit["source_bounds"], spacing_km=fit["spacing_km"], depth_km=fit["depth_km"],
                        band_edges_km=tuple(fit["band_edges_km"]), lag_s=fit["lag_s"], n_folds=fit["n_folds"],
                        holdout_band=fit["holdout_band"], max_brms_nt=settings["max_brms_nt"],
                        component_groups=not settings["no_component_weights"], vector_weight=settings["vector_weight"],
                        seed=settings["seed"], max_memory_mib=40960, external_field="linear",
                        crosstrack_altitude_km=fit["crosstrack_config"]["altitude_km"],
                        crosstrack_order=fit["crosstrack_config"]["order"], test_fraction=0.2,
                        project_gradient_drift=project_gradient_drift)


def solve(system, fold=None):
    matrix, rhs = system.assemble(weights, fold)
    return system.solve_l2(system.with_constraints(matrix, weights), rhs, weights["alpha_l2"])


data, grid, system, _, _ = system_for(False)
rows = []
for fold in list(range(data["n_folds"])) + [TEST_FOLD]:
    model = solve(system, None if fold == TEST_FOLD else fold)
    ids, kernel_rows, observed = system.eval_vector[fold]
    residual = np.einsum("ncp,p->nc", kernel_rows, model) - observed
    frame = pd.DataFrame(residual, columns=COMPONENTS)
    frame["pass_id"] = data["pass_id"][ids]
    for pass_id, group in frame.groupby("pass_id"):
        rows.append(dict(pass_id=pass_id, fold=fold, n=len(group),
                         **{f"rms_{c}": float(np.sqrt(np.mean(group[c] ** 2))) for c in COMPONENTS}))
passes = pd.DataFrame(rows)
# external descriptors from the all-training fit (constant + drift per pass, SEL)
model_all = solve(system)
external = estimate_external_fields(data, predict_local(data["xyz_km"], grid, model_all))
external["start"] = data["seconds"][np.searchsorted(data["pass_id"], external["pass_id"])]
external = external.sort_values("start").reset_index(drop=True)
vectors = external[["bx_ext_nt", "by_ext_nt", "bz_ext_nt"]].to_numpy()
drift = external[["dbx_ext_nt_per_100s", "dby_ext_nt_per_100s", "dbz_ext_nt_per_100s"]].to_numpy()
gap = np.diff(external["start"].to_numpy())
contrast = np.full(len(external), np.nan)
for k in range(len(external)):
    neighbours = []
    if k > 0 and gap[k - 1] < 2.5 * 3600:
        neighbours.append(vectors[k - 1])
    if k + 1 < len(external) and gap[k] < 2.5 * 3600:
        neighbours.append(vectors[k + 1])
    if neighbours:
        contrast[k] = np.linalg.norm(vectors[k] - np.mean(neighbours, axis=0))
external["neighbour_contrast_nt"] = contrast
external["imf_nt"] = np.linalg.norm(vectors, axis=1)
external["drift_nt_per_100s"] = np.linalg.norm(drift, axis=1)
merged = passes.merge(external[["pass_id", "neighbour_contrast_nt", "imf_nt", "drift_nt_per_100s",
                                "median_altitude_km"]], on="pass_id").dropna()
merged.to_csv(output / "per_pass_btheta.csv", index=False)
print(f"{len(merged)} lowest-band passes with held-out residuals and neighbours\n")
table = []
for descriptor in ("neighbour_contrast_nt", "drift_nt_per_100s", "imf_nt", "median_altitude_km"):
    row = {"descriptor": descriptor}
    for c in COMPONENTS:
        rho, p = spearmanr(merged[descriptor], merged[f"rms_{c}"])
        row[f"rho_{c}"], row[f"p_{c}"] = rho, p
    table.append(row)
table = pd.DataFrame(table)
table.to_csv(output / "correlations.csv", index=False)
print("Spearman rank correlation of per-pass held-out RMS with each descriptor (p-values in brackets):")
for _, r in table.iterrows():
    print(f"  {r.descriptor:24s} " + "  ".join(f"{c} {r[f'rho_{c}']:+.2f} ({r[f'p_{c}']:.3f})" for c in COMPONENTS))
q = merged["neighbour_contrast_nt"].quantile([1 / 3, 2 / 3]).to_numpy()
merged["contrast_tercile"] = np.digitize(merged["neighbour_contrast_nt"], q)
print("\nmedian per-pass held-out RMS by neighbour-contrast tercile (nT):")
print(merged.groupby("contrast_tercile")[["neighbour_contrast_nt", "rms_Br", "rms_Btheta", "rms_Bphi"]].median()
      .round(2).to_string())

print("\nleak test: per-pass drift also projected out of the 5 s gradient rows")
for flag in (False, True):
    if flag:
        data, grid, system, _, _ = system_for(True)
    cv = system.evaluate(weights)
    test = system.test_score(solve(system))
    print(f"  project_gradient_drift={flag!s:5s} CV {cv['vector_rmse_nt']:.4f} (Bt {cv['vector_rmse_Btheta_nt']:.3f}) | "
          f"test {test['vector_rmse_nt']:.4f} (Br {test['vector_rmse_Br_nt']:.3f} Bt {test['vector_rmse_Btheta_nt']:.3f} "
          f"Bp {test['vector_rmse_Bphi_nt']:.3f}) | test gradients {test['gradient_rmse_nt']:.4f}")
