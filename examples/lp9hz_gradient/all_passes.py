#!/usr/bin/env python3
"""Reiner Gamma with all passes: add dayside (solar wind) and magnetotail passes to the adopted atom model.

Data classes: wake passes keep the adopted three drift classes (weights
1 / 0.426 / 0.170); magnetotail passes (class 3) and solar-wind dayside passes
(class 4) get weights searched by CV with the atom prior's stage A. The CV
folds, the 11 test passes and the exact scored samples are those of the
adopted model (fold_override + score_mask via tt2000), so the extra passes
enter training only. A nightside-only baseline in the same system (dayside
weights 1e-3) and the best mixture both get the sparse stage and one test score.
"""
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
from gravmagpy import load_regional_9hz_dataset, surface_maps  # noqa: E402
from gravmagpy.gradient_dipole import (COMPONENTS, MOMENT_UNIT_AM2, TEST_FOLD, build_system, pass_quality,  # noqa: E402
                                       predict_local, prepare_multialtitude_data, striping_index)
from gravmagpy.phase_space import build_atoms, evaluate_atoms, fit_phase_space, scale_tau  # noqa: E402

O = HERE / "output"
output = O / "reiner_gamma_all_passes"
reference = O / "reiner_gamma_crosstrack"
adopted_dir = O / "reiner_gamma_atoms_drift_search"
fit = json.loads((reference / "fit.json").read_text())
settings = fit["metadata"]["args"]
adopted = json.loads((adopted_dir / "summary.json").read_text())
w = fit["weights"]
base_weights = {"band": np.array(w["band"]), "type": np.array(w["type_vector_gradient"]),
                "component": np.array(w["component_Br_Btheta_Bphi"]), "alpha_l2": w["alpha_l2"],
                "alpha_crosstrack": w.get("alpha_crosstrack", 0.0)}
wake_weights = np.asarray(adopted["class_weights"], float)
tau0, beta = adopted["tau0"], adopted["beta"]
common = dict(band_edges_km=tuple(fit["band_edges_km"]), lag_s=fit["lag_s"], n_folds=fit["n_folds"],
              holdout_band=fit["holdout_band"], seed=settings["seed"], external_field="linear")

# ---- the adopted model's folds, scored samples and drift classes, keyed by tt2000
old_obs = load_regional_9hz_dataset(reference / "dataset_9hz.csv", sigma_nt=settings["sigma_nt"])
old_pass = old_obs["table"]["pass_id"].to_numpy()
old_drift_metrics = pd.read_csv(O / "exclude_disturbed/pass_metrics.csv").set_index("pass_id")["drift"]
new_drift = pd.read_csv(adopted_dir / "drift_values.csv", index_col=0)["new_drift"]
old = prepare_multialtitude_data(old_obs, test_fraction=0.2, stratify=old_drift_metrics.reindex(old_pass).to_numpy(),
                                 quality=new_drift.reindex(old_pass).to_numpy(), quality_classes=3, **common)
old_t = old["table"]["tt2000_ns"].to_numpy()
fold_of = dict(zip(old_t, old["sample_fold"]))
scored_of = dict(zip(old_t, old["evaluate"]))
class_of = dict(zip(old_t, old["quality_class"]))

# ---- all-passes dataset with environment classes
obs = load_regional_9hz_dataset(output / "dataset_9hz.csv", sigma_nt=settings["sigma_nt"])
table = obs["table"]
times = table["tt2000_ns"].to_numpy()
environment = pd.read_csv(output / "pass_environment.csv").set_index("pass_id")["env"]
env = environment.reindex(table["pass_id"].to_numpy()).to_numpy()
klass = np.where(env == "tail", 3, np.where(env == "solar wind", 4, -1))
mapped = np.array([class_of.get(t, -1) for t in times])
# a wake-majority pass takes its (single) drift class from the earlier samples it contains
for pass_id in np.unique(table["pass_id"][env == "wake"]):
    members = np.flatnonzero(table["pass_id"].to_numpy() == pass_id)
    known = mapped[members][mapped[members] >= 0]
    klass[members] = np.bincount(known).argmax() if len(known) else 0
override = np.array([fold_of.get(t, np.nan) for t in times], float)
scored = np.array([bool(scored_of.get(t, False)) for t in times])
print(f"{len(table)} samples, {table.pass_id.nunique()} passes; classes "
      f"{dict(zip(*np.unique(klass, return_counts=True)))}; scored samples {scored.sum()} (adopted: {old['evaluate'].sum()})",
      flush=True)

started = time.perf_counter()
data, grid, system, screening, _ = build_system(
    obs, bounds=fit["source_bounds"], spacing_km=fit["spacing_km"], depth_km=fit["depth_km"],
    max_brms_nt=settings["max_brms_nt"], component_groups=not settings["no_component_weights"],
    vector_weight=settings["vector_weight"], max_memory_mib=58000, quality=klass, quality_classes=5,
    quality_given=True, fold_override=override, score_mask=scored, screen_by_class=True, **common)
screening.to_csv(output / "screening.csv", index=False)
print(f"system: {system.nparam} parameters, {data['n_test_passes']} test passes, "
      f"{data['evaluate'].sum()} scored samples [{time.perf_counter() - started:.0f}s]", flush=True)
phi, atoms = build_atoms(grid, wavelengths_km=(200.0, 100.0, 50.0, 30.0), orientations=4)
tau = scale_tau(atoms, tau0, beta)


def weights_for(log_tail, log_sw):
    return dict(base_weights, quality=np.r_[wake_weights, 10.0**log_tail, 10.0**log_sw])


rows = []


def score(x, label="search"):
    x = np.clip(np.asarray(x, float), -3.0, 1.0)
    metrics = evaluate_atoms(system, weights_for(*x), phi, tau)
    rows.append(dict(stage=label, log10_tail=float(x[0]), log10_solar_wind=float(x[1]), cost_nt=metrics["vector_rmse_nt"],
                     **{f"cv_{c}": metrics[f"vector_rmse_{c}_nt"] for c in COMPONENTS}))
    pd.DataFrame(rows).to_csv(output / "environment_weight_search.csv", index=False)
    print(f"  tail 10^{x[0]:+.2f} solar wind 10^{x[1]:+.2f}: stage-A CV {metrics['vector_rmse_nt']:.4f} "
          f"(Br {metrics['vector_rmse_Br_nt']:.3f} Bt {metrics['vector_rmse_Btheta_nt']:.3f} "
          f"Bp {metrics['vector_rmse_Bphi_nt']:.3f})", flush=True)
    return metrics["vector_rmse_nt"]


baseline_cost = score([-3.0, -3.0], "nightside only")
score([0.0, 0.0], "all passes, equal class weight")
score([0.0, -3.0], "tail only added")
score([-3.0, 0.0], "solar wind only added")
for x in qmc.scale(qmc.LatinHypercube(d=2, seed=1).random(8), [-3, -3], [1, 1]):
    score(x)
history = pd.DataFrame(rows)
x0 = history.loc[history.cost_nt.idxmin(), ["log10_tail", "log10_solar_wind"]].to_numpy(float)
minimize(score, x0, method="Nelder-Mead", bounds=[(-3, 1), (-3, 1)], options={"maxfev": 15, "xatol": 0.05})
history = pd.DataFrame(rows)
best = history.loc[history.cost_nt.idxmin()]
print(f"best stage-A: tail 10^{best.log10_tail:+.2f}, solar wind 10^{best.log10_solar_wind:+.2f}: {best.cost_nt:.4f} "
      f"(nightside-only {baseline_cost:.4f})", flush=True)

results = {}
for label, x in (("nightside only", (-3.0, -3.0)), ("best mixture", (best.log10_tail, best.log10_solar_wind))):
    started = time.perf_counter()
    weights = weights_for(*x)
    result = fit_phase_space(system, weights, phi, atoms, tau0_grid=(tau0,), beta_grid=(beta,),
                             strength_factors=(2.0, 4.0), epsilon_factors=(0.05,))
    model = result["model"]
    test = system.test_score(model)
    prediction = predict_local(data["xyz_km"], grid, model)
    quality = pass_quality(data, prediction)
    flagged = set(quality.loc[quality.flagged, "pass_id"])
    test_passes = set(np.unique(data["pass_id"][data["sample_fold"] == TEST_FOLD]))
    by_flag = {name: system.test_score(model, passes=p) for name, p in
               (("quiet", test_passes - flagged), ("flagged", test_passes & flagged)) if p}
    maps = surface_maps({"grid": grid, "source_xyz_km": grid["source_xyz_km"],
                         "moments": model.reshape(-1, 3) * MOMENT_UNIT_AM2},
                        bounds=tuple(settings["data_bounds"]), altitudes_km=(0.0, 18.7))
    stripes = striping_index(maps, "18.7km", background_quantile=0.5)
    chosen = result["best_stage_b"] if result["used_sparse"] else result["best_stage_a"]
    tag = label.replace(" ", "_")
    np.savez_compressed(output / f"solution_{tag}.npz", source_xyz_km=grid["source_xyz_km"],
                        moments=model.reshape(-1, 3) * MOMENT_UNIT_AM2, coefficients=result["coefficients"])
    np.savez_compressed(output / f"maps_{tag}.npz", **maps)
    quality.to_csv(output / f"pass_quality_{tag}.csv", index=False)
    results[label] = dict(log10_tail=float(x[0]), log10_solar_wind=float(x[1]), cv_nt=float(chosen["cost_nt"]),
                          strength=None if not result["used_sparse"] else float(chosen["strength_factor"]),
                          test={k: v for k, v in test.items() if k != "fold_vector_rmse_nt"},
                          test_by_flag={k: {m: v for m, v in s.items() if m != "fold_vector_rmse_nt"}
                                        for k, s in by_flag.items()},
                          stripes_18_7km_background=stripes, peak_18_7km_nt=float(maps["total_18.7km"].max()),
                          seconds=time.perf_counter() - started)
    print(f"{label:15s} CV {results[label]['cv_nt']:.4f} | test {test['vector_rmse_nt']:.4f} (Br {test['vector_rmse_Br_nt']:.3f} "
          f"Bt {test['vector_rmse_Btheta_nt']:.3f} Bp {test['vector_rmse_Bphi_nt']:.3f}) grad {test['gradient_rmse_nt']:.4f} | "
          f"quiet {by_flag.get('quiet', {}).get('vector_rmse_nt', np.nan):.4f} | stripes {stripes['Br']:.2f}/"
          f"{stripes['Btheta']:.2f}/{stripes['Bphi']:.2f} | peak 18.7 km {results[label]['peak_18_7km_nt']:.1f} nT", flush=True)
    (output / "all_passes_summary.json").write_text(json.dumps(
        dict(adopted_test_nt=adopted["test"]["vector_rmse_nt"], results=results), indent=2, default=float) + "\n")
