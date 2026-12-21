#!/usr/bin/env python3
"""Compare per-pass external-field models (linear drift vs time splines) on fixed CV folds and test passes.

Each model is trained with its own external projection (vector rows and, for
the spline modes, gradient rows) but every model is scored the same way:
held-out vectors after removing a constant + linear-drift field per pass
('linear' scoring), plus raw along-track differences (no external removal).
The model's own removal ('self' scoring) is reported for information only:
a more flexible removal lowers that score by itself.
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
from gravmagpy import load_regional_9hz_dataset, surface_maps  # noqa: E402
from gravmagpy.gradient_dipole import (COMPONENTS, MOMENT_UNIT_AM2, TEST_FOLD, build_system,  # noqa: E402
                                       predict_local, project_external, search_weights, striping_index)
from refine_crosstrack import log_weights  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", default=str(HERE / "output/refine_crosstrack/final"))
    parser.add_argument("--models", nargs="+", default=("linear", "spline_theta:120", "spline_theta:60",
                                                        "spline:120", "spline:60"))
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--n-initial", type=int, default=10)
    parser.add_argument("--n-refine", type=int, default=20)
    parser.add_argument("--output", default=str(HERE / "output/compare_external"))
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    reference = Path(args.reference)
    fit = json.loads((reference / "fit.json").read_text())
    settings = fit["metadata"]["args"]
    w = fit["weights"]
    weights0 = {"band": np.array(w["band"]), "type": np.array(w["type_vector_gradient"]),
                "component": np.array(w["component_Br_Btheta_Bphi"]), "alpha_l2": w["alpha_l2"],
                "alpha_crosstrack": w.get("alpha_crosstrack", 0.0)}
    config = fit.get("crosstrack_config") or {"altitude_km": 0.0, "order": 1}
    observations = load_regional_9hz_dataset(reference / "dataset_9hz.csv", sigma_nt=settings["sigma_nt"])
    rows = []
    for item in args.models:
        mode, _, knot = item.partition(":")
        knot = float(knot or 60)
        started = time.perf_counter()
        data, grid, system, _, _ = build_system(
            observations, bounds=fit["source_bounds"], spacing_km=fit["spacing_km"], depth_km=fit["depth_km"],
            band_edges_km=tuple(fit["band_edges_km"]), lag_s=fit["lag_s"], n_folds=fit["n_folds"],
            holdout_band=fit["holdout_band"], max_brms_nt=settings["max_brms_nt"],
            component_groups=not settings["no_component_weights"], vector_weight=settings["vector_weight"],
            seed=settings["seed"], max_memory_mib=40960, external_field=mode, external_knot_s=knot,
            crosstrack_altitude_km=config["altitude_km"], crosstrack_order=config["order"],
            test_fraction=args.test_fraction)
        base = log_weights(weights0, system.nbands, data["holdout_band"])
        fixed = {k: v for k, v in base.items() if k not in ("log10_alpha_l2", "log10_alpha_crosstrack")}
        search = search_weights(system, n_initial=args.n_initial, n_refine=args.n_refine, fixed=fixed,
                                start={k: base[k] for k in ("log10_alpha_l2", "log10_alpha_crosstrack")})
        weights, best = search["weights"], search["best"]
        matrix, rhs = system.assemble(weights)
        model = system.solve_l2(system.with_constraints(matrix, weights), rhs, weights["alpha_l2"])
        test = system.test_score(model)
        ids = np.flatnonzero((data["sample_fold"] == TEST_FOLD) & (data["band"] == data["holdout_band"]))
        residual = predict_local(data["xyz_km"][ids], grid, model) - data["vector_nt"][ids]
        own = project_external(residual, data, ids)  # model's own external removal: not comparable
        maps = surface_maps({"grid": grid, "source_xyz_km": grid["source_xyz_km"],
                             "moments": model.reshape(-1, 3) * MOMENT_UNIT_AM2},
                            bounds=tuple(settings["data_bounds"]), altitudes_km=(18.7,), shape=(121, 121))
        stripes = striping_index(maps, "18.7km", background_quantile=0.5)
        row = dict(model=item, cv_nt=float(best["cost_nt"]), test_nt=test["vector_rmse_nt"],
                   **{f"test_{c}": test[f"vector_rmse_{c}_nt"] for c in COMPONENTS},
                   test_gradient_nt=test["gradient_rmse_nt"],
                   **{f"test_gradient_{c}": test[f"gradient_rmse_{c}_nt"] for c in COMPONENTS},
                   self_scored_test_nt=float(np.sqrt(np.mean(own**2))),
                   self_scored_test_Btheta=float(np.sqrt(np.mean(own[:, 1] ** 2))),
                   **{f"stripes_{c}": v for c, v in stripes.items()},
                   alpha_l2=weights["alpha_l2"], alpha_crosstrack=weights["alpha_crosstrack"],
                   seconds=time.perf_counter() - started)
        rows.append(row)
        pd.DataFrame(rows).to_csv(output / "external_models.csv", index=False)
        print(f"{item:16s} CV {row['cv_nt']:.4f} | test {row['test_nt']:.4f} (Br {row['test_Br']:.3f} "
              f"Bt {row['test_Btheta']:.3f} Bp {row['test_Bphi']:.3f}) | test gradients {row['test_gradient_nt']:.4f} "
              f"(Bt {row['test_gradient_Btheta']:.3f}) | self-scored {row['self_scored_test_nt']:.3f} "
              f"(Bt {row['self_scored_test_Btheta']:.3f}) | stripes {stripes['Br']:.2f}/{stripes['Btheta']:.2f}/"
              f"{stripes['Bphi']:.2f} [{row['seconds']:.0f}s]", flush=True)
        del system, data
    print(f"\nsaved {output / 'external_models.csv'}")


if __name__ == "__main__":
    main()
