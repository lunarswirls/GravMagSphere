#!/usr/bin/env python3
"""Refine the cross-track-penalty dipole inversion with an untouched test set.

1. Rebuild the reference run's system with ``--test-fraction`` of the lowest-band
   passes set aside (never trained on, never in CV folds).
2. Re-score the reference weights (baseline for this campaign).
3. Cross-track variants (evaluation altitude x gradient/curvature): restricted
   search over log10 alpha_l2 and alpha_crosstrack, data weights fixed.
4. Grid variants (spacing, depth) with the best variant by CV.
5. Full warm-started search of all weights for the best configuration (by CV),
   saved as a normal run directory.

Selection uses CV only; the test set is reported but never used to choose.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
from gravmagpy import load_regional_9hz_dataset, save_multialtitude_fit, surface_maps  # noqa: E402
from gravmagpy.gradient_dipole import (MOMENT_UNIT_AM2, build_system, fit_multialtitude_dipoles,  # noqa: E402
                                       search_weights, striping_index)

WEIGHT_NAMES = None


def log_weights(weights, nbands, holdout):
    values = {f"log10_band{b}_weight": float(np.log10(weights["band"][b])) for b in range(nbands) if b != holdout}
    values["log10_vector_weight"] = float(np.log10(weights["type"][0]))
    values["log10_Btheta_weight"] = float(np.log10(weights["component"][1]))
    values["log10_Bphi_weight"] = float(np.log10(weights["component"][2]))
    values["log10_alpha_l2"] = float(np.log10(weights["alpha_l2"]))
    values["log10_alpha_crosstrack"] = float(np.log10(max(weights.get("alpha_crosstrack", 1e-5), 1e-5)))
    return values


def final_scores(system, grid, weights, data_bounds):
    matrix, rhs = system.assemble(weights)
    model = system.solve_l2(system.with_constraints(matrix, weights), rhs, weights["alpha_l2"])
    test = system.test_score(model)
    maps = surface_maps({"grid": grid, "source_xyz_km": grid["source_xyz_km"],
                         "moments": model.reshape(-1, 3) * MOMENT_UNIT_AM2},
                        bounds=data_bounds, altitudes_km=(18.7,), shape=(121, 121))
    stripes = striping_index(maps, "18.7km", background_quantile=0.5)
    return test, stripes


def restricted(system, base, nbands, holdout, *, n_initial, n_refine, label, log):
    fixed = {k: v for k, v in base.items() if k not in ("log10_alpha_l2", "log10_alpha_crosstrack")}
    start = {k: base[k] for k in ("log10_alpha_l2", "log10_alpha_crosstrack")}
    started = time.perf_counter()
    search = search_weights(system, n_initial=n_initial, n_refine=n_refine, fixed=fixed, start=start)
    best = search["best"]
    log(f"  {label}: CV {best['cost_nt']:.4f} nT (Br {best['vector_rmse_Br_nt']:.3f} Bt {best['vector_rmse_Btheta_nt']:.3f} "
        f"Bp {best['vector_rmse_Bphi_nt']:.3f}) alpha_l2 10^{best['log10_alpha_l2']:.2f} "
        f"alpha_ct 10^{best['log10_alpha_crosstrack']:.2f} [{time.perf_counter() - started:.0f}s]")
    return search


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", default=str(HERE / "output/reiner_gamma_crosstrack"))
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--altitudes", nargs="+", type=float, default=(0.0, 10.0, 20.0))
    parser.add_argument("--orders", nargs="+", type=int, default=(1, 2))
    parser.add_argument("--grids", nargs="+", default=("12.5:5", "10:10", "8.5:5"),
                        help="spacing_km:depth_km pairs tried with the best cross-track variant")
    parser.add_argument("--n-initial", type=int, default=10)
    parser.add_argument("--n-refine", type=int, default=20)
    parser.add_argument("--final-initial", type=int, default=16)
    parser.add_argument("--final-refine", type=int, default=60)
    parser.add_argument("--output", default=str(HERE / "output/refine_crosstrack"))
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "refine.log"

    def log(message):
        print(message, flush=True)
        with log_path.open("a") as stream:
            stream.write(message + "\n")

    reference = Path(args.reference)
    fit = json.loads((reference / "fit.json").read_text())
    settings = fit["metadata"]["args"]
    w = fit["weights"]
    reference_weights = {"band": np.array(w["band"]), "type": np.array(w["type_vector_gradient"]),
                         "component": np.array(w["component_Br_Btheta_Bphi"]), "alpha_l2": w["alpha_l2"],
                         "alpha_crosstrack": w.get("alpha_crosstrack", 0.0)}
    observations = load_regional_9hz_dataset(reference / "dataset_9hz.csv", sigma_nt=settings["sigma_nt"])
    common = dict(bounds=fit["source_bounds"], band_edges_km=tuple(fit["band_edges_km"]), lag_s=fit["lag_s"],
                  n_folds=fit["n_folds"], holdout_band=fit["holdout_band"], max_brms_nt=settings["max_brms_nt"],
                  component_groups=not settings["no_component_weights"], vector_weight=settings["vector_weight"],
                  seed=settings["seed"], max_memory_mib=40960, external_field=fit["external_field"],
                  test_fraction=args.test_fraction)
    data_bounds = tuple(settings["data_bounds"])
    rows = []

    def record(stage, label, system, grid, weights, cv, **extra):
        test, stripes = final_scores(system, grid, weights, data_bounds)
        row = dict(stage=stage, variant=label, cv_nt=cv["vector_rmse_nt"], test_nt=test["vector_rmse_nt"],
                   **{f"cv_{c}": cv[f"vector_rmse_{c}_nt"] for c in ("Br", "Btheta", "Bphi")},
                   **{f"test_{c}": test[f"vector_rmse_{c}_nt"] for c in ("Br", "Btheta", "Bphi")},
                   cv_gradient_nt=cv["gradient_rmse_nt"], test_gradient_nt=test["gradient_rmse_nt"],
                   **{f"stripes_{c}": v for c, v in stripes.items()},
                   alpha_l2=weights["alpha_l2"], alpha_crosstrack=weights.get("alpha_crosstrack", 0.0),
                   n_parameters=system.nparam, **extra)
        rows.append(row)
        pd.DataFrame(rows).to_csv(output / "variants.csv", index=False)
        log(f"    -> test {row['test_nt']:.4f} nT, background stripes Br/Bt/Bp "
            f"{stripes['Br']:.2f}/{stripes['Btheta']:.2f}/{stripes['Bphi']:.2f}")
        return row

    started = time.perf_counter()
    data, grid, system, _, _ = build_system(observations, spacing_km=fit["spacing_km"], depth_km=fit["depth_km"], **common)
    log(f"system: {system.nparam} parameters, {data['n_test_passes']} test passes held out "
        f"[{time.perf_counter() - started:.0f}s]")
    nbands, holdout = system.nbands, data["holdout_band"]
    base = log_weights(reference_weights, nbands, holdout)
    cv = system.evaluate(reference_weights)
    log(f"reference weights on this split: CV {cv['vector_rmse_nt']:.4f} nT")
    record("reference", "reference weights, gradient @ 0 km", system, grid, reference_weights, cv,
           crosstrack_altitude_km=0.0, crosstrack_order=1, spacing_km=fit["spacing_km"], depth_km=fit["depth_km"])

    log("cross-track variants (data weights fixed; alpha_l2 and alpha_crosstrack searched):")
    best_variant = None
    for order in args.orders:
        for altitude in args.altitudes:
            system.set_crosstrack(altitude, order)
            label = f"{'gradient' if order == 1 else 'curvature'} @ {altitude:g} km"
            search = restricted(system, base, nbands, holdout, n_initial=args.n_initial, n_refine=args.n_refine,
                                label=label, log=log)
            row = record("crosstrack", label, system, grid, search["weights"], search["best"],
                         crosstrack_altitude_km=altitude, crosstrack_order=order,
                         spacing_km=fit["spacing_km"], depth_km=fit["depth_km"])
            if best_variant is None or row["cv_nt"] < best_variant["row"]["cv_nt"]:
                best_variant = {"row": row, "weights": search["weights"]}
    altitude = best_variant["row"]["crosstrack_altitude_km"]
    order = best_variant["row"]["crosstrack_order"]
    log(f"best cross-track variant by CV: {best_variant['row']['variant']}")
    del system, data  # free the base system's normal matrices before building larger grids

    log("grid variants with that cross-track variant:")
    best_config = dict(best_variant["row"])
    best_weights = best_variant["weights"]
    for item in args.grids:
        spacing, depth = map(float, item.split(":"))
        started = time.perf_counter()
        try:
            data_g, grid_g, system_g, _, _ = build_system(observations, spacing_km=spacing, depth_km=depth,
                                                          crosstrack_altitude_km=altitude, crosstrack_order=order,
                                                          **common)
        except ValueError as error:
            log(f"  grid {spacing:g} km / {depth:g} km skipped: {error}")
            continue
        log(f"  grid {spacing:g} km spacing, {depth:g} km depth: {system_g.nparam} parameters "
            f"[{time.perf_counter() - started:.0f}s]")
        search = restricted(system_g, log_weights(best_weights, nbands, holdout), nbands, holdout,
                            n_initial=args.n_initial, n_refine=args.n_refine,
                            label=f"grid {spacing:g}/{depth:g}", log=log)
        row = record("grid", f"grid {spacing:g} km / {depth:g} km", system_g, grid_g, search["weights"], search["best"],
                     crosstrack_altitude_km=altitude, crosstrack_order=order, spacing_km=spacing, depth_km=depth)
        if row["cv_nt"] < best_config["cv_nt"]:
            best_config, best_weights = dict(row), search["weights"]
        del system_g

    log(f"best configuration by CV: {best_config['variant']} (spacing {best_config['spacing_km']:g} km, depth "
        f"{best_config['depth_km']:g} km, cross-track {order} @ {altitude:g} km); full warm-started search follows")

    def progress(count, row):
        if count % 10 == 0:
            log(f"  [full search {count}] best so far tracked; this eval {row['cost_nt']:.4f} nT")

    final_dir = output / "final"
    solution = fit_multialtitude_dipoles(
        observations, spacing_km=best_config["spacing_km"], depth_km=best_config["depth_km"],
        crosstrack_altitude_km=altitude, crosstrack_order=order, n_initial=args.final_initial,
        n_refine=args.final_refine, search_start=log_weights(best_weights, nbands, holdout), progress=progress,
        **{k: v for k, v in common.items()})
    low = float(np.median(solution["data"]["altitude_km"][solution["data"]["band"] == holdout]))
    maps = surface_maps(solution, bounds=data_bounds, altitudes_km=(0.0, round(low, 1)))
    stripes = {key[4:]: {"all": striping_index(maps, key[4:]),
                         "background": striping_index(maps, key[4:], background_quantile=0.5)}
               for key in maps if key.startswith("rtp_")}
    summary = save_multialtitude_fit(solution, final_dir, maps=maps, metadata={
        "args": dict(settings, spacing_km=best_config["spacing_km"], depth_km=best_config["depth_km"],
                     crosstrack_altitude=altitude, crosstrack_order=order, test_fraction=args.test_fraction,
                     output=str(final_dir)),
        "dataset": str(reference / "dataset_9hz.csv"), "striping_index_ew_over_ns": stripes,
        "refinement": str(output / "variants.csv")})
    (final_dir / "dataset_9hz.csv").write_bytes((reference / "dataset_9hz.csv").read_bytes())
    from run import plot
    plot(solution, maps, final_dir)
    best = solution["search"]["best"]
    test = summary["test_metrics"]
    rows.append(dict(stage="final", variant=f"full search: {best_config['variant']}", cv_nt=float(best["cost_nt"]),
                     test_nt=test["vector_rmse_nt"],
                     **{f"cv_{c}": float(best[f"vector_rmse_{c}_nt"]) for c in ("Br", "Btheta", "Bphi")},
                     **{f"test_{c}": test[f"vector_rmse_{c}_nt"] for c in ("Br", "Btheta", "Bphi")},
                     cv_gradient_nt=float(best["gradient_rmse_nt"]), test_gradient_nt=test["gradient_rmse_nt"],
                     **{f"stripes_{c}": v for c, v in stripes[f"{round(low, 1):g}km"]["background"].items()},
                     alpha_l2=solution["weights"]["alpha_l2"],
                     alpha_crosstrack=solution["weights"].get("alpha_crosstrack", 0.0),
                     n_parameters=solution["system"].nparam, crosstrack_altitude_km=altitude, crosstrack_order=order,
                     spacing_km=best_config["spacing_km"], depth_km=best_config["depth_km"]))
    table = pd.DataFrame(rows)
    table.to_csv(output / "variants.csv", index=False)
    log("\n" + table[["stage", "variant", "cv_nt", "test_nt", "stripes_Br", "stripes_Btheta", "stripes_Bphi",
                      "n_parameters"]].round(3).to_string(index=False))
    log(f"final run saved in {final_dir}")


if __name__ == "__main__":
    main()
