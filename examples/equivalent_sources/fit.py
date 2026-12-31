"""Run finite-solid or stacked-monopole magnetic fits from files or synthetic data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gravmagpy import load_lpmag_csv, regional_monopole_grid, spherical_to_cartesian
from gravmagpy.ravat import monopole_kernel
from gravmagpy.solid_sources import cylinder_gravity, fit_solid, predict_solid
from gravmagpy.stacked_monopoles import fit_stacked_monopoles, stack_observations

HERE = Path(__file__).resolve().parent
SHAPES = {"cuboid": dict(east_km=6., north_km=4.), "cylinder": dict(diameter_km=6.),
          "segment": dict(inner_km=1., width_km=2., start_deg=0., span_deg=90.)}


def solid(args):
    if args.input:
        if len(args.input) != 1 or not args.config:
            raise ValueError("provide one survey CSV and --config for a solid")
        config = json.loads(args.config.read_text())
        if config["initial"]["shape"] != args.shape:
            raise ValueError("initial shape must match the requested geometry")
        table = pd.read_csv(args.input[0])
        observed = table[["br_nt", "btheta_nt", "bphi_nt"]].to_numpy(float)
    else:
        source = dict(shape=args.shape, lat_deg=0., lon_deg=0., depth_top_km=4., height_km=2.,
                      me_a_m=1., mn_a_m=-2., mu_a_m=3., **SHAPES[args.shape])
        config = dict(initial=dict(source, me_a_m=0., mn_a_m=0., mu_a_m=1., depth_top_km=3.),
                      bounds=dict(me_a_m=[-10, 10], mn_a_m=[-10, 10], mu_a_m=[-10, 10], depth_top_km=[1, 8]))
        axis = np.rad2deg(np.linspace(-8., 8., 13)/args.radius_km)
        lon, lat = np.meshgrid(axis, axis)
        table = pd.DataFrame(dict(lat_deg=lat.ravel(), lon_deg=lon.ravel(), altitude_km=2.))
    xyz = spherical_to_cartesian(table.lat_deg, table.lon_deg, args.radius_km + table.altitude_km)
    if not args.input:
        observed = predict_solid(xyz, source, radius_km=args.radius_km)
        table[["br_nt", "btheta_nt", "bphi_nt"]] = observed
    fit = fit_solid(xyz, observed, radius_km=args.radius_km, **config)
    if not fit["success"]:
        raise RuntimeError(fit["message"])
    if args.scene:
        from scene import plot_scene
        plot_scene(xyz, fit["source"], args.radius_km, args.output / "field.html")
    if args.density is not None:
        table["gravity_model_down_mgal"] = cylinder_gravity(xyz, fit["source"], args.density, radius_km=args.radius_km)
    (args.output / "fit.json").write_text(json.dumps(fit["source"], indent=2) + "\n")
    if not args.input:
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return table, observed, fit["brtp_nt"], ["br", "btheta", "bphi"]


def monopoles(args):
    west, south, east, north = args.region
    grid = regional_monopole_grid(args.region, spacing_km=args.spacing_km, depth_km=args.depth_km,
                                  a_km=args.radius_km, b_km=args.radius_km)
    if args.input:
        table = load_lpmag_csv(args.input, radius_km=args.radius_km, latitude_range=(south, north),
                               longitude_range=(west, east), wake_only=False)["table"]
    else:
        lon, lat, alt = np.meshgrid(np.linspace(west, east if east > west else east+360, 12),
                                    np.linspace(south, north, 12), [10., 20.])
        table = pd.DataFrame(dict(lon_deg=lon.ravel(), lat_deg=lat.ravel(), altitude_km=alt.ravel()))
        xyz = spherical_to_cartesian(table.lat_deg, table.lon_deg, args.radius_km+table.altitude_km)
        table[["x_km", "y_km", "z_km"]] = xyz
        charges = np.zeros(len(grid["table"]))
        charges[len(charges)//2] = 1000.
        table[["bx_nt", "by_nt", "bz_nt"]] = monopole_kernel(xyz, grid["source_xyz_km"]) @ charges
    table.to_csv(args.output / "observations.csv", index=False)
    stack = stack_observations(table, bins=args.bins, min_count=args.min_count, west_deg=west)
    fit = fit_stacked_monopoles(stack, grid, bounds=args.charge_bounds, damping=args.damping,
                                reference=args.reference, weight_by_count=args.weight_by_count)
    fit["sources"].to_csv(args.output / "monopoles.csv", index=False)
    return stack, stack[["bx_nt", "by_nt", "bz_nt"]].to_numpy(), fit["field_nt"], ["bx", "by", "bz"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", choices=[*SHAPES, "monopoles"])
    parser.add_argument("--input", type=Path, nargs="+", help="omit for a synthetic survey")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--radius-km", type=float, default=1737.4)
    finite = parser.add_argument_group("solids")
    finite.add_argument("--scene", action="store_true", help="write a Plotly field-line scene")
    finite.add_argument("--config", type=Path, help="JSON with initial, bounds and optional weights")
    finite.add_argument("--density", type=float, help="post-fit cylinder or segment density contrast, kg/m³")
    point = parser.add_argument_group("monopoles")
    point.add_argument("--region", type=float, nargs=4, metavar=("W", "S", "E", "N"))
    point.add_argument("--spacing-km", type=float, default=10.)
    point.add_argument("--depth-km", type=float, default=10.)
    point.add_argument("--bins", type=float, nargs=3, default=(.1, .1, 5.))
    point.add_argument("--min-count", type=int, default=1)
    point.add_argument("--weight-by-count", action="store_true")
    point.add_argument("--charge-bounds", type=float, nargs=2, default=(-np.inf, np.inf))
    point.add_argument("--damping", type=float, default=0.)
    point.add_argument("--reference", type=float, default=0.)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.scene and args.shape == "monopoles":
        parser.error("--scene requires a solid")
    if args.shape == "monopoles" and args.input and not args.region:
        parser.error("--region W S E N is required for monopole data")
    if args.config and (not args.input or args.shape == "monopoles"):
        parser.error("--config applies to measured solid surveys only")
    if args.density is not None and args.shape not in ("cylinder", "segment"):
        parser.error("--density requires cylinder or segment")
    args.region = args.region or (-.5, -.5, .5, .5)
    args.output = args.output or HERE / "output" / args.shape
    destinations = {args.output / name for name in ("fit.json", "observations.csv", "predictions.csv", "monopoles.csv")}
    if any(p.resolve() in {d.resolve() for d in destinations} for p in (args.input or []) + [args.config] if p):
        parser.error("choose a separate --output directory to avoid overwriting input data")
    args.output.mkdir(parents=True, exist_ok=True)
    table, observed, predicted, labels = monopoles(args) if args.shape == "monopoles" else solid(args)
    table[[f"{name}_model_nt" for name in labels]] = predicted
    table.to_csv(args.output / "predictions.csv", index=False)
    print("RMSE (nT)", dict(zip(labels, np.sqrt(np.mean((observed-predicted)**2, axis=0)).tolist())))
    if args.plot:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
        for ax, title, field in zip(axes, ["Observed", "Modeled", "Residual"],
                                    [observed, predicted, observed-predicted]):
            image = ax.scatter(table.lon_deg, table.lat_deg, c=np.linalg.norm(field, axis=1),
                               vmin=0, vmax=np.linalg.norm(observed, axis=1).max() if ax != axes[2] else None)
            ax.set(title=title, xlabel="Longitude (°)")
            fig.colorbar(image, ax=ax, label="Vector magnitude (nT)")
        axes[0].set_ylabel("Latitude (°)")
        fig.savefig(args.output / "comparison.png", dpi=150)


if __name__ == "__main__":
    main()
