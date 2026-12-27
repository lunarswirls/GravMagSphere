"""Summarize out-of-fold predictions and plot all-pass maps separately."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd
from validate_passes import OUT, REGIONS


def summary(data):
    groups = []
    for (name, kind, model), e in data.groupby(["region", "kind", "model"]):
        if e.pass_id.duplicated().any() or e.fold.nunique() != 5:
            raise ValueError("Incomplete or repeated holdout")
        groups.append(dict(region=name, kind=kind, model=model, passes=len(e), samples=e["size"].sum(),
            pooled=np.sqrt(np.average(e["mean"], weights=e["size"])), equal_pass=np.sqrt(e["mean"].mean())))
    return pd.DataFrame(groups)


def main():
    rows, panels = [], []
    for name, (folder, _) in REGIONS.items():
        dest = OUT / folder
        errors = pd.read_csv(dest / "errors.csv")
        split = pd.read_csv(dest / "split.csv").set_index("pass_id").fold
        for _, group in errors.groupby(["kind", "model"]):
            if set(group.pass_id) != set(split.index[split >= 0]) or not np.all(group.fold == group.pass_id.map(split)):
                raise ValueError(name)
        rows.append(errors)
        maps = dict(np.load(dest / "map.npz"))
        panels.append((name, maps))
    result = summary(pd.concat(rows))
    result.to_csv(OUT / "summary.csv", index=False)
    print(result.to_string(index=False))
    widths = [(np.ptp(m["lon_deg"])+2)*np.cos(np.deg2rad(m["lat_deg"].mean())) /
              (np.ptp(m["lat_deg"])+2) for _, m in panels]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 4.1), layout="constrained", gridspec_kw={"width_ratios": widths})
    for label, (region, maps), ax in zip("abc", panels, axes):
        lon, lat = maps["lon_deg"], maps["lat_deg"]
        if maps["total_20km"].max() > 45:
            raise ValueError(f"{region}: field exceeds the shared color limit")
        ax.set_facecolor("#e6eaef")
        mesh = ax.pcolormesh(lon, lat, maps["total_20km"], shading="nearest",
                             cmap="inferno", norm=PowerNorm(0.5, vmin=0, vmax=45), rasterized=True)
        x, y, _ = maps["tracks"].T
        ax.scatter(x, y, s=0.45, color="#6ffaff", lw=0, alpha=0.73, rasterized=True)
        ax.set(xlim=(lon[0]-1, lon[-1]+1), ylim=(lat[0]-1, lat[-1]+1))
        ax.set_aspect(1 / np.cos(np.deg2rad(lat.mean())))
        ax.set_title(f"({label})  {region}", loc="left", fontsize=11, weight="bold")
        ax.tick_params(labelsize=9)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
    axes[1].set_xlabel("Longitude (°E)", fontsize=11)
    # Center on the map row while keeping the shared label in the figure margin.
    fig.supylabel("Latitude (°N)", fontsize=11, y=0.5,
                  transform=blended_transform_factory(fig.transFigure, axes[0].transAxes))
    bar = fig.colorbar(mesh, ax=axes, orientation="horizontal", shrink=0.80,
                       aspect=36, pad=0.045, ticks=[0, 1, 3, 5, 10, 15, 20, 30, 45])
    bar.set_label("Modeled field magnitude at 20 km (nT)")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"lunar_inversions.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
