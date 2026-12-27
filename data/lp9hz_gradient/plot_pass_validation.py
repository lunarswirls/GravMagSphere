"""Summarize out-of-fold predictions and plot the Reiner Gamma all-pass fits."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import pandas as pd
from validate_passes import MANUSCRIPT_REGION, OUT, REGIONS


def summary(data):
    groups = []
    for (name, kind, model), e in data.groupby(["region", "kind", "model"]):
        if e.overflight_id.duplicated().any() or e.fold.nunique() != 5:
            raise ValueError("Incomplete or repeated holdout")
        groups.append(dict(region=name, kind=kind, model=model, passes=len(e), samples=e["size"].sum(),
            pooled=np.sqrt(np.average(e["mean"], weights=e["size"])), equal_pass=np.sqrt(e["mean"].mean())))
    return pd.DataFrame(groups)


def main():
    name = MANUSCRIPT_REGION
    dest = OUT / REGIONS[name][0]
    errors = pd.read_csv(dest / "errors.csv")
    segments = pd.read_csv(dest / "split.csv")
    if segments.groupby("overflight_id").fold.nunique().gt(1).any():
        raise ValueError(f"{name}: overflight spans multiple folds")
    split = segments.groupby("overflight_id").fold.first()
    if set(errors.region) != {name} or set(zip(errors.kind, errors.model)) != {
            (kind, model) for kind in ("vector", "difference") for model in ("background", "grid", "atoms")}:
        raise ValueError("Expected both observables for the control and both fits")
    for _, group in errors.groupby(["kind", "model"]):
        if (set(group.overflight_id) != set(split.index[split >= 0])
                or not np.all(group.fold == group.overflight_id.map(split))):
            raise ValueError(name)
    result = summary(errors)
    result.to_csv(OUT / "summary.csv", index=False)
    print(result.to_string(index=False))
    with np.load(dest / "map.npz") as archive:
        maps = dict(archive)
    profile = pd.read_csv(dest / "target_profile.csv")
    fig, (ax, section, radial) = plt.subplots(1, 3, figsize=(10.2, 3.9), layout="constrained",
                                              gridspec_kw={"width_ratios": [1, 0.79, 0.77]})
    lon, lat = maps["lon_deg"], maps["lat_deg"]
    if maps["total_20km"].max() > 45:
        raise ValueError("Field exceeds the color limit")
    ax.set_facecolor("#e6eaef")
    mesh = ax.pcolormesh(lon, lat, maps["total_20km"], shading="nearest",
                         cmap="inferno", norm=PowerNorm(0.5, vmin=0, vmax=45), rasterized=True)
    x, y, _ = maps["tracks"].T
    ax.scatter(x, y, s=0.45, color="#6ffaff", lw=0, alpha=0.73, rasterized=True)
    ax.scatter(profile.longitude_deg.iloc[0], profile.latitude_deg.iloc[0], marker="*",
               s=190, color="white", edgecolor="black", linewidth=1.1, zorder=4)
    ax.set(xlim=(lon[0]-1, lon[-1]+1), ylim=(lat[0]-1, lat[-1]+1),
           xlabel="Longitude (°E)", ylabel="Latitude (°N)")
    ax.set_aspect(1 / np.cos(np.deg2rad(lat.mean())))
    ax.set_title("(a)  Reiner Gamma at 20 km", loc="left", fontsize=11, weight="bold")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
    bar = fig.colorbar(mesh, ax=ax, pad=0.035, aspect=24, ticks=[0, 1, 3, 5, 10, 15, 20, 30, 45])
    bar.set_label("Field magnitude (nT)")
    section.set_title("(b)  Lunar Vertex target", loc="left", fontsize=11, weight="bold")
    section.axhspan(0, maps["minimum_altitude_km"].item(), color="#e9eef3", zorder=0)
    section.axhline(20, color="0.5", ls=":", lw=1.1)
    section.plot(profile.grid_total_nt, profile.altitude_km, color="#1166a4", lw=2.3, label="Grid")
    section.plot(profile.atoms_total_nt, profile.altitude_km, color="firebrick", ls="--",
                 lw=2.1, label="Localized")
    limits = profile[["grid_total_nt", "atoms_total_nt"]].to_numpy()
    section.set(xscale="log", xlim=(min(10, 0.9*limits.min()), max(350, 1.10*limits.max())),
                ylim=(0, 30), xlabel="Field magnitude (nT)",
                ylabel="Altitude (km)")
    section.set_xticks([10, 20, 50, 100, 200], labels=["10", "20", "50", "100", "200"])
    section.legend(loc="upper right", frameon=False)
    radial.set_title("(c)  Near-surface field", loc="left", fontsize=11, weight="bold")
    low = profile[profile.altitude_km <= 5.]
    radial.set_facecolor("#e9eef3")
    radial.axvline(0, color="0.4", ls=":", lw=1.1)
    radial.plot(low.grid_br_nt, low.altitude_km, color="#1166a4", lw=2.3)
    radial.plot(low.atoms_br_nt, low.altitude_km, color="firebrick", ls="--", lw=2.1)
    radial.set(ylim=(0, 5), xlabel="Radial field (nT)", ylabel="Altitude (km)")
    radial.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    for panel in (ax, section, radial):
        panel.tick_params(labelsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"reiner_gamma_inversion.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
