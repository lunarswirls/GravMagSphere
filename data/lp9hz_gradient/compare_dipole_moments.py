#!/usr/bin/env python3
"""Compare the final LP 9 Hz moment vectors with the Wishbone dipole array."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, PowerNorm
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "examples/reiner_gamma_test"))
import plot_reiner_gamma_wishbone_surface_fieldlines_3d as wishbone

OUTPUT = HERE / "output" / "reiner_gamma_full"
LOCAL = (299.90, 303.10, 6.27, 8.43)
# Table 4 specifies equal moments. Finite box volumes in the example vary with latitude.
WISHBONE_MOMENT_AM2 = 1.82e11
INK = "#162d42"


def load_sources():
    with np.load(OUTPUT / "solution.npz") as fit:
        x, y, z = fit["source_xyz_km"].T
        # The saved XYZ vectors already sum all wavelengths, including Gaussian terms.
        lp = (np.degrees(np.arctan2(y, x)) % 360, np.degrees(np.arctan2(z, np.hypot(x, y))),
              np.linalg.norm(fit["moments"], axis=1))
    bodies = wishbone.parse_body_models(wishbone.INPUT_IN)
    ref = (np.array([b["lon_center_deg"] for b in bodies]) % 360,
           np.array([b["lat_center_deg"] for b in bodies]),
           np.full(len(bodies), WISHBONE_MOMENT_AM2))
    return lp, ref


def draw(lp, ref, regional=False):
    if regional:
        with np.load(OUTPUT / "maps.npz") as grid:
            west, east = grid["lon_deg"][[0, -1]]
            south, north = grid["lat_deg"][[0, -1]]
    else:
        west, east, south, north = LOCAL
        with np.load(wishbone.WAC_CACHE_NPZ) as patch:
            lon, lat, wac = patch["lon"] % 360, patch["lat"], patch["wac_norm"]

    def crop(source):
        x, y, moment = source
        keep = (x >= west) & (x <= east) & (y >= south) & (y <= north)
        return x[keep], y[keep], moment[keep]

    panels = [crop(lp), crop(ref)]
    mag = np.concatenate([p[2] for p in panels])
    norm = LogNorm(mag.min(), mag.max())
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.7 if regional else 5.65))
    fig.subplots_adjust(left=.069, right=.888, top=.793, bottom=.155, wspace=.17)
    fig.text(.055, .924, "Reiner Gamma dipole moment distribution", color=INK,
             fontsize=18, weight="bold")
    titles = ["LP MAG 9Hz GravMagSphere", "Hemingway & Garrick-Bethell Wishbone"]
    for ax, title, (x, y, moment) in zip(axes, titles, panels):
        if regional:
            ax.set_facecolor("#edf0f3")
            ax.grid(color="white", linewidth=.8)
            ax.set_axisbelow(True)
            ax.add_patch(plt.Rectangle(LOCAL[::2], LOCAL[1]-LOCAL[0], LOCAL[3]-LOCAL[2],
                                       fill=False, edgecolor=INK, ls="--", lw=.9, zorder=4))
        else:
            ax.pcolormesh(lon, lat, wac, shading="nearest", cmap="gray",
                          norm=PowerNorm(gamma=.75, vmin=.085, vmax=.75, clip=True), rasterized=True)
            ax.set_xticks(np.arange(300, 303.1, .5))
            ax.set_yticks(np.arange(6.5, 8.1, .5))
        sc = ax.scatter(x, y, c=moment, s=12 if regional else 46, cmap="inferno_r",
                        norm=norm, edgecolors="white", linewidths=.25 if regional else .55)
        ax.set(xlim=(west, east), ylim=(south, north),
               aspect=1/np.cos(np.deg2rad((north+south)/2)))
        ax.set_title(title, fontsize=11, weight="bold", color=INK, pad=10)
        ax.set_xlabel("Longitude (°E)", color=INK)
        ax.set_ylabel("Latitude (°N)", color=INK)
        ax.tick_params(colors=INK, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#8494a2")
    bar = fig.colorbar(sc, cax=axes[1].inset_axes([1.045, 0, .04, 1]))
    bar.set_label("Dipole moment magnitude (A m²)", labelpad=8, color=INK)
    bar.ax.tick_params(labelsize=9, colors=INK)
    return fig


if __name__ == "__main__":
    sources = load_sources()
    for regional in (False, True):
        fig = draw(*sources, regional=regional)
        name = "dipole_moments_vs_wishbone" + ("_regional" if regional else "")
        for ext in ("png", "pdf"):
            fig.savefig(OUTPUT / f"{name}.{ext}", dpi=240, bbox_inches="tight", pad_inches=.18)
        plt.close(fig)
