"""Plot the measured section and two out-of-sample profiles from osborne.py."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from osborne import HERE, strike_intervals


def plot(out):
    data = pd.read_csv(out / "profiles.csv")
    sec = pd.read_csv(HERE / "section.csv")
    models = json.loads((HERE / "models.json").read_text())
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 9.5, "pdf.fonttype": 42, "axes.axisbelow": True})
    fig = plt.figure(figsize=(7.4, 7.55))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.17, .87, .83], hspace=.51,
                            wspace=.29, left=.1, right=.935, top=.954, bottom=.068)
    axes = [fig.add_subplot(g) for g in grid]
    for ax, col, label in zip(axes, ["tmi", "w4_r0"], ["(a) Observed anomaly", "(b) Tapered prediction"]):
        im = ax.scatter(data.E / 1000, data.N / 1000, c=data[col], s=10, linewidth=0,
                        vmin=-2000, vmax=5600, cmap="RdBu_r")
        ax.set(title=label, xlabel="East (km)", xlim=(-1.5, 1.5), ylim=(-1.45, 1.5),
               xticks=[-1, 0, 1], yticks=[-1, 0, 1])
        ax.set_aspect("equal")
        for line in [5675, 5677]:
            ax.text(-1.58, data.loc[data.line == line, "N"].mean() / 1000, str(line),
                    ha="right", va="center", color="#30475a", fontsize=7)
    axes[0].set_ylabel("North (km)", labelpad=16)
    bounds = axes[1].get_position()
    cax = fig.add_axes([bounds.x1+.015, bounds.y0, .014, bounds.height])
    fig.colorbar(im, cax=cax, label="Anomaly (nT)", ticks=[-2000,0,2000,4000])
    red, blue = "#cf500c", "#006ca5"
    for ax, line, tag in zip(axes[2:4], [5675,5677], ["c","d"]):
        s = data[data.line == line]
        ax.grid(alpha=.22)
        ax.plot(s.E/1000, s.benchmark, "--", color=red, lw=1.5, label="Uniform")
        ax.plot(s.E/1000, s.w4_r0, color=blue, lw=1.6, label="Tapered")
        ax.plot(s.E/1000, s.tmi, "o", ms=2.8, color="#152632", markeredgewidth=0, label="Observed")
        ax.set(title=f"({tag}) Withheld line {line}", xlabel="East (km)", xlim=(-1.4, 1.4),
               ylim=(-1050, 6300), yticks=[0, 2000, 4000, 6000], xticks=[-1, -.5, 0, .5, 1])
    axes[2].set_ylabel("Anomaly (nT)")
    axes[3].legend(loc="upper left", frameon=False, fontsize=7.6, handlelength=2.1, handletextpad=.45)
    ax = axes[4]
    for k, s in sec.groupby("domain"):
        color = ["#0072b2", "#d55e00", "#009e73", "#bb6297"][k-1]
        ax.fill(s.x_m, s.depth_m, edgecolor=color, facecolor=color+"8c", lw=1)
    ax.axhline(0, color="0.35", lw=.85)
    ax.set(title="(e) Geological section", xlabel="Across strike toward NE (m)",
           ylabel="Depth (m)", ylim=(320,-4), xlim=(0,500))
    ax.set_aspect("equal")
    ax = axes[5]
    for width, color, ls, label in [(0, red, "--", "Uniform"), (.4, blue, "-", "Tapered")]:
        cells = list(strike_intervals(width))
        x = [c - d/2 for c, d, w in cells] + [(1 + width)/2]
        ax.stairs([w for c, d, w in cells], x, color=color, linestyle=ls,
                  lw=1.6, label=label)
    ax.set(title="(f) Along-strike magnetization", xlabel=r"Distance from center / $L$",
           ylabel="Relative amplitude", ylim=(-.025,1.12), xlim=(-.85,.85),
           yticks=[0, 1/3, 2/3, 1], yticklabels=["0", "1/3", "2/3", "1"])
    ax.grid(alpha=.22)
    for ext in ["pdf", "png"]:
        fig.savefig(out / ("earth_osborne_taper." + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "output")
    plot(parser.parse_args().out)
