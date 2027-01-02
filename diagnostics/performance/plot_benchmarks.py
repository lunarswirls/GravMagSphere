"""Replot the archived measurements as the manuscript scaling figure.

With no argument, read results/. Pass --new to read the latest run in output/, or pass a
folder that holds forward.csv and inverse.csv.
"""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BLUE, RED, TEAL = "#164b85", "#bd471c", "#007667"


def plot(folder):
    f = pd.read_csv(folder/"forward.csv")
    inv = pd.read_csv(folder/"inverse.csv")
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.25, 5.55), layout="constrained")
    opts = dict(ms=4.5, lw=1.3, mec="white", mew=0.6)
    for sweep, key, label, style, color in [
        ("sources", "elements", "Mass elements", "o-", "goldenrod"),
        ("positions", "positions", "Observation points", "s--", "firebrick")]:
        u = f[(f.sweep == sweep) & (f.method == "direct_sum")]
        a.loglog(u[key], u.median_s, style, color=color, label=label, **opts)
    a.set(xlabel="Number varied", ylabel="Wall time (s)")
    for sweep, label, style, color in [
        ("mesh", "Direct", "o-", BLUE), ("degree", "Schmidt", "^--", TEAL),
        ("order", "Quadrature", "s-", RED)]:
        u = f[f.sweep == sweep]
        b.loglog(u.median_s, u.relative_l2, style, color=color, label=label, **opts)
    b.set(xlabel="Wall time (s)", ylabel="Relative vector error", ylim=(2e-16, 5))
    u = f[f.sweep == "threads"]
    c.plot(u.threads, u.speedup, "o-", color="darkviolet", **opts)
    for row in u.itertuples():
        # the one-thread label sits beside its point, clear of the rising line
        offset, align = ((5, -3), "left") if row.threads == 1 else ((0, 7), "center")
        c.annotate(f"{row.efficiency:.0%}", (row.threads, row.speedup),
                   xytext=offset, textcoords="offset points", ha=align, fontsize=9)
    top = np.ceil((u.speedup.max()+0.05)*10)/10
    c.set(xlabel="OpenMP threads", ylabel="Speedup over one thread", xticks=u.threads, ylim=(0.95, top))
    for method, label, style, color in [("dipole_grid", "Dipole moments", "o-", "lightseagreen"),
                                         ("density", "Density contrasts", "s--", "hotpink")]:
        u = inv[inv.method == method]
        d.loglog(u.unknowns, u.median_s, style, color=color, label=label, **opts)
    d.set(xlabel="Fitted parameters", ylabel="Wall time (s)")
    for ax, title in zip((a, b, c, d), ("(a)  Direct summation", "(b)  Accuracy and cost",
                                       "(c)  Schmidt calculation at degree 360", "(d)  Inversion")):
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.tick_params(labelsize=9)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        if ax != c:
            ax.legend(fontsize=9, loc="upper left" if ax != b else "center right", frameon=False)
    (HERE/"output").mkdir(exist_ok=True)
    fig.savefig(HERE/"output"/"scaling.pdf")
    plt.close(fig)


if __name__ == "__main__":
    arguments = [item for item in sys.argv[1:] if item != "--new"]
    plot(Path(arguments[0]) if arguments else HERE/("output" if "--new" in sys.argv else "results"))
