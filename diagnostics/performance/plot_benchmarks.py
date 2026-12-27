"""Replot the archived measurements, or pass --new to use the latest run."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
BLUE, RED, TEAL = "#164b85", "#bd471c", "#007667"


def plot(folder):
    f = pd.read_csv(folder/"forward.csv")
    inv = pd.read_csv(folder/"inverse.csv")
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(8.4, 6.2), layout="constrained")
    opts = dict(ms=5, lw=1.6)
    for sweep, key, label, style, color in [
        ("sources", "elements", "Mass elements", "o-", BLUE),
        ("positions", "positions", "Observation points", "s--", RED)]:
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
    c.plot(u.threads, u.speedup, "o-", color=TEAL, **opts)
    for row in u.itertuples():
        c.annotate(f"{row.efficiency:.0%}", (row.threads, row.speedup),
                   xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
    c.set(xlabel="OpenMP threads", ylabel="Speedup", xticks=u.threads, ylim=(0.9, 2.04))
    for method, label, style, color in [("dipole_grid", "Dipole moments", "o-", BLUE),
                                         ("density", "Density contrasts", "s--", RED)]:
        u = inv[inv.method == method]
        d.loglog(u.unknowns, u.median_s, style, color=color, label=label, **opts)
    d.set(xlabel="Fitted parameters", ylabel="Wall time (s)")
    for ax, title in zip((a, b, c, d), ("(a)  Direct summation", "(b)  Accuracy and cost",
                                       "(c)  Schmidt transform", "(d)  Inversion")):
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
    plot(HERE/("output" if "--new" in sys.argv else "results"))
