"""Reproduce the clean and noisy block experiments in Sichler & Hékinian (2002)."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import solve

# Local inclination (down positive), declination (east of north), degrees.
TABLE = (-16.21, -18.05)
APPENDIX = (-16.2, -8.05)
SIGMA_DATA, SIGMA_MODEL = 6.1, 10.0
# Approximate (east km, north km, signed nT) read from Figure A1a, Archimer
# scan p. 10. Outer contours use the 40 nT spacing on the upper scale 1.
CONTOURS = np.array([
    (11, 20, 20), (24.4, 20, 20), (9.7, 16.1, 20), (26.1, 15.4, 20),
    (11.8, 14.4, 60), (17.8, 18.7, 60), (17.5, 17.1, 100),
    (32.1, 11.9, -20), (29.9, 15.1, -20), (29.2, 4.2, 20), (27.2, 0, 20),
    (23.8, 2.5, 60), (22.5, 4.5, 100), (17, 0, 20), (15.4, 4.4, 20),
    (11.7, 4.2, -20), (8, 7.6, -20), (11.3, 7.5, -60),
])


def direction(angles):
    """Field unit vector in global XYZ (up, east, north at 0°N, 0°E)."""
    inc, dec = np.radians(angles)
    return np.array([-np.sin(inc), np.cos(inc)*np.sin(dec), np.cos(inc)*np.cos(dec)])


def cell_matrix(thickness, offset, angles, order=10):
    """Planar finite-volume response in nT per A/m, projected along the main field.

    Compute each unique source/receiver displacement once. Distances and
    volume elements use km throughout, so the distance powers cancel.
    """
    east, north = np.meshgrid(np.arange(41), np.arange(21))
    sx, sy = np.meshgrid(np.arange(offset, 40.5, 1), np.arange(offset, 20.5, 1))
    dx = east.reshape(-1, 1) - sx.ravel()
    dy = north.reshape(-1, 1) - sy.ravel()
    x, ix = np.unique(dx.ravel(), return_inverse=True)
    y, iy = np.unique(dy.ravel(), return_inverse=True)
    up, e, n = direction(angles)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    kernel = np.zeros((len(y), len(x)))
    # 1 km x 1 km rectangular cells, upper surface 1 km below observations.
    for a, wa in zip(nodes, weights):
        ex = x - a/2
        for b, wb in zip(nodes, weights):
            ny = y[:, None] - b/2
            horizontal2 = ex**2 + ny**2
            horizontal_dot = e*ex + n*ny
            for c, wc in zip(nodes, weights):
                z = 1 + thickness*(1+c)/2
                r2 = horizontal2 + z*z
                dot = horizontal_dot + up*z
                kernel += wa*wb*wc * (3*dot**2/r2 - 1) / r2**1.5
    kernel *= 100 * thickness/8  # mu0/(4 pi) in nT and quadrature Jacobian
    return kernel[iy, ix].reshape(dx.shape), sx, sy


def invert(matrix, data):
    """Appendix A, equation A1 with zero prior and diagonal covariances."""
    system = matrix @ matrix.T
    system.flat[::len(system)+1] += (SIGMA_DATA/SIGMA_MODEL)**2
    return matrix.T @ solve(system, data, assume_a="pos")


def plot_experiment(path, title, fields, models, sx, sy, width, height):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.7), layout="constrained",
                             sharex=True, sharey=True)
    fig.suptitle(title, fontsize=15)
    for row, (field, model) in enumerate(zip(fields, models)):
        left, right = axes[row]
        left.set_title(["Magnetic anomaly", "Anomaly with noise"][row])
        right.set_title(["Recovered magnetization", "Recovery with noise"][row])
        image = left.contourf(np.arange(41), np.arange(21), field,
                              levels=np.arange(-660, 661, 40), cmap="RdBu_r", extend="both")
        left.contour(np.arange(41), np.arange(21), field, levels=np.arange(-660, 661, 40),
                     colors="0.2", linewidths=.35, linestyles="solid")
        recovery = right.pcolormesh(sx, sy, model, shading="nearest", cmap="RdBu_r",
                                    vmin=-14, vmax=14)
        for ax in (left, right):
            ax.set(xlim=(0, 40), ylim=(0, 20), aspect="equal", yticks=np.arange(0, 21, 5))
            ax.add_patch(plt.Rectangle((20-width/2, 10-height/2), width, height,
                                       fill=False, lw=1.3, ec="#ed4aba"))
        left.set_ylabel("North (km)")
    for ax in axes[1]:
        ax.set_xlabel("East (km)")
    for ax, artist, ticks, label in [
        (axes[1, 0], image, [-660, -440, -220, 0, 220, 440, 660], "Anomaly (nT)"),
        (axes[1, 1], recovery, np.arange(-12, 13, 4), "Magnetization (A/m)"),
    ]:
        fig.colorbar(artist, cax=ax.inset_axes([0, -.44, 1, .085]),
                     orientation="horizontal", ticks=ticks, label=label)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_contours(path, maps):
    """Compare only contour levels identifiable in the published scan."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.45), sharey=True)
    fig.subplots_adjust(left=.06, right=.985, bottom=.22, top=.82, wspace=.08)
    fig.suptitle("St. Paul magnetic anomaly", fontsize=16)
    levels = np.unique(CONTOURS[:, 2])
    colors = ["#214a8b", "#2389af", "#d79924", "#da562a", "#941135"]
    for ax, (title, field, width, height) in zip(axes, maps):
        ax.set_title(title)
        ax.set(aspect="equal", xlabel="East (km)", yticks=np.arange(0, 21, 5))
        ax.add_patch(plt.Rectangle((20-width/2, 10-height/2), width, height,
                                   fc="#eeeeee", ec=".55", linestyle="--"))
        ax.contour(field, levels=levels, colors=colors, linewidths=1.35)
        for level, color in zip(levels, colors):
            x, y = CONTOURS[CONTOURS[:, 2] == level, :2].T
            ax.scatter(x, y, s=38, color=color, edgecolor="white", zorder=4, clip_on=False)
    axes[0].set_ylabel("North (km)")
    handles = [Line2D([], [], color=c, label=f"{level:+.0f} nT") for c, level in zip(colors, levels)]
    handles.append(Line2D([], [], marker="o", color=".2", linestyle="none", label="Figure A1a samples"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def reproduce(total, card, here):
    """Compare the literal block and an inclusive grid-cell interpretation."""
    output = here / "output"
    inc, dec = np.radians(card["property"][3:5])
    np.testing.assert_allclose([np.cos(inc)*np.cos(dec), np.cos(inc)*np.sin(dec), np.sin(inc)],
                               direction(TABLE), atol=1e-10, rtol=0)
    # The reference card has 250 m spacing. Sample at the paper's 1 km interval.
    signed = total @ direction(TABLE)
    y, x = np.indices(signed.shape)
    pd.DataFrame(dict(east_km=x.ravel()/4, north_km=y.ravel()/4,
                      anomaly_nt=signed.ravel())).to_csv(output / "sichler_a1_sphere.csv", index=False)
    noise = np.random.default_rng(2002).normal(0, SIGMA_DATA, (21, 41))
    points = pd.DataFrame(CONTOURS, columns=["east_km", "north_km", "contour_nt"])
    rows, maps = [], []
    for name, width, height, thickness, offset, title in [
        ("block", 10, 4, 1, .5, "Published block (10 × 4 × 1 km)"),
        ("cells", 11, 5, .5, 0, "Inferred cell model (11 × 5 × 0.5 km)"),
    ]:
        for source, angles in [("table", TABLE), ("appendix", APPENDIX)]:
            matrix, sx, sy = cell_matrix(thickness, offset, angles)
            active = (abs(sx-20) <= width/2) & (abs(sy-10) <= height/2)
            clean = (matrix @ (10*active.ravel())).reshape(21, 41)
            sample = RegularGridInterpolator((np.arange(21), np.arange(41)), clean)
            values = sample(CONTOURS[:, [1, 0]])
            points[f"{name}_{source}_nt"] = values
            rms = np.sqrt(np.mean((values - CONTOURS[:, 2])**2))
            row = dict(model=name, direction=source, minimum_nt=clean.min(), maximum_nt=clean.max(),
                       contour_rms_nt=rms)
            rows.append(row)
            if source != "table":
                continue
            maps.append((title, clean, width, height))
            if name == "block":
                delta = signed[::4, ::4] - clean
                row["sphere_vs_flat_max_nt"] = np.abs(delta).max()
                if np.abs(delta).max() > 1:
                    raise ValueError("Check reference geometry, sampling and field direction")
            fields = np.stack([clean, clean + noise])
            models = invert(matrix, fields.reshape(2, -1).T).T.reshape(2, *sx.shape)
            for label, model in zip(("clean", "noisy"), models):
                row[label+"_min_am"] = model.min()
                row[label+"_max_am"] = model.max()
            np.savez_compressed(output / f"sichler_a1_{name}.npz", fields_nt=fields,
                                magnetization_am=models, east_km=sx, north_km=sy)
            plot_experiment(here / "figs" / f"sichler_a1_{name}.png",
                            title, fields, models, sx, sy, width, height)
    plot_contours(here / "figs" / "sichler_a1_contours.png", maps)
    points.to_csv(output / "sichler_a1_contours.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "sichler_a1_comparison.csv", index=False)
