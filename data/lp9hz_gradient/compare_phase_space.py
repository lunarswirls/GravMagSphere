#!/usr/bin/env python3
"""Compare the LP 9 Hz all-pass Gabor fit with the Wishbone source locations."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples/reiner_gamma_test"))
import plot_reiner_gamma_wishbone_surface_fieldlines_3d as wishbone
from gravmagpy.gradient_dipole import MOMENT_UNIT_AM2, sphere_dipole_grid
from gravmagpy.phase_space import build_atoms

OUTPUT = HERE / "output" / "reiner_gamma_full"


def reconstruct(output):
    """Project each fitted wavelength separately, including its Gaussian terms."""
    summary = json.loads((output / "summary.json").read_text())
    grid = sphere_dipole_grid(summary["data"]["bounds"], spacing_km=summary["grid"]["spacing_km"],
                              depth_km=summary["grid"]["depth_km"])
    atoms = pd.read_csv(output / "atoms.csv")
    with np.load(output / "solution.npz") as fit:
        np.testing.assert_allclose(grid["source_xyz_km"], fit["source_xyz_km"])
        np.testing.assert_allclose(atoms.coefficient, fit["coefficients"], atol=1e-15)
        atoms["coefficient"] = fit["coefficients"]
        expected = fit["moments"]
    atoms["energy"] = atoms.coefficient**2
    shares = 100 * atoms.groupby("wavelength_km").energy.sum() / atoms.energy.sum()
    centers, moments = {}, {}
    for wavelength, group in atoms.groupby("wavelength_km"):
        phi, metadata = build_atoms(grid, wavelengths_km=[wavelength])
        pd.testing.assert_frame_equal(metadata, group[metadata.columns].reset_index(drop=True),
                                      check_dtype=False, check_exact=False, atol=1e-10)
        moments[wavelength] = (phi @ group.coefficient.to_numpy()).reshape(-1, 3) * MOMENT_UNIT_AM2
        del phi
        cells = group.groupby(["lon_deg", "lat_deg"], as_index=False).energy.sum()
        centers[wavelength] = cells.assign(amplitude=np.sqrt(cells.energy))
    np.testing.assert_allclose(sum(moments.values()), expected, rtol=1e-7, atol=1.0)
    sources = {w: grid["table"].assign(amplitude=np.linalg.norm(m, axis=1)) for w, m in moments.items()}
    return shares, centers, sources


def draw(shares, centers, sources):
    bodies = wishbone.parse_body_models(wishbone.INPUT_IN)
    ref_lon = np.array([b["lon_center_deg"] for b in bodies]) % 360
    ref_lat = np.array([b["lat_center_deg"] for b in bodies])
    with np.load(wishbone.WAC_CACHE_NPZ) as patch:
        lon, lat, wac = patch["lon"] % 360, patch["lat"], patch["wac_norm"]
    bands = shares.nlargest(2).index
    west, east, south, north = 299.90, 303.10, 6.27, 8.43
    assert np.all((west < ref_lon) & (ref_lon < east) & (south < ref_lat) & (ref_lat < north))
    ink = "#162d42"
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.8))
    fig.subplots_adjust(left=.085, right=.872, bottom=.125, top=.837, wspace=.16, hspace=.23)
    fig.text(.055, .958, "Reiner Gamma  /  LP 9 Hz full solution", fontsize=20, weight="bold", color=ink)
    fig.text(.055, .922, "Phase-space wavelengths and reconstructed dipole moments", fontsize=13, color=ink)
    fig.legend([plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="#46f5ef",
                           markeredgecolor=ink, markersize=7)],
               [f"Hemingway & Garrick-Bethell (2012)\nWishbone · {len(bodies)} dipoles"],
               frameon=False, loc="upper right", bbox_to_anchor=(.96, .987), fontsize=11, labelcolor=ink)
    for col, w in enumerate(bands):
        axes[0, col].set_title(f"λ = {w:g} km   ·   {shares[w]:.2f}% of coefficient energy",
                               pad=12, fontsize=12, color=ink, weight="bold")
    for row, (data, marker, size, label) in enumerate([
        (centers, "s", 245, r"Coefficient amplitude  $\sqrt{\sum c^2}$"),
        (sources, "o", 135, "Dipole moment magnitude (A m²)"),
    ]):
        cells = [data[w].query("@west <= lon_deg <= @east and @south <= lat_deg <= @north") for w in bands]
        values = pd.concat(cells).amplitude
        norm = LogNorm(values.min(), values.max())
        for ax, cell, w in zip(axes[row], cells, bands):
            ax.pcolormesh(lon, lat, wac, shading="nearest", cmap="gray", vmin=-1.3, vmax=1.05, rasterized=True)
            points = ax.scatter(cell.lon_deg, cell.lat_deg, c=cell.amplitude, marker=marker, s=size,
                                norm=norm, cmap="inferno_r", edgecolor="white", linewidth=.55)
            ax.scatter(ref_lon, ref_lat, s=22, facecolor="#46f5ef", edgecolor=ink, linewidth=.75)
            ax.set(xlim=(west, east), ylim=(south, north), xticks=np.arange(300, 303.1, .5),
                   yticks=np.arange(6.5, 8.1, .5), aspect=1/np.cos(np.deg2rad(ref_lat.mean())))
            ax.tick_params(labelsize=9, colors=ink)
            for spine in ax.spines.values():
                spine.set_color("#8b9aa5")
            if row == 0:
                # A wavelength measured along the parallel at the source radius.
                y = 8.23
                length = np.rad2deg(w / ((wishbone.MOON_MEAN_RADIUS_KM - 5) * np.cos(np.deg2rad(y))))
                ax.plot([300.02, 300.02 + length], [y, y], "|-", lw=2, color=ink, markeredgewidth=2)
                ax.text(300.02 + length/2, y + .035, f"{w:g} km", ha="center", color=ink, fontsize=9)
            else:
                ax.set_xlabel("Longitude (°E)", color=ink)
        axes[row, 0].set_ylabel("Latitude (°N)", color=ink)
        bar = fig.colorbar(points, cax=axes[row, 1].inset_axes([1.045, 0, .04, 1]))
        bar.set_label(label, color=ink, labelpad=8)
        bar.ax.tick_params(labelsize=9, colors=ink)
    weak = shares.drop(bands)
    fig.text(.055, .046, "Squares show fitted pattern centers. Large circles show LP dipole moments at 5 km depth. "
             "Each row shares a logarithmic color scale.", fontsize=10, color=ink)
    fig.text(.055, .021, f"Shares use the full fit, including Gaussian terms. The 100 and 200 km bands together "
             f"account for {weak.sum():.6f}%.  LROC WAC imagery.", fontsize=10, color=ink)
    return fig


if __name__ == "__main__":
    figure = draw(*reconstruct(OUTPUT))
    for extension in ("png", "pdf"):
        figure.savefig(OUTPUT / f"phase_space_vs_wishbone.{extension}", dpi=200)
    plt.close(figure)
