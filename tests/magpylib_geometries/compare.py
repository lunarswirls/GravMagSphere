"""Regenerate the CSV and oblique radial-field comparison in this directory."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from test_geometries import (
    ALTITUDES, AXIS, MAGNETIZATIONS, SHAPES, cartesian_field, components, errors,
    magpy, reference, spherical_field,
)

HERE = Path(__file__).resolve().parent


def compare():
    if magpy is None:
        raise SystemExit("Install magpylib>=5,<6 before running the comparisons.")
    maps = {}
    with (HERE / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["shape", "magnetization", "height_km", "method", "relative_l2",
                         "max_abs_nt", "rmse_br_nt", "rmse_btheta_nt", "rmse_bphi_nt"])
        for shape in SHAPES:
            for name, magnetization in MAGNETIZATIONS.items():
                ref = components(reference(shape, magnetization))
                flat = components(cartesian_field(shape, magnetization, 12))
                blocks = components(spherical_field(shape, magnetization, 96))
                for label, field in (("cartesian", flat), ("spherical", blocks)):
                    for i, height in enumerate(ALTITUDES):
                        rmse = np.sqrt(np.mean((field[i]-ref[i])**2, axis=(0, 1)))
                        metrics = (*errors(field[i], ref[i]), *rmse)
                        writer.writerow([shape, name, height, label, *(f"{v:.9g}" for v in metrics)])
                if name == "oblique":
                    maps[shape] = ref[0, :, :, 0], blocks[0, :, :, 0]
    return maps


def plot(maps):
    fig, axes = plt.subplots(3, 3, figsize=(11, 10), layout="constrained", sharex=True, sharey=True)
    fig.suptitle(f"Radial magnetic field at {ALTITUDES[0]:g} km above the tangent plane"
                 "   •   Oblique magnetization", fontsize=15)
    for ax, title in zip(axes[0], ("Magpylib (nT)", "GravMagSphere blocks (nT)", "Blocks − Magpylib (pT)")):
        ax.set_title(title, pad=12)
    for row, (shape, (ref, blocks)) in zip(axes, maps.items()):
        limit = max(abs(ref).max(), abs(blocks).max())
        for j, (ax, values) in enumerate(zip(row, (ref, blocks, (blocks-ref)*1000))):
            bound = limit if j < 2 else abs(values).max()
            mesh = ax.pcolormesh(AXIS, AXIS, values, cmap="RdBu_r", norm=Normalize(-bound, bound),
                                 shading="nearest")
            ax.set_aspect("equal")
            ax.set_xticks([-8, -4, 0, 4, 8])
            ax.set_yticks([-8, -4, 0, 4, 8])
            if j:
                fig.colorbar(mesh, ax=ax, shrink=0.8, pad=0.03)
        row[0].set_ylabel(shape.replace("CylinderSegment", "Cylinder segment") + "\nNorth (km)")
    for ax in axes[-1]:
        ax.set_xlabel("East (km)")
    fig.savefig(HERE / "radial_fields.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(compare())
