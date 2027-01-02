"""Compare a buried uniform sphere and a shrinking magnetic block with their exterior fields."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from gravmagpy import block, polygon, run_sphere_model, sphere_model, spherical_to_cartesian

HERE = Path(__file__).resolve().parent
RADIUS = 1737.4  # km
DEPTH = 20.0
SIZE = 6.0  # sphere radius in km
CENTER = RADIUS - DEPTH
VOLUME = 4 * np.pi * (SIZE * 1000)**3 / 3
MAGNETIZATION = np.array([1., -2., 3.])
MOMENT = VOLUME * MAGNETIZATION
DENSITY = 400.  # kg/m3


def sphere_layers(count, gravity):
    """Approximate each radial slice by the spherical cap at its midpoint."""
    material = {"density_kg_m3": DENSITY} if gravity else {"magnetization_a_m": MAGNETIZATION}
    edges = np.linspace(DEPTH - SIZE, DEPTH + SIZE, count + 1)
    angle = np.arange(4 * count) * (2 * np.pi / (4 * count))
    for top, bottom in zip(edges, edges[1:]):
        r = RADIUS - (top + bottom) / 2
        cap = np.arccos((CENTER**2 + r**2 - SIZE**2) / (2 * CENTER * r))
        lat = np.arcsin(np.sin(cap) * np.sin(angle))
        lon = np.arctan2(np.sin(cap) * np.cos(angle), np.cos(cap))
        yield polygon(np.rad2deg(np.column_stack((lat, lon))), [top, bottom], **material)


def small_block(width):
    """Hold the magnetic moment fixed as the block shrinks."""
    half = width / (2 * CENTER)
    bounds = np.rad2deg([-half, half])
    depth = [DEPTH - width / 2, DEPTH + width / 2]
    outer, inner = (RADIUS - np.array(depth)) * 1000
    volume = (outer**3 - inner**3) / 3 * (2 * half) * (2 * np.sin(half))
    return block(bounds, bounds, depth, magnetization_a_m=MOMENT / volume)


def exterior_field(xyz_km, gravity):
    delta = (xyz_km - np.array([CENTER, 0, 0])) * 1000
    r = np.linalg.norm(delta, axis=-1, keepdims=True)
    if gravity:
        return -6.67430e-6 * DENSITY * VOLUME * delta / r**3  # mGal
    return 100 * (3 * (delta @ MOMENT)[..., None] * delta / r**5 - MOMENT / r**3)  # nT


def measurements():
    axis = np.linspace(-1, 1, 7)
    lat, lon = np.meshgrid(axis, axis, indexing="ij")
    for altitude in (0, 18, 30):
        xyz = spherical_to_cartesian(lat, lon, RADIUS + altitude)
        for case in ("magnetic_sphere", "gravity_sphere", "dipole_limit"):
            gravity = case == "gravity_sphere"
            reference = exterior_field(xyz, gravity)
            for resolution in (4, 8, 16):
                width = 32 / resolution if case == "dipole_limit" else None
                sources = [small_block(width)] if width else list(sphere_layers(resolution, gravity))
                model = sphere_model(sources, latitude_deg=axis, longitude_deg=axis,
                                     altitude_km=altitude, radius_km=RADIUS)
                for solver, options in (("direct_sum", {"refine_factor": 1}),
                                        ("gauss_legendre", {"radial_order": 6, "latitude_order": 16,
                                                            "longitude_order": 16})):
                    result = run_sphere_model(model, solver=solver, solver_options=options)
                    diff = result["field"] - reference
                    yield dict(case=case, solver=solver, altitude_km=altitude, layers=len(sources),
                               block_width_km=width, unit=result["unit"],
                               relative_l2=np.linalg.norm(diff) / np.linalg.norm(reference),
                               max_vector_error=np.linalg.norm(diff, axis=-1).max())


def main():
    output = HERE / "output/analytical_fields.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        for index, row in enumerate(measurements()):
            if index == 0:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
    print(output)


OFFSETS = np.linspace(-.75, .75, 7)
# Cartesian axes at 0 N, 0 E are up, east, north.


@lru_cache(None)
def prism(width, depth, height, order):
    x, w = np.polynomial.legendre.leggauss(order)
    s = ((x[None, :]+np.arange(-3, 4, 2)[:, None])*width/8).ravel()
    v = np.tile(w*width/8, 4)
    z, q = np.polynomial.legendre.leggauss(8 if order == 20 else 12)
    dx, sy, sz = np.meshgrid(height+depth+3+3*z, s, s, indexing='ij')
    volume = (3*q[:, None, None]*v[None, :, None]*v[None, None, :]).ravel()
    dx, sy, sz = dx.ravel(), sy.ravel(), sz.ravel()
    vectors = []
    for north in OFFSETS*width:
        for east in OFFSETS*width:
            dy, dz = east-sy, north-sz
            r2 = dx*dx+dy*dy+dz*dz
            weight = volume/(r2*np.sqrt(r2))
            dot = 3*(MAGNETIZATION[0]*dx+MAGNETIZATION[1]*dy+MAGNETIZATION[2]*dz)/r2
            g = [-6.67430e-3*DENSITY*np.dot(weight, d) for d in (dx, dy, dz)]
            b = [100*np.dot(weight, d*dot-m) for d, m in zip((dx, dy, dz), MAGNETIZATION)]
            vectors.append([g, b])
    return np.array(vectors).reshape(7, 7, 2, 3)


def rel(a, b):
    return np.linalg.norm(a-b)/np.linalg.norm(b)


def compare_prism(R, width, depth, height, magnetic):
    angle = width/R
    ext = np.rad2deg(angle)*np.array([-.5, .5])
    grid = np.rad2deg(angle)*OFFSETS
    props = dict(magnetization_a_m=MAGNETIZATION) if magnetic else dict(density_kg_m3=DENSITY)
    body = block(ext, ext, [depth, depth+6], **props)
    model = sphere_model([body], latitude_deg=grid, longitude_deg=grid, altitude_km=height, radius_km=R)
    scale = 2*angle*np.sin(angle/2)*((R-depth)**3-(R-depth-6)**3)/(3*width**2*6)
    def pair(n):
        sp = run_sphere_model(model, solver='gauss_legendre', solver_options=dict(
            radial_order=3 if n == 20 else 4, latitude_order=n, longitude_order=n, subdivisions=4))['field']
        flat = prism(width, depth, height, n)[:, :, int(magnetic), :]*scale
        return sp, flat
    a, b = pair(20)
    s, f = pair(28)
    return [scale, rel(s, f), rel(f, s), rel(a, s), rel(b, f), np.linalg.norm(s-f, axis=-1).max()]


def run_curvature(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out/'comparison.csv').open('w') as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(['radius_km', 'width_km', 'depth_km', 'height_km', 'field', 'volume_ratio',
                         'relative_to_flat', 'relative_to_sphere', 'sphere_change', 'flat_change', 'max_vector_error'])
        for width in [10, 30, 60, 120, 240]:
            for depth in [2, 10]:
                for height in [10, 30, 100]:
                    for R in [6371, 3390, 1737.4, 500]:
                        for mag in [False, True]:
                            writer.writerow([R, width, depth, height, 'magnetic' if mag else 'gravity',
                                             *compare_prism(R, width, depth, height, mag)])
                            stream.flush()


def plot_curvature(table, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(table)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.right": False,
                         "axes.spines.top": False, "legend.frameon": False, "legend.fontsize": 8})
    blue, orange = "#24578e", "#c64c12"
    teal, purple = "#007f72", "#805390"
    assert len(df) == 240 and df[["sphere_change", "flat_change"]].max().max() < 1e-7
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.2), sharey=True)
    fig.subplots_adjust(wspace=.12, bottom=.28)
    for ax, field, title in zip(axes, ["gravity", "magnetic"], ["(a) Gravity", "(b) Magnetism"]):
        d = df[(df.field == field) & (df.depth_km == 2) & (df.height_km == 30)]
        for R, col, mark in zip([6371, 3390, 1737.4, 500], [blue, teal, orange, purple], "os^D"):
            g = d[d.radius_km == R].sort_values("width_km")
            ax.loglog(g.width_km / R, g.relative_to_sphere * 100, "-"+mark, color=col,
                      ms=4, label=f"{R:g} km")
        ax.axhline(1, color=".45", linestyle=":", lw=1)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set(xlabel="Width / radius", ylim=(.06, 55))
        ax.set_xticks([.002, .01, .05, .2, .5], [".002", ".01", ".05", ".2", ".5"])
        ax.set_yticks([.1, 1, 10, 50], [".1", "1", "10", "50"])
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Vector difference (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=True, fancybox=True)
    destination.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(destination / f"curvature.{suffix}", bbox_inches="tight", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--curvature", action="store_true", help="Compare spherical blocks with tangent-plane prisms")
    modes.add_argument("--plot-curvature", choices=("archive", "new"), help="Plot archived or newly computed results")
    args = parser.parse_args()
    output_dir = HERE / "output"
    if args.curvature:
        run_curvature(output_dir / "curvature")
    elif args.plot_curvature:
        source = HERE / "results" if args.plot_curvature == "archive" else output_dir / "curvature"
        plot_curvature(source / "comparison.csv", output_dir / "figures")
    else:
        main()
