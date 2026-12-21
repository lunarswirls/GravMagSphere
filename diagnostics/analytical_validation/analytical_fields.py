"""Compare a buried uniform sphere and a shrinking magnetic block with their exterior fields."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from gravmagpy import block, polygon, run_sphere_model, sphere_model, spherical_to_cartesian

RADIUS = 1737.4  # km
DEPTH = 20.0
SIZE = 6.0  # sphere radius in km
CENTER = RADIUS - DEPTH
VOLUME = 4 * np.pi * (SIZE * 1000)**3 / 3
MOMENT = VOLUME * np.array([1., -2., 3.])
DENSITY = 400.  # kg/m3


def sphere_layers(count, gravity):
    """Approximate each radial slice by the spherical cap at its midpoint."""
    material = {"density_kg_m3": DENSITY} if gravity else {"magnetization_a_m": MOMENT / VOLUME}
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


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    output = Path(__file__).resolve().parent / "output/analytical_fields.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        for index, row in enumerate(measurements()):
            if index == 0:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
    print(output)
