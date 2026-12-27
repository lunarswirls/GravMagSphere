"""Finite-volume tests independent of the Fortran kernels. Requires Harmonica and Choclo."""
import csv
from pathlib import Path
import sys
import choclo
import harmonica as hm
import numpy as np
from scipy.special import roots_legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from gravmagpy import block, sphere_model, run_sphere_model

R = 1737.4
M = np.array([1., -2., 3.])


def forward(radius, lat, lon, source):
    model = sphere_model([source], radius_km=radius, altitude_km=30, latitude_deg=lat, longitude_deg=lon)
    return run_sphere_model(model, solver="gauss_legendre", solver_options=dict(
        radial_order=12, latitude_order=24, longitude_order=24))["field"]


def basis(lat, lon):
    c, s = np.cos(lon), np.sin(lon)
    u, v = np.cos(lat), np.sin(lat)
    return np.stack((u*c, u*s, v), -1), np.stack((-v*c, -v*s, u), -1), np.stack((-s, c, 0*s), -1)


def surface_field(stations, lat, lon, order):
    """Integrate M dot outward normal on all six curved faces, in km and nT."""
    bounds = [(R-8, R-2), np.deg2rad(lat), np.deg2rad(lon)]
    nodes, weights = roots_legendre(order)
    out = np.zeros_like(stations)
    for axis, ends in enumerate(bounds):
        for value, sign in zip(ends, (-1, 1)):
            rules = [(np.array([value]), np.ones(1)) if i == axis else
                     (a + (nodes+1)*(b-a)/2, weights*(b-a)/2) for i, (a, b) in enumerate(bounds)]
            r, p, l = [x.ravel() for x in np.meshgrid(*(x for x, _ in rules), indexing="ij")]
            w = np.prod(np.meshgrid(*(y for _, y in rules), indexing="ij"), axis=0).ravel()
            vectors = basis(p, l)
            area = (r**2*np.cos(p), r*np.cos(p), r)[axis]
            charge = sign * area * w * (vectors[axis] @ M)
            for i, point in enumerate(stations):
                delta = point - r[:, None]*vectors[0]
                out[i] += 100 * (charge / np.linalg.norm(delta, axis=1)**3) @ delta
    return out


def metric(x, y):
    return np.linalg.norm(x-y) / np.linalg.norm(y), np.max(abs(x-y))


def cases():
    for p, l in ((7, -59), (75, 180)):
        lat, lon = [p-1, p+1], [l-1, l+1]
        a, b = p + np.linspace(-1.5, 1.5, 25), l + np.linspace(-1.5, 1.5, 25)
        x, y = [z.ravel() for z in np.meshgrid(b, a)]
        up = basis(np.deg2rad(y), np.deg2rad(x))[0]
        g = forward(R, a, b, block(lat, lon, [2, 8], density_kg_m3=400))
        down = -np.sum(g.reshape(-1, 3)*up, axis=1)
        ref = hm.tesseroid_gravity((x, y, np.full_like(x, 1000*(R+30))),
            [*lon, *lat, 1000*(R-8), 1000*(R-2)], 400., field="g_z", parallel=False)
        yield "Harmonica", p, l, R, "mGal", *metric(down, ref)
        # Refine the independent discretization without changing the body.
        a_edges, b_edges = np.linspace(*lat, 17), np.linspace(*lon, 17)
        cells = [[w, e, s, n, 1000*(R-8), 1000*(R-2)]
                 for w, e in zip(b_edges, b_edges[1:]) for s, n in zip(a_edges, a_edges[1:])]
        ref = hm.tesseroid_gravity((x, y, np.full_like(x, 1000*(R+30))), cells,
              np.full(len(cells), 400.), field="g_z", parallel=False)
        yield "Harmonica_16x16", p, l, R, "mGal", *metric(down, ref)
        m = forward(R, a, b, block(lat, lon, [2, 8], magnetization_a_m=M))
        ref = surface_field(up*(R+30), lat, lon, 32)
        assert metric(ref, surface_field(up*(R+30), lat, lon, 24))[0] < 1e-10
        yield "surface_charge", p, l, R, "nT", *metric(m.reshape(-1, 3), ref)
    # At (0,0), global x,y,z correspond to up,east,north.
    xy = np.linspace(-45000, 45000, 25)
    ref = np.array([choclo.prism.magnetic_field(x, y, 30000., -30000., 30000., -30000., 30000.,
                    -8000., -2000., *M[[1, 2, 0]]) for y in xy for x in xy])[:, [2, 0, 1]] * 1e9
    for radius in (R, 10*R, 100*R, 1000*R):
        edges = np.rad2deg(np.array([-30., 30.]) / radius)
        angles = np.rad2deg(xy / (1000*radius))
        field = forward(radius, angles, angles, block(edges, edges, [2, 8], magnetization_a_m=M))
        yield "Choclo_limit", 0, 0, radius, "nT", *metric(field.reshape(-1, 3), ref)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "output"
    out.mkdir(exist_ok=True)
    with (out / "independent.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["reference", "lat_deg", "lon_deg", "radius_km", "unit", "relative_l2", "max_abs"])
        for row in cases():
            print(row, flush=True)
            writer.writerow(row)
