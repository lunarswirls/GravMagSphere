"""Resample the finite-source experiment with nested and offset evaluation grids."""
import csv
from pathlib import Path
import numpy as np
import gauss_legendre_compare as g


def subsets():
    for step in (4, 2, 1):
        yield "nested", slice(None, None, step)
        if step > 1:
            yield "centers", slice(step//2, None, step)


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    exe = str(g.build_fortran("spectral"))
    g.settings.update(latitude_deg=np.linspace(5.5, 8.5, 25).tolist(),
                      longitude_deg=np.linspace(-60.5, -57.5, 25).tolist())
    with (out / "fine_grids.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "height_km", "degree", "grid", "side", "reference_change",
                         "relative_l2", "peak_normalized_max", "max_error", "units"])
        for h in (0, 5, 15, 30, 50, 100, 250):
            for name, kind, shape in g.resolution_cases():
                model = g.make_model(kind, shape, h)
                ref, check = [g.run_sphere_model(model, solver="gauss_legendre",
                              solver_options=g.settings[key])["field"] for key in ("reference_options", "check_options")]
                if not g.rel(check, ref) < g.settings["reference_tolerance"]:
                    raise ValueError(f"Unresolved reference for {name} at {h} km")
                for degree in (96, 180, 360, 720):
                    field, _, _ = g.spectrum(exe, model, degree, 16)
                    for grid, s in subsets():
                        a, b = field[s, s], ref[s, s]
                        maximum = np.linalg.norm(a-b, axis=-1).max()
                        writer.writerow([name, h, degree, grid, len(b), g.rel(check[s, s], b), g.rel(a, b),
                                         maximum / np.linalg.norm(b, axis=-1).max(), maximum,
                                         "nT" if kind == "magnetic" else "mGal"])
                print(h, name, g.rel(field, ref), g.rel(check, ref), flush=True)
                stream.flush()


if __name__ == "__main__":
    run(Path(__file__).resolve().parent / "output")
