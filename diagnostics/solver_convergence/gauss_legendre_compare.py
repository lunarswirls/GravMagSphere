"""Compare solvers on matched grids or sweep harmonic degree and altitude."""

import argparse
import csv
import tempfile
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src"))
from gravmagpy.sphere import _solver_arguments
from gravmagpy import block, polygon, sphere_model, run_sphere_model, write_model_input, build_fortran


HERE = Path(__file__).resolve().parent

# edit these settings to extend the source, altitude or resolution sweep
settings = {
    "radius_km": 1737.4,
    "latitude_deg": np.linspace(5.5, 8.5, 7).tolist(),
    "longitude_deg": np.linspace(-60.5, -57.5, 7).tolist(),
    "orders": [4, 8, 16, 32, 64],
    "refine_factors": [1, 2, 4],
    "degrees": [4, 8, 12, 24],
    "reference_options": {"radial_order": 16, "latitude_order": 48, "longitude_order": 48, "subdivisions": 4},
    "check_options": {"radial_order": 12, "latitude_order": 32, "longitude_order": 32, "subdivisions": 4},
    "reference_tolerance": 1e-4,
}


def compare_fields(field, reference):
    """use vector differences so opposing component residuals cannot cancel"""
    difference = field-reference
    return {"relative_l2": float(np.linalg.norm(difference)/np.linalg.norm(reference)),
            "component_rmse": np.sqrt(np.mean(difference**2, axis=(0, 1))).tolist(),
            "vector_rmse": float(np.sqrt(np.mean(np.sum(difference**2, axis=-1)))),
            "max_vector_difference": float(np.max(np.linalg.norm(difference, axis=-1)))}


def make_model(kind, geometry, altitude):
    """Use the same finite bodies and output locations in both sweeps."""
    material = {"magnetization_a_m": [1, -2, 3]} if kind == "magnetic" else {"density_kg_m3": 400}
    if geometry == "block":
        source = block([6, 8], [-60, -58], [2, 8], **material)
    elif geometry == "polygon":
        source = polygon([[6, -60], [6, -58], [6.5, -58], [6.5, -59],
                          [7.5, -59], [7.5, -58], [8, -58], [8, -60]], [2, 8], **material)
    else:
        source = polygon([[6, -60], [8, -59.5], [7, -58]], [2, 8], **material)
    return sphere_model([source], radius_km=settings["radius_km"], altitude_km=altitude,
                         latitude_deg=settings["latitude_deg"], longitude_deg=settings["longitude_deg"])


def resolution_cases():
    return (("block", "magnetic", "block"), ("concave", "magnetic", "polygon"),
            ("triangle", "gravity", "triangle"))


def run_comparison(destination):
    destination.mkdir(parents=True, exist_ok=True)
    os.environ["GRAVMAG_DIAGNOSTICS"] = "1"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # compile before timing so cache misses do not distort solver comparisons
    binaries = {solver: build_fortran(solver) for solver in ("gauss_legendre", "direct_sum", "spectral")}
    compiler = subprocess.run([os.environ.get("FC", "gfortran"), "--version"],
                              check=True, capture_output=True, text=True).stdout.splitlines()[0]
    cases = []
    for name, kind, altitude, geometry in (
            ("magnetic_block_surface", "magnetic", 0, "block"),
            ("magnetic_block_orbital", "magnetic", 30, "block"),
            ("magnetic_concave_polygon_orbital", "magnetic", 30, "polygon"),
            ("gravity_sloping_polygon_orbital", "gravity", 30, "triangle"),
            ("magnetic_block_far", "magnetic", 5000, "block"),
            ("gravity_block_far", "gravity", 5000, "block")):
        model = make_model(kind, geometry, altitude)
        cases.append({"name": name, "model": model})

    rows = []
    references = []
    arrays = {}
    for case in cases:
        name, model = case["name"], case["model"]
        print(f"comparing {name}", flush=True)
        write_model_input(model, destination/f"{name}.in")
        reference = run_sphere_model(model, solver="gauss_legendre", solver_options=settings["reference_options"])
        check = run_sphere_model(model, solver="gauss_legendre", solver_options=settings["check_options"])
        metrics = compare_fields(check["field"], reference["field"])
        references.append({"case": name, "unit": reference["unit"], "peak": float(np.max(reference["total"])),
                           "check_relative_l2": metrics["relative_l2"],
                           "converged": metrics["relative_l2"] < settings["reference_tolerance"]})
        arrays[f"{name}__reference"] = reference["field"]
        arrays[f"{name}__reference_check"] = check["field"]
        runs = [("gauss_legendre", f"order_{order}", {"radial_order": order, "latitude_order": order,
                  "longitude_order": order}) for order in settings["orders"]]
        runs += [("gauss_legendre", "order_8_panels_4", {"radial_order": 8, "latitude_order": 8,
                   "longitude_order": 8, "subdivisions": 4})]
        runs += [("direct_sum", f"refine_{refine}", {"refine_factor": refine}) for refine in settings["refine_factors"]]
        runs += [("spectral", f"degree_{degree}", {"lmax": degree, "ntheta_fit": max(24, 2*degree+2),
                  "nphi_fit": max(48, 4*degree+4), "auto_mode": 0, "edge_correction": 0, "hybrid_mode": 0,
                  "reg_lambda": 0, "refine_factor": 4, "source_nr": 12}) for degree in settings["degrees"]]
        # Use the same source and harmonic controls for all harmonic conventions.
        harmonic_runs = [item for item in runs if item[0] == "spectral"]
        for normalization in (2, 3):
            runs += [("spectral", label, dict(options, normalization=normalization))
                     for _, label, options in harmonic_runs]
        for solver, label, options in runs:
            start = perf_counter()
            result = run_sphere_model(model, solver=solver, solver_options=options)
            elapsed = perf_counter()-start
            metrics = compare_fields(result["field"], reference["field"])
            mode = options.get("normalization", 1)
            series = f"spectral_{result['normalization']}" if solver == "spectral" and mode > 1 else solver
            rows.append({"case": name, "solver": solver, "series": series,
                         "normalization": result.get("normalization", "none"), "setting": label, "unit": result["unit"],
                         "elapsed_s": elapsed, **metrics, "options": options,
                         "diagnostics": result["stdout"].splitlines(), "stderr": result["stderr"]})
            arrays[f"{name}__{series}__{label}"] = result["field"]

    np.savez_compressed(destination/"fields.npz", **arrays)
    report = {"settings": settings, "platform": platform.platform(), "python": platform.python_version(),
              "numpy": np.__version__, "compiler": compiler, "threads": os.environ["OMP_NUM_THREADS"],
              "unnormalized_spectral_algorithm": "dense_regularized_least_squares",
              "normalized_spectral_algorithm": "native_gauss_legendre_fourier",
              "normalization_options": {"1": "unnormalized", "2": "schmidt", "3": "fully_normalized_4pi"},
              "binaries": {key: str(value) for key, value in binaries.items()},
              "cases": cases, "references": references, "runs": rows}
    (destination/"results.json").write_text(json.dumps(report, indent=2)+"\n")
    columns = ["case", "solver", "series", "normalization", "setting", "unit", "relative_l2", "vector_rmse", "max_vector_difference", "elapsed_s"]
    with (destination/"results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# Gauss–Legendre, direct_sum and pure spectral comparison", "",
             "Residuals are vector L2 differences divided by the reference vector L2 norm over identical observation grids. "
             "The reference is higher-order composite Gauss–Legendre integration, checked against a second resolution. "
             "Independent kernel, geometry and unit checks live in "
             "`tests/test_gauss_legendre.py`.", "",
             "Spectral option 1 uses unnormalized dense least squares. Spectral options 2/3 use native Gauss–Legendre/Fourier transforms with extended-range Schmidt or fully normalized harmonics, without the Condon-Shortley phase. Harmonic comparisons set `auto_mode=0`, `edge_correction=0`, `hybrid_mode=0` and `reg_lambda=0`. "
             "For options 2/3, fit latitudes are Gauss–Legendre nodes and longitude counts round upward to powers of two. Their source mesh uses horizontal refine factor 4 and 12 radial samples. Direct summation retains the card radial count of 4. "
             "Each timing is one warmed-build Python call including subprocess startup and file I/O. It is not a repeated benchmark.", "",
             "The cases span magnetic surface/orbital/far fields, a concave magnetic polygon and gravity. "
             "Low harmonic degrees cannot resolve the narrow near-surface sources. Spectral gravity includes the degree-zero "
             "mass term from the signed sum of discretized source masses, with degrees 1 through lmax fitted to the remaining field. "
             "The direct_sum magnetic solver orients side-wall normals using polygon winding, including at concave edges. "
             "The notched footprint is independently checked against a sum of nonoverlapping rectangles in the tests.", "",
             f"Compiler: {compiler}. Platform: {platform.platform()}.", "",
             "## Reference convergence", "", "| Case | Unit | Peak magnitude | Reference change | Converged |",
             "|---|---|---:|---:|---|"]
    for item in references:
        lines.append(f"| {item['case']} | {item['unit']} | {item['peak']:.6g} | {item['check_relative_l2']:.3e} | {item['converged']} |")
    lines += ["", "## Resolution sweeps", "", "| Case | Solver | Setting | Relative L2 | Vector RMSE | Time (s) |",
              "|---|---|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['case']} | {row['series']} | {row['setting']} | {row['relative_l2']:.3e} | "
                     f"{row['vector_rmse']:.3e} | {row['elapsed_s']:.4f} |")
    lines += ["", "![Convergence and cost](convergence.png)", "", "Exact models, options, per-component RMSE and solver diagnostics "
              "are saved in `results.json`. Summed XYZ fields are saved in `fields.npz`. Residual units follow each case. "
              "`results.csv` provides the compact sweep table. Plot labels show the first and final node orders, direct_sum refine "
              "factors or spectral degrees. The separate diamond labelled 8×4 uses order 8 with four panels in each dimension.", ""]
    (destination/"README.md").write_text("\n".join(lines))

    figure, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for axis, case in zip(axes.flat, cases):
        for solver, marker in (("gauss_legendre", "o"), ("direct_sum", "s"), ("spectral", "^"),
                               ("spectral_schmidt", "v"), ("spectral_fully_normalized", "x")):
            selected = [row for row in rows if row["case"] == case["name"] and row["series"] == solver
                        and "panels" not in row["setting"]]
            curves = axis.loglog([row["elapsed_s"] for row in selected], [max(row["relative_l2"], 1e-15) for row in selected],
                                 marker=marker, label=solver)
            for index, row in enumerate((selected[0], selected[-1])):
                label = row["setting"].split("_")[-1]
                axis.annotate(label, (row["elapsed_s"], max(row["relative_l2"], 1e-15)),
                              xytext=((-6, 7) if index == 0 else (5, -9)), ha="right" if index == 0 else "left",
                              textcoords="offset points", fontsize=7)
            if solver == "gauss_legendre":
                composite = next(row for row in rows if row["case"] == case["name"] and "panels" in row["setting"])
                point = (composite["elapsed_s"], max(composite["relative_l2"], 1e-15))
                axis.plot(*point, marker="D", markerfacecolor="none", color=curves[0].get_color())
                axis.annotate("8×4", point, xytext=(4, 10), textcoords="offset points", fontsize=7)
        axis.set(title=case["name"].replace("_", " "), xlabel="elapsed time (s)", ylabel="relative vector L2 difference")
        axis.grid(True, which="both", alpha=0.2)
        axis.margins(x=0.12, y=0.15)
    axes.flat[0].legend(fontsize=8)
    figure.savefig(destination/"convergence.png", dpi=180)
    plt.close(figure)
    print(f"saved comparison to {destination}")
    if not all(item["converged"] for item in references):
        raise SystemExit("reference convergence check failed. Increase reference and check resolution before interpreting residuals")


degrees = [24, 48, 96, 180, 360, 720, 1440]
heights = [30, 0, 5, 15, 50, 100, 250]


def spectral_options(L, mesh, sampling):
    return dict(normalization=2, lmax=L, ntheta_fit=sampling*(L+1), nphi_fit=sampling*(2*L+1),
                   auto_mode=0, edge_correction=0, hybrid_mode=0, reg_lambda=0, refine_factor=1,
                   source_nlat=mesh, source_nlon=mesh, source_nr=mesh//4)


def spectrum(exe, model, L, mesh, sampling=1):
    options = spectral_options(L, mesh, sampling)
    with tempfile.TemporaryDirectory() as tmp:
        card, result = Path(tmp)/'model.in', Path(tmp)/'field.txt'
        write_model_input(model, card)
        args = [exe, str(model['radius_km']), str(card), str(result), *map(str, _solver_arguments('spectral', options))]
        start = perf_counter()
        pid = os.posix_spawn(exe, args, os.environ)
        _, status, usage = os.wait4(pid, 0)
        elapsed = perf_counter()-start
        if status:
            raise RuntimeError(args)
        field = np.loadtxt(result)[:, 3:6].reshape(len(settings["latitude_deg"]), len(settings["longitude_deg"]), 3)
        if not np.isfinite(field).all():
            raise ValueError("Nonfinite spectral field")
        return field, elapsed, usage.ru_maxrss/(2**20 if sys.platform == 'darwin' else 1024)


def rel(a, b):
    return np.linalg.norm(a-b)/np.linalg.norm(b)


def run_resolution(out):
    out.mkdir(parents=True, exist_ok=True)
    exe = str(build_fortran('spectral'))
    with (out/'errors.csv').open('w') as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(['case', 'height_km', 'degree', 'mesh', 'sampling', 'reference_change', 'relative_l2',
                         'max_vector_error', 'wall_s', 'peak_mib'])
        for h in heights:
            for name, kind, geometry in resolution_cases():
                model = make_model(kind, geometry, h)
                ref = run_sphere_model(model, solver="gauss_legendre", solver_options=settings["reference_options"])["field"]
                check = run_sphere_model(model, solver="gauss_legendre", solver_options=settings["check_options"])["field"]
                change = rel(check, ref)
                fields = {'reference':ref}
                for mesh, sampling in [(8, 1), (16, 1)]+([(8, 2)] if h == 30 else []):
                    for L in degrees if sampling == 1 else [180, 360, 720]:
                        f, dt, rss = spectrum(exe, model, L, mesh, sampling)
                        fields[f'L{L}_mesh{mesh}_sampling{sampling}'] = f
                        writer.writerow([name, h, L, mesh, sampling, change, rel(f, ref),
                                         np.linalg.norm(f-ref, axis=-1).max(), dt, rss])
                        stream.flush()
                np.savez_compressed(out/f'{name}_{h}.npz', **fields)


def plot_comparison(table, destination):
    """draw the manuscript figure forward_comparison from the six-case results.csv"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    rows = pd.read_csv(table)
    destination.mkdir(parents=True, exist_ok=True)
    red, blue, green, purple = "#b83024", "#1571a6", "#07836c", "#8b5096"
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, (volume, harmonic) = plt.subplots(1, 2, figsize=(7.2, 2.45))
    for case, label, color, marker in (
            ("magnetic_block_surface", "Magnetic block at 0 km", red, "o"),
            ("magnetic_block_orbital", "Magnetic block at 30 km", blue, "s"),
            ("magnetic_concave_polygon_orbital", "Concave magnet at 30 km", green, "^"),
            ("gravity_sloping_polygon_orbital", "Gravity triangle at 30 km", purple, "D")):
        # one panel per dimension only; the order-8 subdivided run is reported separately
        part = rows[(rows.case == case) & (rows.solver == "gauss_legendre") & ~rows.setting.str.contains("panels")]
        order = part.setting.str.removeprefix("order_").astype(int)
        volume.plot(order, part.relative_l2, color=color, marker=marker, lw=1.5, ms=4.5, label=label)
    volume.set_xscale("log", base=2)
    volume.set_xticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"])
    volume.set(yscale="log", xlabel="Quadrature order", ylabel="Relative vector difference",
               yticks=[1e-1, 1e-4, 1e-7, 1e-10, 1e-13])
    volume.set_title("(a) Volume integration", loc="left", weight="bold", fontsize=11)
    for case, label, color in (("magnetic_block_orbital", "Magnetic block at 30 km", blue),
                               ("magnetic_block_far", "Magnetic block at 5000 km", red),
                               ("gravity_block_far", "Gravity block at 5000 km", green)):
        for series, style in (("spectral", dict(ls=":", marker="o", mfc="white", zorder=2)),
                              ("spectral_schmidt", dict(ls="-", marker="s", zorder=3, label=label))):
            part = rows[(rows.case == case) & (rows.series == series)]
            degree = part.setting.str.removeprefix("degree_").astype(int)
            harmonic.plot(degree, part.relative_l2, color=color, lw=1.5, ms=4.5, **style)
    harmonic.set(yscale="log", xlabel="Maximum harmonic degree", xticks=[4, 8, 12, 16, 20, 24],
                 yticks=[1e-1, 1e-3, 1e-5, 1e-7])
    harmonic.set_title("(b) Harmonic representation", loc="left", weight="bold", fontsize=11)
    for axis in (volume, harmonic):
        axis.grid(alpha=0.25)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), fontsize=8.5)
    fig.subplots_adjust(wspace=0.32)
    for suffix in ("pdf", "png"):
        fig.savefig(destination / f"forward_comparison.{suffix}", bbox_inches="tight", dpi=350)
    plt.close(fig)


def plot_resolution(table, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.colors import BoundaryNorm, ListedColormap

    df = pd.read_csv(table)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.right": False,
                         "axes.spines.top": False, "legend.frameon": False, "legend.fontsize": 8})
    blue, orange = "#24578e", "#c64c12"
    assert len(df) == 303 and df.reference_change.max() < 1e-8
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5), height_ratios=[1.35, 1])
    fig.subplots_adjust(hspace=.44, wspace=.16)
    cmap = ListedColormap(["#084661", "#237b8b", "#99d6ce", "#f7e4ba", "#e4874d", "#9d352e"])
    norm = BoundaryNorm([0, .1, 1, 5, 10, 50, 150], 6)
    for i, (name, title) in enumerate(zip(["block", "concave", "triangle"],
            ["Magnetic block", "Concave magnetic body", "Gravity triangle"])):
        d = df[(df.case == name) & (df.sampling == 1)]
        grid = d[d.mesh == 16].pivot(index="height_km", columns="degree", values="relative_l2") * 100
        assert np.isfinite(grid).all().all()
        ax = axes[0, i]
        ax.imshow(grid, cmap=cmap, norm=norm, origin="lower", aspect="auto")
        for (j, k), value in np.ndenumerate(grid.values):
            label = f"{value:.0f}" if value >= 10 else f"{value:.1f}" if value >= 1 else f"{value:.2f}"
            ax.text(k, j, label if value >= .01 else "<.01", ha="center", va="center",
                    color="white" if value < 1 or value >= 50 else "#222222", fontsize=7.6)
        ax.set_title(f"({'abc'[i]}) {title}", loc="left", fontsize=10)
        ax.set_yticks(range(7), grid.index)
        ax.set_xticks(range(7), grid.columns)
        ax.tick_params(length=0, labelleft=i == 0, labelsize=8)
        ax.spines[:].set_visible(False)
        ax = axes[1, i]
        for mesh, col, mark in [(8, orange, "s"), (16, blue, "o")]:
            g = d[(d.height_km == 30) & (d.mesh == mesh)].sort_values("degree")
            ax.semilogy(range(7), g.relative_l2 * 100, "-"+mark, ms=4, color=col,
                        label=f"{mesh} × {mesh} × {mesh//4}")
        ax.set_xticks(range(7), grid.columns, fontsize=8)
        ax.set(ylim=(.07, 180), xlabel="Maximum degree")
        ax.set_yticks([.1, 1, 10, 100], [".1", "1", "10", "100"])
        ax.tick_params(labelleft=i == 0)
        ax.grid(axis="y", alpha=.25)
        ax.set_title(f"({'def'[i]}) At 30 km", loc="left", fontsize=10)
    axes[0, 0].set_ylabel("Altitude (km)")
    axes[1, 0].set_ylabel("Vector error (%)")
    axes[1, 0].legend(loc="lower left", handlelength=1.5, frameon=True, fancybox=True)
    destination.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(destination / f"finite_resolution.{suffix}", bbox_inches="tight", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "The default comparison uses six magnetic and gravity cases. Pure spectral runs disable "
        "automatic selection, edge correction and hybrid evaluation."))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resolution", action="store_true", help="Sweep Schmidt degree, altitude and source mesh")
    modes.add_argument("--plot-resolution", choices=("archive", "new"), help="Plot archived or newly computed results")
    modes.add_argument("--plot-comparison", choices=("archive", "new"),
                       help="Plot the six-case comparison (manuscript forward_comparison) from archived or new results")
    parser.add_argument("output_directory", nargs="?", type=Path, default=HERE / "output",
                        help="Default: diagnostics/solver_convergence/output")
    args = parser.parse_args()
    output_dir = args.output_directory.expanduser().resolve()
    if args.resolution:
        run_resolution(output_dir / "resolution")
    elif args.plot_resolution:
        source = HERE / "results" if args.plot_resolution == "archive" else output_dir / "resolution"
        plot_resolution(source / "errors.csv", output_dir / "figures")
    elif args.plot_comparison:
        source = HERE / "results" if args.plot_comparison == "archive" else output_dir
        plot_comparison(source / "results.csv", output_dir / "figures")
    else:
        run_comparison(output_dir)
