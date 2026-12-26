"""Recover a buried dipole or test finite-block ambiguity with synthetic magnetic observations."""

import argparse
import csv
from functools import cache
from pathlib import Path

import numpy as np

from gravmagpy import build_fortran, predict_field, fit_equivalent_sources, predict_equivalent_field, spherical_to_cartesian


HERE = Path(__file__).resolve().parent


def main():
    radius_km = 1737.4
    depth_km = 10
    altitude_km = 5
    output = HERE / "output" / "synthetic_inversion"

    # Place one dipole under the equator. Its Cartesian moment is in A m².
    moment = np.array([1e12, -2e12, 3e12])
    source = {"lat_deg": 0, "lon_deg": 0, "radius_m": (radius_km - depth_km) * 1000,
              "mx_am2": moment[0], "my_am2": moment[1], "mz_am2": moment[2]}

    # Simulate a survey of 100 locations at constant altitude, without noise.
    angles = np.linspace(-1, 0.8, 10)
    longitude, latitude = np.meshgrid(angles, angles)
    xyz = spherical_to_cartesian(latitude.ravel(), longitude.ravel(), radius_km + altitude_km)
    field = predict_equivalent_field(xyz, [source], radius_km=radius_km)

    # Fit only the moments. The 3 × 3 candidate grid includes the true location.
    observations = {"xyz_km": xyz, "field_nt": field, "radius_km": radius_km}
    fit = fit_equivalent_sources(observations, depth_km=depth_km, spacing_deg=(1, 1),
                                 output_dir=output)

    # Save the synthetic survey so it can also be used with run_dipole_grid_fit.sh.
    np.savetxt(output / "observations.csv",
               np.column_stack((latitude.ravel(), longitude.ravel(), np.full(len(xyz), altitude_km), field)),
               delimiter=",", header="latitude_deg,longitude_deg,altitude_km,bx_nt,by_nt,bz_nt", comments="")

    strongest = np.linalg.norm(fit["moments_a_m2"], axis=1).argmax()
    recovered = fit["source_table"].iloc[strongest]
    print(f"Strongest fitted dipole at {recovered.lat_deg:z.2f}°, {recovered.lon_deg:z.2f}° (latitude, longitude)")
    print("True moment   [A m²]", moment)
    print("Fitted moment [A m²]", fit["moments_a_m2"][strongest])
    print(f"Field RMSE {fit['rmse_nt']:.3g} nT")
    print(f"Saved observations.csv, dipoles.csv and predictions.csv in {output}")


# Finite magnetic block with progressively fewer fixed parameters.
R = 1737.4
lat, lon = np.meshgrid(np.linspace(5.5, 9.5, 13), np.linspace(-61, -57, 11), indexing='ij')
h = np.repeat([20, 40, 80], lat.size)
xyz = spherical_to_cartesian(np.tile(lat.ravel(), 3), np.tile(lon.ravel(), 3), R+h)
keys = 'lat_deg lon_deg lat_width_deg lon_width_deg depth_top_km mx_a_m my_a_m mz_a_m thickness_km'.split()
truth = np.array([7.5, -59, 1.2, 1.5, 8, 1.5, -.7, .9, 6])
bounds = np.array([[6, 9], [-60.5, -57.5], [.5, 2], [.5, 2.5], [1, 25], *([[-8, 8]]*3), [2, 14]]).T
starts = np.array([[7.7, -58.8, 1, 1.8, 12, 1, -1, 1, 4],
                 [7.3, -59.2, 1.6, 1.1, 5, 1.2, -.4, .6, 10],
                 [7.6, -59.1, .9, 1.3, 9, 2, -1.2, 1.4, 7]])


@cache
def library():
    return build_fortran('orbital')


def forward(x, p, n=10):
    return predict_field(x, [dict(zip(keys, p))], radius_km=R, quadrature_order=n, library=library())


def moment(p):
    lat, lon, w, v, d, *_, t = p
    vol = np.deg2rad(v)*2*np.cos(np.deg2rad(lat))*np.sin(np.deg2rad(w/2))*((R-d)**3-(R-d-t)**3)/3
    return vol*1e9*p[5:8]


def observed(clean, seed):
    if not seed:
        return clean
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, .03, clean.shape)
    # Each longitude at each altitude is a separate meridional track.
    drift = rng.normal(0, .1, (3, 1, 11, 3))
    return clean+noise+np.broadcast_to(drift, (3, 13, 11, 3)).reshape(-1, 3)


def rms(a):
    return np.sqrt(np.mean(a*a))


def fit(clean, mode, start, seed, height, t=None):
    from scipy.optimize import least_squares

    use = h <= height
    x = xyz[use]
    y = observed(clean, seed)[use]
    n = dict(A=5, B=6, C=8, D=9, E=9, profile=8)[mode]
    limits = bounds[:, :n].copy()
    p0 = starts[start, :n].copy()
    if mode == 'B':
        limits[:, 5] = [0, 8]
        p0[5] = np.linalg.norm(starts[start, 5:8])
    def unpack(q):
        p = truth.copy()
        p[:n] = q
        if mode == 'B':
            p[5:8] = truth[5:8]*q[5]/np.linalg.norm(truth[5:8])
        if t is not None:
            p[8] = t
        return p
    sol = least_squares(lambda q: (forward(x, unpack(q))-y).ravel(), p0, bounds=limits,
                      x_scale='jac', max_nfev=1500)
    p = unpack(sol.x)
    pred = forward(xyz, p)
    m = p[5:8]
    angle = np.rad2deg(np.arccos(np.clip(m@truth[5:8]/np.linalg.norm(m)/np.linalg.norm(truth[5:8]), -1, 1)))
    return [mode, start, seed, height, *p, np.linalg.norm(m), angle, np.linalg.norm(moment(p)),
            np.linalg.norm(moment(p)-moment(truth))/np.linalg.norm(moment(truth)),
            rms(sol.fun), rms((pred-clean)[h == 80]), sol.nfev, sol.status]


def run_ambiguity(out):
    out.mkdir(parents=True, exist_ok=True)
    clean = forward(xyz, truth, 16)
    with (out/'fits.csv').open('w') as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(['mode', 'start', 'seed', 'top_height_km', *keys, 'amplitude', 'angle_deg', 'moment_Am2',
                         'moment_vector_relative_error', 'train_nt', 'test_nt', 'nfev', 'status'])
        for height in [20, 40]:
            for mode in ['profile', 'A', 'B', 'C', 'D', 'E']:
                for seed in (range(41, 51) if mode == 'E' else [41 if mode == 'profile' else 0]):
                    for start in (range(1) if mode == 'profile' else range(3)):
                        for t in (np.arange(2, 15) if mode == 'profile' else [None]):
                            writer.writerow(fit(clean, mode, start, seed, height, t))
                            stream.flush()


def plot_ambiguity(table, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(table)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.right": False,
                         "axes.spines.top": False, "legend.frameon": False, "legend.fontsize": 8})
    blue, orange = "#24578e", "#c64c12"
    assert len(df) == 110 and (df.status > 0).all()
    best = df[df["mode"] == "E"].sort_values("train_nt").drop_duplicates(["seed", "top_height_km"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.1, 3.1), layout="constrained")
    groups = [(20, orange, "s", "20 km"), (40, blue, "o", "20 and 40 km")]
    profile = df[(df["mode"] == "profile") & (df.top_height_km == 40)]
    a.plot(profile.depth_top_km, profile.amplitude, ":", color=".4", label="Fixed thickness fits")
    for height, color, marker, label in groups:
        d = best[best.top_height_km == height]
        a.scatter(d.depth_top_km, d.amplitude, facecolor="none", edgecolor=color,
                  marker=marker, s=35, label=label)
        b.scatter(d.thickness_km, d.test_nt * 1000, facecolor="none", edgecolor=color,
                  marker=marker, s=35)
    a.scatter([8], [np.sqrt(3.55)], marker="*", color="black", s=65, label="Input")
    a.set(xlabel="Depth to top (km)", ylabel="Magnetization (A/m)", ylim=(.45, 6.1))
    a.set_title("(a) Fitted block properties", loc="left", fontsize=10)
    a.legend(loc="upper left")
    b.axvline(6, color=".4", ls=":", lw=1)
    b.set(xlabel="Thickness (km)", ylabel="80 km RMSE (pT)", ylim=(0, 8.5))
    b.set_title("(b) Prediction at withheld altitude", loc="left", fontsize=10)
    for ax in (a, b):
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
    destination.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(destination / f"magnetic_ambiguity.{suffix}", bbox_inches="tight", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--ambiguity", action="store_true", help="Fit block thickness and magnetization with multiple starts")
    modes.add_argument("--plot-ambiguity", choices=("archive", "new"), help="Plot archived or newly computed results")
    args = parser.parse_args()
    output_dir = HERE / "output/synthetic_inversion"
    if args.ambiguity:
        run_ambiguity(output_dir / "ambiguity")
    elif args.plot_ambiguity:
        source = HERE / "results" if args.plot_ambiguity == "archive" else output_dir / "ambiguity"
        plot_ambiguity(source / "fits.csv", output_dir / "figures")
    else:
        main()
