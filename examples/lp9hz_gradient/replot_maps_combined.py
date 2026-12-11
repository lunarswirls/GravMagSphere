#!/usr/bin/env python3
"""Replot the 18.7 km and 0 km surface maps saved by run_full.py in one figure.

One row per altitude (default: 18.7 km on top, 0 km below), columns Br / Btheta
/ Bphi / |B|, with a bold vertical altitude label to the left of each row,
outside the latitude axis label. The maps can be smoothed with a Gaussian low
pass of fixed sigma in km (SMOOTH_SIGMA_KM). Reads maps.npz, so no refit is needed. Edit
the settings below and run `python replot_maps_combined.py`.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------- settings
RUN_DIR = HERE / "output/reiner_gamma_full"   # holds maps.npz (and predictions.csv for SHOW_TRACKS)
ROWS = ["18.7km", "0km"]                      # altitude keys in maps.npz, top row first
ROW_LABELS = ["18.7 km", "0 km"]              # bold label left of each row (same order as ROWS)
COMPONENTS = ["Br", "Btheta", "Bphi", "total"]  # columns, in order

# smoothing (Gaussian low pass applied to Br/Btheta/Bphi before plotting)
SMOOTH_SIGMA_KM = 3.0    # sigma in km: None/0 (off), one number for all rows, or {"18.7km": 3.0, "0km": 5.0}
SMOOTH_TOTAL_FROM_COMPONENTS = True  # True: |B| = norm of the smoothed components; False: smooth |B| itself
SMOOTH_MODE = "nearest"  # edge handling for scipy.ndimage: "nearest", "reflect", "mirror", "constant", "wrap"
MOON_RADIUS_KM = 1737.4  # converts degrees to km (map sphere radius = MOON_RADIUS_KM + altitude)

# row labels
ROW_LABEL_SIZE = 20
ROW_LABEL_WEIGHT = "bold"

# color limits
PERCENTILE = 99.0        # limit = this percentile of |values| per panel (used when VMAX is None)
VMAX = None              # fixed limits in nT: None, or {"18.7km": 20 or [..per column..], "0km": ...}
SHARED_SCALE = False     # one symmetric limit for Br/Btheta/Bphi within each row (|B| keeps its own)
SAME_LIMITS_ALL_ROWS = False  # True: each column uses the same limit in every row (the largest of the rows)
CMAP = "RdBu_r"          # colormap for the signed components
TOTAL_CMAP = "viridis"   # colormap for |B|

# overlays
CONTOURS = None          # |B| contour levels in nT on every panel: None (off), an int (auto levels) or a list
SHOW_TRACKS = False      # overlay the data ground tracks from predictions.csv
TRACK_MAX_ALT = None     # with SHOW_TRACKS, only samples below this altitude (km); None = all
TRACK_SIZE = 0.05        # marker size of the track points
TRACK_ALPHA = 0.3

# axes
COS_LAT_ASPECT = False   # True: aspect 1/cos(mean lat) so km scale matches in x and y; False: equal degrees
XLIM = None              # (lon_min, lon_max) in deg E, or None for the full map
YLIM = None              # (lat_min, lat_max) in deg N, or None for the full map
TITLES_ALL_ROWS = False  # False: component titles on the top row only; True: on every row
XLABEL_ALL_ROWS = False  # False: longitude label on the bottom row only; True: on every row

# figure
TITLE = None             # figure suptitle, or None
PANEL_SIZE = (4.25, 4.2) # width, height per panel (inches)
DPI = 140
OUTPUT = None            # output file (extension sets format); None = RUN_DIR / "map_combined_replot.png"
SHOW = False             # also open an interactive window
# -----------------------------------------------------------------------------

PANELS = {"Br": 0, "Btheta": 1, "Bphi": 2, "total": None}
LABELS = {"Br": r"$B_r$", "Btheta": r"$B_\theta$", "Bphi": r"$B_\phi$", "total": r"$|B|$"}


def load_maps(run_dir):
    path = Path(run_dir) / "maps.npz"
    maps = np.load(path)
    available = sorted(k[4:] for k in maps.files if k.startswith("rtp_"))
    lon, lat = maps["lon_deg"], maps["lat_deg"]
    lon = np.where(lon < lon[0], lon + 360, lon)  # keep longitude monotonic across 0/360
    fields = {}
    for row in ROWS:
        if f"rtp_{row}" not in maps.files:
            raise SystemExit(f"altitude '{row}' not in {path}; available: {', '.join(available)}")
        rtp, total = maps[f"rtp_{row}"], maps[f"total_{row}"]
        sigma = SMOOTH_SIGMA_KM.get(row) if isinstance(SMOOTH_SIGMA_KM, dict) else SMOOTH_SIGMA_KM
        if sigma:
            radius = MOON_RADIUS_KM + float(row.removesuffix("km"))
            rtp = np.stack([gaussian_smooth(rtp[..., c], lon, lat, sigma, radius) for c in range(3)], axis=-1)
            total = (np.linalg.norm(rtp, axis=-1) if SMOOTH_TOTAL_FROM_COMPONENTS
                     else gaussian_smooth(total, lon, lat, sigma, radius))
            print(f"{row}: Gaussian low pass sigma = {sigma:g} km")
        fields[row] = {name: (rtp[..., c] if c is not None else total) for name, c in PANELS.items()}
    return lon, lat, fields


def gaussian_smooth(values, lon, lat, sigma_km, radius_km):
    """Gaussian low pass with a sigma fixed in km on a regular lon/lat grid (values shaped [lat, lon]).

    Separable: one pass along latitude, then one pass along longitude per latitude row
    with the sigma in pixels scaled by 1/cos(lat), so sigma stays sigma_km everywhere.
    """
    from scipy.ndimage import gaussian_filter1d
    dlat_km = np.radians(np.abs(np.diff(lat)).mean()) * radius_km
    dlon_km = np.radians(np.abs(np.diff(lon)).mean()) * radius_km * np.cos(np.radians(lat))
    out = gaussian_filter1d(values, sigma_km / dlat_km, axis=0, mode=SMOOTH_MODE)
    for i, step in enumerate(dlon_km):
        out[i] = gaussian_filter1d(out[i], sigma_km / step, mode=SMOOTH_MODE)
    return out


def row_limits(row, values):
    if VMAX is not None and row in VMAX:
        fixed = list(np.atleast_1d(VMAX[row]))
        if len(fixed) not in (1, len(COMPONENTS)):
            raise SystemExit(f"VMAX['{row}'] needs 1 or {len(COMPONENTS)} values, got {len(fixed)}")
        return dict(zip(COMPONENTS, fixed * len(COMPONENTS) if len(fixed) == 1 else fixed))
    limits = {n: float(np.nanpercentile(np.abs(values[n]), PERCENTILE)) for n in COMPONENTS}
    if SHARED_SCALE:
        shared = max((limits[n] for n in COMPONENTS if n != "total"), default=None)
        limits.update({n: shared for n in COMPONENTS if n != "total"})
    return limits


def color_limits(fields):
    limits = {row: row_limits(row, fields[row]) for row in ROWS}
    if SAME_LIMITS_ALL_ROWS:
        for name in COMPONENTS:
            top = max(limits[row][name] for row in ROWS)
            for row in ROWS:
                limits[row][name] = top
    return limits


def load_tracks(run_dir):
    import pandas as pd
    path = Path(run_dir) / "predictions.csv"
    if not path.exists():
        raise SystemExit(f"SHOW_TRACKS needs {path}")
    tracks = pd.read_csv(path, usecols=["pass_id", "lon_deg", "lat_deg", "altitude_km"])
    if TRACK_MAX_ALT is not None:
        tracks = tracks[tracks.altitude_km <= TRACK_MAX_ALT]
    return tracks


def main():
    unknown = [c for c in COMPONENTS if c not in PANELS]
    if unknown:
        raise SystemExit(f"unknown COMPONENTS {unknown}; choose from {list(PANELS)}")
    if len(ROW_LABELS) != len(ROWS):
        raise SystemExit(f"ROW_LABELS needs {len(ROWS)} entries, got {len(ROW_LABELS)}")
    import matplotlib
    if not SHOW:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lon, lat, fields = load_maps(RUN_DIR)
    limits = color_limits(fields)
    tracks = load_tracks(RUN_DIR) if SHOW_TRACKS else None

    n_cols, n_rows = len(COMPONENTS), len(ROWS)
    fig = plt.figure(figsize=(PANEL_SIZE[0] * n_cols, PANEL_SIZE[1] * n_rows), layout="constrained")
    # one subfigure per row, so each row's supylabel sits outside its latitude axis label
    subfigs = np.atleast_1d(fig.subfigures(n_rows, 1))
    for r, (subfig, row, row_label) in enumerate(zip(subfigs, ROWS, ROW_LABELS)):
        axes = subfig.subplots(1, n_cols, squeeze=False)[0]
        for ax, name in zip(axes, COMPONENTS):
            values, limit = fields[row][name], limits[row][name]
            if name == "total":
                mesh = ax.pcolormesh(lon, lat, values, cmap=TOTAL_CMAP, shading="auto", vmin=0, vmax=limit)
            else:
                mesh = ax.pcolormesh(lon, lat, values, cmap=CMAP, shading="auto", vmin=-limit, vmax=limit)
            if CONTOURS is not None:
                ax.contour(lon, lat, fields[row]["total"], levels=CONTOURS, colors="k", linewidths=0.6, alpha=0.6)
            if tracks is not None:
                track_lon = np.where(tracks.lon_deg < lon[0] - 1, tracks.lon_deg + 360, tracks.lon_deg)
                ax.scatter(track_lon, tracks.lat_deg, s=TRACK_SIZE, c="k", alpha=TRACK_ALPHA, rasterized=True,
                           linewidths=0)
            if r == 0 or TITLES_ALL_ROWS:
                ax.set_title(LABELS[name], fontsize=14)
            if r == n_rows - 1 or XLABEL_ALL_ROWS:
                ax.set_xlabel("longitude (deg E)")
            ax.set_xlim(XLIM or (lon.min(), lon.max()))
            ax.set_ylim(YLIM or (lat.min(), lat.max()))
            ax.set_aspect(1 / np.cos(np.radians(lat.mean())) if COS_LAT_ASPECT else "equal")
            subfig.colorbar(mesh, ax=ax, label="nT", extend="max" if name == "total" else "both")
        axes[0].set_ylabel("latitude (deg N)")
        subfig.supylabel(row_label, fontsize=ROW_LABEL_SIZE, fontweight=ROW_LABEL_WEIGHT)
    if TITLE:
        fig.suptitle(TITLE)

    output = Path(OUTPUT) if OUTPUT else Path(RUN_DIR) / "map_combined_replot.png"
    fig.savefig(output, dpi=DPI)
    print(f"wrote {output}")
    if SHOW:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
