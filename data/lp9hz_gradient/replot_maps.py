#!/usr/bin/env python3
"""Replot the Br / Btheta / Bphi / |B| surface maps saved by run_full.py.

Reads maps.npz (keys lon_deg, lat_deg, rtp_<alt>, total_<alt>) so no refit is
needed. Edit the settings below and run `python replot_maps.py`. With the
defaults it reproduces output/reiner_gamma_full/map_18.7km.png, written next
to the original as map_18.7km_replot.png.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------- settings
RUN_DIR = HERE / "output/reiner_gamma_full"   # holds maps.npz (and predictions.csv for SHOW_TRACKS)
ALTITUDE = "18.7km"                           # key in maps.npz: "18.7km" or "0km"
COMPONENTS = ["Br", "Btheta", "Bphi", "total"]  # panels to draw, in order

# color limits
PERCENTILE = 99.0        # limit = this percentile of |values| per panel (used when VMAX is None)
VMAX = None              # fixed limit(s) in nT: None, one number for all panels, or a list (one per panel)
SHARED_SCALE = False     # one symmetric limit for Br/Btheta/Bphi (|B| keeps its own)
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

# figure
TITLE = None             # figure suptitle, or None
PANEL_SIZE = (4.25, 4.2) # width, height per panel (inches)
DPI = 140
OUTPUT = None            # output file (extension sets format); None = RUN_DIR / "map_<ALTITUDE>_replot.png"
SHOW = False             # also open an interactive window
# -----------------------------------------------------------------------------

PANELS = {"Br": 0, "Btheta": 1, "Bphi": 2, "total": None}
LABELS = {"Br": r"$B_r$", "Btheta": r"$B_\theta$", "Bphi": r"$B_\phi$", "total": r"$|B|$"}


def load_maps(run_dir, altitude):
    path = Path(run_dir) / "maps.npz"
    maps = np.load(path)
    key = altitude if altitude.endswith("km") else f"{altitude}km"
    if f"rtp_{key}" not in maps.files:
        available = sorted(k[4:] for k in maps.files if k.startswith("rtp_"))
        raise SystemExit(f"altitude '{key}' not in {path}; available: {', '.join(available)}")
    lon, lat = maps["lon_deg"], maps["lat_deg"]
    lon = np.where(lon < lon[0], lon + 360, lon)  # keep longitude monotonic across 0/360
    fields = {name: (maps[f"rtp_{key}"][..., c] if c is not None else maps[f"total_{key}"])
              for name, c in PANELS.items()}
    return key, lon, lat, fields


def colour_limits(fields):
    if VMAX is not None:
        values = list(np.atleast_1d(VMAX))
        if len(values) not in (1, len(COMPONENTS)):
            raise SystemExit(f"VMAX needs 1 or {len(COMPONENTS)} values, got {len(values)}")
        return dict(zip(COMPONENTS, values * len(COMPONENTS) if len(values) == 1 else values))
    limits = {n: float(np.nanpercentile(np.abs(fields[n]), PERCENTILE)) for n in COMPONENTS}
    if SHARED_SCALE:
        shared = max((limits[n] for n in COMPONENTS if n != "total"), default=None)
        limits.update({n: shared for n in COMPONENTS if n != "total"})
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
    import matplotlib
    if not SHOW:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    key, lon, lat, fields = load_maps(RUN_DIR, ALTITUDE)
    limits = colour_limits(fields)
    tracks = load_tracks(RUN_DIR) if SHOW_TRACKS else None

    n = len(COMPONENTS)
    fig, axes = plt.subplots(1, n, figsize=(PANEL_SIZE[0] * n, PANEL_SIZE[1]), constrained_layout=True, squeeze=False)
    axes = axes[0]
    for ax, name in zip(axes, COMPONENTS):
        values, limit = fields[name], limits[name]
        if name == "total":
            mesh = ax.pcolormesh(lon, lat, values, cmap=TOTAL_CMAP, shading="auto", vmin=0, vmax=limit)
        else:
            mesh = ax.pcolormesh(lon, lat, values, cmap=CMAP, shading="auto", vmin=-limit, vmax=limit)
        if CONTOURS is not None:
            ax.contour(lon, lat, fields["total"], levels=CONTOURS, colors="k", linewidths=0.6, alpha=0.6)
        if tracks is not None:
            track_lon = np.where(tracks.lon_deg < lon[0] - 1, tracks.lon_deg + 360, tracks.lon_deg)
            ax.scatter(track_lon, tracks.lat_deg, s=TRACK_SIZE, c="k", alpha=TRACK_ALPHA, rasterized=True,
                       linewidths=0)
        ax.set_title(f"{LABELS[name]} at {key}")
        ax.set_xlabel("longitude (deg E)")
        ax.set_xlim(XLIM or (lon.min(), lon.max()))
        ax.set_ylim(YLIM or (lat.min(), lat.max()))
        ax.set_aspect(1 / np.cos(np.radians(lat.mean())) if COS_LAT_ASPECT else "equal")
        fig.colorbar(mesh, ax=ax, label="nT", extend="max" if name == "total" else "both")
    axes[0].set_ylabel("latitude (deg N)")
    if TITLE:
        fig.suptitle(TITLE)

    output = Path(OUTPUT) if OUTPUT else Path(RUN_DIR) / f"map_{key}_replot.png"
    fig.savefig(output, dpi=DPI)
    print(f"wrote {output}")
    if SHOW:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
