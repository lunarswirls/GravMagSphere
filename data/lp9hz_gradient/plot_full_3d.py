#!/usr/bin/env python3
"""Plot the Reiner Gamma LP 9 Hz all-pass solution over the wishbone WAC patch."""
from pathlib import Path
import sys

import numpy as np
import plotly.graph_objects as go

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples/reiner_gamma_test"))
import plot_reiner_gamma_wishbone_surface_fieldlines_3d as wishbone
from gravmagpy.utils import build_fortran
from gravmagpy.geometry import spherical_to_cartesian
from gravmagpy.gradient_dipole import predict_dipole_grid_field

OUTPUT = HERE / "output" / "reiner_gamma_full"
WAC = wishbone.WAC_CACHE_NPZ
RADIUS_KM = 1737.4
LEVELS_KM = np.arange(31.0)
TARGET_NT = 50.0


def field_volume(solution, lat, lon):
    """Sample the entire fitted source grid, including sources outside the WAC view."""
    library = build_fortran("orbital")
    unit = spherical_to_cartesian(lat.ravel(), lon.ravel(), 1.0)
    volume = np.empty((len(LEVELS_KM), *lat.shape))
    for layer, altitude in zip(volume, LEVELS_KM):
        xyz = unit * (RADIUS_KM + altitude)
        field = predict_dipole_grid_field(xyz, solution, batch=256, library=library)
        layer[:] = field["total_nt"].reshape(lat.shape)
    return volume


def crossing_height(volume):
    """Interpolate the highest 50 nT crossing, leaving gaps outside its footprint."""
    above = volume >= TARGET_NT
    if above[-1].any() or not above.any():
        raise ValueError("Altitude grid must extend above the 50 nT surface and intersect it.")
    height = np.full(volume.shape[1:], np.nan)
    for k in range(len(LEVELS_KM) - 1):
        mask = above[k] & ~above[k + 1]
        lower = volume[k][mask]
        upper = volume[k + 1][mask]
        fraction = (lower - TARGET_NT) / (lower - upper)
        height[mask] = LEVELS_KM[k] + fraction * (LEVELS_KM[k + 1] - LEVELS_KM[k])
    return height


def make_figure(lat, lon, wac, height, sources):
    x, y, z = sources.T
    slon = np.degrees(np.arctan2(y, x))
    slat = np.degrees(np.arctan2(z, np.hypot(x, y)))
    inside = ((slon >= lon.min()) & (slon <= lon.max()) &
              (slat >= lat.min()) & (slat <= lat.max()))
    coords = "Longitude %{x:.3f}°<br>Latitude %{y:.3f}°<br>"
    fig = go.Figure()
    fig.add_surface(
        x=lon, y=lat, z=np.zeros_like(lat), surfacecolor=wac, name="WAC plane",
        colorscale=[[0, "black"], [1, "white"]], cmin=0, cmax=1, showscale=False,
        lighting=dict(ambient=0.92, diffuse=0.65, roughness=0.95, specular=0.05),
        lightposition=dict(x=150, y=250, z=500),
        hovertemplate=coords + "LROC WAC · 0 km<extra></extra>",
    )
    buttons = []
    for label, surface in [("Smoothed", wishbone.smooth_iso_altitude_km(height)[0]), ("Raw", height)]:
        smooth = label == "Smoothed"
        fig.add_surface(
            x=lon, y=lat, z=surface, colorscale="Turbo", opacity=0.6,
            cmin=0, cmax=float(np.nanmax(height)), visible=smooth,
            name="50 nT surface", showlegend=True,
            colorbar=dict(title="Altitude of 50 nT [km]", len=0.65),
            hovertemplate=coords + label + " · 50 nT at %{z:.2f} km<extra></extra>",
        )
        buttons.append(dict(label=label, method="restyle",
                            args=[{"visible": [smooth, not smooth]}, [1, 2]]))
    fig.add_scatter3d(
        x=slon[inside], y=slat[inside], z=np.zeros(inside.sum()), mode="markers",
        marker=dict(size=3, color="black"), name="Source centers", showlegend=True,
        customdata=RADIUS_KM - np.linalg.norm(sources[inside], axis=1),
        hovertemplate=coords + "Source depth %{customdata:.1f} km<extra></extra>",
    )
    axis = dict(showgrid=False, zeroline=False, showspikes=False,
                backgroundcolor="rgba(255,255,255,0.04)")
    fig.update_layout(
        title="Reiner Gamma · LP 9 Hz full solution",
        updatemenus=[dict(type="buttons", direction="right", buttons=buttons,
                          x=0.02, xanchor="left", y=0.86, yanchor="top")],
        margin=dict(l=0, r=0, b=0, t=55), legend=dict(x=0.02, y=0.98),
        scene=dict(
            xaxis=dict(axis, title="Longitude [°]"),
            yaxis=dict(axis, title="Latitude [°]"),
            zaxis=dict(title="Altitude [km]", range=[0, float(np.nanmax(height))],
                       showgrid=True, zeroline=False, showbackground=False, showspikes=False,
                       gridcolor="rgba(60,60,60,0.55)", gridwidth=2),
            aspectmode="cube", camera=dict(eye=dict(x=1.55, y=-1.45, z=0.95)),
        ),
    )
    return fig


def main():
    with np.load(WAC) as patch, np.load(OUTPUT / "solution.npz") as fit:
        lat, lon, wac = patch["lat"], patch["lon"], patch["wac_norm"]
        solution = dict(fit)
    height = crossing_height(field_volume(solution, lat, lon))
    fig = make_figure(lat, lon, wac, height, solution["source_xyz_km"])
    path = OUTPUT / "reiner_gamma_full_50nt_3d.html"
    fig.write_html(path, include_plotlyjs=True, config=dict(responsive=True, displaylogo=False))
    print(f"Wrote {path} (peak altitude {np.nanmax(height):.2f} km)")


if __name__ == "__main__":
    main()
