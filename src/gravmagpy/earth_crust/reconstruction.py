"""Run regional, publication-derived dipoles through GravMagSphere."""
from pathlib import Path

import numpy as np
import pandas as pd

from .fields import EARTH_RADIUS_KM, anomaly
from ..geometry import spherical_to_cartesian
from ..ravat import spherical_basis


def magnetic_dipoles(model, lon, lat, depth, volume, magnetization, *, induced):
    """Use local field directions, scaling amplitudes by F/50000 only for Meyer."""
    radius = (EARTH_RADIUS_KM-depth)*1000
    xyz = spherical_to_cartesian(lat, lon, radius/1000)
    local = model.expand(lat=lat, lon=lon, r=radius)
    field = np.einsum("ni,nij->nj", local, spherical_basis(xyz))
    strength = np.linalg.norm(field, axis=1)
    if induced:
        magnetization = magnetization*strength/50000.
    moment = field * (volume*magnetization/strength)[:, None]
    table = pd.DataFrame(dict(lat_deg=lat, lon_deg=lon, radius_m=radius,
                              volume_m3=volume, magnetization_apm=magnetization))
    table[["mx_am2", "my_am2", "mz_am2"]] = moment
    np.testing.assert_allclose(np.linalg.norm(moment, axis=1), volume*np.abs(magnetization))
    return table


def calculate(folder, model, dipoles, lon, lat, heights, *, cutoff_deg=None):
    """Evaluate a saved dipole table at each height and return the final grid."""
    output = Path(folder) / "output" / "reconstruction"
    output.mkdir(exist_ok=True, parents=True)
    path = output / "dipoles.csv"
    dipoles.to_csv(path, index=False)
    recovered = pd.read_csv(path)
    rows = []
    for height in heights:
        fields = anomaly(model, lon, lat, height, recovered, cutoff_deg=cutoff_deg)
        np.savez_compressed(output / f"field_{height}km.npz", **fields)
        for key in ("delta_f", "z_down"):
            a = fields[key]
            assert a.shape == (len(lat), len(lon)) and np.isfinite(a).all()
            low, high = (np.unravel_index(i, a.shape) for i in [a.argmin(), a.argmax()])
            rows.append(dict(height_km=height, field=key, min_nt=a[low], max_nt=a[high],
                             min_lon=lon[low[1]], min_lat=lat[low[0]],
                             max_lon=lon[high[1]], max_lat=lat[high[0]]))
    results = pd.DataFrame(rows)
    results.to_csv(output / "summary.csv", index=False)
    print(results.round(3).to_string(index=False))
    return output, fields


def plot_maps(out, title, fields, height, paint_sources, region, last=None):
    """Show the source distribution, both heights and the case-specific diagnostic."""
    from .plotting import boundaries, canvas, subplot_title
    from matplotlib.patches import Rectangle

    fig, axes = canvas(title)
    lon, lat = fields["lon"], fields["lat"]
    bounds = (lon.min(), lon.max(), lat.min(), lat.max())

    def decorate(ax, im, label, unit):
        boundaries(ax, bounds)
        ax.axis(bounds)
        subplot_title(ax, label)
        ax.set(xlabel="Longitude (°E)", ylabel="Latitude (°N)")
        west, east, south, north = region
        ax.add_patch(Rectangle((west,south), east-west, north-south, fc="none",
                               ec="#172738", lw=1.2, ls="--"))
        cax = ax.inset_axes([1.025, 0, .035, 1])
        return fig.colorbar(im, cax=cax, label=unit)

    paint_sources(axes[0], decorate)
    with np.load(out / "field_400km.npz") as data:
        prior = (data["delta_f"], "ΔF at 400 km")
    if last is None:
        last = (fields["z_down"], f"Downward Z at {height} km")
    for ax, (grid, label) in zip(axes[1:], [
            prior, (fields["delta_f"], f"ΔF at {height} km"), last]):
        limit = np.ceil(abs(grid).max())
        im = ax.pcolormesh(lon, lat, grid, cmap="RdBu_r", vmin=-limit, vmax=limit)
        decorate(ax, im, label, "nT")
    fig.savefig(out / "comparison.png", dpi=180, bbox_inches="tight", pad_inches=.18)
