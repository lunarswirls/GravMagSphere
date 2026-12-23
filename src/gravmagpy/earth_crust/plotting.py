"""Map helpers for individual Earth crust cases, with optional GMT coastlines."""
from io import StringIO
import shutil
import subprocess
import tempfile

from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
import numpy as np

INK = "#18364a"


def subplot_title(ax, title):
    ax.set_title(title, fontsize=13, weight="normal", color=INK, pad=9)


def boundaries(ax, bounds):
    if not shutil.which("gmt"):
        return
    region = "-R" + "/".join(map(str, bounds))
    for flag, width in [("-W", .65), ("-N1", .35)]:
        cmd = ["gmt", "coast", "-M", flag, "-Dl", region, "-A5000"]
        # GMT writes its session history in the working directory.
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run(cmd, cwd=work, capture_output=True, text=True, check=True)
        lines = [np.loadtxt(StringIO(s.partition("\n")[2]), ndmin=2)
                 for s in result.stdout.split(">")[1:] if s.partition("\n")[2].strip()]
        ax.add_collection(LineCollection(lines, colors=INK, linewidths=width, alpha=.72))


def panel(ax, lon, lat, field, title, *, limit=None):
    if limit is None:
        image = ax.pcolormesh(lon, lat, field, cmap="viridis", norm=LogNorm(), shading="nearest")
    else:
        image = ax.pcolormesh(lon, lat, field, cmap="RdBu_r", vmin=-limit, vmax=limit, shading="nearest")
    bounds = (lon.min(), lon.max(), lat.min(), lat.max())
    boundaries(ax, bounds)
    ax.axis(bounds)
    subplot_title(ax, title)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    cax = ax.inset_axes([1.025, 0, .035, 1])
    ax.figure.colorbar(image, cax=cax, label="nT (log scale)" if limit is None else "nT")


def canvas(title):
    fig = Figure(figsize=(13.5, 8.6))
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.067, right=.921, top=.88, bottom=.08, wspace=.43, hspace=.39)
    fig.suptitle(title, fontsize=17, weight="semibold", color=INK, y=.975)
    return fig, axes.flat


def plot_benchmark(output, native, fields, label, altitude, height, limit, *, show_z=False):
    """Plot native vector magnitudes and signed anomalies for one source distribution."""
    vectors = [("spectral_xyz", "Field magnitude")]
    if "volume_xyz" in native:
        vectors = [("spectral_xyz", "Hybrid |B|"), ("volume_xyz", "Finite-volume |B|")]
    quantities = [("delta_f", "ΔF")]
    if show_z:
        quantities.append(("z_down", "Downward Z"))
    n = len(vectors) + len(quantities)
    fig = Figure(figsize=(6.3*n, 4.6))
    axes = fig.subplots(1, n)
    fig.subplots_adjust(left=.06, right=.935, top=.79, bottom=.15, wspace=.44)
    fig.suptitle(f"{label} crustal field", fontsize=17, color=INK, weight="semibold", y=.97)
    lon, lat = native["lon"], native["lat"]
    for ax, (key, method) in zip(axes, vectors):
        field = np.linalg.norm(native[key], axis=1).reshape(len(lat), len(lon))
        title = f"{method} at {altitude:g} km"
        panel(ax, lon, lat, field, title)
    for ax, (key, quantity) in zip(axes[len(vectors):], quantities):
        field = fields[key]
        title = f"{quantity} at {height} km"
        panel(ax, fields["lon"], fields["lat"], field, title, limit=limit)
    fig.savefig(output / "comparison.png", dpi=170, bbox_inches="tight", pad_inches=.18)
