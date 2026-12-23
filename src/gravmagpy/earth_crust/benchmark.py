"""Run the spectral solver for one input deck and check its native grid."""
import subprocess

import numpy as np
import pandas as pd

from .fields import EARTH_RADIUS_KM, sources
from ..cards import read_input
from ..utils import build_fortran
from ..equivalent import predict_equivalent_field
from ..geometry import spherical_to_cartesian


def native_grid(path, *, degree, ny, nx, radius=EARTH_RADIUS_KM):
    """Run a spectral input deck and compare its vectors with a midpoint sum."""
    output = path.parent / "output"
    output.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    result = output / (stem + "_spectral.txt")
    exe = build_fortran("spectral")
    args = [exe, radius, path, result, degree, 1, ny, nx, .05, 4, 1, 1, 1, 0]
    with (output / (stem + ".log")).open("w") as log:
        subprocess.run(list(map(str, args)), stdout=log, stderr=subprocess.STDOUT, check=True)
    cards = read_input(path)
    dipoles, blocks = sources(cards, radius_km=radius)
    y0, x0, dy, dx, altitude, nlat, nlon = cards[0]["grid"]
    altitude += radius - EARTH_RADIUS_KM
    lon, lat = x0 + dx*np.arange(int(nlon)), y0 + dy*np.arange(int(nlat))
    x, y = np.meshgrid(lon, lat)
    data = np.loadtxt(result)
    if data.shape != (x.size, 7) or not np.isfinite(data).all():
        raise ValueError(f"{path}: invalid output")
    np.testing.assert_allclose(data[:, 1], (x.ravel()+180) % 360-180)
    np.testing.assert_allclose(data[:, 2], y.ravel())
    spectral = data[:, 3:6]
    np.testing.assert_allclose(np.linalg.norm(spectral, axis=1), data[:, 6], rtol=2e-7)
    xyz = spherical_to_cartesian(y.ravel(), x.ravel(), EARTH_RADIUS_KM+altitude)
    midpoint = predict_equivalent_field(xyz, dipoles, radius_km=EARTH_RADIUS_KM)
    values = dict(lon=lon, lat=lat, spectral_xyz=spectral, midpoint_xyz=midpoint)
    diff = np.linalg.norm(spectral - midpoint, axis=1)
    metrics = dict(sources=len(cards), points=len(data), default_km=altitude,
                   hybrid_peak_nt=data[:, 6].max(),
                   midpoint_peak_nt=np.linalg.norm(midpoint, axis=1).max(),
                   vector_rms_difference_nt=np.sqrt(np.mean(diff**2)))
    return values, dipoles, blocks, metrics


def save_benchmark(folder, native, fields, metrics, *, height, limit, show_z=False, **diagnostics):
    """Save grids, solver diagnostics and plots for one case directory."""
    from .plotting import plot_benchmark

    output = folder / "output"
    case = folder.name.capitalize()
    np.savez_compressed(output / f"{case}_native.npz", **native)
    np.savez_compressed(output / f"{case}_{height}km.npz", **fields)
    df, z = fields["delta_f"], fields["z_down"]
    row = dict(case=case, **metrics, comparison_km=height,
               min_dF_nt=df.min(), max_dF_nt=df.max(), min_Z_nt=z.min(), max_Z_nt=z.max(),
               **diagnostics)
    pd.DataFrame([row]).to_csv(output / "summary.csv", index=False)
    plot_benchmark(output, native, fields, case, metrics["default_km"], height, limit, show_z=show_z)
    print(f"{case} at {height} km, ΔF range {df.min():+.2f} to {df.max():+.2f} nT")
