"""Voxel averaging and bounded ridge fitting for orbital vector measurements."""

import numpy as np
from scipy.optimize import lsq_linear

from .ravat import monopole_kernel


def stack_observations(table, *, bins=(0.25, 0.25, 5.), min_count=1, west_deg=-180.):
    """Average load_lpmag_csv rows by nearest longitude, latitude and altitude bin."""
    columns = ["lon_deg", "lat_deg", "altitude_km", "x_km", "y_km", "z_km", "bx_nt", "by_nt", "bz_nt"]
    data = table[columns].copy()
    bins = np.asarray(bins, float)
    if bins.shape != (3,) or not np.isfinite(bins).all() or min(bins) <= 0 or min_count < 1:
        raise ValueError("need positive longitude/latitude/altitude steps and minimum count")
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("observations must be finite")
    # Keep a continuous longitude axis across the antimeridian.
    data["lon_deg"] = (data.lon_deg - west_deg) % 360 + west_deg
    keys = np.round(data[columns[:3]].to_numpy() / bins)
    grouped = data.groupby(list(keys.T))
    stack = grouped.mean()
    stack["count"] = grouped.size()
    stack = stack.loc[stack["count"] >= min_count].reset_index(drop=True)
    if stack.empty:
        raise ValueError("no voxels meet min_count")
    return stack


def fit_stacked_monopoles(stack, grid, *, bounds=(-np.inf, np.inf), damping=0.,
                          reference=0., weight_by_count=False, max_memory_mib=512):
    """Fit charges in nT km² on a regional_monopole_grid. Damping has units km^-2."""
    xyz = stack[["x_km", "y_km", "z_km"]].to_numpy(float)
    obs = stack[["bx_nt", "by_nt", "bz_nt"]].to_numpy(float)
    sources = grid["source_xyz_km"]
    n = len(sources)
    if not np.isfinite(damping) or damping < 0:
        raise ValueError("damping must be finite and nonnegative")
    if (3*len(xyz) + (n if damping else 0))*n*8 > max_memory_mib*1024**2:
        raise ValueError("design matrix exceeds max_memory_mib")
    kernel = monopole_kernel(xyz, sources, max_memory_mib=max_memory_mib).reshape(-1, n)
    counts = stack["count"].to_numpy(float) if weight_by_count else np.ones(len(stack))
    weights = np.repeat(np.sqrt(counts), 3)
    design = kernel * weights[:, None]
    target = obs.ravel() * weights
    if damping:
        design = np.vstack((design, damping*np.eye(n)))
        target = np.concatenate((target, damping*np.broadcast_to(reference, (n,))))
    result = lsq_linear(design, target, bounds=bounds)
    if not result.success:
        raise RuntimeError(result.message)
    prediction = (kernel @ result.x).reshape(-1, 3)
    fitted = grid["table"].copy()
    fitted["charge_nt_km2"] = result.x
    return dict(sources=fitted, field_nt=prediction, rmse_nt=np.sqrt(np.mean((prediction-obs)**2, axis=0)))
