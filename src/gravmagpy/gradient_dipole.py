"""Multi-altitude, Ravat-style gradient inversion onto a spherical dipole grid.

Vector point dipoles (three moment components each) sit on a latitude-row grid
on a sphere of radius ``radius_km - depth_km``. They are fitted to
along-track vector differences (Ravat et al. 2020 "gradients") and, with a
searchable weight, to the vectors themselves, at every orbital altitude. The
L2 stage penalizes surface Br power; an optional second stage fits the
residual with a smooth-L1 surface-Br penalty, as in Ravat's L2resL1.

Data enter through per-group normal equations: one group per altitude band,
data type (vector/gradient) and local component (Br/Btheta/Bphi). Any choice
of group weights is then a weighted sum of stored matrices, so many weighting
schemes can be scored cheaply. Each scheme is scored by cross-validated RMSE
on held-out whole passes in the lowest altitude band. See
docs/lp9hz_gradient.md for assumptions and limits.
"""

import ctypes
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import qmc

from .geometry import spherical_to_cartesian
from .ravat import spherical_basis
from .utils import build_fortran

MOMENT_UNIT_AM2 = 1e12
COMPONENTS = ("Br", "Btheta", "Bphi")
TYPES = ("vector", "gradient")


# ---------------------------------------------------------------- geometry

def sphere_dipole_grid(bounds, *, spacing_km=10.0, depth_km=5.0, radius_km=1737.4):
    """Approximately equal-spacing dipoles on a sphere below the reference surface.

    bounds=(west, south, east, north) in degrees east. Latitude rows are
    ``spacing_km`` apart; longitude spacing grows by 1/cos(latitude). Each
    dipole has a regularization point at the same lat/lon on the reference
    sphere and a solid-angle cell weight.
    """
    bounds = np.asarray(bounds, float)
    if bounds.shape != (4,) or not np.isfinite(bounds).all():
        raise ValueError("bounds must be finite (west, south, east, north)")
    west, south, east, north = bounds
    if east < west:
        east += 360
    if not (0 < east - west <= 180 and -90 < south < north < 90):
        raise ValueError("bounds must avoid the poles and span at most 180 degrees of longitude")
    if not np.isfinite([spacing_km, depth_km, radius_km]).all() or spacing_km <= 0 or not 0 < depth_km < radius_km:
        raise ValueError("need positive spacing and 0 < depth_km < radius_km")
    source_radius = radius_km - depth_km
    step = np.rad2deg(spacing_km / source_radius)
    nlat = max(1, int(np.ceil((north - south) / step)))
    edges = np.linspace(south, north, nlat + 1)
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        lat = (low + high) / 2
        nlon = max(1, int(np.ceil((east - west) * np.cos(np.deg2rad(lat)) / step)))
        weight = (np.sin(np.deg2rad(high)) - np.sin(np.deg2rad(low))) * np.deg2rad((east - west) / nlon)
        for lon in west + (np.arange(nlon) + 0.5) * (east - west) / nlon:
            rows.append((lat, lon % 360, weight))
    table = pd.DataFrame(rows, columns=["lat_deg", "lon_deg", "area_weight"])
    table["radius_km"] = source_radius
    return {"source_xyz_km": spherical_to_cartesian(table.lat_deg, table.lon_deg, source_radius),
            "surface_xyz_km": spherical_to_cartesian(table.lat_deg, table.lon_deg, radius_km),
            "area_weights": table.area_weight.to_numpy() / table.area_weight.sum(),
            "table": table, "radius_km": float(radius_km), "depth_km": float(depth_km),
            "spacing_km": float(spacing_km), "bounds": [float(v) for v in bounds]}


@lru_cache(maxsize=8)
def _backend(library):
    backend = ctypes.CDLL(str(library))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    backend.dipole_kernel.argtypes = [ctypes.c_int, ctypes.c_int, array, array, array, ctypes.POINTER(ctypes.c_int)]
    backend.dipole_kernel.restype = None
    return backend


def dipole_kernel(xyz_km, source_xyz_km, *, library=None, max_memory_mib=2048):
    """Planet-fixed XYZ field (nT) per MOMENT_UNIT_AM2, shape (n, 3, 3*nsource).

    Columns are source-major: (s0 mx, s0 my, s0 mz, s1 mx, ...).
    """
    xyz = np.ascontiguousarray(xyz_km, dtype=np.float64)
    sources = np.ascontiguousarray(source_xyz_km, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or sources.ndim != 2 or sources.shape[1] != 3:
        raise ValueError("positions must be (n, 3) arrays in km")
    if not np.isfinite(xyz).all() or not np.isfinite(sources).all() or not len(xyz) or not len(sources):
        raise ValueError("positions must be finite and nonempty")
    if 9 * len(xyz) * len(sources) * 8 > max_memory_mib * 1024**2:
        raise ValueError("dipole kernel exceeds max_memory_mib; evaluate in smaller batches")
    kernel = np.empty((len(xyz), 3, len(sources), 3))
    status = ctypes.c_int()
    _backend(str(library or build_fortran("orbital"))).dipole_kernel(
        len(xyz), len(sources), xyz, sources, kernel, ctypes.byref(status))
    if status.value or not np.isfinite(kernel).all():
        raise ValueError(f"dipole kernel failed (status {status.value}); check source/observer separation")
    return kernel.reshape(len(xyz), 3, -1) * MOMENT_UNIT_AM2


def local_dipole_kernel(xyz_km, source_xyz_km, *, library=None, max_memory_mib=2048):
    """Kernel rotated to each observation's local (r, theta south, phi east) frame."""
    kernel = dipole_kernel(xyz_km, source_xyz_km, library=library, max_memory_mib=max_memory_mib)
    return np.einsum("nci,nip->ncp", spherical_basis(xyz_km), kernel)


def crosstrack_operator(grid, *, altitude_km=0.0, order=1, library=None):
    """East-west (cross-track) finite differences of the modelled field.

    Polar-orbit tracks run north-south, so structure varying only from track to
    track (striping) is weakly constrained by along-track data. For each pair
    of east-west neighbours in a latitude row of the grid, rows give the
    difference of the local (r, theta, phi) field at ``altitude_km`` divided
    by their separation (nT/km). Returns (rows (m, P), weights (m,)) with
    weights from the cell areas, normalized to sum to one. order=2 uses
    second differences (curvature, nT/km^2) instead, which penalize
    alternating stripes without damping a steady east-west gradient.
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 (gradient) or 2 (curvature)")
    table = grid["table"]
    radius = grid["radius_km"] + altitude_km
    points = spherical_to_cartesian(table.lat_deg, table.lon_deg, radius)
    kernel = local_dipole_kernel(points, grid["source_xyz_km"], library=library, max_memory_mib=16384)
    rows, weights = [], []
    area = np.asarray(grid["area_weights"], float)
    for _, index in table.groupby("lat_deg", sort=False).indices.items():
        index = np.sort(index)
        if len(index) < 2:
            continue
        lon = table.lon_deg.to_numpy()[index]
        east_order = np.argsort((lon - lon[0]) % 360)
        index, lon = index[east_order], lon[east_order]
        step = np.deg2rad(((lon[1:] - lon[:-1]) % 360)) * radius * np.cos(np.deg2rad(table.lat_deg.iloc[index[0]]))
        if order == 1:
            difference = (kernel[index[1:]] - kernel[index[:-1]]) / step[:, None, None]
            weight = (area[index[1:]] + area[index[:-1]]) / 2
        else:
            if len(index) < 3:
                continue
            spacing = (step[1:] + step[:-1]) / 2
            difference = (kernel[index[2:]] - 2 * kernel[index[1:-1]] + kernel[index[:-2]]) / (spacing**2)[:, None, None]
            weight = area[index[1:-1]]
        rows.append(difference.reshape(-1, kernel.shape[2]))
        weights.append(np.repeat(weight, 3))
    if not rows:
        raise ValueError("cross-track operator needs at least two sources in a latitude row")
    weights = np.concatenate(weights)
    return np.vstack(rows), weights / weights.sum()


# E-W / N-S RMS gradient ratio of an isotropic potential field: Bphi is itself an
# east-west derivative (ratio sqrt 3), Btheta a north-south one (1/sqrt 3)
ISOTROPIC_GRADIENT_RATIO = {"Br": 1.0, "Btheta": 1 / np.sqrt(3), "Bphi": np.sqrt(3)}


def striping_index(maps, altitude_key, *, highpass_km=30.0, radius_km=1737.4, background_quantile=None):
    """East-west / north-south RMS gradient of high-passed map components, isotropic = 1.

    A Gaussian smooth of width ``highpass_km`` is subtracted first so that
    short-wavelength structure (where track-parallel stripes live), rather
    than the anomaly's overall shape, dominates. Each ratio is divided by its
    value for an isotropic potential field. Values above 1 mean east-west
    (cross-track) roughness in excess of north-south: striping.
    ``background_quantile`` (e.g. 0.5) restricts the statistics to pixels
    whose smoothed |B| is below that quantile, so strong anomalies do not
    dominate the index of the weak background where stripes are visible.
    """
    from scipy.ndimage import gaussian_filter
    lat, lon = np.asarray(maps["lat_deg"], float), np.unwrap(np.deg2rad(maps["lon_deg"]))
    field = np.asarray(maps[f"rtp_{altitude_key}"], float)
    dy = np.deg2rad(np.diff(lat))[:, None] * radius_km
    dx = np.diff(lon)[None, :] * radius_km * np.cos(np.deg2rad(lat))[:, None]
    sigma = (highpass_km / np.mean(np.abs(dy)), highpass_km / np.mean(np.abs(dx)))
    keep = np.ones(field.shape[:2], bool)
    if background_quantile is not None:
        smooth = gaussian_filter(np.linalg.norm(field, axis=-1), sigma, mode="nearest")
        keep = smooth <= np.quantile(smooth, background_quantile)
    keep_east, keep_north = keep[:, 1:] & keep[:, :-1], keep[1:, :] & keep[:-1, :]
    result = {}
    for c, component in enumerate(COMPONENTS):
        values = field[..., c] - gaussian_filter(field[..., c], sigma, mode="nearest")
        east = (np.diff(values, axis=1) / dx)[keep_east]
        north = (np.diff(values, axis=0) / dy)[keep_north]
        ratio = np.sqrt(np.mean(east**2)) / np.sqrt(np.mean(north**2))
        result[component] = float(ratio / ISOTROPIC_GRADIENT_RATIO[component])
    return result


def surface_radial_kernel(grid, *, library=None):
    surface = grid["surface_xyz_km"]
    kernel = dipole_kernel(surface, grid["source_xyz_km"], library=library, max_memory_mib=8192)
    radial = spherical_basis(surface)[:, 0]
    return np.einsum("ni,nip->np", radial, kernel)


# ---------------------------------------------------------------- data

EXTERNAL_MODES = ("uniform", "linear", "spline_theta", "spline", "none")
SPLINE_MODES = ("spline_theta", "spline")
TEST_FOLD = -2  # untouched test passes: excluded from training and from the CV folds


def _time_splines(seconds, knot_s):
    """Clamped cubic B-spline basis in time over one pass, knots about knot_s apart."""
    from scipy.interpolate import BSpline
    t0, t1 = float(seconds.min()), float(seconds.max())
    intervals = max(1, int(round((t1 - t0) / knot_s)))
    inner = np.linspace(t0, t1, intervals + 1)
    knots = np.r_[[t0] * 3, inner, [t1] * 3]
    return BSpline.design_matrix(np.clip(seconds, t0, t1), knots, 3).toarray()


def _external_design(xyz_km, seconds, mode, knot_s=60.0):
    """Local-frame design of a spatially uniform external field over one pass.

    'uniform': a constant planet-fixed vector (3 parameters), e.g. IMF or lobe
    field draped through the wake over a few-minute regional pass.
    'linear': plus a linear drift in time (6 parameters).
    'spline_theta': linear, plus a cubic B-spline in time (knots ~knot_s apart)
    on the local theta (north-south, along-track) component only.
    'spline': linear, plus the B-spline on all three planet-fixed components.
    Returns (n, 3, q): local (r, theta, phi) components per parameter.
    """
    basis = spherical_basis(xyz_km)
    if mode == "uniform":
        return basis
    tau = (seconds - seconds.mean())[:, None, None] / 100.0
    linear = np.concatenate((basis, basis * tau), axis=2)
    if mode == "linear":
        return linear
    splines = _time_splines(seconds, knot_s)  # (n, m)
    if mode == "spline_theta":
        extra = np.zeros((len(seconds), 3, splines.shape[1]))
        extra[:, 1, :] = splines
    elif mode == "spline":
        extra = (basis[:, :, :, None] * splines[:, None, None, :]).reshape(len(seconds), 3, -1)
    else:
        raise ValueError(f"unknown external mode {mode!r}")
    return np.concatenate((linear, extra), axis=2)


def _project(values, design_blocks):
    """Project each block of rows onto the complement of its design's column space."""
    for sel, design in design_blocks:
        flat = design.reshape(-1, design.shape[2])
        u, s, _ = np.linalg.svd(flat, full_matrices=False)
        u = u[:, s > 1e-10 * max(s.max(), 1e-300)]
        block = values[sel].reshape(-1, values.shape[2])
        block -= u @ (u.T @ block)
        values[sel] = block.reshape(sel.stop - sel.start, 3, -1)
    return values


def project_external(values, data, ids, *, scale=None, mask=None, mode=None):
    """Remove each pass's best-fit external field from local-frame values.

    values: (n, 3) or (n, 3, P) for samples ``ids`` (whole passes, grouped).
    scale whitens rows before the projection (and the result stays whitened);
    masked entries are excluded from the fit and returned as zero. Applying
    this to residuals equals jointly fitting the external field per pass.
    mode defaults to the training model ``data['external_field']``.
    """
    mode = data.get("external_field", "none") if mode is None else mode
    knot_s = data.get("external_knot_s", 60.0)
    values = np.array(values, dtype=float, copy=True)
    squeeze = values.ndim == 2
    if squeeze:
        values = values[:, :, None]
    if scale is not None:
        values *= scale[:, :, None]
    if mask is not None:
        values *= mask[:, :, None]
    if mode == "none":
        return values[:, :, 0] if squeeze else values
    passes = data["pass_id"][ids]
    edges = np.flatnonzero(np.r_[True, passes[1:] != passes[:-1], True])
    blocks = []
    for start, stop in zip(edges[:-1], edges[1:]):
        sel = slice(start, stop)
        design = _external_design(data["xyz_km"][ids[sel]], data["seconds"][ids[sel]], mode, knot_s)
        if scale is not None:
            design = design * scale[sel][:, :, None]
        if mask is not None:
            design = design * mask[sel][:, :, None]
        blocks.append((sel, design))
    values = _project(values, blocks)
    return values[:, :, 0] if squeeze else values


def project_external_pairs(values, data, pair_ids, *, scale=None, mask=None, mode=None):
    """Remove each pass's best-fit external field from along-track difference rows.

    A time-varying external field does not cancel in differences: its
    contribution is E(later) - E(earlier). Used for the spline modes, where
    that term is not negligible. pair_ids index data['pairs'] (grouped by pass).
    """
    mode = data.get("external_field", "none") if mode is None else mode
    values = np.array(values, dtype=float, copy=True)
    squeeze = values.ndim == 2
    if squeeze:
        values = values[:, :, None]
    if scale is not None:
        values *= scale[:, :, None]
    if mask is not None:
        values *= mask[:, :, None]
    if mode not in SPLINE_MODES and not (mode == "linear" and data.get("project_gradient_drift")):
        return values[:, :, 0] if squeeze else values
    knot_s = data.get("external_knot_s", 60.0)
    left, right = data["pairs"][pair_ids].T
    passes = data["pass_id"][left]
    edges = np.flatnonzero(np.r_[True, passes[1:] != passes[:-1], True])
    blocks = []
    for start, stop in zip(edges[:-1], edges[1:]):
        sel = slice(start, stop)
        members = np.flatnonzero(data["pass_id"] == passes[start])
        design = _external_design(data["xyz_km"][members], data["seconds"][members], mode, knot_s)
        position = {index: k for k, index in enumerate(members)}
        design = (design[[position[i] for i in right[sel]]] - design[[position[i] for i in left[sel]]])
        if scale is not None:
            design = design * scale[sel][:, :, None]
        if mask is not None:
            design = design * mask[sel][:, :, None]
        blocks.append((sel, design))
    values = _project(values, blocks)
    return values[:, :, 0] if squeeze else values


def estimate_external_fields(data, prediction):
    """Per-pass uniform external field (planet-fixed SEL XYZ, nT) fitted to obs - model."""
    mode = data.get("external_field", "uniform")
    if mode == "none":
        mode = "uniform"
    if mode in SPLINE_MODES:
        mode = "linear"  # report the constant + drift part (comparable with upstream IMF)
    residual = data["vector_nt"] - prediction
    rows = []
    passes = data["pass_id"]
    edges = np.flatnonzero(np.r_[True, passes[1:] != passes[:-1], True])
    for start, stop in zip(edges[:-1], edges[1:]):
        design = _external_design(data["xyz_km"][start:stop], data["seconds"][start:stop], mode)
        coefficients = np.linalg.lstsq(design.reshape(-1, design.shape[2]), residual[start:stop].ravel(), rcond=None)[0]
        remaining = residual[start:stop] - np.einsum("ncq,q->nc", design, coefficients)
        row = {"pass_id": passes[start], "n": stop - start,
               "median_altitude_km": float(np.median(data["altitude_km"][start:stop])),
               "start_seconds_tt2000": float(data["seconds"][start]),
               "duration_s": float(data["seconds"][stop - 1] - data["seconds"][start]),
               "bx_ext_nt": coefficients[0], "by_ext_nt": coefficients[1], "bz_ext_nt": coefficients[2],
               "b_ext_nt": float(np.linalg.norm(coefficients[:3])),
               "residual_rms_after_nt": float(np.sqrt(np.mean(remaining**2)))}
        if mode == "linear":
            row.update(dbx_ext_nt_per_100s=coefficients[3], dby_ext_nt_per_100s=coefficients[4],
                       dbz_ext_nt_per_100s=coefficients[5])
        if "utc" in data["table"]:
            row["start_utc"] = data["table"]["utc"].iloc[start]
        rows.append(row)
    return pd.DataFrame(rows)


def pass_quality(data, prediction, *, metric="nonlinear_Btheta_nt", mad_threshold=2.0, min_excess=0.25,
                 min_samples=60):
    """Per-pass disturbance diagnostics and a quality flag.

    For each pass: the constant + drift external field fitted to the residual
    (observation - crustal prediction), its drift rate, and the *nonlinear
    residual*: the RMS misfit left after also removing that per-pass field
    (Btheta and all components). Within each altitude band a pass is flagged
    when ``metric`` exceeds the band median by more than ``mad_threshold``
    robust standard deviations (1.4826 * MAD) and by at least ``min_excess`` of
    the median. Passes with fewer than ``min_samples`` samples get status
    'short' (a straight line fits them too easily to judge) and are not flagged.

    The defaults were calibrated on held-out errors of passes outside the
    Reiner Gamma test set: the Btheta nonlinear residual at z > 2 flags ~14%
    of passes holding ~54% of the held-out Btheta squared error (median 2.1 vs
    0.6 nT). Flag passes for reporting rather than exclude them: excluding
    them from training did not help under cross-validation.
    """
    ids = np.arange(len(prediction))
    residual = project_external(data["vector_nt"] - prediction, data, ids, mode="linear")
    external = estimate_external_fields(dict(data, external_field="linear"), prediction)
    frame = pd.DataFrame(residual, columns=COMPONENTS)
    frame["pass_id"] = data["pass_id"]
    frame["band"] = data["band"]
    rows = []
    for pass_id, group in frame.groupby("pass_id", sort=False):
        values = group[list(COMPONENTS)].to_numpy()
        rows.append(dict(pass_id=pass_id, band=int(np.bincount(group["band"]).argmax()), n=len(group),
                         nonlinear_Btheta_nt=float(np.sqrt(np.mean(values[:, 1] ** 2))),
                         nonlinear_all_nt=float(np.sqrt(np.mean(values**2)))))
    table = pd.DataFrame(rows).merge(external.drop(columns=["n"]), on="pass_id", how="left")
    table["drift_nt_per_100s"] = np.linalg.norm(
        table[["dbx_ext_nt_per_100s", "dby_ext_nt_per_100s", "dbz_ext_nt_per_100s"]].to_numpy(), axis=1)
    table["fold"] = [int(data["sample_fold"][np.flatnonzero(data["pass_id"] == p)[0]]) for p in table["pass_id"]]
    table["flagged"] = False
    table["robust_z"] = np.nan
    table["status"] = np.where(table["n"] < min_samples, "short", "ok")
    for band, group in table.groupby("band"):
        usable = group[group["status"] == "ok"]
        if len(usable) < 3:
            continue
        values = usable[metric]
        median = values.median()
        scale = 1.4826 * np.median(np.abs(values - median)) or 1e-9
        z = (values - median) / scale
        flag = (z > mad_threshold) & (values > (1 + min_excess) * median)
        table.loc[usable.index, "robust_z"] = z
        table.loc[usable.index, "flagged"] = flag
    table.loc[table["flagged"], "status"] = "flagged"
    table.attrs["flag_rule"] = (f"{metric} > band median + {mad_threshold} robust sd and > {1 + min_excess:g} x median; "
                                f"passes with < {min_samples} samples are 'short'")
    return table


def prepare_multialtitude_data(observations, *, band_edges_km=(0, 25, 60, 100, 250), lag_s=5.0, tolerance_s=0.3,
                               n_folds=5, holdout_band=0, max_brms_nt=None, seed=0, external_field="linear",
                               test_fraction=0.0, external_knot_s=60.0, score_external=None,
                               project_gradient_drift=False, quality=None, quality_classes=1, stratify=None,
                               quality_given=False, fold_override=None, score_mask=None):
    """Organize samples, along-track differences, altitude bands and CV folds.

    observations: dictionary from ``load_regional_9hz_dataset`` (or any
    loader providing xyz_km, field_nt, sigma_nt, a table with tt2000_ns or
    utc, and per-sample ``track_ids``). Differences pair each sample with the
    sample ``lag_s`` later on the same pass (later minus earlier) in local
    spherical components; no detrending is applied.

    Cross-validation holds out whole passes whose samples are mostly in
    ``holdout_band``. All samples of a held-out pass leave training for that
    fold; its holdout-band samples are scored.

    external_field ('linear' (default), 'uniform' or 'none') sets the per-pass
    external field (IMF/lobe) that is projected out of vector rows in training
    and removed from held-out residuals before scoring: a uniform SEL vector,
    plus a linear drift in time for 'linear'.

    For the spline modes the external field is also projected out of the
    gradient rows; project_gradient_drift=True does the same for 'linear',
    removing the constant per-pass offset a drift leaves in 5 s differences. score_external sets the removal used when *scoring*
    held-out vectors; it defaults to the training mode, except that spline
    modes score with 'linear' so that scores stay comparable across models
    (a more flexible removal lowers the score by itself).

    quality (a table column name, or a per-sample array in input order) with
    quality_classes > 1 splits samples into that many classes by quantile
    within each altitude band (class 0 = lowest values); each class becomes
    its own data group with a searchable weight. A difference takes the
    larger class of its two endpoints.

    stratify (column name or per-sample array in input order) draws the test
    passes and assigns the CV folds evenly across the per-pass median of that
    variable instead of at random, so disturbed passes are spread evenly.

    quality_given=True means ``quality`` already holds integer classes
    0..quality_classes-1 (e.g. environment classes) and is used as is.

    fold_override (per-sample, input order; -1 training only, 0.. CV fold,
    TEST_FOLD test, NaN unassigned) fixes the CV/test assignment, e.g. to
    reuse another run's folds after adding passes: each pass takes the fold
    of its assigned samples; passes without any are training only.
    score_mask (per-sample bool, input order) restricts which held-out
    samples are scored, so scores stay comparable with that run.

    test_fraction sets aside that share of the holdout-band passes as an
    untouched test set (fold TEST_FOLD): never in training, never in the CV
    folds, scored only by ``NormalEquations.test_score``.
    """
    if external_field not in EXTERNAL_MODES:
        raise ValueError(f"external_field must be one of {EXTERNAL_MODES}")
    table = pd.DataFrame(observations["table"]).reset_index(drop=True)
    xyz = np.asarray(observations["xyz_km"], float)
    field = np.asarray(observations["field_nt"], float)
    sigma = np.broadcast_to(np.asarray(observations.get("sigma_nt", 1.0), float), field.shape).copy()
    radius = float(observations.get("radius_km", 1737.4))
    if xyz.shape != field.shape or xyz.ndim != 2 or xyz.shape[1] != 3 or len(table) != len(xyz):
        raise ValueError("positions, fields and table rows must match")
    if not np.isfinite(xyz).all() or not np.isfinite(field).all() or np.any(sigma <= 0):
        raise ValueError("positions/fields must be finite and sigma positive")
    keep = np.ones(len(xyz), bool)
    if max_brms_nt is not None:
        if "brms_nt" not in table:
            raise ValueError("max_brms_nt requires a brms_nt column")
        keep &= table["brms_nt"].to_numpy(float) <= max_brms_nt
    if "tt2000_ns" in table:
        seconds = table["tt2000_ns"].to_numpy(np.int64) / 1e9
    else:
        seconds = pd.to_datetime(table["utc"], utc=True).astype("int64").to_numpy() / 1e9
    passes = np.asarray(observations.get("track_ids", table.get("pass_id")))
    if passes is None or len(passes) != len(xyz):
        raise ValueError("per-sample track_ids (pass identifiers) are required")
    xyz, field, sigma, seconds, passes, table = (v[keep] for v in (xyz, field, sigma, seconds, passes, table))
    table = table.reset_index(drop=True)
    order = np.lexsort((seconds, passes))
    xyz, field, sigma, seconds, passes = (v[order] for v in (xyz, field, sigma, seconds, passes))
    table_input = table
    table = table.iloc[order].reset_index(drop=True)

    def aligned(values):
        if values is None:
            return None
        if isinstance(values, str):
            return table[values].to_numpy(float)
        values = np.asarray(values, float)
        if len(values) != len(keep):
            raise ValueError("per-sample arrays must match the input observations")
        return values[keep][order]
    del table_input
    altitude = np.linalg.norm(xyz, axis=1) - radius
    edges = np.asarray(band_edges_km, float)
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("band_edges_km must be increasing")
    band = np.searchsorted(edges, altitude, side="right") - 1
    inside = (band >= 0) & (band < len(edges) - 1)
    if not inside.all():
        raise ValueError(f"{(~inside).sum()} samples fall outside band_edges_km {list(edges)}")
    basis = spherical_basis(xyz)
    vector = np.einsum("nci,ni->nc", basis, field)
    variance = np.einsum("nci,ni,nci->nc", basis, sigma**2, basis)  # diagonal of the rotated covariance
    # along-track pairs at the requested lag inside each pass
    pairs = []
    for pass_id in np.unique(passes):
        index = np.flatnonzero(passes == pass_id)
        t = seconds[index]
        target = np.searchsorted(t, t + lag_s - tolerance_s, side="left")
        ok = target < len(t)
        ok[ok] &= np.abs(t[target[ok]] - t[ok] - lag_s) <= tolerance_s
        pairs.append(np.column_stack((index[ok], index[target[ok]])))
    pairs = np.concatenate(pairs) if pairs else np.empty((0, 2), int)
    left, right = pairs.T
    pair_band = np.searchsorted(edges, (altitude[left] + altitude[right]) / 2, side="right") - 1
    quality_class = np.zeros(len(xyz), int)
    metric = aligned(quality)
    if quality_classes > 1 and quality_given:
        quality_class = np.asarray(metric, int)
        if quality_class.min() < 0 or quality_class.max() >= quality_classes:
            raise ValueError("given quality classes must lie in 0..quality_classes-1")
    elif quality_classes > 1:
        if metric is None:
            raise ValueError("quality_classes > 1 needs a quality metric")
        metric = np.where(np.isfinite(metric), metric, np.nanmedian(metric))
        for b in np.unique(band):
            members = band == b
            cuts = np.quantile(metric[members], np.arange(1, quality_classes) / quality_classes)
            quality_class[members] = np.searchsorted(cuts, metric[members], side="right")
    pair_quality_class = np.maximum(quality_class[left], quality_class[right])
    # folds over passes concentrated in the holdout band
    unique, inverse = np.unique(passes, return_inverse=True)
    share = np.bincount(inverse, weights=band == holdout_band, minlength=len(unique)) / np.bincount(inverse)
    candidates = np.flatnonzero(share >= 0.5)
    if n_folds < 2 or len(candidates) < n_folds:
        raise ValueError(f"need at least {n_folds} passes in the holdout band; found {len(candidates)}")
    rng = np.random.default_rng(seed)
    pass_fold = np.full(len(unique), -1)
    n_test = int(round(test_fraction * len(candidates)))
    if n_test and len(candidates) - n_test < n_folds:
        raise ValueError("test_fraction leaves fewer holdout-band passes than folds")
    strat = aligned(stratify)
    override = aligned(fold_override)
    if override is not None:
        for k in range(len(unique)):
            assigned = override[inverse == k]
            assigned = np.unique(assigned[np.isfinite(assigned)]).astype(int)
            if len(assigned) > 1:
                raise ValueError(f"pass {unique[k]} has samples from different folds in fold_override")
            pass_fold[k] = assigned[0] if len(assigned) else -1
        n_test = int(np.sum(pass_fold == TEST_FOLD))
    elif strat is None:
        shuffled = rng.permutation(candidates)
        pass_fold[shuffled[:n_test]] = TEST_FOLD
        pass_fold[shuffled[n_test:]] = np.arange(len(candidates) - n_test) % n_folds
    else:
        per_pass = np.array([np.nanmedian(strat[inverse == k]) for k in candidates])
        ordered = candidates[np.argsort(per_pass, kind="stable")]
        test = [rng.choice(block) for block in np.array_split(ordered, n_test)] if n_test else []
        pass_fold[test] = TEST_FOLD
        remaining = np.array([k for k in ordered if k not in set(test)])
        for start in range(0, len(remaining), n_folds):
            block = remaining[start:start + n_folds]
            pass_fold[block] = rng.permutation(n_folds)[:len(block)]
    sample_fold = pass_fold[inverse]
    # scored rows: CV folds and the test set (fold TEST_FOLD), holdout band only
    evaluate = ((sample_fold >= 0) | (sample_fold == TEST_FOLD)) & (band == holdout_band)
    scored = aligned(score_mask)
    scored = np.ones(len(xyz), bool) if scored is None else scored.astype(bool)
    evaluate &= scored
    return {"xyz_km": xyz, "vector_nt": vector, "variance_nt2": variance, "seconds": seconds,
            "pass_id": passes, "altitude_km": altitude, "band": band, "band_edges_km": edges.tolist(),
            "pairs": pairs, "difference_nt": vector[right] - vector[left],
            "difference_variance_nt2": variance[left] + variance[right], "pair_band": pair_band,
            "sample_fold": sample_fold, "pair_fold": sample_fold[left], "evaluate": evaluate,
            "evaluate_pair": ((sample_fold[left] >= 0) | (sample_fold[left] == TEST_FOLD))
                             & (band[left] == holdout_band) & (band[right] == holdout_band)
                             & scored[left] & scored[right],
            "n_test_passes": n_test, "quality_class": quality_class, "pair_quality_class": pair_quality_class,
            "n_quality_classes": int(max(quality_classes, 1)), "stratified": strat is not None,
            "n_folds": int(n_folds), "holdout_band": int(holdout_band), "radius_km": radius, "table": table,
            "lag_s": float(lag_s), "tolerance_s": float(tolerance_s), "max_brms_nt": max_brms_nt,
            "removed_by_brms": int((~keep).sum()), "external_field": external_field,
            "external_knot_s": float(external_knot_s), "project_gradient_drift": bool(project_gradient_drift),
            "score_external": score_external or ("linear" if external_field in SPLINE_MODES else external_field)}


def _pass_chunks(pass_id, max_samples):
    """Contiguous index ranges containing whole passes, about max_samples long."""
    boundaries = np.flatnonzero(np.r_[True, pass_id[1:] != pass_id[:-1], True])
    chunks, start = [], 0
    for stop in boundaries[1:]:
        if stop - start >= max_samples:
            chunks.append((start, stop))
            start = stop
    if start < len(pass_id):
        chunks.append((start, len(pass_id)))
    return chunks


# ---------------------------------------------------------------- normal equations

def _gram(rows):
    """rows^T rows (full symmetric) with one BLAS syrk on the upper triangle."""
    from scipy.linalg.blas import dsyrk
    upper = dsyrk(1.0, rows.T, trans=0, lower=0)  # rows is C-contiguous, so rows.T is Fortran-ordered (P, n)
    return np.triu(upper) + np.triu(upper, 1).T


class NormalEquations:
    """Per-group normal equations with fold contributions and held-out rows."""

    def __init__(self, data, grid, *, component_groups=True, library=None, chunk_samples=3000,
                 max_memory_mib=24576, vector_mask=None, pair_mask=None, crosstrack_altitude_km=0.0,
                 crosstrack_order=1, low_rank_folds=False):
        self.data, self.grid = data, grid
        # low_rank_folds: keep each CV fold's whitened rows R instead of its (P, P) matrices and
        # subtract R^T W R when assembling; exact, far less memory when held-out rows << P x groups
        self.low_rank_folds = bool(low_rank_folds)
        self.library = str(library or build_fortran("orbital"))
        self.nparam = 3 * len(grid["source_xyz_km"])
        self.nbands = len(data["band_edges_km"]) - 1
        self.component_groups = component_groups
        self.ncomp = 3 if component_groups else 1
        self.nquality = int(data.get("n_quality_classes", 1))
        n = len(data["xyz_km"])
        self.vector_mask = np.ones((n, 3), bool) if vector_mask is None else np.asarray(vector_mask, bool)
        self.pair_mask = np.ones((len(data["pairs"]), 3), bool) if pair_mask is None else np.asarray(pair_mask, bool)
        ngroups = self.nbands * 2 * self.ncomp * self.nquality
        fold_groups = self._fold_group_count()
        eval_rows = 3 * (int(data["evaluate"].sum()) + int(data["evaluate_pair"].sum()))
        if self.low_rank_folds:
            fold_rows = 3 * (int(np.sum(data["sample_fold"] >= 0)) + int(np.sum(data["pair_fold"] >= 0)))
            estimate = 8 * (self.nparam**2 * (ngroups + 4) + (fold_rows + eval_rows) * self.nparam) / 1024**2
        else:
            estimate = 8 * (self.nparam**2 * (ngroups + fold_groups + 4) + eval_rows * self.nparam) / 1024**2
        self.estimated_memory_mib = float(estimate)
        if estimate > max_memory_mib:
            raise ValueError(f"normal equations need about {estimate:.0f} MiB (> {max_memory_mib}); "
                             "coarsen spacing, shrink the region, or set component_groups=False")
        self.chunk_samples = chunk_samples
        self._accumulate()
        radial = surface_radial_kernel(grid, library=self.library)
        self.radial = radial
        self.area = np.asarray(grid["area_weights"], float)
        self.regularization = radial.T @ (self.area[:, None] * radial)
        self.set_crosstrack(crosstrack_altitude_km, crosstrack_order)

    def set_crosstrack(self, altitude_km=0.0, order=1):
        """(Re)build the cross-track penalty matrix; the data matrices are unchanged."""
        self.crosstrack_rows, self.crosstrack_weights = crosstrack_operator(
            self.grid, altitude_km=altitude_km, order=order, library=self.library)
        self.crosstrack = self.crosstrack_rows.T @ (self.crosstrack_weights[:, None] * self.crosstrack_rows)
        self.crosstrack_config = {"altitude_km": float(altitude_km), "order": int(order)}

    def test_score(self, model, passes=None):
        """Scores on the untouched test passes for a model fitted without them.

        passes (optional pass ids) restricts the score to those test passes.
        """
        if TEST_FOLD not in self.eval_vector:
            raise ValueError("no test passes; set test_fraction in prepare_multialtitude_data")
        totals = self.new_totals()
        if passes is None:
            self.score_fold(TEST_FOLD, model, totals)
            return self.summarize(totals)
        passes = np.asarray(list(passes))
        pass_of_pair = self.data["pass_id"][self.data["pairs"][:, 0]]
        for name, store, owner in (("vector", self.eval_vector, self.data["pass_id"]),
                                   ("gradient", self.eval_gradient, pass_of_pair)):
            ids, rows, observed = store[TEST_FOLD]
            chosen = np.isin(owner[ids], passes)
            if not chosen.any():
                continue
            residual = np.einsum("ncp,p->nc", rows[chosen], model) - observed[chosen]
            totals["sse"][name] += np.sum(residual**2, axis=0)
            totals["count"][name] += len(residual)
            if name == "vector":
                totals["fold_rmse"].append(float(np.sqrt(np.mean(residual**2))))
        return self.summarize(totals)

    def with_constraints(self, matrix, weights):
        """Add the cross-track penalty alpha_crosstrack^2 * D^T W D (applies to the total model)."""
        alpha = weights.get("alpha_crosstrack", 0.0)
        return matrix + alpha**2 * self.crosstrack if alpha else matrix

    def group(self, band, kind, component, quality=0):
        return ((band * 2 + kind) * self.ncomp + (component if self.component_groups else 0)) * self.nquality + quality

    def _fold_group_count(self):
        d = self.data
        keys = set()
        for b, f in zip(d["band"], d["sample_fold"]):
            if f >= 0:
                keys.add((int(f), int(b), 0))
        for b, f in zip(d["pair_band"], d["pair_fold"]):
            if f >= 0:
                keys.add((int(f), int(b), 1))
        return len(keys) * self.ncomp * self.nquality

    def _add(self, store, key, rows, target):
        if not len(rows):
            return
        if key not in store:
            store[key] = [np.zeros((self.nparam, self.nparam)), np.zeros(self.nparam), 0.0, 0]
        entry = store[key]
        entry[0] += rows.T @ rows
        entry[1] += rows.T @ target
        entry[2] += float(target @ target)
        entry[3] += len(rows)

    def _add_rows(self, store, key, rows, target):
        """Low-rank fold storage: keep the whitened rows; matrices are formed at assembly."""
        if not len(rows):
            return
        if key not in store:
            store[key] = [[], np.zeros(self.nparam), 0.0, 0]
        entry = store[key]
        entry[0].append(np.ascontiguousarray(rows))
        entry[1] += rows.T @ target
        entry[2] += float(target @ target)
        entry[3] += len(rows)

    def _accumulate(self):
        d = self.data
        sources = self.grid["source_xyz_km"]
        self.total, self.folds = {}, {}
        folds = list(range(d["n_folds"])) + ([TEST_FOLD] if np.any(d["sample_fold"] == TEST_FOLD) else [])
        self.eval_vector = {f: [] for f in folds}
        self.eval_gradient = {f: [] for f in folds}
        pair_left = d["pairs"][:, 0]
        for start, stop in _pass_chunks(d["pass_id"], self.chunk_samples):
            kernel = local_dipole_kernel(d["xyz_km"][start:stop], sources, library=self.library, max_memory_mib=16384)
            index = np.arange(start, stop)
            pair_index = np.flatnonzero((pair_left >= start) & (pair_left < stop))
            pl, pr = d["pairs"][pair_index].T
            gradient = kernel[pr - start] - kernel[pl - start]
            # whitened rows; vector rows have each pass's uniform external field projected out
            scale_v = 1 / np.sqrt(d["variance_nt2"][index])
            vector_rows = project_external(kernel, d, index, scale=scale_v, mask=self.vector_mask[index])
            vector_target = project_external(d["vector_nt"][index], d, index, scale=scale_v,
                                             mask=self.vector_mask[index])
            scale_g = 1 / np.sqrt(d["difference_variance_nt2"][pair_index])
            # spline modes: the time-varying external field does not cancel in differences
            gradient_rows = project_external_pairs(gradient, d, pair_index, scale=scale_g,
                                                   mask=self.pair_mask[pair_index])
            gradient_target = project_external_pairs(d["difference_nt"][pair_index], d, pair_index, scale=scale_g,
                                                     mask=self.pair_mask[pair_index])
            sample_quality = d.get("quality_class", np.zeros(len(d["xyz_km"]), int))
            pair_quality = d.get("pair_quality_class", np.zeros(len(d["pairs"]), int))
            for kind, rows_all, whitened, obs, band, fold, mask, evaluate, ids, quality in (
                    (0, kernel, (vector_rows, vector_target), d["vector_nt"][index], d["band"][index],
                     d["sample_fold"][index], self.vector_mask[index], d["evaluate"][index], index,
                     sample_quality[index]),
                    (1, gradient, (gradient_rows, gradient_target), d["difference_nt"][pair_index],
                     d["pair_band"][pair_index], d["pair_fold"][pair_index], self.pair_mask[pair_index],
                     d["evaluate_pair"][pair_index], pair_index, pair_quality[pair_index])):
                if not len(rows_all):
                    continue
                for c in range(3):
                    rows = whitened[0][:, c, :]
                    target = whitened[1][:, c]
                    for b in np.unique(band):
                        for q in np.unique(quality):
                            selected = (band == b) & (quality == q) & mask[:, c] & (fold != TEST_FOLD)
                            g = self.group(int(b), kind, c, int(q))
                            self._add(self.total, g, rows[selected], target[selected])
                            for f in np.unique(fold[selected & (fold >= 0)]):
                                chosen = selected & (fold == f)
                                add = self._add_rows if self.low_rank_folds else self._add
                                add(self.folds, (int(f), g), rows[chosen], target[chosen])
                for f in np.unique(fold[evaluate]):
                    chosen = evaluate & (fold == f)
                    store = self.eval_vector if kind == 0 else self.eval_gradient
                    eval_rows, eval_obs = rows_all[chosen], obs[chosen]
                    if kind == 0:
                        # score held-out vectors after removing each held-out pass's own
                        # best-fit external field (unpredictable from other passes)
                        score_mode = d.get("score_external")
                        eval_rows = project_external(eval_rows, d, ids[chosen], mode=score_mode)
                        eval_obs = project_external(eval_obs, d, ids[chosen], mode=score_mode)
                    store[int(f)].append((ids[chosen], np.array(eval_rows), eval_obs))
            del kernel, gradient, vector_rows, gradient_rows
        if self.low_rank_folds:
            for entry in self.folds.values():
                entry[0] = np.concatenate(entry[0])
        for store in (self.eval_vector, self.eval_gradient):
            for f, parts in store.items():
                if parts:
                    store[f] = (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                                np.concatenate([p[2] for p in parts]))
                else:
                    store[f] = (np.empty(0, int), np.empty((0, 3, self.nparam)), np.empty((0, 3)))

    # weights: dict(band=(nbands,), type=(2,), component=(3,), alpha_l2=float)
    def group_weights(self, weights):
        w = {}
        quality_weights = np.asarray(weights.get("quality", np.ones(self.nquality)), float)
        for g, entry in self.total.items():
            rest, q = divmod(g, self.nquality)
            band, rest = divmod(rest, 2 * self.ncomp)
            kind, comp = divmod(rest, self.ncomp)
            component = weights["component"][comp] if self.component_groups else 1.0
            # normalize by row count so a unit weight gives each group equal influence
            w[g] = (weights["band"][band] * weights["type"][kind] * component * quality_weights[q]
                    / max(entry[3], 1))
        return w

    def assemble(self, weights, fold=None):
        w = self.group_weights(weights)
        matrix = np.zeros((self.nparam, self.nparam))
        rhs = np.zeros(self.nparam)
        held_out = []
        for g, value in w.items():
            if value == 0:
                continue
            matrix += value * self.total[g][0]
            rhs += value * self.total[g][1]
            if fold is not None and (fold, g) in self.folds:
                rhs -= value * self.folds[(fold, g)][1]
                if self.low_rank_folds:
                    held_out.append(np.sqrt(value) * self.folds[(fold, g)][0])
                else:
                    matrix -= value * self.folds[(fold, g)][0]
        if held_out:
            matrix -= _gram(np.concatenate(held_out))
        return matrix, rhs

    def _solve_spd(self, system, rhs, what):
        """Cholesky solve, adding the smallest diagonal jitter that restores definiteness."""
        jitter = 0.0
        for _ in range(8):
            try:
                factor = cho_factor(system + jitter * np.eye(self.nparam) if jitter else system, lower=False,
                                    check_finite=False)
                return cho_solve(factor, rhs, check_finite=False)
            except np.linalg.LinAlgError:
                jitter = max(jitter * 100, 1e-12 * np.trace(system) / self.nparam)
        raise np.linalg.LinAlgError(f"{what} normal equations are not positive definite; increase damping")

    def solve_l2(self, matrix, rhs, alpha):
        return self._solve_spd(matrix + alpha**2 * self.regularization, rhs, "L2")

    def solve_l1(self, matrix, rhs, baseline, alpha, *, epsilon_nt=0.1, max_iterations=50, tolerance=1e-4):
        """Smooth-L1 surface-Br correction fitted to the baseline residual (IRLS/MM)."""
        target = rhs - matrix @ baseline
        correction = np.zeros(self.nparam)
        history = []
        converged = False
        for iteration in range(max_iterations):
            br = self.radial @ correction
            weights = self.area / np.sqrt(br**2 + epsilon_nt**2)
            system = matrix + alpha**2 * (self.radial.T @ (weights[:, None] * self.radial))
            updated = self._solve_spd(system, target, "L1")
            new_br = self.radial @ updated
            change = np.linalg.norm(np.sqrt(self.area) * (new_br - br)) / max(np.linalg.norm(np.sqrt(self.area) * new_br), 1e-12)
            correction = updated
            objective = float(correction @ matrix @ correction - 2 * target @ correction
                              + 2 * alpha**2 * np.sum(self.area * np.sqrt(new_br**2 + epsilon_nt**2)))
            history.append({"iteration": iteration + 1, "objective": objective, "relative_br_change": float(change)})
            if iteration and change < tolerance:
                converged = True
                break
        return correction, pd.DataFrame(history), converged

    def score_fold(self, fold, model, totals):
        """Accumulate held-out squared errors for one fold's model into ``totals``."""
        for name, store in (("vector", self.eval_vector), ("gradient", self.eval_gradient)):
            _, rows, observed = store[fold]
            if not len(rows):
                continue
            residual = np.einsum("ncp,p->nc", rows, model) - observed
            totals["sse"][name] += np.sum(residual**2, axis=0)
            totals["count"][name] += len(residual)
            if name == "vector":
                totals["fold_rmse"].append(float(np.sqrt(np.mean(residual**2))))

    @staticmethod
    def new_totals():
        return {"sse": {"vector": np.zeros(3), "gradient": np.zeros(3)},
                "count": {"vector": np.zeros(3), "gradient": np.zeros(3)}, "fold_rmse": []}

    @staticmethod
    def summarize(totals):
        result = {}
        for name in totals["sse"]:
            rmse = np.sqrt(totals["sse"][name] / np.maximum(totals["count"][name], 1))
            for c, component in enumerate(COMPONENTS):
                result[f"{name}_rmse_{component}_nt"] = float(rmse[c])
            result[f"{name}_rmse_nt"] = float(np.sqrt(np.mean(rmse**2)))
        result["fold_vector_rmse_nt"] = totals["fold_rmse"]
        return result

    def evaluate(self, weights, *, alpha_l1=None, epsilon_nt=0.1, l1_iterations=30):
        """Cross-validated held-out RMSE per component for one weighting scheme."""
        totals = self.new_totals()
        for fold in range(self.data["n_folds"]):
            matrix, rhs = self.assemble(weights, fold)
            matrix = self.with_constraints(matrix, weights)
            model = self.solve_l2(matrix, rhs, weights["alpha_l2"])
            if alpha_l1:
                correction, _, _ = self.solve_l1(matrix, rhs, model, alpha_l1, epsilon_nt=epsilon_nt,
                                                 max_iterations=l1_iterations)
                model = model + correction
            self.score_fold(fold, model, totals)
        return self.summarize(totals)


# ---------------------------------------------------------------- weight search

def _weights_from_vector(x, names, nbands, fixed_type=None, alpha_crosstrack=0.0, nquality=1):
    """Map named log10 parameters to weights; holdout band, gradient type and Br are references."""
    values = dict(zip(names, map(float, x)))
    band = np.array([10 ** values.get(f"log10_band{b}_weight", 0.0) for b in range(nbands)])
    vector = 10 ** values["log10_vector_weight"] if "log10_vector_weight" in values else fixed_type
    component = np.array([1.0, 10 ** values.get("log10_Btheta_weight", 0.0), 10 ** values.get("log10_Bphi_weight", 0.0)])
    crosstrack = 10 ** values["log10_alpha_crosstrack"] if "log10_alpha_crosstrack" in values else alpha_crosstrack
    quality = np.array([1.0] + [10 ** values.get(f"log10_quality{q}_weight", 0.0) for q in range(1, nquality)])
    return {"band": band, "type": np.array([vector, 1.0]), "component": component, "quality": quality,
            "alpha_l2": float(10 ** values["log10_alpha_l2"]), "alpha_crosstrack": float(crosstrack)}


def parameter_names(nbands, holdout_band, component_groups, *, search_type=True, search_crosstrack=True,
                    nquality=1):
    names = [f"log10_band{b}_weight" for b in range(nbands) if b != holdout_band]
    names += [f"log10_quality{q}_weight" for q in range(1, nquality)]
    if search_type:
        names.append("log10_vector_weight")
    if component_groups:
        names += ["log10_Btheta_weight", "log10_Bphi_weight"]
    names.append("log10_alpha_l2")
    if search_crosstrack:
        names.append("log10_alpha_crosstrack")
    return names


def search_weights(system, *, n_initial=32, n_refine=60, seed=0, band_range=(-2.0, 2.0), vector_range=(-3.0, 1.0),
                   component_range=(-1.0, 1.0), alpha_range=(-4.0, 1.0), crosstrack_range=(-5.0, 1.0),
                   vector_weight=None, crosstrack=True, cost="vector", progress=None, fixed=None, start=None):
    """Latin-hypercube exploration then bounded Nelder-Mead refinement.

    Parameters are log10 weights relative to the holdout band, gradient data
    and Br, the L2 damping and (if ``crosstrack``) the cross-track penalty.
    ``crosstrack`` may also be a fixed alpha_crosstrack value (number) instead
    of True (searched) or False (off). ``cost`` is the CV RMSE used for
    ranking ('vector', 'gradient' or 'mean' of both). ``vector_weight`` fixes
    the vector weight instead of searching it (0 gives a gradient-only fit).
    ``fixed`` maps parameter names to log10 values held constant (removed from
    the search); ``start`` maps names to log10 values of an extra first
    evaluation (a warm start; missing names take the neutral value).
    """
    holdout = system.data["holdout_band"]
    search_crosstrack = crosstrack is True
    fixed_crosstrack = 0.0 if crosstrack is True or crosstrack is False else float(crosstrack)
    all_names = parameter_names(system.nbands, holdout, system.component_groups, search_type=vector_weight is None,
                                search_crosstrack=search_crosstrack, nquality=system.nquality)
    fixed = dict(fixed or {})
    unknown = set(fixed) - set(all_names)
    if unknown:
        raise ValueError(f"unknown fixed parameters {sorted(unknown)}; choose from {all_names}")
    names = [n for n in all_names if n not in fixed]
    lower, upper = [], []
    for name in names:
        span = (band_range if ("band" in name or "quality" in name) else vector_range if "vector" in name
                else crosstrack_range if "crosstrack" in name else alpha_range if "alpha" in name
                else component_range)
        lower.append(span[0])
        upper.append(span[1])
    lower, upper = np.array(lower), np.array(upper)
    rows = []

    n_explore = n_initial + (2 if start else 1)  # neutral (+ warm start) + Latin hypercube

    def to_weights(x):
        values = dict(zip(names, map(float, x)), **fixed)
        return _weights_from_vector(list(values.values()), list(values), system.nbands, fixed_type=vector_weight,
                                    alpha_crosstrack=fixed_crosstrack, nquality=system.nquality)

    def score(x):
        x = np.clip(x, lower, upper)
        weights = to_weights(x)
        started = time.perf_counter()
        metrics = system.evaluate(weights)
        value = (metrics["vector_rmse_nt"] if cost == "vector" else metrics["gradient_rmse_nt"] if cost == "gradient"
                 else 0.5 * (metrics["vector_rmse_nt"] + metrics["gradient_rmse_nt"]))
        row = dict(zip(names, map(float, x)), **fixed, cost_nt=float(value), seconds=time.perf_counter() - started,
                   stage="explore" if len(rows) < n_explore else "refine", **metrics)
        rows.append(row)
        if progress:
            progress(len(rows), row)
        return value

    sampler = qmc.LatinHypercube(d=len(names), seed=seed)
    initial = qmc.scale(sampler.random(n_initial), lower, upper)
    # include a neutral scheme (unit weights, moderate damping) so the search can only improve on it
    neutral = np.where(["alpha" in n for n in names], np.clip(-2.0, *alpha_range), 0.0)
    neutral = np.where(["vector" in n for n in names], np.clip(-1.0, *vector_range), neutral)
    # the neutral scheme has the cross-track penalty effectively off
    neutral = np.where(["crosstrack" in n for n in names], crosstrack_range[0], neutral)
    first = [neutral]
    if start:
        first.append(np.array([start.get(n, v) for n, v in zip(names, neutral)]))
    for x in np.vstack((*first, initial)):
        score(x)
    best = min(rows, key=lambda r: r["cost_nt"])
    if n_refine > 0:
        x0 = np.array([best[n] for n in names])
        minimize(score, x0, method="Nelder-Mead", bounds=list(zip(lower, upper)),
                 options={"maxfev": n_refine, "xatol": 0.02, "fatol": 1e-4,
                          "initial_simplex": np.vstack((x0, x0 + np.diag(np.where(x0 + 0.5 <= upper, 0.5, -0.5))))})
    history = pd.DataFrame(rows)
    best = history.loc[history["cost_nt"].idxmin()]
    weights = to_weights([best[n] for n in names])
    return {"history": history, "best": best, "weights": weights, "parameter_names": names}


def search_alpha_l1(system, weights, *, alphas=(0.0, 0.3, 1.0, 3.0, 10.0, 30.0), epsilon_nt=0.1, cost="vector",
                    l1_iterations=30):
    """Cross-validated choice of the residual-L1 damping for fixed L2 weights."""
    rows = []
    for alpha in alphas:
        metrics = system.evaluate(weights, alpha_l1=alpha or None, epsilon_nt=epsilon_nt, l1_iterations=l1_iterations)
        value = (metrics["vector_rmse_nt"] if cost == "vector" else metrics["gradient_rmse_nt"] if cost == "gradient"
                 else 0.5 * (metrics["vector_rmse_nt"] + metrics["gradient_rmse_nt"]))
        rows.append(dict(alpha_l1=float(alpha), cost_nt=float(value), **metrics))
    table = pd.DataFrame(rows)
    return table, float(table.loc[table["cost_nt"].idxmin(), "alpha_l1"])


# ---------------------------------------------------------------- screening, prediction, end to end

def screen_outliers(system, weights, *, cutoff=4.5, by_class=False):
    """Flag rows whose residual exceeds cutoff robust (MAD) scales of their group.

    Uses an all-data fit, so screening does not use held-out information
    beyond what a final fit would; returns (vector_mask, pair_mask, summary).
    """
    d = system.data
    matrix, rhs = system.assemble(weights)
    model = system.solve_l2(system.with_constraints(matrix, weights), rhs, weights["alpha_l2"])
    prediction = predict_local(d["xyz_km"], system.grid, model, library=system.library)
    ids = np.arange(len(prediction))
    vector_residual = project_external(prediction - d["vector_nt"], d, ids, scale=1 / np.sqrt(d["variance_nt2"]))
    left, right = d["pairs"].T
    gradient_residual = project_external_pairs((prediction[right] - prediction[left]) - d["difference_nt"], d,
                                               np.arange(len(d["pairs"])),
                                               scale=1 / np.sqrt(d["difference_variance_nt2"]))
    masks, summary = [], []
    # screen within band x component; with by_class also within each data (quality) class, so that
    # noisier classes (e.g. solar-wind passes) do not loosen the thresholds of quieter ones. Off by
    # default: per-drift-class screening tightened thresholds for quiet wake data and cost ~2% CV.
    zeros_s, zeros_p = np.zeros(len(d["xyz_km"]), int), np.zeros(len(d["pairs"]), int)
    sample_class = d.get("quality_class", zeros_s) if by_class else zeros_s
    pair_class = d.get("pair_quality_class", zeros_p) if by_class else zeros_p
    for name, residual, band, klass in (("vector", vector_residual, d["band"], sample_class),
                                        ("gradient", gradient_residual, d["pair_band"], pair_class)):
        mask = np.ones(residual.shape, bool)
        for b in np.unique(band):
            for q in np.unique(klass[band == b]):
                members = np.flatnonzero((band == b) & (klass == q))
                for c in range(3):
                    values = residual[members, c]
                    centre = np.median(values)
                    scale = 1.4826 * np.median(np.abs(values - centre)) or 1.0
                    bad = np.abs(values - centre) > cutoff * scale
                    mask[members, c] = ~bad
                    summary.append(dict(data=name, band=int(b), quality_class=int(q), component=COMPONENTS[c],
                                        rows=int(len(values)), rejected=int(bad.sum()), robust_scale_nt=float(scale)))
        masks.append(mask)
    return masks[0], masks[1], pd.DataFrame(summary)


def predict_local(xyz_km, grid, model, *, library=None, batch=2000):
    """Predicted (r, theta, phi) field in nT at arbitrary positions."""
    xyz = np.asarray(xyz_km, float)
    out = np.empty((len(xyz), 3))
    for start in range(0, len(xyz), batch):
        sl = slice(start, start + batch)
        out[sl] = np.einsum("ncp,p->nc", local_dipole_kernel(xyz[sl], grid["source_xyz_km"], library=library,
                                                             max_memory_mib=16384), model)
    return out


def predict_dipole_grid_field(xyz_km, solution, *, part="total", library=None, batch=2000):
    """Planet-fixed XYZ, local r/theta/phi and |B| from a saved or fitted solution."""
    key = {"total": "moments", "baseline": "baseline_moments", "correction": "correction_moments"}[part]
    model = np.asarray(solution[key], float).ravel() / MOMENT_UNIT_AM2
    sources = np.asarray(solution["source_xyz_km"], float)
    xyz = np.asarray(xyz_km, float)
    field = np.empty((len(xyz), 3))
    for start in range(0, len(xyz), batch):
        sl = slice(start, start + batch)
        field[sl] = np.einsum("ncp,p->nc", dipole_kernel(xyz[sl], sources, library=library, max_memory_mib=16384), model)
    local = np.einsum("nci,ni->nc", spherical_basis(xyz), field)
    return {"xyz_nt": field, "rtp_nt": local, "total_nt": np.linalg.norm(field, axis=1)}


def band_metrics(data, prediction):
    """Per altitude band and component: observed and predicted RMS, RMSE, correlation.

    The RMS ratio across bands shows whether predicted field strength grows
    toward low altitude as the observations do.
    """
    rows = []
    left, right = data["pairs"].T
    ids = np.arange(len(prediction))
    external = []
    if data.get("external_field", "none") != "none":
        # crustal comparison: each pass's best-fit uniform external field removed from both
        score_mode = data.get("score_external")
        external = [("vector_external_removed", project_external(data["vector_nt"], data, ids, mode=score_mode),
                     project_external(prediction, data, ids, mode=score_mode), data["band"])]
    for name, observed, predicted, band in (
            ("vector", data["vector_nt"], prediction, data["band"]), *external,
            ("gradient", data["difference_nt"], prediction[right] - prediction[left], data["pair_band"])):
        for b in np.unique(band):
            selected = band == b
            altitude = data["altitude_km"][selected] if name != "gradient" else data["altitude_km"][left[selected]]
            for c, component in enumerate(COMPONENTS):
                o, p = observed[selected, c], predicted[selected, c]
                rows.append(dict(data=name, band=int(b), component=component, n=int(selected.sum()),
                                 median_altitude_km=float(np.median(altitude)),
                                 observed_rms_nt=float(np.sqrt(np.mean(o**2))),
                                 predicted_rms_nt=float(np.sqrt(np.mean(p**2))),
                                 rmse_nt=float(np.sqrt(np.mean((p - o)**2))),
                                 correlation=float(np.corrcoef(o, p)[0, 1]) if np.std(o) > 0 and np.std(p) > 0 else np.nan))
    table = pd.DataFrame(rows)
    table["rms_ratio"] = table["predicted_rms_nt"] / table["observed_rms_nt"]
    return table


def build_system(observations, *, bounds, spacing_km=10.0, depth_km=5.0, band_edges_km=(0, 25, 60, 100, 250),
                 lag_s=5.0, tolerance_s=0.3, n_folds=5, holdout_band=0, max_brms_nt=None, component_groups=True,
                 vector_weight=None, screen=True, screen_cutoff=4.5, seed=0, max_memory_mib=24576, library=None,
                 external_field="linear", crosstrack_altitude_km=0.0, crosstrack_order=1, test_fraction=0.0,
                 external_knot_s=60.0, score_external=None, project_gradient_drift=False, quality=None,
                 quality_classes=1, stratify=None, quality_given=False, fold_override=None, score_mask=None,
                 screen_by_class=False, low_rank_folds=False):
    """Prepare data, the dipole grid and screened per-group normal equations.

    Returns (data, grid, system, screening table, timings). Shared by the
    dipole-grid search and the phase-space atom inversion so both use the same
    data, external-field projection, screening and folds. low_rank_folds stores the CV
    folds' rows instead of their matrices (exact; for regions whose matrices do not fit).
    """
    library = str(library or build_fortran("orbital"))
    timings = {}
    started = time.perf_counter()
    data = prepare_multialtitude_data(observations, band_edges_km=band_edges_km, lag_s=lag_s, tolerance_s=tolerance_s,
                                      n_folds=n_folds, holdout_band=holdout_band, max_brms_nt=max_brms_nt, seed=seed,
                                      external_field=external_field, test_fraction=test_fraction,
                                      external_knot_s=external_knot_s, score_external=score_external,
                                      project_gradient_drift=project_gradient_drift, quality=quality,
                                      quality_classes=quality_classes, stratify=stratify,
                                      quality_given=quality_given, fold_override=fold_override,
                                      score_mask=score_mask)
    grid = sphere_dipole_grid(bounds, spacing_km=spacing_km, depth_km=depth_km, radius_km=data["radius_km"])
    timings["prepare_s"] = time.perf_counter() - started
    started = time.perf_counter()
    crosstrack = dict(crosstrack_altitude_km=crosstrack_altitude_km, crosstrack_order=crosstrack_order)
    system = NormalEquations(data, grid, component_groups=component_groups, library=library, max_memory_mib=max_memory_mib,
                             low_rank_folds=low_rank_folds, **crosstrack)
    timings["accumulate_s"] = time.perf_counter() - started
    screening = pd.DataFrame()
    if screen:
        started = time.perf_counter()
        neutral = {"band": np.ones(system.nbands), "type": np.array([0.1 if vector_weight is None else vector_weight, 1.0]),
                   "component": np.ones(3), "alpha_l2": 1e-2}
        vector_mask, pair_mask, screening = screen_outliers(system, neutral, cutoff=screen_cutoff,
                                                            by_class=screen_by_class)
        del system  # free the unscreened matrices before rebuilding (peak memory would otherwise double)
        system = NormalEquations(data, grid, component_groups=component_groups, library=library,
                                 max_memory_mib=max_memory_mib, vector_mask=vector_mask, pair_mask=pair_mask,
                                 low_rank_folds=low_rank_folds, **crosstrack)
        timings["screen_s"] = time.perf_counter() - started
    return data, grid, system, screening, timings


def fit_multialtitude_dipoles(observations, *, bounds, spacing_km=10.0, depth_km=5.0, band_edges_km=(0, 25, 60, 100, 250),
                              lag_s=5.0, tolerance_s=0.3, n_folds=5, holdout_band=0, max_brms_nt=None,
                              component_groups=True, n_initial=32, n_refine=60, vector_weight=None, cost="vector",
                              alpha_l1_grid=(0.0, 0.3, 1.0, 3.0, 10.0, 30.0), epsilon_nt=0.1, screen=True,
                              screen_cutoff=4.5, seed=0, max_memory_mib=24576, library=None, progress=None,
                              external_field="linear", crosstrack=True, crosstrack_altitude_km=0.0,
                              crosstrack_order=1, test_fraction=0.0, search_start=None, search_fixed=None):
    """End to end: prepare data, screen outliers, search weights, choose L1 damping, refit.

    The final model is refitted on all data (held-out passes included) with
    the selected weights. Its CV scores come from the search, not this refit.
    crosstrack=True searches the east-west (cross-track) roughness penalty,
    False disables it, and a number fixes alpha_crosstrack. With
    test_fraction > 0 the final model is fitted without the untouched test
    passes and ``test_metrics`` reports its score on them.
    """
    library = str(library or build_fortran("orbital"))
    data, grid, system, screening, timings = build_system(
        observations, bounds=bounds, spacing_km=spacing_km, depth_km=depth_km, band_edges_km=band_edges_km,
        lag_s=lag_s, tolerance_s=tolerance_s, n_folds=n_folds, holdout_band=holdout_band, max_brms_nt=max_brms_nt,
        component_groups=component_groups, vector_weight=vector_weight, screen=screen, screen_cutoff=screen_cutoff,
        seed=seed, max_memory_mib=max_memory_mib, library=library, external_field=external_field,
        crosstrack_altitude_km=crosstrack_altitude_km, crosstrack_order=crosstrack_order, test_fraction=test_fraction)
    started = time.perf_counter()
    search = search_weights(system, n_initial=n_initial, n_refine=n_refine, seed=seed, vector_weight=vector_weight,
                            crosstrack=crosstrack, cost=cost, progress=progress, start=search_start,
                            fixed=search_fixed)
    timings["search_s"] = time.perf_counter() - started
    weights = search["weights"]
    started = time.perf_counter()
    l1_table, alpha_l1 = search_alpha_l1(system, weights, alphas=alpha_l1_grid, epsilon_nt=epsilon_nt, cost=cost)
    timings["l1_search_s"] = time.perf_counter() - started
    matrix, rhs = system.assemble(weights)
    matrix = system.with_constraints(matrix, weights)
    baseline = system.solve_l2(matrix, rhs, weights["alpha_l2"])
    correction = np.zeros_like(baseline)
    l1_history, l1_converged = pd.DataFrame(), True
    if alpha_l1:
        correction, l1_history, l1_converged = system.solve_l1(matrix, rhs, baseline, alpha_l1, epsilon_nt=epsilon_nt)
    model = baseline + correction
    test_metrics = system.test_score(model) if data.get("n_test_passes") else None
    prediction = predict_local(data["xyz_km"], grid, model, library=library)
    metrics = band_metrics(data, prediction)
    return {"data": data, "grid": grid, "system": system, "search": search, "l1_search": l1_table,
            "alpha_l1": alpha_l1, "weights": weights, "baseline": baseline, "correction": correction, "model": model,
            "l1_history": l1_history, "l1_converged": bool(l1_converged), "prediction_rtp_nt": prediction,
            "band_metrics": metrics, "screening": screening, "timings": timings, "test_metrics": test_metrics,
            "crosstrack_config": system.crosstrack_config,
            "external_fields": estimate_external_fields(data, prediction),
            "source_xyz_km": grid["source_xyz_km"],
            "moments": model.reshape(-1, 3) * MOMENT_UNIT_AM2,
            "baseline_moments": baseline.reshape(-1, 3) * MOMENT_UNIT_AM2,
            "correction_moments": correction.reshape(-1, 3) * MOMENT_UNIT_AM2}


def surface_maps(solution, *, bounds=None, altitudes_km=(0.0,), shape=(121, 121), library=None):
    """Br/Btheta/Bphi/|B| maps at constant altitudes over bounds (default: grid bounds)."""
    grid = solution["grid"]
    west, south, east, north = bounds or grid["bounds"]
    if east < west:
        east += 360
    lat = np.linspace(south, north, shape[0])
    lon = np.linspace(west, east, shape[1])
    lon2, lat2 = np.meshgrid(lon, lat)
    maps = {"lat_deg": lat, "lon_deg": lon % 360}
    for altitude in altitudes_km:
        xyz = spherical_to_cartesian(lat2.ravel(), lon2.ravel(), grid["radius_km"] + altitude)
        field = predict_dipole_grid_field(xyz, solution, library=library)
        maps[f"rtp_{altitude:g}km"] = field["rtp_nt"].reshape(*shape, 3)
        maps[f"total_{altitude:g}km"] = field["total_nt"].reshape(shape)
    return maps


def _test_by_flag(solution, flagged):
    """Test scores for quiet and flagged test passes (None without a test set)."""
    data, system = solution["data"], solution["system"]
    if not data.get("n_test_passes"):
        return None
    test_passes = set(np.unique(data["pass_id"][data["sample_fold"] == TEST_FOLD]))
    out = {}
    for name, passes in (("quiet", test_passes - flagged), ("flagged", test_passes & flagged)):
        if passes:
            score = system.test_score(solution["model"], passes=passes)
            out[name] = dict(passes=len(passes), **{k: v for k, v in score.items() if k != "fold_vector_rmse_nt"})
    return out


def save_multialtitude_fit(solution, directory, *, maps=None, metadata=None):
    """Write dipoles, weights, search history, CV scores, band metrics and predictions."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    grid, data = solution["grid"], solution["data"]
    table = grid["table"][["lat_deg", "lon_deg", "radius_km", "area_weight"]].copy()
    xyz = grid["source_xyz_km"]
    local = np.einsum("nci,ni->nc", spherical_basis(xyz), solution["moments"])
    for i, axis in enumerate("xyz"):
        table[f"m{axis}_am2"] = solution["moments"][:, i]
    for i, axis in enumerate(("r", "theta", "phi")):
        table[f"m{axis}_am2"] = local[:, i]
    table.to_csv(directory / "dipoles.csv", index=False)
    np.savez_compressed(directory / "solution.npz", source_xyz_km=xyz, moments=solution["moments"],
                        baseline_moments=solution["baseline_moments"], correction_moments=solution["correction_moments"],
                        radius_km=grid["radius_km"], depth_km=grid["depth_km"], spacing_km=grid["spacing_km"],
                        bounds=np.asarray(grid["bounds"]))
    solution["search"]["history"].to_csv(directory / "search_history.csv", index=False)
    solution["l1_search"].to_csv(directory / "l1_search.csv", index=False)
    solution["band_metrics"].to_csv(directory / "band_metrics.csv", index=False)
    if "external_fields" in solution:
        solution["external_fields"].to_csv(directory / "external_fields.csv", index=False)
    if len(solution["screening"]):
        solution["screening"].to_csv(directory / "screening.csv", index=False)
    if len(solution["l1_history"]):
        solution["l1_history"].to_csv(directory / "history_l1.csv", index=False)
    predictions = data["table"][[c for c in ("utc", "tt2000_ns", "source_file", "pass_id", "lat_deg", "lon_deg")
                                 if c in data["table"]]].copy()
    predictions["altitude_km"] = data["altitude_km"]
    predictions["band"] = data["band"]
    predictions["cv_fold"] = data["sample_fold"]
    predictions["cv_scored"] = data["evaluate"]
    for c, component in enumerate(COMPONENTS):
        predictions[f"observed_{component}_nt"] = data["vector_nt"][:, c]
        predictions[f"predicted_{component}_nt"] = solution["prediction_rtp_nt"][:, c]
    quality = pass_quality(data, solution["prediction_rtp_nt"])
    quality.to_csv(directory / "pass_quality.csv", index=False)
    flagged = set(quality.loc[quality["flagged"], "pass_id"])
    predictions["pass_flagged"] = np.isin(data["pass_id"], list(flagged))
    predictions.to_csv(directory / "predictions.csv", index=False)
    weights = solution["weights"]
    best = solution["search"]["best"]
    summary = {
        "weights": {"band": weights["band"].tolist(), "type_vector_gradient": weights["type"].tolist(),
                    "component_Br_Btheta_Bphi": weights["component"].tolist(), "alpha_l2": weights["alpha_l2"],
                    "alpha_crosstrack": weights.get("alpha_crosstrack", 0.0),
                    "alpha_l1": solution["alpha_l1"]},
        "band_edges_km": data["band_edges_km"], "holdout_band": data["holdout_band"], "n_folds": data["n_folds"],
        "cv_best_l2": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                       for k, v in best.items() if k.endswith("_nt") and k != "fold_vector_rmse_nt"},
        "cv_l1": solution["l1_search"].loc[solution["l1_search"]["alpha_l1"] == solution["alpha_l1"]].iloc[0].drop(
            "fold_vector_rmse_nt").to_dict(),
        "n_evaluations": int(len(solution["search"]["history"])), "l1_converged": solution["l1_converged"],
        "n_samples": int(len(data["xyz_km"])), "n_pairs": int(len(data["pairs"])), "n_passes": int(len(np.unique(data["pass_id"]))),
        "n_sources": int(len(xyz)), "n_parameters": int(3 * len(xyz)), "spacing_km": grid["spacing_km"],
        "depth_km": grid["depth_km"], "source_bounds": grid["bounds"], "lag_s": data["lag_s"],
        "external_field": data["external_field"],
        "crosstrack_config": solution.get("crosstrack_config"),
        "n_test_passes": int(data.get("n_test_passes", 0)),
        "test_metrics": None if not solution.get("test_metrics") else {
            k: v for k, v in solution["test_metrics"].items() if k != "fold_vector_rmse_nt"},
        "flagged_passes": int(len(flagged)),
        "flag_rule": quality.attrs["flag_rule"],
        "test_metrics_by_flag": _test_by_flag(solution, flagged),
        "removed_by_brms": data["removed_by_brms"], "timings_s": solution["timings"],
        "estimated_memory_mib": solution["system"].estimated_memory_mib}
    if metadata:
        summary["metadata"] = metadata
    (directory / "fit.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    if maps is not None:
        np.savez_compressed(directory / "maps.npz", **maps)
    return summary
