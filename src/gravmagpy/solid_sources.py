"""Fit uniform Cartesian magnets tangent to a reference sphere with GravMagSphere."""

import ctypes
from functools import cache

import numpy as np
from scipy.optimize import least_squares
from scipy.constants import mu_0

from .forward import quadrature
from .utils import build_fortran
from .geometry import spherical_to_cartesian
from .ravat import spherical_basis


def _frame(source, radius_km):
    """Rows rotate planet-fixed XYZ to source-centred east, north, up."""
    lat, lon = source["lat_deg"], source["lon_deg"]
    top, height = source["depth_top_km"], source["height_km"]
    if not (np.isfinite([lat, lon, top, height, radius_km]).all() and
            abs(lat) < 90 and top >= 0 and height > 0 and top + height < radius_km):
        raise ValueError("invalid source latitude, radius, depth or height")
    center = spherical_to_cartesian(lat, lon, radius_km - top - height/2)
    up, south, east = spherical_basis(center[None, :])[0]
    return center, np.array([east, -south, up])


def _dimensions(source):
    """Return solid dimensions in metres and degrees."""
    shape = source["shape"]
    h = source["height_km"] * 1000
    if not np.isfinite(h) or h <= 0:
        raise ValueError("height must be finite and positive")
    if shape == "cuboid":
        lengths = (source["east_km"]*1000, source["north_km"]*1000, h)
    elif shape == "cylinder":
        lengths = (source["diameter_km"]*1000, h)
    elif shape == "segment":
        inner, width = source["inner_km"], source["width_km"]
        start, span = source["start_deg"], source["span_deg"]
        if not (np.isfinite([inner, width, start, span]).all() and
                inner >= 0 and width > 0 and 0 < span <= 360):
            raise ValueError("segment requires inner >= 0, width > 0 and span in (0,360]")
        start = start % 360
        return inner*1000, (inner+width)*1000, h, start, start+span
    else:
        raise ValueError("shape must be cuboid, cylinder or segment")
    if min(lengths) <= 0 or not np.isfinite(lengths).all():
        raise ValueError("solid dimensions must be finite and positive")
    return lengths


@cache
def _solid_backend():
    backend = ctypes.CDLL(str(build_fortran("orbital")))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    backend.solid_field.argtypes = [ctypes.c_int, ctypes.c_int, array, array, array, array, array, array]
    backend.solid_field.restype = None
    return backend


def _footprint(source):
    """Return the common vertical extrusion parameters in metres and radians."""
    dims = _dimensions(source)
    if source["shape"] == "cuboid":
        east, north, height = dims
        return 1., east/2, north/2, height, 0., 0.
    if source["shape"] == "cylinder":
        diameter, height = dims
        return 0., 0., diameter/2, height, 0., 2*np.pi
    inner, outer, height, start, _ = dims
    return 0., inner, outer, height, np.deg2rad(start), np.deg2rad(source["span_deg"])


def local_field_nt(local_m, source):
    """Uniform magnet field in the local ENU frame, for points away from edges."""
    stations = np.ascontiguousarray(local_m, dtype=np.float64)
    if stations.ndim != 2 or stations.shape[1] != 3 or not np.isfinite(stations).all():
        raise ValueError("supply finite (n, 3) stations in metres")
    shape = np.array(_footprint(source), dtype=np.float64)
    mag = np.array([source[key] for key in ("me_a_m", "mn_a_m", "mu_a_m")], dtype=np.float64)
    if mag.shape != (3,) or not np.isfinite(mag).all():
        raise ValueError("magnetization must have three finite components")
    nodes, weights = quadrature(12)
    result = np.empty_like(stations)
    _solid_backend().solid_field(len(stations), len(nodes), stations, shape, mag, nodes, weights, result)
    if not np.isfinite(result).all():
        raise ValueError("undefined solid field at a source boundary")
    return result * (mu_0 * 1e9 / (4*np.pi))


def predict_solid(xyz_km, source, *, radius_km=1737.4):
    """Return (Br, Btheta south, Bphi east) in nT at planet-fixed XYZ stations."""
    basis = spherical_basis(xyz_km)
    center, frame = _frame(source, radius_km)
    local_m = (np.asarray(xyz_km) - center) @ frame.T * 1000
    field = local_field_nt(local_m, source) @ frame
    return np.einsum("nij,nj->ni", basis, field)


def fit_solid(xyz_km, brtp_nt, initial, bounds, *, radius_km=1737.4,
              weights=(1., 1., 1.), max_nfev=200):
    """Fit bounded parameters only. Weights multiply squared r, theta, phi residuals."""
    observed = np.asarray(brtp_nt, float)
    weights = np.asarray(weights, float)
    if observed.shape != np.shape(xyz_km) or not np.isfinite(observed).all():
        raise ValueError("brtp_nt must be finite and match xyz_km")
    if (weights.shape != (3,) or not np.isfinite(weights).all() or
            np.any(weights < 0) or not weights.any()):
        raise ValueError("need three nonnegative weights with at least one positive")
    dimensions = {"cuboid": {"east_km", "north_km"}, "cylinder": {"diameter_km"},
                  "segment": {"inner_km", "width_km", "start_deg", "span_deg"}}
    allowed = {"lat_deg", "lon_deg", "depth_top_km", "height_km", "me_a_m", "mn_a_m", "mu_a_m"}
    if initial.get("shape") not in dimensions or set(initial) != allowed | dimensions[initial["shape"]] | {"shape"}:
        raise ValueError("initial parameters must match the selected shape")
    names = list(bounds)
    if not names or not set(names) <= set(initial) - {"shape"}:
        raise ValueError("bounds must name one or more numeric source parameters")
    limits = np.asarray([bounds[k] for k in names], float)
    if limits.shape != (len(names), 2) or not np.isfinite(limits).all():
        raise ValueError("supply finite (lower, upper) pairs")
    lower, upper = limits.T
    for end in (lower, upper):
        extreme = {**initial, **dict(zip(names, end))}
        _frame(extreme, radius_km)
        _dimensions(extreme)

    def unpack(x):
        return {**initial, **dict(zip(names, x.tolist()))}

    def residual(x):
        predicted = predict_solid(xyz_km, unpack(x), radius_km=radius_km)
        return ((predicted - observed) * np.sqrt(weights)).ravel()

    result = least_squares(residual, [initial[k] for k in names], bounds=(lower, upper),
                           x_scale="jac", max_nfev=max_nfev)
    source = unpack(result.x)
    predicted = predict_solid(xyz_km, source, radius_km=radius_km)
    return dict(source=source, brtp_nt=predicted, success=result.success, message=result.message,
                rmse_nt=np.sqrt(np.mean((predicted-observed)**2, axis=0)))


def _cylinder_nodes(source, order):
    """Local points in m and volume weights in m³ for a cylindrical solid."""
    _, inner, outer, height, start, span = _footprint(source)

    def rule(lo, hi, n):
        nodes, weights = np.polynomial.legendre.leggauss(n)
        return (lo+hi)/2 + nodes*(hi-lo)/2, weights*(hi-lo)/2

    rules = [rule(inner, outer, order), rule(start, start+span, 3*order),
             rule(-height/2, height/2, order)]
    r, a, z = (x.ravel() for x in np.meshgrid(*(x for x, _ in rules), indexing="ij"))
    dv = r * np.prod(np.meshgrid(*(w for _, w in rules), indexing="ij"), axis=0).ravel()
    points = np.column_stack((r*np.cos(a), r*np.sin(a), z))
    return points, dv


def cylinder_gravity(xyz_km, source, density_kg_m3, *, radius_km=1737.4, order=12):
    """Downward mGal outside a cylinder or annular sector, by volume quadrature."""
    if source["shape"] not in ("cylinder", "segment") or not np.isfinite(density_kg_m3):
        raise ValueError("need a cylinder or segment and finite density contrast")
    center, frame = _frame(source, radius_km)
    if not isinstance(order, int) or not 1 <= order <= 64:
        raise ValueError("quadrature order must be between 1 and 64")
    down = -spherical_basis(xyz_km)[:, 0] @ frame.T
    stations = (np.asarray(xyz_km)-center) @ frame.T * 1000

    points, dv = _cylinder_nodes(source, order)
    gravity = np.empty(len(stations))
    for i, station in enumerate(stations):
        delta = points - station
        gravity[i] = (dv / np.linalg.norm(delta, axis=1)**3) @ (delta @ down[i])
    return 6.67430e-6 * density_kg_m3 * gravity


def harmonic_survey(magnetic, lat_deg, lon_deg, *, radius_km, shape=None, altitude_km=0., lmax=None):
    """Sample PySHTOOLS SHMagCoeffs (nT) and optional SHCoeffs surface radii (m)."""
    lat, lon = [v.ravel() for v in np.broadcast_arrays(lat_deg, lon_deg)]
    if getattr(magnetic, "units", "nT") != "nT":
        raise ValueError("supply magnetic coefficients in nT")
    radii = np.full(lat.shape, radius_km*1000.)
    if shape is not None:
        radii = np.asarray(shape.expand(lat=lat, lon=lon, lmax_calc=lmax), float)
    radii = radii + altitude_km*1000
    field = magnetic.expand(lat=lat, lon=lon, r=radii, lmax_calc=lmax)
    return spherical_to_cartesian(lat, lon, radii/1000), np.asarray(field)
