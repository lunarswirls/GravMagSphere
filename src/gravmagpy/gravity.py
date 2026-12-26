"""Downward gravity at individual stations and bounded spherical density inversion."""

import ctypes
from functools import lru_cache

import numpy as np
from scipy import sparse

from .utils import build_fortran


@lru_cache(maxsize=8)
def _backend(library):
    routine = ctypes.CDLL(str(library)).gravity_kernel
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    routine.argtypes = [ctypes.c_int]*3 + [array]*5
    routine.restype = None
    return routine


def gravity_kernel(xyz_km, latitude_edges_deg, longitude_edges_deg, depth_edges_km, *,
                   radius_km=1737.4, quadrature_order=6, library=None):
    """Return downward gravity per kg/m³ in mGal, shaped (station, depth, lat, lon).

    Stations are body-fixed Cartesian positions in km, on or above the top
    of the mesh. Supply increasing edge arrays, unwrapping longitude across
    a seam. Cell order agrees with equivalent_source_grid. The dense matrix
    needs eight bytes per station-cell pair.
    """
    xyz = np.asarray(xyz_km, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("xyz_km must be a nonempty finite (n, 3) array")
    if not np.isfinite(radius_km) or radius_km <= 0:
        raise ValueError("radius_km must be positive and finite")
    if not isinstance(quadrature_order, (int, np.integer)) or not 1 <= quadrature_order <= 128:
        raise ValueError("quadrature_order must be an integer from 1 to 128")
    edges = [np.asarray(v, dtype=float) for v in (depth_edges_km, latitude_edges_deg, longitude_edges_deg)]
    for v in edges:
        if v.ndim != 1 or v.size < 2 or not np.isfinite(v).all() or np.any(np.diff(v) <= 0):
            raise ValueError("mesh edges must be finite, increasing one-dimensional arrays")
    depth, lat, lon = edges
    if depth[0] < 0 or depth[-1] >= radius_km or np.max(abs(lat)) > 90 or np.ptp(lon) > 360:
        raise ValueError("mesh extends beyond valid depth or angular bounds")
    r = np.linalg.norm(xyz, axis=1)
    if not np.isfinite(r).all() or np.any(r < radius_km-depth[0]-1e-10):
        raise ValueError("stations must be on or above the shallowest cell top")
    x, y, z = xyz.T
    stations = np.column_stack((np.arctan2(z, np.hypot(x, y)), np.arctan2(y, x), r*1000))
    iz, iy, ix = np.indices(tuple(v.size-1 for v in edges))
    cells = np.stack((np.deg2rad(lat[iy]), np.deg2rad(lon[ix]), (radius_km-depth[iz])*1000,
                      np.deg2rad(np.diff(lat)[iy]), np.deg2rad(np.diff(lon)[ix]),
                      np.diff(depth)[iz]*1000), axis=-1)
    nodes, weights = np.polynomial.legendre.leggauss(quadrature_order)
    kernel = np.empty((len(xyz), *iz.shape))
    _backend(library or build_fortran("orbital"))(
        len(xyz), iz.size, quadrature_order, stations, cells, (nodes+1)/2, weights/2, kernel)
    if not np.isfinite(kernel).all():
        raise FloatingPointError("nonfinite gravity sensitivity")
    return kernel


def _matrix(kernel):
    g = np.asarray(kernel, dtype=float)
    if g.ndim != 4 or not g.size or not np.isfinite(g).all():
        raise ValueError("kernel must have finite shape (station, depth, latitude, longitude)")
    return g


def predict_gravity(kernel, density_kg_m3):
    """Predict downward radial gravity in mGal on the kernel's stations."""
    g = _matrix(kernel)
    density = np.broadcast_to(np.asarray(density_kg_m3, float), g.shape[1:])
    if not np.isfinite(density).all():
        raise ValueError("density must be finite")
    return g.reshape(len(g), -1) @ density.ravel()


def _penalty(shape, smoothness):
    """I + sum s_i^2 D_i.T D_i, with no wrap or external boundary cells."""
    ids = np.arange(np.prod(shape)).reshape(shape)
    result = sparse.eye(ids.size, format="csr")
    for axis, scale in enumerate(smoothness):
        if not scale or shape[axis] == 1:
            continue
        v = np.moveaxis(ids, axis, 0)
        left, right = v[:-1].ravel(), v[1:].ravel()
        i = np.concatenate((left, right))
        j = np.concatenate((right, left))
        adj = sparse.csr_matrix((np.full(i.size, scale**2), (i, j)), shape=result.shape)
        result += sparse.diags(np.asarray(adj.sum(axis=1)).ravel()) - adj
    return result


def fit_density(kernel, gravity_mgal, *, sigma_mgal=1., bounds_kg_m3=(0., np.inf),
                reference_kg_m3=0., weights=1., smoothness=0., regularization,
                initial_kg_m3=None, max_iterations=5000, tolerance=1e-7):
    """Invert downward gravity for a bounded density contrast in every cell.

    Minimize ||(G rho - d)/sigma||² + regularization² (||q||² +
    sum_i smoothness_i² ||diff_i(q)||²), q = weights * (rho - reference).
    Cell quantities broadcast to (depth, latitude, longitude). For per-layer
    weighting, use weights[:, None, None]. Smoothness is scalar or three ratios
    of smoothing length to cell spacing, in mesh order. Bounds default to a
    nonnegative contrast. Use (-np.inf, np.inf) to allow both signs.

    Returns the model, predicted minus observed residuals, fit diagnostics
    and convergence status. The stopping tolerance is relative to the initial
    projected gradient in diagonally scaled variables.
    """
    g = _matrix(kernel)
    shape = g.shape[1:]
    d = np.asarray(gravity_mgal, float)
    if d.shape != (len(g),) or not np.isfinite(d).all():
        raise ValueError("gravity_mgal must contain one finite value per station")
    sigma = np.broadcast_to(np.asarray(sigma_mgal, float), d.shape)
    if not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("sigma_mgal must be positive and finite")
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError("regularization must be finite and nonnegative")
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not np.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError("tolerance must be between zero and one")
    smooth = np.broadcast_to(np.asarray(smoothness, float), (3,))
    if np.any(smooth < 0) or not np.isfinite(smooth).all():
        raise ValueError("smoothness must be finite and nonnegative")

    def cells(value):
        return np.broadcast_to(np.asarray(value, float), shape).ravel()

    lower, upper = map(cells, bounds_kg_m3)
    if not np.all(lower <= upper) or np.any(np.isposinf(lower)) or np.any(np.isneginf(upper)):
        raise ValueError("invalid density bounds")
    ref, w = cells(reference_kg_m3), cells(weights)
    start = ref if initial_kg_m3 is None else cells(initial_kg_m3)
    if not np.isfinite(ref).all() or not np.isfinite(start).all():
        raise ValueError("initial and reference densities must be finite")
    if not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("weights must be positive and finite")

    # Work in q, then scale columns to put a unit diagonal on the Hessian.
    matrix = g.reshape(len(g), -1)
    b = (d - matrix @ ref)/sigma
    a = matrix/sigma[:, None]/w
    penalty = _penalty(shape, smooth)*regularization**2
    scale = np.sqrt(np.einsum("ij,ij->j", a, a) + penalty.diagonal())
    scale[scale == 0] = 1.
    a /= scale
    inv = sparse.diags(1./scale)
    h = (inv @ penalty @ inv).tocsr()
    # Row-sum bound on the Hessian norm without forming the dense normal matrix.
    positive = np.abs(a)
    lipschitz = np.max(positive.T @ positive.sum(axis=1) + np.asarray(abs(h).sum(axis=1)).ravel())
    if not np.isfinite(lipschitz) or lipschitz <= 0:
        raise ValueError("degenerate kernel or ill-scaled penalties")
    step = 1./lipschitz
    factor = w*scale
    lo, hi = (lower-ref)*factor, (upper-ref)*factor
    x = np.clip((start-ref)*factor, lo, hi)
    y, momentum = x, 1.
    # Accelerated projected gradient with adaptive restart at a direction reversal.
    for iteration in range(1, max_iterations+1):
        gradient = a.T @ (a @ y-b) + h @ y
        candidate = np.clip(y-step*gradient, lo, hi)
        norm = np.linalg.norm(candidate-y)
        if iteration == 1:
            first = norm
        if norm <= tolerance*first:
            x = candidate
            break
        delta = candidate-x
        if (y-candidate) @ delta > 0:
            y, momentum = candidate, 1.
        else:
            next_momentum = (1.+np.sqrt(1.+4.*momentum**2))/2.
            y = candidate + ((momentum-1.)/next_momentum)*delta
            momentum = next_momentum
        x = candidate
    density = np.clip(ref+x/factor, lower, upper)
    pred = matrix @ density
    residual = pred-d
    return dict(density_kg_m3=density.reshape(shape), predicted_mgal=pred, residual_mgal=residual,
                rmse_mgal=float(np.sqrt(np.mean(residual**2))), chi2=float(np.sum((residual/sigma)**2)),
                penalty=float(x @ (h @ x)), iterations=iteration, converged=bool(norm <= tolerance*first),
                relative_gradient=float(norm/first if first else 0.))
