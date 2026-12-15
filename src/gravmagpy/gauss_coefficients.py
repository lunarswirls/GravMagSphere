"""Internal-field spherical-harmonic (Gauss coefficient) models: read .cof files and evaluate B = -grad V.

Convention (Schmidt semi-normalised, no Condon-Shortley phase), as in published lunar crustal models such as
Ravat et al. (2020) LP1999_L1_d450.cof and Purucker's Sequential.cof:

    V(r, theta, phi) = a sum_{n>=1} (a/r)^(n+1) sum_{m=0}^{n} (g_n^m cos m phi + h_n^m sin m phi) P_n^m(cos theta)

with a the reference radius [km], g, h in nT, theta colatitude and phi east longitude. Then

    Br     = -dV/dr                    = sum (n+1) (a/r)^(n+2) (g cos + h sin) P
    Btheta = -(1/r) dV/dtheta          = -sum (a/r)^(n+2) (g cos + h sin) dP/dtheta
    Bphi   = -(1/(r sin theta)) dV/dphi = sum (a/r)^(n+2) m (g sin - h cos) P / sin theta

Local components follow gravmagpy: r outward, theta southward, phi eastward. Body-fixed XYZ via
``gravmagpy.ravat.spherical_basis``.

The angular sums are independent of radius, so ``gauss_angular_terms`` evaluates them once per point set and
degree (the costly Legendre recursion), and ``gauss_field_from_terms`` then gives any radius, reference radius,
scale factor or degree band cheaply. ``predict_gauss_field`` wraps both for arbitrary xyz positions.
The recursion is stable to high degree away from the poles; points within ~1e-7 rad of a pole are rejected.
"""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np

from .ravat import spherical_basis

TERMS = ("radial", "theta", "phi")


def read_gauss_coefficients(path, *, nmax=None, radius_km=None):
    """Read an 'n m g h' coefficient file [nT].

    Non-numeric lines are skipped. A five-number line before the coefficients (SHTOOLS-style header, e.g.
    Ravat's '1737.4 0.0012 1738.1 450 450': radius, flattening, equatorial radius, degree, order) sets the
    reference radius; ``radius_km`` overrides it. Returns a dict with g, h (nmax+1, nmax+1) arrays [nT],
    nmax, radius_km (None if neither the file nor the caller gives one) and path.
    """
    rows, header_radius = [], None
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        try:
            values = [float(v) for v in parts]
        except ValueError:
            continue
        if len(values) == 5 and not rows and header_radius is None:
            header_radius = values[0]
        elif len(values) == 4 and values[0] == int(values[0]) and values[1] == int(values[1]):
            rows.append(values)
    if not rows:
        raise ValueError(f"{path}: no 'n m g h' coefficient lines")
    table = np.array(rows)
    degree, order = table[:, 0].astype(int), table[:, 1].astype(int)
    if np.any(degree < 0) or np.any(order < 0) or np.any(order > degree):
        raise ValueError(f"{path}: need 0 <= m <= n on every line")
    keep = degree <= (degree.max() if nmax is None else nmax)
    top = int(degree[keep].max())
    g, h = np.zeros((top + 1, top + 1)), np.zeros((top + 1, top + 1))
    g[degree[keep], order[keep]] = table[keep, 2]
    h[degree[keep], order[keep]] = table[keep, 3]
    radius = header_radius if radius_km is None else float(radius_km)
    return {"g": g, "h": h, "nmax": top, "radius_km": radius, "path": str(path)}


def schmidt_legendre(theta, nmax):
    """Yield (n, m, P_n^m(cos theta), dP_n^m/dtheta), Schmidt semi-normalised, m outer, n inner.

    theta: colatitude [rad] array. Sectoral terms by P_m^m = sqrt((2m-1)/(2m)) sin(theta) P_{m-1}^{m-1}
    (P_1^1 = sin theta), then the standard three-term recurrence in n; the derivative from
    sin(theta) dP_n^m/dtheta = n cos(theta) P_n^m - sqrt(n^2 - m^2) P_{n-1}^m.
    """
    theta = np.asarray(theta, dtype=float)
    ct, st = np.cos(theta), np.sin(theta)
    if np.any(st < 1e-7):
        raise ValueError("schmidt_legendre: points at (or within 1e-7 rad of) a pole are not supported")
    pmm = np.ones_like(theta)
    for m in range(nmax + 1):
        if m == 1:
            pmm = st.copy()
        elif m > 1:
            pmm = pmm * np.sqrt((2 * m - 1) / (2 * m)) * st
        p2, p1 = np.zeros_like(theta), pmm
        for n in range(m, nmax + 1):
            if n == m:
                p, previous = pmm, np.zeros_like(theta)
            else:
                p = ((2 * n - 1) * ct * p1 - np.sqrt((n - 1) ** 2 - m ** 2) * p2) / np.sqrt(n * n - m * m)
                previous = p1
                p2, p1 = p1, p
            yield n, m, p, (n * ct * p - np.sqrt(n * n - m * m) * previous) / st


def _angular_chunk(arguments):
    g, h, theta, phi = arguments
    nmax = g.shape[0] - 1
    radial, south, east = (np.zeros((nmax + 1, theta.size)) for _ in range(3))
    st = np.sin(theta)
    m_last = -1
    for n, m, p, dp in schmidt_legendre(theta, nmax):
        if m != m_last:
            cm, sm, m_last = np.cos(m * phi), np.sin(m * phi), m
        if n == 0:
            continue
        a = g[n, m] * cm + h[n, m] * sm
        radial[n] += (n + 1) * a * p
        south[n] -= a * dp
        if m:
            east[n] += m * (g[n, m] * sm - h[n, m] * cm) * p / st
    return radial, south, east


def gauss_angular_terms(coefficients, lat_deg, lon_deg, *, nmax=None, workers=1, chunks=None):
    """Per-degree angular sums at points (lat, lon) of any common shape (radius-independent).

    Returns a dict: 'radial', 'theta', 'phi' arrays (nmax+1, npoints), 'shape' (the points' shape), 'nmax'.
    Memory is 3 (nmax+1) npoints doubles (~0.7 GB for degree 450 on 60k points). workers > 1 splits the
    points over processes (the Legendre recursion is a Python loop over (n, m), ~1e5 steps at degree 450);
    the processes are forked where the platform allows it.
    """
    lat, lon = np.broadcast_arrays(np.asarray(lat_deg, float), np.asarray(lon_deg, float))
    top = coefficients["nmax"] if nmax is None else min(int(nmax), coefficients["nmax"])
    g, h = coefficients["g"][:top + 1, :top + 1], coefficients["h"][:top + 1, :top + 1]
    theta, phi = np.deg2rad(90.0 - lat.ravel()), np.deg2rad(lon.ravel())
    workers = max(1, int(workers))
    pieces = np.array_split(np.arange(theta.size), chunks or (1 if workers == 1 else 4 * workers))
    pieces = [p for p in pieces if p.size]
    tasks = [(g, h, theta[p], phi[p]) for p in pieces]
    if workers == 1:
        results = [_angular_chunk(t) for t in tasks]
    else:
        # fork where available: spawn would re-import __main__, which breaks unguarded scripts and stdin/notebook use
        context = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else None
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            results = list(pool.map(_angular_chunk, tasks))
    terms = {name: np.concatenate([r[i] for r in results], axis=1) for i, name in enumerate(TERMS)}
    return terms | {"shape": lat.shape, "nmax": top}


def gauss_field_from_terms(terms, radius_km, *, reference_radius_km, factor=1.0, nmin=1, nmax=None, weights=None):
    """(..., 3) local (Br, Btheta, Bphi) [nT] at radius_km (scalar or array of the terms' shape).

    Degrees nmin..nmax (default all in terms) at reference radius a, multiplied by factor. weights: optional degree
    taper w_n (array indexed by degree, length > nmax), i.e. coefficients g_nm, h_nm -> w_n g_nm, w_n h_nm.
    """
    top = terms["nmax"] if nmax is None else min(int(nmax), terms["nmax"])
    if not 1 <= nmin <= top:
        raise ValueError(f"need 1 <= nmin <= nmax ({top})")
    radius = np.broadcast_to(np.asarray(radius_km, float), terms["shape"]).ravel()
    if np.any(radius <= 0):
        raise ValueError("radius_km must be positive")
    degrees = np.arange(nmin, top + 1)[:, None]
    continuation = (reference_radius_km / radius[None, :]) ** (degrees + 2)
    if weights is not None:
        weights = np.asarray(weights, float)
        if weights.ndim != 1 or len(weights) <= top:
            raise ValueError(f"weights must be a 1-D array indexed by degree with length > {top}")
        continuation = continuation * weights[nmin:top + 1, None]
    field = np.stack([(continuation * terms[name][nmin:top + 1]).sum(0) for name in TERMS], axis=-1)
    return factor * field.reshape(tuple(terms["shape"]) + (3,))


def predict_gauss_field(xyz_km, coefficients, *, reference_radius_km=None, nmax=None, nmin=1, factor=1.0,
                        weights=None, workers=1, batch=20000):
    """Field of a Gauss-coefficient model at planet-fixed positions (n, 3) [km].

    Same output as predict_dipole_grid_field: 'xyz_nt' (body-fixed), 'rtp_nt' (r, theta south, phi east),
    'total_nt'. reference_radius_km defaults to the file header radius; weights is an optional degree taper
    (see gauss_field_from_terms).
    """
    xyz = np.asarray(xyz_km, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("xyz_km must be finite nonempty (n, 3) positions in km")
    a = coefficients.get("radius_km") if reference_radius_km is None else reference_radius_km
    if a is None:
        raise ValueError("no reference radius: pass reference_radius_km (the file has no header radius)")
    radius = np.linalg.norm(xyz, axis=1)
    lat = np.rad2deg(np.arcsin(xyz[:, 2] / radius))
    lon = np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0]))
    local = np.empty_like(xyz)
    for start in range(0, len(xyz), batch):
        sl = slice(start, start + batch)
        terms = gauss_angular_terms(coefficients, lat[sl], lon[sl], nmax=nmax, workers=workers)
        local[sl] = gauss_field_from_terms(terms, radius[sl], reference_radius_km=a, factor=factor, nmin=nmin,
                                           weights=weights)
    field = np.einsum("nci,nc->ni", spherical_basis(xyz), local)
    return {"xyz_nt": field, "rtp_nt": local, "total_nt": np.linalg.norm(field, axis=1)}


def gauss_potential(xyz_km, coefficients, *, reference_radius_km=None, nmax=None):
    """Scalar potential V [nT km] at positions (n, 3) [km] (for checks; B = -grad V)."""
    xyz = np.asarray(xyz_km, float)
    a = coefficients.get("radius_km") if reference_radius_km is None else reference_radius_km
    if a is None:
        raise ValueError("no reference radius: pass reference_radius_km")
    top = coefficients["nmax"] if nmax is None else min(int(nmax), coefficients["nmax"])
    g, h = coefficients["g"], coefficients["h"]
    radius = np.linalg.norm(xyz, axis=1)
    theta, phi = np.arccos(xyz[:, 2] / radius), np.arctan2(xyz[:, 1], xyz[:, 0])
    potential = np.zeros(len(xyz))
    for n, m, p, _ in schmidt_legendre(theta, top):
        if n:
            potential += a * (a / radius) ** (n + 1) * (g[n, m] * np.cos(m * phi) + h[n, m] * np.sin(m * phi)) * p
    return potential


MU0_4PI_NT_KM3 = 1e-7   # mu0 / (4 pi) for moments in A m^2, distances in km and B in nT


def dipole_gauss_coefficients(source_xyz_km, moments_am2, nmax, *, radius_km=1737.4):
    """Exact Gauss coefficients [nT] of point dipoles (planet-fixed positions [km], moments [A m^2]).

    With 1/|r - r0| = sum_n (1/a) (a/r)^(n+1) sum_m [C_nm(r0) cos m phi + S_nm(r0) sin m phi] P_n^m(cos theta),
    C_nm + i S_nm = (r0/a)^n P_n^m(cos theta0) e^(i m phi0) (Schmidt addition theorem), the dipole potential
    V = mu0/(4 pi) m . grad_r0 (1/|r - r0|) gives g_nm = mu0/(4 pi) m . grad C_nm / a^2, h_nm likewise with S_nm,
    with the gradient of the solid harmonic taken analytically in the source's local (r, theta, phi) frame.

    The expansion describes the field for r > max |r0| (outside the shallowest source). Truncated
    at degree nmax it is the dipole field at the resolution of a degree-nmax model; close above shallow sources
    it converges slowly (term ratio ~ (|r0|/r)^n), so the truncated field there is band-limited, not the full field.
    Returns the same dict as read_gauss_coefficients (g, h, nmax, radius_km).
    """
    sources = np.asarray(source_xyz_km, float)
    moments = np.asarray(moments_am2, float)
    if sources.ndim != 2 or sources.shape[1] != 3 or moments.shape != sources.shape:
        raise ValueError("need (n, 3) source positions [km] and (n, 3) moments [A m^2]")
    a = float(radius_km)
    r0 = np.linalg.norm(sources, axis=1)
    theta = np.arccos(sources[:, 2] / r0)
    phi = np.arctan2(sources[:, 1], sources[:, 0])
    m_r, m_t, m_p = np.einsum("nci,ni->cn", spherical_basis(sources), moments)    # local r, theta (south), phi (east)
    rho = r0 / a
    st = np.sin(theta)
    g, h = np.zeros((nmax + 1, nmax + 1)), np.zeros((nmax + 1, nmax + 1))
    scale = MU0_4PI_NT_KM3 / a ** 3
    m_last = -1
    for n, m, p, dp in schmidt_legendre(theta, nmax):
        if n == 0:
            continue
        if m != m_last:
            cm, sm, m_last = np.cos(m * phi), np.sin(m * phi), m
        radial = rho ** (n - 1)
        # a grad[(r0/a)^n P cos m phi0] = (r0/a)^(n-1) [n P cos, dP/dtheta cos, -m P sin / sin(theta)] in (r, theta, phi)
        g[n, m] = scale * (radial * (n * p * cm * m_r + dp * cm * m_t - m * p * sm / st * m_p)).sum()
        h[n, m] = scale * (radial * (n * p * sm * m_r + dp * sm * m_t + m * p * cm / st * m_p)).sum()
    return {"g": g, "h": h, "nmax": int(nmax), "radius_km": a, "path": None}
