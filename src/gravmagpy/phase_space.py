"""Position-wavenumber (Gabor) atoms parametrizing the spherical dipole grid.

The dipole moments are written as m = Phi c, where each column of Phi is an
atom: a Gaussian envelope (width sigma) times a plane wave (wavelength
lambda, orientation theta, cosine or sine phase), or a plain Gaussian, placed
on a lattice of positions, applied to one local moment component (r, theta,
phi). Atoms are unit-norm on the grid. The forward model stays the exact
spherical dipole kernel; only the parametrization of the moments is in phase
space.

Stage A (Gaussian prior per scale): coefficients have prior standard
deviation tau_lambda = tau0 * (lambda / 100 km)^beta, i.e. a constant
amplitude per scale everywhere. Stage B (sparse): a smooth-L1 penalty on
c / tau, solved by IRLS (majorize-minimize), lets amplitude concentrate
where anomalies are.

Both stages are solved in the P-sized dual: with M the data (+ optional
dipole-space penalty) normal matrix, b the right-hand side and
C = Phi diag(v) Phi^T (v the per-atom prior variances or IRLS variances),
y = (M C + I)^-1 b, m = C y and c = v * (Phi^T y). This equals the primal
solution of (Phi^T M Phi + diag(1/v)) c = Phi^T b without forming the
atom-sized system.
"""

import time

import numpy as np
import pandas as pd
import scipy.linalg

from .ravat import spherical_basis

COMPONENT_NAMES = ("r", "theta", "phi")


def tangent_coordinates(grid):
    """Local east/north coordinates (km) of the grid's dipoles about the grid centre."""
    table = grid["table"]
    lat = np.deg2rad(table.lat_deg.to_numpy())
    lon = np.deg2rad(table.lon_deg.to_numpy())
    lat0 = np.mean(lat)
    lon0 = np.angle(np.mean(np.exp(1j * lon)))
    radius = grid["radius_km"] - grid["depth_km"]
    east = radius * np.cos(lat) * np.angle(np.exp(1j * (lon - lon0)))
    north = radius * (lat - lat0)
    return east, north, np.rad2deg(lat0), np.rad2deg(lon0) % 360


def build_atoms(grid, *, wavelengths_km=(200.0, 100.0, 50.0, 30.0), orientations=4, sigma_per_wavelength=0.5,
                spacing_per_sigma=1.0, support_sigmas=3.0, min_points=3):
    """Return (Phi (P, A), atom table) for a Gabor frame on the dipole grid.

    For each wavelength: sigma = sigma_per_wavelength * wavelength, lattice
    spacing = spacing_per_sigma * sigma, envelopes truncated at
    support_sigmas * sigma. Per position: one Gaussian atom plus cosine and
    sine atoms at ``orientations`` directions in [0, 180) degrees. Each pattern
    is repeated for the three local moment components.
    """
    east, north, lat0, lon0 = tangent_coordinates(grid)
    basis = spherical_basis(grid["source_xyz_km"])  # rows r, theta, phi in planet-fixed xyz
    nsource = len(east)
    patterns, rows = [], []
    for wavelength in wavelengths_km:
        sigma = sigma_per_wavelength * wavelength
        spacing = spacing_per_sigma * sigma
        xs = np.arange(east.min(), east.max() + spacing / 2, spacing)
        ys = np.arange(north.min(), north.max() + spacing / 2, spacing)
        xs += (east.min() + east.max() - xs[0] - xs[-1]) / 2
        ys += (north.min() + north.max() - ys[0] - ys[-1]) / 2
        cx, cy = (v.ravel() for v in np.meshgrid(xs, ys))
        dx, dy = east[None, :] - cx[:, None], north[None, :] - cy[:, None]
        envelope = np.exp(-(dx**2 + dy**2) / (2 * sigma**2)) * ((dx**2 + dy**2) <= (support_sigmas * sigma) ** 2)
        k = 2 * np.pi / wavelength
        kinds = [("gaussian", 0.0, 0.0)]
        for o in range(orientations):
            angle = np.pi * o / orientations
            kinds += [("cos", angle, 0.0), ("sin", angle, -np.pi / 2)]
        for kind, angle, phase in kinds:
            if kind == "gaussian":
                pattern = envelope.copy()
            else:
                pattern = envelope * np.cos(k * (dx * np.cos(angle) + dy * np.sin(angle)) + phase)
            norm = np.linalg.norm(pattern, axis=1)
            keep = (norm > 1e-12) & (np.count_nonzero(envelope > 1e-3, axis=1) >= min_points)
            pattern = pattern[keep] / norm[keep, None]
            patterns.append(pattern)
            for x, y in zip(cx[keep], cy[keep]):
                rows.append((wavelength, sigma, kind, np.rad2deg(angle) if kind != "gaussian" else np.nan, x, y))
    pattern = np.vstack(patterns)  # (n_patterns, nsource)
    table = pd.DataFrame(rows, columns=["wavelength_km", "sigma_km", "kind", "orientation_deg", "east_km", "north_km"])
    radius = grid["radius_km"] - grid["depth_km"]
    table["lat_deg"] = lat0 + np.rad2deg(table.north_km / radius)
    table["lon_deg"] = (lon0 + np.rad2deg(table.east_km / (radius * np.cos(np.deg2rad(table.lat_deg))))) % 360
    # one column per (pattern, local moment component): m_xyz(i) = basis[i, j, :] * pattern(i)
    phi = np.empty((nsource, 3, 3 * len(pattern)))
    for j in range(3):
        phi[:, :, j::3] = basis[:, j, :][:, :, None] * pattern.T[:, None, :]
    table = table.loc[table.index.repeat(3)].reset_index(drop=True)
    table["component"] = np.tile(COMPONENT_NAMES, len(pattern))
    return phi.reshape(3 * nsource, -1), table


def scale_tau(table, tau0, beta, reference_km=100.0):
    return tau0 * (table["wavelength_km"].to_numpy() / reference_km) ** beta


def solve_dual(matrix, rhs, phi, variances, *, covariance_fn=None):
    """Minimize m'Mm - 2b'm + sum(c^2 / v) with m = Phi c; returns (m, c)."""
    covariance = (phi * variances) @ phi.T if covariance_fn is None else covariance_fn(variances)
    system = matrix @ covariance
    system[np.diag_indices_from(system)] += 1.0
    y = scipy.linalg.solve(system, rhs, check_finite=False)
    return covariance @ y, variances * (phi.T @ y)


def solve_sparse(matrix, rhs, phi, tau, strength, epsilon, *, initial, iterations=10, tolerance=1e-3,
                 covariance_fn=None):
    """Smooth-L1 on c/tau: minimize m'Mm - 2b'm + 2 s sum sqrt((c/tau)^2 + eps^2), by IRLS.

    Each step minimizes the quadratic majorizer, so the objective never increases.
    An optional covariance_fn(v) must evaluate Phi diag(v) Phi.T for the same frame.
    """
    c = np.asarray(initial, float).copy()
    history = []
    model = None
    for iteration in range(iterations):
        u = c / tau
        variances = tau**2 * np.sqrt(u**2 + epsilon**2) / strength
        updated, c = solve_dual(matrix, rhs, phi, variances, covariance_fn=covariance_fn)
        objective = float(updated @ matrix @ updated - 2 * rhs @ updated
                          + 2 * strength * np.sum(np.sqrt((c / tau) ** 2 + epsilon**2)))
        change = np.inf if model is None else np.linalg.norm(updated - model) / max(np.linalg.norm(updated), 1e-30)
        model = updated
        history.append({"iteration": iteration + 1, "objective": objective, "relative_change": float(change)})
        if change < tolerance:
            break
    return model, c, pd.DataFrame(history)


def evaluate_atoms(system, weights, phi, tau, *, sparse=None, iterations=10, dipole_penalties=False, initial=None):
    """Cross-validated held-out RMSE for a phase-space prior (stage A, or stage B if ``sparse``).

    sparse: dict(strength=..., epsilon=...). dipole_penalties keeps the
    dipole-space alpha_l2 and cross-track penalties of ``weights``.
    """
    totals = system.new_totals()
    variances = tau**2
    covariance = None
    for fold in range(system.data["n_folds"]):
        matrix, rhs = system.assemble(weights, fold)
        if dipole_penalties:
            matrix = system.with_constraints(matrix, weights) + weights["alpha_l2"] ** 2 * system.regularization
        if covariance is None:
            covariance = (phi * variances) @ phi.T  # fold independent for the Gaussian prior
        system_matrix = matrix @ covariance
        system_matrix[np.diag_indices_from(system_matrix)] += 1.0
        y = scipy.linalg.solve(system_matrix, rhs, check_finite=False)
        model, c = covariance @ y, variances * (phi.T @ y)
        if sparse:
            model, c, _ = solve_sparse(matrix, rhs, phi, tau, sparse["strength"], sparse["epsilon"], initial=c,
                                       iterations=iterations)
        system.score_fold(fold, model, totals)
    return system.summarize(totals)


def fit_phase_space(system, weights, phi, table, *, tau0_grid=None, beta_grid=(-1.0, 0.0, 1.0, 2.0),
                    strength_factors=(0.25, 1.0, 4.0), epsilon_factors=(0.05, 0.3), iterations=10,
                    dipole_penalties=False, progress=None, completed=None, sparse_only=False):
    """Stage A grid search (tau0, beta), then stage B sparse search, then refit on all data.

    sparse_only: select the best stage B candidate even when stage A scores better.
    completed: rows of evaluations already done (e.g. from a checkpoint of an interrupted run); a grid point
    with a matching row is not evaluated again and ``progress`` is not called for it.
    """
    tau0_grid = np.logspace(-2, 2, 9) if tau0_grid is None else np.asarray(tau0_grid, float)
    done = list(completed or [])

    def previous(stage, **keys):
        for row in done:
            if row.get("stage") == stage and all(np.isclose(np.nan if row.get(k) is None else float(row[k]), v)
                                                 for k, v in keys.items()):
                return row
        return None

    rows = []
    for beta in beta_grid:
        for tau0 in tau0_grid:
            row = previous("A", tau0=tau0, beta=beta)
            if row is not None:
                rows.append(row)
                continue
            started = time.perf_counter()
            tau = scale_tau(table, tau0, beta)
            metrics = evaluate_atoms(system, weights, phi, tau, dipole_penalties=dipole_penalties)
            row = dict(stage="A", tau0=float(tau0), beta=float(beta), cost_nt=metrics["vector_rmse_nt"],
                       seconds=time.perf_counter() - started, **metrics)
            rows.append(row)
            if progress:
                progress(row)
    stage_a = pd.DataFrame(rows)
    best_a = stage_a.loc[stage_a["cost_nt"].idxmin()]
    tau = scale_tau(table, best_a["tau0"], best_a["beta"])
    # scale the sparse strength and epsilon to the typical normalized amplitude of the stage-A solution
    matrix_all, rhs_all = system.assemble(weights)
    if dipole_penalties:
        matrix_all = system.with_constraints(matrix_all, weights) + weights["alpha_l2"] ** 2 * system.regularization
    _, c_a = solve_dual(matrix_all, rhs_all, phi, tau**2)
    typical = float(np.sqrt(np.mean((c_a / tau) ** 2)))
    for factor in strength_factors:
        for eps_factor in epsilon_factors:
            row = previous("B", tau0=best_a["tau0"], beta=best_a["beta"], strength_factor=factor,
                           epsilon_factor=eps_factor)
            if row is not None:
                rows.append(row)
                continue
            started = time.perf_counter()
            sparse = {"strength": factor * typical, "epsilon": eps_factor * typical}
            metrics = evaluate_atoms(system, weights, phi, tau, sparse=sparse, iterations=iterations,
                                     dipole_penalties=dipole_penalties)
            row = dict(stage="B", tau0=float(best_a["tau0"]), beta=float(best_a["beta"]), strength_factor=factor,
                       epsilon_factor=eps_factor, cost_nt=metrics["vector_rmse_nt"],
                       seconds=time.perf_counter() - started, **metrics)
            rows.append(row)
            if progress:
                progress(row)
    history = pd.DataFrame(rows)
    stage_b = history[history.stage == "B"]
    best_b = stage_b.loc[stage_b["cost_nt"].idxmin()] if len(stage_b) else None
    if sparse_only and best_b is None:
        raise ValueError("sparse_only requires a stage B candidate")
    use_sparse = best_b is not None and (sparse_only or best_b["cost_nt"] < best_a["cost_nt"])
    model, c = solve_dual(matrix_all, rhs_all, phi, tau**2)
    sparse_history = pd.DataFrame()
    if use_sparse:
        model, c, sparse_history = solve_sparse(matrix_all, rhs_all, phi, tau, best_b["strength_factor"] * typical,
                                                best_b["epsilon_factor"] * typical, initial=c, iterations=3 * iterations)
    atoms = table.copy()
    atoms["coefficient"] = c
    atoms["tau"] = tau
    return {"history": history, "best_stage_a": best_a, "best_stage_b": best_b, "used_sparse": bool(use_sparse),
            "model": model, "coefficients": c, "atoms": atoms, "typical_normalized_amplitude": typical,
            "sparse_history": sparse_history, "dipole_penalties": dipole_penalties}


def scale_energy(atoms):
    """Coefficient energy by wavelength and atom kind, and the share of atoms holding 90% of it."""
    energy = atoms.assign(energy=atoms.coefficient**2)
    summary = energy.groupby(["wavelength_km", "kind"])["energy"].sum().unstack(fill_value=0.0)
    ordered = np.sort(energy.energy.to_numpy())[::-1]
    share = float(np.searchsorted(np.cumsum(ordered) / ordered.sum(), 0.9) + 1) / len(ordered)
    return summary, share
