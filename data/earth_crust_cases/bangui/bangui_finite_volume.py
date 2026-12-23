"""Bangui at Magsat altitude. Separate blind forward predictions from one-number fits."""
from itertools import islice
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from gravmagpy.earth_crust import EARTH_RADIUS_KM as R, dgrf, sources
from gravmagpy import build_fortran, read_input
from gravmagpy.cards import run_grid_model, write_source_input
from gravmagpy.equivalent import predict_equivalent_field
from gravmagpy.forward import predict_field
from gravmagpy.geometry import spherical_to_cartesian
from gravmagpy.ravat import spherical_basis

DEST = HERE / "output" / "finite_volume"
TARGET = -22.0  # Taylor, Bangui Anomaly (NASA NTRS 20040081281), p. 1
HEIGHT = 375.
MAG = ["mx_a_m", "my_a_m", "mz_a_m"]


def direction(inc, dec):
    """Local outward, south, east components, inclination positive down."""
    i, d = np.deg2rad([inc, dec])
    return np.array([-np.sin(i), -np.cos(i)*np.cos(d), np.cos(i)*np.sin(d)])


def delta_f(background, perturbation):
    return np.linalg.norm(background + perturbation, axis=-1) - np.linalg.norm(background, axis=-1)


def standalone_field(path, coords, nsource):
    """Re-read the exported deck with the standalone solver and sum per-cell vectors."""
    field = np.zeros((len(coords), 3))
    with TemporaryDirectory(dir=DEST) as tmp:
        output = Path(tmp) / "per_cell.txt"
        run_grid_model(path, output, radius_km=R, solver="gauss_legendre", options=(3, 3, 3, 1))
        with output.open() as stream:
            data = (line for line in stream if not line.startswith("#") and line.strip())
            for body in range(1, nsource + 1):
                rows = np.loadtxt(islice(data, len(coords)))
                np.testing.assert_equal(rows[:, 0], body)
                np.testing.assert_allclose(rows[:, 2:0:-1], coords)
                field += rows[:, 3:6]
            if next(data, None) is not None:
                raise ValueError("Unexpected additional sources in the exported model")
    return field


def circular_disc(xyz, center, order, library):
    """Integrate the curved disc with a circular boundary instead of half-degree steps.

    Use Gauss nodes in radius and cosine of angular distance, periodic azimuth
    samples, and the orbital dipole kernel to accumulate weighted dV elements.
    """
    up, south, east = spherical_basis(spherical_to_cartesian(*center, 1.)[None, :])[0]
    nodes, weights = np.polynomial.legendre.leggauss(order)
    dr, wr = np.polynomial.legendre.leggauss(4)
    half = (1 - np.cos(400/R))/2
    azimuth = np.arange(4*order) * (2*np.pi/(4*order))
    u, az, radius = np.meshgrid(1-half+half*nodes, azimuth, R-5.25+2.25*dr, indexing="ij")
    dv = (radius**2 * 1e9 * 2.25 * wr * half * weights[:, None, None] * (2*np.pi/len(azimuth)))
    exact = 4*np.pi*half*((R-3)**3-(R-7.5)**3)*1e9/3
    np.testing.assert_allclose(dv.sum(), exact, rtol=1e-11)
    u, az = u.ravel()[:, None], az.ravel()[:, None]
    unit = u*up + np.sqrt(1-u**2)*(np.cos(az)*south + np.sin(az)*east)
    moments = (direction(25, -18) @ spherical_basis(unit)) * (10*dv.ravel()[:, None])
    table = pd.DataFrame(dict(lat_deg=np.rad2deg(np.arcsin(unit[:, 2])),
                              lon_deg=np.rad2deg(np.arctan2(unit[:, 1], unit[:, 0])),
                              radius_m=radius.ravel()*1000))
    table[["mx_am2", "my_am2", "mz_am2"]] = moments
    return predict_equivalent_field(xyz, table, radius_km=R, library=library)


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    cards = read_input(HERE / "bangui_equivalent_dipoles.in")
    dipoles, cells = sources(cards)
    y0, x0, dy, dx, _, ny, nx = cards[0]["grid"]
    lon, lat = x0+dx*np.arange(int(nx)), y0+dy*np.arange(int(ny))
    x, y = np.meshgrid(lon, lat)
    coords = np.column_stack([y.ravel(), x.ravel()])
    main = dgrf(HERE, 1980.)
    library = build_fortran("orbital")

    def observers(height):
        radius = np.full(x.size, R+height)
        xyz = spherical_to_cartesian(*coords.T, radius)
        field = main.expand(lat=coords[:, 0], lon=coords[:, 1], r=radius*1000)
        return xyz, field, spherical_basis(xyz)

    def integrate(obs, blocks=cells, order=3):
        return predict_field(obs, blocks.to_dict("records"), radius_km=R,
                             quadrature_order=order, library=library)

    xyz, bg, basis = observers(HEIGHT)
    maps, rows = {}, []

    def record(label, cartesian, height=HEIGHT, main_field=bg, rotation=basis, fitted=False):
        local = np.einsum("nij,nj->ni", rotation, cartesian)
        df = delta_f(main_field, local)
        ymin, xmin = coords[df.argmin()]
        maps[label] = df.reshape(x.shape)
        rows.append(dict(case=label, fitted=fitted, altitude_km=height, minimum_nt=df.min(),
                         min_lat_deg=ymin, min_lon_deg=xmin, maximum_nt=df.max(),
                         peak_to_trough_nt=np.ptp(df), at_6N_18E_nt=df[(x.ravel()==18)&(y.ravel()==6)].item()))
        return df

    midpoint = predict_equivalent_field(xyz, dipoles, radius_km=R, library=library)
    record("midpoint", midpoint)
    field = integrate(xyz)
    record("finite_volume", field)
    checks = {}
    for q in (2, 4, 5):
        higher = integrate(xyz, order=q)
        record(f"order_{q}", higher)
        checks[f"max_vector_change_order_{q}_vs_3_nt"] = np.linalg.norm(higher-field, axis=1).max()
    checks["max_vector_change_midpoint_vs_3_nt"] = np.linalg.norm(midpoint-field, axis=1).max()
    checks["max_scalar_change_midpoint_vs_3_nt"] = np.abs(maps["midpoint"]-maps["finite_volume"]).max()
    for height in (300., 350., 400., 450.):
        obs, background, rotation = observers(height)
        record(f"height_{height:g}", integrate(obs), height, background, rotation)

    center = (4.37, 18.56)
    exact = circular_disc(xyz, center, 12, library)
    record("circular_boundary", exact)
    coarse = circular_disc(xyz, center, 8, library)
    checks["circular_convergence_nt"] = np.linalg.norm(exact-coarse, axis=1).max()
    record("circular_at_6N_18E", circular_disc(xyz, (6., 18.), 12, library))
    constant = cells.copy()
    constant[MAG] = np.tile(10*direction(25, -18) @ spherical_basis(
        spherical_to_cartesian(*center, 1.)[None, :])[0], (len(cells), 1))
    record("uniform_cartesian", integrate(xyz, constant))
    record("top_at_surface", integrate(xyz, cells.assign(depth_top_km=0.)))
    fixed_bg = np.linalg.norm(bg, axis=1)[:, None]*direction(-12, -3)
    record("fixed_background_direction", field, main_field=fixed_bg)

    # Linear response to one A/m in each local direction, with exact finite cell geometry.
    source_basis = spherical_basis(spherical_to_cartesian(cells.lat_deg, cells.lon_deg, 1.))
    responses = []
    for axis in range(3):
        unit = cells.copy()
        unit[MAG] = source_basis[:, axis, :]
        responses.append(integrate(xyz, unit))
    response = np.stack(responses, axis=-1)
    np.testing.assert_allclose(response @ (10*direction(25, -18)), field, atol=1e-6)
    record("east_declination", response @ (10*direction(25, 18)))
    # |B+b|-|B| >= Bhat dot b. Minimize that projection over every coherent 10 A/m direction.
    unit_bg = bg / np.linalg.norm(bg, axis=1)[:, None]
    sensitivity = np.einsum("ni,nij,njk->nk", unit_bg, basis, response)
    checks["lower_bound_any_shared_direction_10Apm_nt"] = -10*np.linalg.norm(sensitivity, axis=1).max()

    # Add an induced component at each cell midpoint. The 1980 main field is
    # extrapolated only 5.25 km below R. No self-demagnetizing field is included.
    b_source = main.expand(lat=dipoles.lat_deg.to_numpy(), lon=dipoles.lon_deg.to_numpy(),
                           r=dipoles.radius_m.to_numpy())
    h_source = np.einsum("ni,nij->nj", b_source, source_basis)*1e-9/(4*np.pi*1e-7)
    unit_chi = cells.copy()
    unit_chi[MAG] = h_source
    induced = integrate(xyz, unit_chi)
    local = np.einsum("nij,nj->ni", basis, field)
    local_induced = np.einsum("nij,nj->ni", basis, induced)
    record("plus_induced_chi_0.63", field + .63*induced)
    chi = brentq(lambda k: delta_f(bg, local+k*local_induced).min()-TARGET, 0., .63)
    checks["fitted_effective_susceptibility_SI"] = chi
    checks["mean_added_induced_Apm"] = chi*np.linalg.norm(h_source, axis=1).mean()
    combined = cells.copy()
    combined[MAG] += chi*h_source
    fitted_field = integrate(xyz, combined, order=5)
    induced_fit = record("fit_induction", fitted_field, fitted=True)
    np.testing.assert_allclose(induced_fit.min(), TARGET, atol=1e-5)

    scale = brentq(lambda a: delta_f(bg, a*local).min()-TARGET, 1., 3.)
    scaled = cells.copy()
    scaled[MAG] *= scale
    calibrated = integrate(xyz, scaled, order=5)
    matched = record("fit_strength", calibrated, fitted=True)
    checks["fitted_magnetization_Apm"] = 10*scale
    np.testing.assert_allclose(matched.min(), TARGET, atol=1e-5)
    # Independent one-parameter alternative. Keep all other inputs fixed.
    def thickness_residual(t):
        result = integrate(xyz, cells.assign(thickness_km=t))
        return delta_f(bg, np.einsum("nij,nj->ni", basis, result)).min()-TARGET

    thickness = brentq(thickness_residual, 4.5, 10., xtol=1e-7)
    checks["fitted_thickness_km"] = thickness
    thicker = integrate(xyz, cells.assign(thickness_km=thickness), order=5)
    alt = record("fit_thickness", thicker, fitted=True)
    np.testing.assert_allclose(alt.min(), TARGET, atol=1e-5)
    checks["max_difference_between_fits_nt"] = np.max(np.abs(matched-alt))

    # Hold the 375 km calibration fixed for a comparison with Cosmos 49 at 350 km.
    obs, background, rotation = observers(350.)
    record("strength_fit_at_350", integrate(obs, scaled), 350., background, rotation, fitted=True)
    record("induction_fit_at_350", integrate(obs, combined), 350., background, rotation, fitted=True)
    deck = write_source_input(combined.to_dict("records"), DEST / "bangui_fitted_induction.in",
                              radius_km=R, grid=(y0, x0, dy, dx, HEIGHT, ny, nx), mesh=(3, 3, 3))
    standalone = standalone_field(deck, coords, len(cells))
    standalone_df = record("fit_induction_standalone", standalone, fitted=True)
    checks["standalone_max_vector_difference_nt"] = np.linalg.norm(standalone-fitted_field, axis=1).max()
    checks["standalone_max_scalar_difference_nt"] = np.max(np.abs(standalone_df-induced_fit))
    np.testing.assert_allclose(standalone, fitted_field, rtol=0, atol=1e-5)
    np.testing.assert_allclose(standalone_df, induced_fit, rtol=0, atol=1e-5)
    np.savez_compressed(DEST / "maps.npz", lon=lon, lat=lat, **maps)
    scenarios = pd.DataFrame(rows)
    scenarios.to_csv(DEST / "scenarios.csv", index=False)
    # Taylor (2004), p. 1. Only compare predictions made without fitting to Magsat.
    blind = scenarios[scenarios.case.isin(["midpoint", "finite_volume"])].copy()
    blind["magsat_min_nt"] = TARGET
    blind["predicted_minus_magsat_nt"] = blind.minimum_nt - TARGET
    blind["magnitude_shortfall_pct"] = 100 * (1 - blind.minimum_nt.abs() / abs(TARGET))
    blind.to_csv(DEST / "magsat_check.csv", index=False)
    pd.Series(checks, name="value").to_csv(DEST / "checks.csv", index_label="metric")
    print(scenarios.round(4).to_string(index=False))
    print(pd.Series(checks).to_string())
    return maps, lon, lat


def plot(maps, lon, lat):
    from gravmagpy.earth_crust.plotting import INK, boundaries, subplot_title
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8.5))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.55, 1], width_ratios=[1, 1, .035],
                            left=.085, right=.93, bottom=.09, top=.88, wspace=.23, hspace=.36)
    fig.suptitle("Bangui magnetic anomaly at 375 km", color=INK, fontsize=17, weight="semibold", y=.975)
    models = [("finite_volume", "Remanence only", "#007877"),
              ("fit_induction", "Remanence with fitted induction", "#983e19")]
    profile = fig.add_subplot(grid[1, :2])
    for i, (name, title, color) in enumerate(models):
        ax = fig.add_subplot(grid[0, i])
        values = maps[name]
        im = ax.pcolormesh(lon, lat, values, cmap="RdBu_r", vmin=-24, vmax=24, shading="nearest")
        ax.contour(lon, lat, values, levels=[-20, -15, -10, -5, 0, 5], colors="white", linewidths=.7)
        bounds = (lon.min(), lon.max(), lat.min(), lat.max())
        boundaries(ax, bounds)
        ax.axis(bounds)
        ax.set_aspect("equal")
        ax.axvline(19, color=INK, ls=":", lw=1.1)
        j, k = np.unravel_index(values.argmin(), values.shape)
        ax.plot(lon[k], lat[j], "o", ms=5, mfc="white", mec=INK)
        ax.set(xlabel="Longitude (°E)", ylabel="Latitude (°N)")
        subplot_title(ax, title)
        profile.plot(lat, values[:, lon == 19], lw=2.3, color=color, label=title)
    fig.colorbar(im, cax=fig.add_subplot(grid[0, 2]), label="ΔF (nT)")
    profile.axhline(TARGET, color=INK, lw=1.3, ls="--", label="Magsat minimum")
    profile.set(xlim=(lat.min(), lat.max()), ylim=(-25, 9), xlabel="Latitude (°N)", ylabel="ΔF (nT)")
    subplot_title(profile, "Profiles at 19°E")
    profile.spines[["top", "right"]].set_visible(False)
    profile.grid(axis="y", alpha=.2)
    profile.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .15))
    for suffix in ("png", "pdf"):
        fig.savefig(DEST / f"bangui_comparison.{suffix}", dpi=180)


if __name__ == "__main__":
    plot(*run())
