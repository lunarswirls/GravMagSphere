"""Reconstruct the synthetic dike in Figures 1 and 2 of Li & Oldenburg (1998).

The 4,000 densities are independent unknowns. The prescribed dike geometry
enters only the synthetic observations, numerical checks and diagnostics.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from gravmagpy import fit_density, gravity_kernel, predict_gravity, spherical_to_cartesian


RADIUS_M = 6_371_000.
AXIS = np.arange(0., 1001., 50.)
DEPTH = np.arange(0., 501., 50.)
EAST, NORTH = np.meshgrid(AXIS, AXIS)


def synthetic(seed):
    """Independent rectangular-prism integral for downward gravity in mGal."""
    density = np.zeros((10, 20, 20))
    signal = np.zeros_like(EAST)
    for layer in range(7):
        density[layer+1, 7:13, 11-layer:16-layer] = 1000.
        for i, j, k in np.ndindex(2, 2, 2):
            x = 550. - layer*50 + i*250 - EAST
            y = 350. + j*300 - NORTH
            z = 50. + (layer+k)*50
            r = np.sqrt(x*x+y*y+z*z)
            signal += (-1)**(i+j+k)*(x*np.log(r+y)+y*np.log(r+x)-z*np.arctan2(x*y, z*r))
    signal *= 6.67430e-11*1000*1e5
    sigma = .001+.02*abs(signal)
    observed = signal + np.random.default_rng(seed).normal(size=signal.shape)*sigma
    return density, signal.ravel(), observed.ravel(), sigma.ravel()


def sensitivities(order):
    edges = np.rad2deg((AXIS-500)/RADIUS_M)
    lon, lat = np.meshgrid(edges, edges)
    xyz = spherical_to_cartesian(lat.ravel(), lon.ravel(), RADIUS_M/1000)
    return gravity_kernel(xyz, edges, edges, DEPTH/1000, radius_km=RADIUS_M/1000,
                          quadrature_order=order)


def discrepancy_fit(kernel, observed, sigma, weighted):
    """Select the damping by matching chi-squared to the number of input stations."""
    depth = (DEPTH[:-1]+DEPTH[1:])/2
    weights = (depth[0]+16.8)/(depth+16.8) if weighted else np.ones_like(depth)
    # alpha_s = 0.0005 m^-2, alpha_x = alpha_y = alpha_z = 1, spacing = 50 m.
    smoothness = 1/(50*np.sqrt(.0005))
    lo, hi = .001, .1
    for _ in range(24):
        damping = np.sqrt(lo*hi)
        fit = fit_density(kernel, observed, sigma_mgal=sigma, weights=weights[:, None, None],
                          smoothness=smoothness, regularization=damping, tolerance=1e-8,
                          max_iterations=15000)
        if not fit['converged']:
            raise RuntimeError(f"Density fit failed to converge at damping {damping}")
        if abs(fit['chi2']/len(observed)-1) <= .002:
            return fit, damping
        if fit['chi2'] > len(observed):
            hi = damping
        else:
            lo = damping
    raise RuntimeError("Training discrepancy outside the damping search interval")


def rms(v):
    return float(np.sqrt(np.mean(v**2)))


def metrics(model, truth):
    # Exact shell volume, cell masses and depths of cell centers.
    r = RADIUS_M-DEPTH
    angles = (AXIS-500)/RADIUS_M
    volumes = -np.diff(r**3)[:, None, None]/3 * np.diff(np.sin(angles))[None, :, None] * np.diff(angles)
    mass = model*volumes
    peaks = np.flatnonzero((model == model.max()).any(axis=(1, 2)))
    return dict(mass_kg=float(mass.sum()), maximum_kg_m3=float(model.max()),
                mass_fraction_outside=float(mass[truth == 0].sum()/mass.sum()),
                peak_depth_m=float(DEPTH[peaks[0]]+25) if len(peaks) == 1 else None,
                centroid_depth_m=float(np.average(DEPTH[:-1]+25, weights=mass.sum(axis=(1, 2)))))


def repeat_predictions(g, training, directory, seed, count):
    """Repeat the alternating split, retuning both penalties for each training set."""
    rows = []
    for current in range(seed, seed+count):
        _, clean, data, sigma = synthetic(current)
        row = [current, rms((data-clean)[~training])]
        for weighted in [True, False]:
            fit, damping = discrepancy_fit(g[training], data[training], sigma[training], weighted)
            pred = predict_gravity(g[~training], fit['density_kg_m3'])
            row.extend([rms(pred-data[~training]), damping])
        rows.append(row)
    np.savetxt(directory/'noise_trials.csv', rows, fmt='%.12g', delimiter=',', comments='',
               header='seed,noise_rms_mgal,weighted_rmse_mgal,weighted_damping,uniform_rmse_mgal,uniform_damping')
    return np.asarray(rows)


def run(directory, seed=20261225, trials=1):
    if trials < 1:
        raise ValueError('trials must be positive')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    truth, clean, data, sigma = synthetic(seed)
    training = NORTH.ravel() % 100 == 0
    g = sensitivities(6)
    refined = sensitivities(8)
    results = dict(seed=seed, input=metrics(truth, truth), station_count=len(data),
                   training_count=int(training.sum()), test_count=int((~training).sum()),
                   kernel_relative_change=float(np.linalg.norm(refined-g)/np.linalg.norm(refined)),
                   spherical_vs_cartesian_rms_mgal=rms(predict_gravity(g, truth)-clean),
                   held_noise_rms_mgal=rms((data-clean)[~training]))
    models = dict(input=truth)
    columns = dict(east_m=EAST.ravel(), north_m=NORTH.ravel(), training=training, true_mgal=clean,
                   observed_mgal=data, sigma_mgal=sigma)
    for tag, mask in [('full', np.ones_like(training)), ('split', training)]:
        for weighted in [True, False]:
            name = tag + ('_weighted' if weighted else '_uniform')
            fit, damping = discrepancy_fit(g[mask], data[mask], sigma[mask], weighted)
            model = fit['density_kg_m3']
            prediction = predict_gravity(g, model)
            stats = metrics(model, truth)
            stats.update(damping=float(damping), chi2=fit['chi2'], iterations=fit['iterations'],
                         training_rmse_mgal=fit['rmse_mgal'], relative_gradient=fit['relative_gradient'],
                         refinement_rms_mgal=rms(predict_gravity(refined, model)-prediction))
            if not mask.all():
                stats['held_rmse_mgal'] = rms((prediction-data)[~mask])
            models[name] = model
            columns[name+'_mgal'] = prediction
            results[name] = stats
            print(name, stats, flush=True)
    np.savez_compressed(directory/'density.npz', **models, east_edges_m=AXIS, north_edges_m=AXIS,
                        depth_edges_m=DEPTH)
    np.savetxt(directory/'stations.csv', np.column_stack(list(columns.values())), fmt='%.12g',
               header=','.join(columns), comments='', delimiter=',')
    if trials > 1:
        draws = repeat_predictions(g, training, directory, seed, trials)
        results['trials'] = dict(count=trials, mean_held_noise_mgal=float(draws[:, 1].mean()),
                                 weighted_mean_mgal=float(draws[:, 2].mean()),
                                 uniform_mean_mgal=float(draws[:, 4].mean()),
                                 weighted_wins=int((draws[:, 2] < draws[:, 4]).sum()))
    (directory/'metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'output'/'gravity_dike')
    parser.add_argument('--seed', type=int, default=20261225)
    parser.add_argument("--trials", type=int, default=1, help="number of noise realizations")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    run(args.output, args.seed, args.trials)
