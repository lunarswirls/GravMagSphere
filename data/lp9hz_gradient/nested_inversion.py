"""Refit the historical drift-weighted inversion on disjoint sets of overflights."""
import time

import numpy as np
import pandas as pd
from scipy.linalg.blas import dsyrk

from gravmagpy.gradient_dipole import (
    NormalEquations, estimate_external_fields, local_dipole_kernel, predict_local,
    prepare_multialtitude_data, project_external, screen_outliers, search_weights,
)


def tag(excluded):
    return "omit_" + "".join(map(str, sorted(excluded))) if excluded else "all"


def training_data(obs, fold, excluded, drift=None):
    """Slice before any data-dependent operation, including the MAD screen."""
    keep = ~np.isin(fold, excluded)
    part = {k: v[keep] if k in ("xyz_km", "field_nt", "track_ids") else v for k, v in obs.items()}
    part["table"] = obs["table"].loc[keep].reset_index(drop=True)
    part["sigma_nt"] = np.broadcast_to(obs.get("sigma_nt", 1.), obs["field_nt"].shape)[keep]
    quality = None
    if drift is not None:
        quality = part["table"].pass_id.map(drift).to_numpy()
        if not np.isfinite(quality).all() or set(drift.index) != set(part["table"].pass_id):
            raise ValueError("Drift estimates must describe exactly the training segments")
    d = prepare_multialtitude_data(part, n_folds=2, fold_override=np.full(keep.sum(), -1),
                                   quality=quality, quality_classes=3 if drift is not None else 1)
    return d


class TrainingEquations(NormalEquations):
    """Only training rows. Pack symmetric matrices to keep several splits in memory."""

    def _add(self, store, key, rows, target):
        if not len(rows):
            return
        if key not in store:
            store[key] = [np.zeros((self.nparam, self.nparam), order="F"), np.zeros(self.nparam), 0., 0]
        entry = store[key]
        entry[0] = dsyrk(1., rows.T, beta=1., c=entry[0], overwrite_c=1)
        entry[1] += rows.T @ target
        entry[3] += len(rows)

    def pack(self):
        n = self.nparam
        if self.folds:
            raise ValueError("Training systems cannot contain held-out rows")
        self.packed = np.empty((len(self.total), n*(n+1)//2))
        for row, entry in zip(self.packed, self.total.values()):
            start = 0
            for j in range(n):
                row[start:start+j+1] = entry[0][:j+1, j]
                start += j+1
            entry[0] = None
        return self

    def assemble(self, weights):
        w = np.array(list(self.group_weights(weights).values()))
        rhs = w @ np.array([e[1] for e in self.total.values()])
        flat = w @ self.packed
        a = np.empty((self.nparam, self.nparam))
        start = 0
        for j in range(self.nparam):
            a[j, :j+1] = flat[start:start+j+1]
            a[:j, j] = flat[start:start+j]
            start += j+1
        return a, rhs

    def fit(self, weights):
        a, b = self.assemble(weights)
        return self.solve_l2(self.with_constraints(a, weights), b, weights["alpha_l2"])


def screened(d, grid):
    raw = TrainingEquations(d, grid, chunk_samples=4000).pack()
    neutral = dict(band=np.ones(raw.nbands), type=[0.1, 1.], component=np.ones(3), alpha_l2=0.01)
    vm, gm, report = screen_outliers(raw, neutral, cutoff=4.5)
    del raw
    system = TrainingEquations(d, grid, vector_mask=vm, pair_mask=gm, chunk_samples=4000).pack()
    return system, report


class Scorer:
    """Holdout rows projected only for scoring. Never screen or weight test residuals."""

    def __init__(self, d, grid, fold):
        self.parts = {}
        for diff in (False, True):
            keep = (d["evaluate_pair"] & (d["pair_fold"] == fold) if diff else
                    d["evaluate"] & (d["sample_fold"] == fold))
            ids = np.flatnonzero(keep)
            if diff:
                ids, right = d["pairs"][ids].T
                rows = (local_dipole_kernel(d["xyz_km"][right], grid["source_xyz_km"]) -
                        local_dipole_kernel(d["xyz_km"][ids], grid["source_xyz_km"]))
                y = d["difference_nt"][keep]
            else:
                kernel = local_dipole_kernel(d["xyz_km"][ids], grid["source_xyz_km"])
                rows = project_external(kernel, d, ids)
                y = project_external(d["vector_nt"][ids], d, ids)
            flights, index, counts = np.unique(d["overflight_id"][ids], return_inverse=True, return_counts=True)
            self.parts[diff] = (rows, y, flights, index, counts)

    def errors(self, model, diff=False):
        rows, y, flights, index, counts = self.parts[diff]
        r = y if model is None else y - (rows.reshape(-1, len(model)) @ model).reshape(y.shape)
        mse = np.bincount(index, weights=np.mean(r*r, axis=1)) / counts
        return pd.DataFrame(dict(overflight_id=flights, size=counts, mean=mse))


class FoldSearch:
    """Interface to the historical search with separate training systems per split."""
    component_groups = True
    data = {"holdout_band": 0}

    def __init__(self, systems, scores):
        self.systems, self.scores = systems, scores
        first = next(iter(systems.values()))
        self.nbands, self.nquality = first.nbands, first.nquality

    def evaluate(self, weights):
        mse = [self.scores[f].errors(system.fit(weights))["mean"].mean()
               for f, system in self.systems.items()]
        return {"vector_rmse_nt": float(np.sqrt(np.mean(mse)))}

    def tune(self, path, budget):
        result = search_weights(self, n_initial=budget[0], n_refine=budget[1], seed=0)
        result["history"].to_csv(path, index=False)
        return result["weights"]


class Experiment:
    def __init__(self, obs, fold, d, grid, dest, folds=range(5)):
        self.obs, self.fold, self.grid, self.dest = obs, fold, grid, dest
        self.folds = tuple(folds)
        self.scores = {f: Scorer(d, grid, f) for f in self.folds}
        self.start = time.monotonic()

    def log(self, *args):
        print(f"{time.monotonic()-self.start:.1f}s", *args, flush=True)

    def system(self, excluded, weighted):
        stem = tag(excluded)
        drift = None
        if weighted:
            drift = pd.read_csv(self.dest / f"{stem}_drift.csv", index_col="pass_id",
                                float_precision="round_trip").drift_nt_per_100s
        d = training_data(self.obs, self.fold, excluded, drift)
        if weighted:
            groups = pd.DataFrame(dict(segment=d["pass_id"], band=d["band"], quality=d["quality_class"]))
            groups.value_counts(sort=False).rename("samples").reset_index().to_csv(
                self.dest / f"{stem}_classes.csv", index=False)
        system, report = screened(d, self.grid)
        stage = "weighted" if weighted else "pilot"
        report.to_csv(self.dest / f"{stem}_{stage}_screen.csv", index=False)
        self.log(stage, stem, len(d["pass_id"]), "training observations")
        return system

    def inner(self, excluded, weighted):
        systems = {f: self.system((*excluded, f), weighted) for f in self.folds if f not in excluded}
        return FoldSearch(systems, self.scores)

    def pilot(self, excluded, budget=(16, 20)):
        stem = tag(excluded)
        weights = self.inner(excluded, False).tune(self.dest / f"{stem}_pilot.csv", budget)
        system = self.system(excluded, False)
        model = system.fit(weights)
        d = system.data
        external = estimate_external_fields(d, predict_local(d["xyz_km"], self.grid, model))
        columns = [f"db{axis}_ext_nt_per_100s" for axis in "xyz"]
        external["drift_nt_per_100s"] = np.linalg.norm(external[columns], axis=1)
        external.to_csv(self.dest / f"{stem}_drift.csv", index=False)
        self.log("drift complete", stem)
        return model

    def fit(self, excluded, frame, budget=(32, 60), iterations=10):
        """Tune gridded and localized models separately for this outer training set."""
        stem = tag(excluded)
        inner = self.inner(excluded, True)
        weights = inner.tune(self.dest / f"{stem}_weights.csv", budget)
        self.log("grid search complete", stem)
        equations = {f: s.assemble(weights) for f, s in inner.systems.items()}
        del inner
        selected = select_atoms(equations, self.scores, frame, self.dest / f"{stem}_atoms.csv",
                                iterations=iterations)
        del equations
        self.log("atom search complete", stem, selected)
        train = self.system(excluded, True)
        grid_model = train.fit(weights)
        matrix, rhs = train.assemble(weights)
        del train
        model, scale, niter = frame.fit(matrix, rhs, **selected, iterations=3*iterations)
        self.log("refit complete", stem)
        params = dict(**selected, unit=scale, iterations=niter,
                      **{k: np.asarray(v).tolist() for k, v in weights.items()})
        return grid_model, model, params


class AtomFrame:
    """Gaussian and Gabor patterns shared by all inner and outer fits."""
    def __init__(self, grid):
        from gravmagpy.phase_space import build_atoms
        from gravmagpy.ravat import spherical_basis

        self.phi, self.table = build_atoms(grid)
        self.basis = spherical_basis(grid["source_xyz_km"])
        # The same scalar pattern multiplies each of the three local basis vectors.
        self.patterns = np.einsum("icp,ic->ip", self.phi[:, ::3].reshape(len(self.basis), 3, -1),
                                  self.basis[:, 0]).copy(order="C")

    def covariance(self, variances):
        """Form Phi diag(v) Phi.T with three local blocks, then rotate back to XYZ."""
        n = len(self.basis)
        blocks = np.empty((n, 3, n))
        for j in range(3):
            blocks[:, j, :] = (self.patterns * variances[j::3]) @ self.patterns.T
        left = self.basis.transpose(0, 2, 1)[:, :, :, None] * blocks[:, None, :, :]
        return np.einsum("iajk,kjb->iakb", left, self.basis).reshape(n*3, n*3)

    def quadratic(self, a, b, tau):
        from gravmagpy.phase_space import solve_dual
        model, initial = solve_dual(a, b, self.phi, tau**2, covariance_fn=self.covariance)
        return model, initial, float(np.sqrt(np.mean((initial / tau)**2)))

    def fit(self, a, b, tau0, beta, strength_factor, iterations, initial_fit=None):
        from gravmagpy.phase_space import scale_tau, solve_sparse
        tau = scale_tau(self.table, tau0, beta)
        model, initial, unit = initial_fit if initial_fit is not None else self.quadratic(a, b, tau)
        if strength_factor == 0:
            return model, unit, 0
        model, _, history = solve_sparse(a, b, self.phi, tau, strength_factor*unit, 0.05*unit,
                                          initial=initial, iterations=iterations, covariance_fn=self.covariance)
        return model, unit, len(history)


def select_atoms(equations, scorers, frame, path, iterations=10):
    """Use each inner training set's own quadratic scale, including during IRLS."""
    from gravmagpy.phase_space import scale_tau
    history = []
    best = None
    for beta in (-1.5, -1., -0.5):
        for tau0 in (1., 3.1623, 10.):
            tau = scale_tau(frame.table, tau0, beta)
            fits = {f: frame.quadratic(a, b, tau) for f, (a, b) in equations.items()}
            cost = np.sqrt(np.mean([scorers[f].errors(fit[0])["mean"].mean() for f, fit in fits.items()]))
            history.append(dict(tau0=tau0, beta=beta, strength_factor=0., cost_nt=cost))
            if best is None or cost < best["cost_nt"]:
                best, initial = history[-1], fits
    for factor in (2., 4., 8.):
        mse = []
        for f, (a, b) in equations.items():
            model, _, _ = frame.fit(a, b, best["tau0"], best["beta"], factor, iterations, initial[f])
            mse.append(scorers[f].errors(model)["mean"].mean())
        history.append(dict(tau0=best["tau0"], beta=best["beta"], strength_factor=factor,
                            cost_nt=np.sqrt(np.mean(mse))))
    table = pd.DataFrame(history)
    table.to_csv(path, index=False)
    return table.loc[table.cost_nt.idxmin(), ["tau0", "beta", "strength_factor"]].to_dict()
