# Lunar Prospector regional inversions

## Manuscript validation

Run the Reiner Gamma analysis from the repository root with the usual Python environment and gfortran.

```sh
python diagnostics/run.py --run lunar
```

[validate_passes.py](validate_passes.py) assigns complete overflights to folds. [nested_inversion.py](nested_inversion.py) fits the 10 km model from [run_full.py](run_full.py) with new screening, drift estimation and parameter searches inside the training splits. [plot_pass_validation.py](plot_pass_validation.py) checks the scored overflights and plots the separate fits to all data. The only required observations are the wake-only `dataset_9hz.csv` and matching JSON under `output/reiner_gamma_crosstrack/`. Neither the historical solution nor its drift or weight files are inputs.

The full calculation took about 76 minutes on a 64 GiB system. Runtime depends on the BLAS implementation, available memory and processor. To continue a matching interrupted run from completed splits, use

```sh
python data/lp9hz_gradient/validate_passes.py --resume
python data/lp9hz_gradient/plot_pass_validation.py
```

### Validation design

1. Retain the original `pass_id` for detrending and differencing within continuous segments. A gap longer than 60 s ends a segment. A gap longer than one hour starts a new overflight. At Reiner Gamma, gaps within overflights range from 63 to 149 s and gaps between overflights start at 6,393 s. Check this separation before applying the rule elsewhere.
2. Of 218 overflights, 49 have at least 30 samples and at least half their samples below 25 km. Assign them cyclically to five folds by median low-altitude longitude. Keep all other overflights in training. Each outer test excludes every sample and difference on the corresponding overflights at all altitudes. The four remaining folds provide inner validation. Drift does not enter the split.
3. For each distinct training set, use 1,459 dipoles at 5 km depth and nominal 10 km spacing. Project out a constant and linear Cartesian trend per segment. Form local vector differences over 5 ± 0.3 s. Use nominal variances of 1 and 2 nT² for vector and difference components. At both the preliminary and weighted stages, fit the neutral grid model on training rows only. Within each altitude band, component and observable, reject training residuals more than 4.5 scaled median absolute deviations from the median. Repeat the external field projection with the retained rows.
4. Tune the preliminary grid within the available training folds using a neutral candidate, 16 Latin hypercube trials and up to 20 bounded Nelder–Mead evaluations. Estimate the magnitude of the fitted background slope for each training segment. Split these slopes into sample-weighted thirds within each altitude band (edges 0, 25, 60, 100, 250 km). A difference takes the larger class of its endpoints. Each inner training set has its own preliminary search, drift estimates, cutoffs and masks. Reuse preliminary results only for identical sets of excluded folds.
5. Search weighted grid models using a neutral candidate, 32 Latin hypercube trials and up to 60 refinement evaluations. Optimize the relative weights of bands, components, vectors versus differences, and drift classes, and the surface radial power and east-west penalties. Divide each group weight by its retained training row count. The objective averages detrended vector component MSE within overflights, then over overflights within folds, then over folds.
6. Transfer the selected data weights to the localized Gaussian and Gabor basis (27,324 coefficients, wavelengths 30, 50, 100 and 200 km). Select the quadratic prior over tau0 = 1, 3.1623, 10 and beta = −1.5, −1, −0.5. Compute the RMS normalized coefficient amplitude u separately from each training fit. Compare the best quadratic fit with sparse penalties of 2u, 4u and 8u, smoothing 0.05u. Allow ten reweightings for selection and thirty for refitting. A zero strength in the output denotes a selected quadratic solution.
7. Score all withheld vectors below 25 km after fitting a constant and a linear trend to each segment's residuals. Score undetrended differences with both endpoints below 25 km. Use no screening or drift weighting in the scores. The controls are the detrended observations and a zero difference prediction. Report the square root of the mean of the per-overflight MSEs (`equal_pass`) and the same statistic weighted by sample count (`pooled`).
8. Separately repeat selection with all five folds, then fit every overflight for mapping and altitude profiles. The [nominal Lunar Vertex target](https://doi.org/10.53480/dme4-z828) is at 7.585°N, 301.275°E. Evaluate the field along a radius at 0.1 km intervals above the 1,737.4 km sphere. The profiles are extrapolations below 17.28 km.

### Outputs

The new results are in `output/nested_weighted/`. Compare with the [saved scores](results/nested_weighted/summary.csv). The previous 15 km validation remains in `output/nested/` and the original exploratory run remains in `output/reiner_gamma_full/`.

* `summary.csv` and `reiner_gamma_inversion.pdf` contain the validation summary and figure. The regional subdirectory contains `inputs.json`, `split.csv`, `errors.csv`, `parameters.csv`, `all_pass_moments.npz` (Cartesian moments in A m² and source coordinates in km), `map.npz` and `target_profile.csv` (radial, southward and eastward components and magnitude in nT).
* In `search/`, the digits after `omit_` are the excluded fold IDs. The prefix `all` denotes the fit to all overflights. The files record training screens, preliminary searches, drift estimates, class assignments, grid and localized prior searches, and refit moments. Checkpoints use solver units of 10¹² A m². Only single-omission checkpoints contribute to reported test scores.

## Historical Reiner Gamma experiments

The earlier `run_full.py` and `plot_lunar_inversions.py` results below characterize exploratory models. The historical 0.803 nT error on 11 segments and the new 0.971 nT error on 49 overflights use different holdouts and scoring rules. The preliminary drift fit used measurements from the full region before splitting passes. References to untouched tests in that experiment mean exclusion from the final fit only. Use the nested results above for predictive claims.

The [Reiner Gamma solution](run_full.py) uses 224 Lunar Prospector wake passes.
At 18.7 km altitude, the [field maps](replot_maps_combined.py) show a peak of
44.8 nT over the main swirl and a secondary maximum of 20.6 nT to the northeast
after Gaussian smoothing of each field component (σ = 3 km).

This folder holds the workflow and experiments behind a regional crustal field
model of Reiner Gamma. The model is built from the pseudocalibrated native
9 Hz Lunar Prospector magnetometer (LPMAG) archive, at every orbital altitude
over the whole mission. It is a Ravat et al. (2020)-style along-track gradient
inversion, extended step by step:

1. per-pass IMF modelling
2. a cross-track constraint
3. a sparse position-wavenumber (Gabor atom) source parametrization
4. quality weighting of disturbed passes

Each step was judged by cross-validated and untouched-test RMSE against the
lowest-altitude field.

Method details are in [`docs/lp9hz_gradient.md`](../../docs/lp9hz_gradient.md);
the library code is in `src/gravmagpy/lp9hz.py`, `gradient_dipole.py` and
`phase_space.py`. All outputs are under `output/`.

**Adopted model: the full end-to-end run** (`run_full.py`, one command,
nightside/wake passes only; output `output/reiner_gamma_full/`, §8.8).

* **Model:** sparse phase-space atoms. Every weight, including the drift-class
  weights, is searched within the run.
* **Test RMSE on its 11 untouched low-altitude passes:** 0.803 nT
  (Br 0.469 / Bθ 1.028 / Bφ 0.811), against 0.827 for dipoles on the same
  passes.
  * quiet passes: 0.741 nT
  * the one flagged disturbed pass: 1.177 nT
* **Striping:** essentially none (background index 1.08 / 1.01 / 1.03 at
  18.7 km).
* **Delivered maps:** refitted with all 224 passes.

---

## Contents

1. [Data](#1-data)
2. [Model and evaluation framework](#2-model-and-evaluation-framework)
3. [External field: the per-pass IMF](#3-external-field-the-per-pass-imf)
4. [Cross-track constraint](#4-cross-track-constraint)
5. [Spectral check and phase-space atoms](#5-spectral-check-and-phase-space-atoms)
6. [Untouched test set and refinement of the cross-track method](#6-untouched-test-set-and-refinement-of-the-cross-track-method)
7. [Diagnosing the remaining Bθ error](#7-diagnosing-the-remaining-bθ-error)
8. [Disturbed passes: weighting, exclusion, flagging](#8-disturbed-passes-weighting-exclusion-flagging)
9. [Field strength at Reiner Gamma and comparison with Ravat et al. 2020](#9-field-strength-at-reiner-gamma-and-comparison-with-ravat-et-al-2020)
10. [Choice of model and justification](#10-choice-of-model-and-justification)
11. [Limitations and open questions](#11-limitations-and-open-questions)
12. [Scripts and outputs](#12-scripts-and-outputs)

All RMSE values are in nT, scored on the lowest altitude band (below 25 km,
median about 18.7 km). "CV" is 5-fold cross-validation over whole held-out
passes, "test" is the untouched test set (§6).

---

## 1. Data

### 1.1 Sources

| Data | Location | Use |
|---|---|---|
| LP MAG pseudocalibrated native 9 Hz (`lp_pcal_mag-9hz`, 566 daily CDF/PDS4 products, 1998-01-16 to 1999-07-29) | `/Volumes/T9/moon/lp_mager_pseudocal/data/mag_9hz_pcal` | magnetic field (despun spacecraft frame, SCD) |
| PDS3 LP orbit-average attitude (spin axis), cumulative monthly tables | `~/Projects/moon/LP_mag/sc_info/attitude/DATA/ATTITUDE` | SCD → SEL rotation |
| SPICE: `lp_ask_*.bsp`, `de440s.bsp`, `naif0012.tls` (moonbroom); `pck00010.tpc` (this repo) | `~/Documents/code/moonbroom/spice_kernels`, `data/spice_kernels` | positions (IAU_MOON), Sun direction |
| PDS 5 s calibrated LP MAG (SEL + positions) | `~/Projects/moon/LP_mag/calibrated/data-lunarcrds` | validation only |
| ACE Level 2 MAG/SWEPAM 64 s merged | fetched from the ACE Science Center into `output/ace_magswe_64s/` | IMF comparison (NASA CDAWeb was unreachable) |
| Ravat et al. (2020) surface field GeoTIFFs | `/Volumes/T9/moon/Magnetic_model_surface_Ravat_2020` | comparison |

### 1.2 Processing (`lp9hz.build_regional_9hz_dataset`, about 10 s for the whole mission)

1. **Quality.** Keep samples with `calibration_valid == 1` and no
   `quality_flags` bit set except 18 (sun pulse estimated, about 40% of
   samples) and 23 (leap second).
2. **Spin filter.** A centred boxcar over one local spin period (about 5 s,
   45 samples), evaluated every 1 s. *Why:* it cancels spin-synchronous offset
   residuals and harmonics. The pseudocalibration is validated only against
   5 s averages, so faster fluctuations are not trusted. Sampling at 1 s rather
   than 5 s avoids aliasing the boxcar's passband, which still passes 64% at
   the 0.1 Hz Nyquist of 5 s sampling. Consecutive samples overlap 80%.
3. **Within-spin statistics.** Each sample also stores its within-window RMS
   (`brms_nt`) and the RMS about a straight line in time
   (`brms_detrended_nt`, §8.1).
4. **Rotation SCD → SEL.** Spin axis (orbit-average attitude, held up to 48 h)
   plus the Moon→Sun direction give SCD → ECLIPJ2000, followed by
   ECLIPJ2000 → IAU_MOON (the archive SEL convention). Positions are LP (-25)
   in IAU_MOON from SPICE.
5. **Selection.** Keep samples in the region 296–308°E, 1–14°N, at 0–250 km
   altitude, in the nightside cone: solar zenith angle ≥ 105° from the Moon
   centre and downstream of the 4°-aberrated anti-sun axis. *Why:* dayside data carry solar-wind compression of the
   crustal field and strong plasma fields.

### 1.3 Validation of the processing

The same boxcar was evaluated at the 5 s product's times and compared with
the archived SEL field.

| Day | median \|ΔB\| | per-component RMSE | position difference (median / p95) |
|---|---|---|---|
| 1998-06-01 (100 km) | 0.15 nT | 0.19 / 0.19 / 0.18 | 2.8 / 6.5 km |
| 1999-03-01 (30 km) | 0.11 nT | 0.25 / 0.26 / 0.22 | 2.9 / 6.2 km |
| 1999-06-15 (30 km) | 0.21 nT | 0.34 / 0.29 / 0.27 | 2.9 / 6.9 km |

* **Attitude frame.** The attitude labels contradict themselves on ecliptic
  vs equatorial angles. ECLIPJ2000 is correct: treating the angles as J2000
  gives errors of 1.7–3.7 nT.
* **Positions.** The position differences come from two different orbit
  solutions (SPICE lp_ask vs the archive), not from a time-tag offset. The
  median radial difference is about 0, so altitudes are consistent.

### 1.4 The regional dataset

**58,473 samples on 224 nightside passes, 17–117 km altitude**, 56,946
along-track 5 s differences.

| altitude | period | samples |
|---|---|---|
| 17–25 km | Jan–Apr 1999 | about 12k |
| 30–40 km | May–Jul 1999 | about 10k |
| 80–100 km | 1998 primary mission | about 14k |
| 100–120 km | 1998 primary mission | about 22k |

Each nightside visit gives about 14 consecutive passes, one visit per month.

---

## 2. Model and evaluation framework

### Sources

* **Base model:** vector dipoles on a sphere of radius R − 5 km, in latitude
  rows 10 km apart, over the data region: **1,459 dipoles, 4,377 parameters**.
* **Phase-space variant (§5):** the dipole moments are parametrized by Gabor
  atoms instead of being free.
* **Forward model:** always the exact spherical dipole kernel (new Fortran
  `dipole_kernel`).

### Data rows

In local r/θ/φ components:

* **gradient:** a sample minus the sample 5 s earlier on the same pass
  (Ravat §3.1);
* **vector:** the spin-averaged field itself.

Rows are grouped by altitude band (0–25 / 25–60 / 60–100 / 100–250 km) × data
type × component (× quality class, §8). Each group has its own stored normal
matrix. *Why:* any weighting scheme is then a weighted sum of stored matrices,
so hundreds of weightings can be scored cheaply.

### Regularization

* L2 on surface Br power (α_l2).
* Optional cross-track penalty (§4).
* Optional residual smooth-L1 stage (Ravat's L2resL1). It never helped
  because the searched α_l2 is so small that the L2 baseline leaves nothing
  for it.

### Cost and validation

**Cost: RMSE against the lowest-altitude field componentwise.**

* **Folds:** cross-validation holds out *whole passes* in the lowest band,
  every sample of a held-out pass, at every altitude, leaves training. *Why:*
  otherwise a pass's own external field leaks in through its other samples.
* **Weight search:** a Latin hypercube plus Nelder–Mead over band, data-type,
  component and damping weights.
* **Untouched test set (from §6 on):** 20% of the lowest-band passes, never
  trained on or searched, scored once per finalist. *Why:* after hundreds of
  CV evaluations on the same folds, CV numbers carry selection bias.

---

## 3. External field: the per-pass IMF

**Motivation.** The first run (no external model,
`output/reiner_gamma/`) gave a CV vector RMSE of **6.01 nT, against 6.13 for
predicting zero**. The held-out passes carried constant offsets of 3–5 nT per
pass, and the observed RMS stayed at 3–5 nT even at 100 km.

**Model.** A spatially uniform SEL field per pass, plus a linear drift in time
(`external_field="linear"`, the default). It is projected out of each pass's
vector rows, which equals fitting it jointly with the dipoles (tested), and
removed from held-out residuals before scoring.

| run | CV (Br / Bθ / Bφ / total) | crustal variance explained on held-out passes |
|---|---|---|
| no external model | 6.72 / 4.63 / 6.46 / **6.01** | 48% (after pass-mean removal) |
| uniform field per pass | 1.48 / 1.54 / 2.10 / **1.73** | about 70% |
| uniform + linear drift | 1.37 / 1.29 / 1.79 / **1.50** | about 75% |

The uniform and drift scores are not strictly comparable: the drift model
also removes a per-pass trend from the scored passes.

**Validation against ACE** (`compare_ace.py`). ACE was propagated
ballistically to the Moon (median delay 57 min). For 218 of
224 passes, all in solar-wind geometry:

| | r | slope LP/ACE | RMS difference |
|---|---|---|---|
| Bx GSE | 0.94 | 1.04 | 1.6 nT |
| By GSE | 0.95 | 1.04 | 1.4 nT |
| Bz GSE | 0.77 | 0.91 | 2.5 nT |
| \|B\| | 0.89 | 1.02 | 1.5 nT |

* The median angle between the vectors is 14°, and the median |B| ratio is
  1.08.
* **The offsets are the IMF.** Disagreement grows with ACE's within-pass
  variability and toward low altitude (|B| ratio 1.13 below 25 km).

**Implications.**

* Modelling the IMF is the single largest improvement in the project.
* Even after it, the weight search keeps the absolute vectors at 0.003–0.012
  of the gradient weight. The along-track differences are the cleaner data,
  as Ravat et al. concluded.

---

## 4. Cross-track constraint

**Motivation.** North-south tracks leave east-west structure weakly
constrained, which shows up as stripes. Data-based cross-track differences were
rejected: adjacent orbits are about 30 km apart (more than the 18 km lowest
altitude), and each pass carries a different IMF.

**Model.** An east-west roughness penalty on the modelled surface field
(all three components, first differences between neighbours in each grid
row), with its strength searched by CV. Held-out passes lie *between*
training tracks, so CV rewards exactly what the penalty provides.

**Striping index** (`striping_index`). The east-west/north-south RMS gradient
of a 30 km high-passed map, normalized by its value for an isotropic potential
field (1 for Br, 1/√3 for Bθ, √3 for Bφ). A value of 1 means isotropic, and
the index reads 1.01 / 1.04 / 1.00 on a synthetic isotropic field.
"Background" uses only pixels below the median |B|, where stripes are visible.

| run | CV | background striping at 18.7 km (Br / Bθ / Bφ) |
|---|---|---|
| no IMF model | 6.01 | 3.76 / 1.27 / 3.56 |
| IMF + drift | 1.50 | 3.19 / 1.60 / 2.60 |
| **IMF + drift + cross-track** | **0.95** (Br 0.54) | **1.64 / 1.28 / 1.39** |

**Implication.** A 37% lower CV error and visibly cleaner maps. This became
the reference dipole model (`output/reiner_gamma_crosstrack/`).

---

## 5. Spectral check and phase-space atoms

### 5.1 Spectral check (`spectral_check.py`)

**Hypothesis to test:** crustal anomalies have constant amplitude in
wavenumber space. The test uses along-track spectra (about 100 km windows) of
the IMF-removed low passes, inside the anomaly box (299.5–305.5°E, 5–12°N)
vs the background.

| anomaly / background power | 100–50 km | 50–25 km | 25–16 km |
|---|---|---|---|
| 18 km, all components | 81 | 35 | 5.6 |
| 18 km, Br | 219 | 117 | 72 |
| 35 km, all components | 4.2 | 3.8 | 1.7 |
| 90–115 km, all components | 0.67 | 0.64 | 0.58 |

* **Not stationary.** Both the amplitude and the spectral shape differ between
  anomaly and background, so a single global spectral prior is wrong.
* **Noise floor.** The 35 km passes (May–Jul 1999) have a higher
  short-wavelength noise floor than the 18 km passes. At 90–115 km, crustal
  signal is below the noise.
* **Resolution floor.** Spin-filter nulls at k ≈ 0.75 and 1.55 rad/km set a
  floor around λ ≈ 16 km.

### 5.2 Phase-space atoms (`gravmagpy.phase_space`, `run_phase_space.py`)

**Atoms.** The dipole moments are written as m = Φc. Each column of Φ is a
unit-norm Gabor atom:

* a Gaussian envelope with σ = λ/2, times a plane wave
* λ ∈ {200, 100, 50, 30} km, 4 orientations, cos and sin phases, plus one
  plain Gaussian per position
* on a lattice spaced σ
* applied per local moment component

That gives **27,324 atoms**.

**Priors.**

* **Stage A:** a Gaussian prior per scale, τ_λ = τ0 (λ/100 km)^β. This is the
  constant-amplitude-per-scale hypothesis.
* **Stage B:** a sparse smooth-L1 penalty on c/τ (IRLS), which lets amplitude
  concentrate where the anomalies are.

**Solve.** Both stages are solved in the P-sized dual without forming the
atom system (tested against the primal).

**First result**, on the same 5 folds as the cross-track model:

| model | CV (Br / Bθ / Bφ / total) | background striping at 18.7 km |
|---|---|---|
| cross-track dipoles | 0.543 / 1.183 / 1.007 / 0.950 | 1.64 / 1.28 / 1.39 |
| atoms, stage A (β = −1) | 0.560 / 1.186 / 1.016 / 0.958 | — |
| **atoms, stage B (sparse)** | **0.513** / 1.180 / 1.008 / **0.944** | **1.40 / 1.24 / 1.16** |

* **Constant amplitude everywhere only ties the dipoles,** consistent with
  the spectral check.
* **Sparsity is what wins.** 90% of the coefficient energy sits in about 0.08%
  of the atoms (about 25 atoms), on the Reiner Gamma core and the
  north-eastern tail.

---

## 6. Untouched test set and refinement of the cross-track method

The weight searches had by now evaluated about 200 weightings on the same
folds, so a test set was introduced: 20% of the lowest-band passes
(11 passes).

The cross-track method was refined against it (`refine_crosstrack.py`).
Each variant searched α_l2 and α_crosstrack with data weights fixed.

| variant | CV | test | background stripes | parameters |
|---|---|---|---|---|
| reference (gradient penalty at the surface) | 0.830 | 1.390 | 1.53 / 1.37 / 1.27 | 4377 |
| gradient penalty at 10 km | 0.834 | 1.390 | 1.54 / 1.32 / 1.35 | 4377 |
| gradient penalty at 20 km | 0.953 | 1.506 | 2.12 / 1.22 / 2.02 | 4377 |
| curvature penalty at the surface | 0.835 | 1.393 | 1.56 / 1.38 / 1.29 | 4377 |
| curvature penalty at 10 km | 0.832 | 1.388 | 1.42 / 1.22 / 1.32 | 4377 |
| curvature penalty at 20 km | 0.912 | 1.450 | 1.78 / 1.13 / 1.78 | 4377 |
| grid 12.5 km, 5 km deep | 0.827 | 1.388 | 1.57 / 1.36 / 1.30 | 2796 |
| grid 10 km, 10 km deep | 0.833 | 1.393 | 1.61 / 1.40 / 1.30 | 4362 |
| grid 8.5 km, 5 km deep | 0.846 | 1.394 | 1.60 / 1.42 / 1.26 | 6024 |
| full re-search, 12.5 km grid | 0.825 | 1.389 | — | 2796 |
| **sparse atoms (re-selected on this split)** | **0.815** | **1.382** | **1.06 / 1.21 / 0.83** | 27,324 atoms |

**Implications.**

* **The cross-track method has plateaued.** Variants agree within 0.5% on the
  test set, the 12.5 km grid gives the same accuracy with a third fewer
  parameters.
* **The atoms are marginally better** (Br 0.464 vs 0.487) and, at ×4
  sparsity, essentially stripe-free.
* **Bθ dominates every model's test error identically (1.78 nT),** which
  motivated §7.

---

## 7. Diagnosing the remaining Bθ error

### 7.1 Spline external fields (`compare_external.py`): negative result

**Hypothesis:** the Bθ error is external variation faster than a linear
drift.

**Test:** per-pass cubic B-splines in time, on Bθ only or on all components,
with 60 or 120 s knots. They are projected out of both vector and gradient
rows. Every model is scored with the *same* constant + drift removal, plus raw
gradients, because a more flexible removal lowers its own score by itself.

| external model | CV | test (Br / Bθ / Bφ) | test gradients | self-scored Bθ |
|---|---|---|---|---|
| linear drift | **0.825** | **1.389** (0.486 / 1.781 / 1.541) | **0.564** | 1.781 |
| spline, Bθ only, 120 s | 0.851 | 1.416 (0.515 / 1.814 / 1.569) | 0.568 | 0.891 |
| spline, Bθ only, 60 s | 0.857 | 1.421 (0.528 / 1.827 / 1.561) | 0.567 | 0.640 |
| spline, all components, 120 s | 1.001 | 1.483 | 0.605 | 0.901 |
| spline, all components, 60 s | 2.634 | 2.893 | 1.396 | 1.793 |

**Conclusion.** A spline absorbs most of the Bθ residual from a pass, but
removing it in training makes the crustal model worse everywhere. Part of the
smooth along-track Bθ is crustal signal. Linear drift stays.

### 7.2 What drives Bθ (`diagnose_btheta.py`)

Ravat et al. (2020) remove external fields by wake/tail selection, fitted
dipole terms, and (for vector data only) ad-hoc per-pass polynomials and
manual removal. Their preferred gradient-only models use none of these. They
do not discuss which component dominates their residuals.

Spearman rank correlation with per-pass held-out error (53 low passes):

| descriptor | Br | Bθ | Bφ |
|---|---|---|---|
| IMF contrast with neighbouring orbits | +0.11 | +0.18 (p 0.19) | **+0.33 (p 0.016)** |
| IMF drift within the pass | +0.14 | **+0.34 (p 0.012)** | +0.31 |
| IMF strength | −0.01 | −0.10 | −0.23 |

* **Neighbour IMF differences appear in Bφ,** as predicted: inconsistent
  neighbours create east-west structure, which carries little Bθ.
* **Bθ follows within-pass IMF drift.**
* **Drift leaking through the gradient rows is ruled out:** projecting the
  drift out of the 5 s differences changes test Bθ only from 1.781 to
  1.769 nT.
* **The large CV-test gap (0.83 vs 1.39) was a split artefact.** The random
  test draw held disturbed passes (median drift 1.68 vs 0.94 nT per 100 s,
  |IMF| 11.5 vs 8.5 nT; per-pass Bθ 1.42 vs 0.56 nT).

---

## 8. Disturbed passes: weighting, exclusion, flagging

From here the **test set and folds are stratified by per-pass IMF drift**, so
disturbed passes are spread evenly. That removed the CV-test gap: in §8.2, CV
0.985 vs test 0.950.

### 8.1 Within-spin Brms

* **Plain within-spin RMS is inflated over the anomaly** (0.52 vs 0.30 nT
  inside vs outside the anomaly box), because the crustal field changes
  across one 8 km spin window.
* **A detrended version (RMS about a straight line in time) fixes that**
  (0.26 vs 0.21 nT). It recovers the noise level on a synthetic ramp.
* **It does not predict the Bθ error** (ρ = −0.01). The disturbance that
  matters varies over minutes, which a 5 s window cannot see.

### 8.2 Quality-class weighting (`quality_weighting.py`, 12.5 km cross-track system)

Three classes per altitude band, each its own data group with a searched
weight.

| configuration | CV | test (Br / Bθ / Bφ) | class weights (quiet → disturbed) |
|---|---|---|---|
| no weighting | 0.985 | 0.950 (0.540 / 1.343 / 0.783) | 1 |
| detrended Brms classes | 0.986 | 0.951 | 1 / 1.75 / 0.56 |
| **IMF drift classes** | **0.977** | **0.939** (0.503 / 1.330 / 0.789) | **1 / 0.37 / 0.28** |

* **Drift weighting:** CV down-weights disturbed passes by itself; test
  improves 1.2% overall and 7% in Br.
* **Brms weighting:** does nothing.
* **Where Bθ sits:** about 2.0 nT in the high-drift test tercile, against
  0.7–1.2 nT elsewhere, in every configuration.

### 8.3 Excluding disturbed passes (`exclude_disturbed.py`)

**Identification works.** Rank correlation with held-out Bθ error:

| metric | ρ |
|---|---|
| nonlinear residual (misfit after removing the crustal prediction and the pass's own constant + drift field), Bθ | **0.98** |
| nonlinear residual, all components | 0.93 |
| drift | 0.34 |
| ACE within-pass variability | 0.23 |

**Exclusion does not help.** Removing the top 10/20/30% of passes from
training (scored on all held-out passes):

* CV never clearly improves (0.979–0.997 vs 0.985).
* The one CV-preferred variant is worse on test (1.004).
* Test changes are inconsistent across thresholds.
* On identical quiet test passes, Bθ is unchanged (within ±0.03 nT) and Br
  moves both ways.

**Implication.** Disturbed passes do not degrade the model for other passes:
each pass's Bθ error is its own external variation. Removing passes mainly
removes coverage between tracks.

### 8.4 Per-pass quality flag (`pass_quality`)

**Rule.** A pass is flagged when its Bθ nonlinear residual exceeds its
altitude band's median by more than 2 robust standard deviations and by at
least 25%. Passes under 60 samples are `short` (not judged).

**Calibration** (42 passes outside the test set):

* The rule flags 14% of passes, which hold 54% of the held-out Bθ squared
  error (median 2.1 vs 0.6 nT).
* An all-component residual at z > 2.5 caught only 15% of that error.
* A log-scale z flagged nothing.

**Use.** For reporting and for judging map reliability, *not* exclusion.

**Outputs.** `pass_quality.csv` and `pass_flagged` in the predictions.

### 8.5 Atom refits with drift weighting (stratified split, same 11 test passes)

| model | CV | test (Br / Bθ / Bφ) | test total | background stripes at 18.7 km |
|---|---|---|---|---|
| cross-track dipoles, 10 km | 0.994 | 0.557 / 1.353 / 0.773 | 0.955 | — |
| cross-track dipoles + drift weighting | 0.980 | 0.506 / 1.332 / 0.783 | 0.939 | — |
| sparse atoms | 0.965 | 0.499 / 1.338 / 0.775 | 0.938 | 1.72 / 1.48 / 1.36 |
| sparse atoms + drift weighting (weights reused from dipoles) | 0.962 | 0.451 / 1.319 / 0.789 | 0.925 | 1.65 / 1.44 / 1.33 |
| **sparse atoms + re-searched drift classes (§8.6)** | **0.962** | **0.423** / 1.313 / 0.788 | **0.917** | **1.49 / 1.31 / 1.25** |

Quality-flag split (first drift-weighted fit / adopted re-searched fit):

| test passes | count | total | Bθ |
|---|---|---|---|
| quiet | 10 | 0.751 / **0.740** nT | 0.94 / **0.93** nT |
| flagged (pass 160) | 1 | 1.754 / 1.755 nT | 2.87 / 2.88 nT |

39 of 224 passes are flagged and 13 are short.

### 8.6 Re-search of the drift classes (`search_drift_classes.py`)

**Motivation.** The drift-class weights in §8.5 were selected on the 12.5 km
dipole system and reused for the atoms. The drift values came from a model
that had seen some current test passes.

**Drift values.** Recomputed from the atom model (fitted without the test
passes). Spearman ρ = 0.993 with the earlier values, same median of 0.59 nT
per 100 s, so the earlier values' exposure to test passes did not matter.

**Search.** For K = 2, 3 and 4 quantile classes per altitude band, the class
weights were searched by CV with the atom prior's stage A (neutral + Latin
hypercube + Nelder–Mead, τ0 = 3.16, β = −0.5 fixed). The best K then got the
sparse stage B (strength ×1, ×2, ×4) and a final fit.

| classes | CV evaluations | stage-A CV, equal weights | stage-A CV, best | best weights (quiet → disturbed) |
|---|---|---|---|---|
| 2 | 19 | 1.0049 | 0.9944 | 1 / 0.316 |
| **3** | 31 | 1.0059 | **0.9868** | **1 / 0.426 / 0.170** |
| 4 | 31 | 1.0148 | 0.9893 | 1 / 0.431 / 0.173 / 0.088 |

**Class boundaries for K = 3** (drift tertiles, nT per 100 s):

| band | boundaries |
|---|---|
| 0–25 km | 0.80, 1.30 |
| 25–60 km | 0.30, 1.01 |
| 60–100 km | 0.40, 0.97 |
| >100 km | 0.34, 0.60 |

**Results.**

* **The weights fall monotonically with drift in every K.** The most
  disturbed third of the data is weighted about 1/6 (1/11 for the top quarter
  at K = 4), the earlier reused weights were 1 / 0.37 / 0.28. Four classes
  add nothing over three.
* **Stage B picked ×4 sparsity.**
* **Final scores:** CV 0.9620 (vs 0.9622 for the reused weights, a tie). Test
  **0.917** nT (Br 0.423 / Bθ 1.313 / Bφ 0.788), against 0.925. Quiet test
  passes 0.740 nT, the flagged pass 1.755 nT. Background striping at 18.7 km
  is 1.49 / 1.31 / 1.25 (vs 1.65 / 1.44 / 1.33). Peak |B| at 18.7 km is
  47.9 nT.

**Implication.** Re-searching the classes on the atom model ties in CV and is
slightly better on test, in Br and in striping. It also removes the caveat
that the quality weights were inherited from the dipole system. It is the
adopted model.

### 8.7 All passes: adding dayside and magnetotail passes (`all_passes.py`): rejected

**Motivation.** Test whether passes outside the lunar wake add useful
information.

**Dataset.** Without the wake cut (`run.py --no-wake`) there are **509 passes**
(133,517 samples):

* 224 wake passes (identical to before);
* 200 solar-wind dayside passes;
* 85 magnetotail passes (Moon at GSE x < 0 within 30 RE of the Sun-Earth
  line).

**No dayside pass is below 25 km**: all low-altitude Reiner Gamma coverage
is nightside. The extra passes add 25–120 km data only.

**Design.** Wake passes keep the adopted drift classes and weights; tail and
solar-wind passes are two extra classes with CV-searched weights. Folds, the
11 test passes and the exact scored samples are carried over from the adopted
model (`fold_override`, `score_mask`), so the extra passes enter training
only.

**Stage-A CV** (15 evaluations, stopped once the trend was clear):

| tail weight | solar-wind weight | CV | Br |
|---|---|---|---|
| 0.001 | 0.001 (nightside only) | **1.007** | 0.670 |
| 0.07 | 0.02 | 1.009 | 0.678 |
| 0.17 | 0.003 | 1.014 | 0.694 |
| 1 | 0.001 | 1.080 | 0.863 |
| 0.001 | 1 | 1.232 | 1.112 |
| 1 | 1 | 1.230 | 1.117 |

* **Solar-wind passes are strongly harmful** (+22% CV, Br nearly doubled).
  This matches Ravat et al.'s exclusion of them: solar-wind pressure
  compresses the crustal field, so these passes carry it in a distorted form
  that a single static source model cannot share with wake data.
* **Magnetotail passes also hurt** (+7% at full weight), and help at no
  weight.
* **The search drives both weights to their lower bound.**

**Decision: Reiner Gamma models use wake data only.** The all-passes dataset
and pass environment labels (`output/reiner_gamma_all_passes/`) remain
available for diagnostics, for example looking for solar-wind compression in
the residuals.

**Side effect, reverted.** Screening outliers separately within each data
class (needed here so solar-wind passes would not loosen wake thresholds)
tightened the thresholds for quiet wake data. It cost about 2% stage-A CV
(1.007 vs 0.987). It is therefore opt-in (`screen_by_class`, used only by
`all_passes.py`), and the adopted pipeline keeps pooled screening.

### 8.8 Full end-to-end run (`run_full.py`): the adopted reference

**Motivation.** The model in §8.6 rested on a chain of separate runs. Its
band, type and component weights were tuned on a dipole system, and its drift
values came from yet another model. `run_full.py` re-derives everything in one
script on the wake-only dataset:

1. a preliminary dipole fit (quick search) gives per-pass IMF drift;
2. the test passes and CV folds are stratified by drift, with three drift
   classes;
3. a full dipole weight search, *including the drift-class weights* (93
   evaluations);
4. sparse atoms with those weights (τ0 × β grid, then sparsity ×2/×4/×8);
5. test scores of the model fitted without the test passes;
6. a final refit with all 224 passes, using the same hyperparameters, for the
   delivered maps.

The fitted state is saved after step 5 (`state.json`), so `--resume-final`
can redo only the final refit.

**Selected settings.**

| setting | value |
|---|---|
| band weights (<25 / 25–60 / 60–100 / >100 km) | 1 / 28.4 / 2.40 / 2.52 |
| vector : gradient | 0.008 |
| Br : Bθ : Bφ | 1 : 0.33 : 0.19 |
| drift classes (quiet → disturbed) | 1 / 0.757 / 0.293 |
| α_l2 | 4.95e-4 |
| α_crosstrack | 0.044 (dipole stage) |
| atom prior | τ0 1, β −1, sparsity ×4 |
| CV: dipoles / atoms | 1.024 / 0.995 nT |

**Test results** (its own 11 drift-stratified test passes):

| model | Br | Bθ | Bφ | total |
|---|---|---|---|---|
| dipoles (same weights) | 0.533 | 1.039 | 0.829 | 0.827 |
| **sparse atoms** | **0.469** | **1.028** | **0.811** | **0.803** |
| atoms, 10 quiet passes | 0.473 | 0.840 | 0.849 | 0.741 |
| atoms, 1 flagged pass | 0.438 | 1.95 | 0.405 | 1.177 |

**Final all-pass model.**

* Background striping at 18.7 km 1.08 / 1.01 / 1.03, essentially isotropic;
  at the surface 1.16 / 0.79 / 1.58.
* Peak |B| at 18.7 km 47.7 nT.
* 40 passes flagged, 13 short.
* 90% of the atom energy is in 0.07% of the atoms.

**Comparison with §8.6.** The two runs use different test passes, because the
drift-based stratification is re-derived, so their totals (0.803 vs 0.917) are
not comparable. The quiet-pass accuracy is the same (0.741 vs 0.740 nT), and
the atoms again beat dipoles (−2.9%, Br −12%). The 25–60 km band is weighted
much more heavily (28 vs 4–6 before), and the drift-class weights are milder
(1 / 0.76 / 0.29). This is the first run with no inherited settings and no
residual striping, so it is the adopted reference.

---

## 9. Field strength at Reiner Gamma and comparison with Ravat et al. 2020

| Peak \|B\|, Reiner Gamma | main body (300–303.5°E, 6–9°N) | NE tail (303.5–306°E, 9.5–12°N) |
|---|---|---|
| **observed, passes below 25 km, IMF removed** | **50.4 nT** at 18.2 km (7.43°N, 301.69°E) | — |
| adopted-type atom model, 18.7 km | 47.3 nT (7.39°N, 301.80°E) | 21.5 nT |
| cross-track dipoles, 18.7 km | 47.8 nT | 21.0 nT |
| Ravat 2020 continued up to 18.7 km (planar FFT) | 24.1 nT | 16.5 nT |
| atom model, surface, smoothed to λ > ~30 km | 287 nT | 133 nT |
| Ravat 2020, surface, same smoothing | 109 nT | 87 nT |
| atom model, surface, raw 0.1° map | 1812 nT | 749 nT |
| Ravat 2020, surface, as published | 173 nT | 162 nT |

The atom-model rows are from the first stratified atom fit
(`reiner_gamma_phase_space_test`).

* **The raw surface peak is a source-depth artefact:** a spike above a point
  dipole 5 km deep. Data at 17 km and above cannot constrain surface
  wavelengths below about 20–30 km, so quote surface strength only at a
  stated resolution.
* **At observation altitude the model matches the data,** while Ravat's map
  is about half as strong. Possible reasons: visually tuned damping, a
  different data selection, and the "2ppd" product possibly being resampled
  from 0.5°.

---

## 10. Choice of model and justification

**Adopted: the full end-to-end run (`run_full.py`, §8.8).**

* **Model:** sparse phase-space atoms (×4 sparsity) with per-pass
  linear-drift IMF projection and three drift classes. All data weights,
  including the drift classes, are searched within the run, on wake data with
  a drift-stratified split.
* **Outputs:** `output/reiner_gamma_full/` (maps from the all-pass refit).
* **Settings for runs on the earlier split:** the §8.6 model
  (`reiner_gamma_atoms_drift_search/`) remains the reference.

### Why this model

1. **Lowest error where it can be judged honestly.**
   * On its own untouched, drift-stratified test set: 0.803 nT against 0.827
     for dipoles with the same weights.
   * On the earlier split, the same recipe with inherited weights (§8.6) was
     best among five alternatives: 0.917 against 0.925–0.955.
   * The quiet-pass accuracy agrees across the two runs (0.741 vs 0.740 nT).
2. **The ranking is consistent across independent comparisons.** Atoms beat
   the cross-track dipoles on every split we tried:

   | comparison | atoms | dipoles |
   |---|---|---|
   | original folds, CV | 0.944 | 0.950 |
   | random test split | 1.382 | 1.389 |
   | stratified test split | 0.938 | 0.955 |
   | stratified, with drift weighting | 0.925 (0.917 re-searched) | 0.939 |
   | full run (own split, all weights searched) | 0.803 | 0.827 |

   The margin is small (1–3%) but always in the same direction, and largest
   in Br (6–24%), the component that carries the anomaly most clearly (§5.1).
3. **Each ingredient is physically motivated and validated separately:**
   * *IMF projection:* the fitted per-pass fields match propagated ACE
     (r = 0.94/0.95/0.77) and give the largest gain in the project (CV 6.01 →
     1.50).
   * *Gradient-dominated weights:* found independently by the search; they
     confirm that vector data carry external contamination.
   * *Sparse atoms:* match the measured non-stationarity of the field (§5.1).
     The anomaly is localized, and about 25 atoms carry 90% of the energy.
   * *Drift weighting:* the variable that measurably drives the residual
     error (§7.2). CV chose monotonically decreasing class weights by itself,
     with the same shape for 2, 3 and 4 classes.
4. **It reproduces the observations at their altitude:** 47 nT against an
   observed 50 nT at about 18 km. A published surface map continued upward
   gives about 24 nT.
5. **The alternatives were tested and rejected on evidence:**
   * adding dayside or magnetotail passes (CV worse at every weight, §8.7)
   * splines for external variation (worse on all comparable scores)
   * Brms weighting (no effect)
   * hard exclusion of disturbed passes (no reliable gain)
   * penalty altitude, penalty order and grid variants (within 0.5%)

### Why not the cross-track dipole model

It is close (about 2.4% worse on test with drift weighting) and about 40×
cheaper to tune: about
3 s per CV evaluation against about 2 min per sparse atom evaluation. It
remains the right tool for fast experiments, and its searched data weights
feed the atom model.

### Caveats on the choice

* **Small margins.** The 11 test passes are a small sample; the atoms' margin
  is consistent but within what one split could produce.
* **Data weights are searched with the dipole system.** In the full run the
  band, type, component and drift-class weights come from the dipole search
  within the same run (searching them with atoms would cost about 40×). The
  atom prior (τ0, β, sparsity) is searched on top of them.
* **Resolved by the full run:** inherited settings from separate runs,
  residual striping (now about 1.0), and chained reproduction (now one
  command).

### How to report accuracy

* About **0.74 nT RMSE on quiet low-altitude passes** (both runs).
* Flagged disturbed passes reported separately: 1.2–1.8 nT, almost all in
  Bθ.
* Field strengths at 18.7 km or at a stated surface resolution.

---

## 11. Limitations and open questions

* **Bθ noise floor.** Bθ on disturbed passes (about 2–3 nT) is external
  variation in those passes' own data. Per-pass models cannot separate it
  from crustal Bθ at 100–200 km along-track scales, and ACE (64 s, about 1 h
  propagation) is too coarse to help.
* **Pseudocalibration and attitude.** The pseudocalibration is empirical and
  validated only at 5 s. The attitude is orbit-averaged, with about 1°
  uncertainty (about 0.35 nT in a 20 nT field).
* **Noise model.** The sigma is assumed, and correlations between overlapping
  boxcars and between gradients are ignored. Weights are relative and no
  formal uncertainties are produced.
* **Scope.** Regional and dense (about 10 GB of normal matrices at 10 km).
  There is no global tiling, and no fitted global dipole terms as in
  Purucker & Nicholas (2010); the per-pass uniform field absorbs them
  regionally.
* **Data selection.** The wake/tail selection follows moonbroom's cone; Ravat
  et al. used wake or tail within 20° of the anti-sun direction plus all data
  poleward of ±75°.
* **Resolution.** Surface fields are not resolved below about 20–30 km
  wavelength, the spin boxcar sets an along-track floor around λ ≈ 16 km.

---

## 12. Scripts and outputs

| Script | Purpose | Output (`output/…`) |
|---|---|---|
| `run.py` | build the dataset; dipole-grid search (IMF, cross-track, test split options) | `reiner_gamma*/` |
| `compare_ace.py` | per-pass external field vs ACE | `*/external_vs_ace*` |
| `spectral_check.py` | stationarity and altitude-consistency spectra | `spectral_check/` |
| `run_phase_space.py` | sparse atoms; defaults reproduce the adopted settings (stratified split, drift weights 1 / 0.426 / 0.170, quality flag) | `reiner_gamma_atoms_adopted/` (earlier fits: `reiner_gamma_atoms_drift/`) |
| `refine_crosstrack.py` | penalty and grid variants with an untouched test set | `refine_crosstrack/` |
| `compare_external.py` | linear vs spline external models | `compare_external/` |
| `diagnose_btheta.py` | per-pass Bθ error drivers; drift-leak test | `diagnose_btheta/` |
| `quality_weighting.py` | Brms vs drift class weighting (stratified split) | `quality/` |
| `exclude_disturbed.py` | disturbance metrics and exclusion test | `exclude_disturbed/` |
| `all_passes.py` | dayside and magnetotail passes added as weighted classes (rejected) | `reiner_gamma_all_passes/` |
| `search_drift_classes.py` | re-search of drift classes and weights for the atoms (§8.6) | `reiner_gamma_atoms_drift_search/` |
| **`run_full.py`** | **adopted pipeline, end to end, wake only** (§8.8) | **`reiner_gamma_full/`** |
| `plot_full_3d.py` | interactive 50 nT surface over LROC WAC imagery | `reiner_gamma_full/reiner_gamma_full_50nt_3d.html` |
| `compare_full_3d.py` | linked LP and Wishbone views with a height difference map | `reiner_gamma_full/reiner_gamma_full_vs_wishbone_50nt_3d.html` |

Run `python plot_full_3d.py` from this directory with Plotly installed, the
all-pass `solution.npz` in place and the WAC patch cached by
[`plot_reiner_gamma_wishbone_surface_fieldlines_3d.py`](../../examples/reiner_gamma_test/plot_reiner_gamma_wishbone_surface_fieldlines_3d.py).
The standalone HTML shows the highest 50 nT crossing interpolated from
1 km altitude steps between 0 and 30 km. **Smoothed** tapers the edges for
display. **Raw** shows the interpolated heights, including near-surface
grid artifacts. Black dots project the equivalent sources onto the map.

Run `python compare_full_3d.py` with the same inputs to compare against
the 55 equivalent dipoles derived from the Wishbone example's surface
input cards. Both panels use the same height and color scales. The difference
map subtracts the raw Wishbone height from the raw LP height only where
both models cross 50 nT. The outlines show each model's full footprint.

**Earlier runs kept for comparison:**

| Output | Contents |
|---|---|
| `reiner_gamma/` | no external model |
| `reiner_gamma_imf_uniform/`, `reiner_gamma_imf_linear/` | external-field models |
| `reiner_gamma_crosstrack/` | reference dipoles |
| `reiner_gamma_phase_space/`, `reiner_gamma_phase_space_test/` | first atom fits |
| `reiner_gamma_atoms_stratified/` | atoms without drift weighting |

**Reproduce the adopted model** from the repository root. It reuses the cached
wake dataset; add `--rebuild` to rescan the 9 Hz archive. It takes about 25 min
on an M4 Max:

```bash
python data/lp9hz_gradient/run_full.py
```

**Earlier chained runs (§8.6 model and the experiments)**, each step feeding
the next:

```bash
E=data/lp9hz_gradient; O=$E/output
# 1. reference dipole run (dataset + searched data weights the atoms reuse)
python $E/run.py --plot --output $O/reiner_gamma_crosstrack
# 2. IMF/drift-only run and its ACE comparison (ACE metric for step 5)
python $E/run.py --crosstrack off --output $O/reiner_gamma_imf_linear
(cd $E && python compare_ace.py output/reiner_gamma_imf_linear)
# 3. refined 12.5 km cross-track model (reference for the drift metrics)
python $E/refine_crosstrack.py
# 4. dataset copy used by the quality scripts (includes brms_detrended_nt)
python $E/run.py --build-only --output $O/quality
# 5. per-pass disturbance metrics (pass_metrics.csv: drift etc.)
python $E/exclude_disturbed.py
# 6. adopted settings: sparse atoms, drift-stratified split, drift weights 1/0.426/0.170, quality flag
python $E/run_phase_space.py
# (the adopted output itself came from: python $E/search_drift_classes.py)
```

Optional diagnostics: `spectral_check.py`, `compare_external.py`,
`diagnose_btheta.py`, `quality_weighting.py`, `search_drift_classes.py`.

**Validation** (`tests` must be on the path, because the atom tests reuse the
dipole test fixtures):

```bash
PYTHONPATH=src:tests python -m unittest tests.test_gradient_dipole tests.test_phase_space tests.test_lp9hz -v
```

There are 17 tests. They cover the kernel physics, dense least-squares
equivalence including folds, external-field projection and invariances, the
test split and stratification, quality classes, the quality flag, the atom
dual/primal equivalence, and the 9 Hz reader and frame geometry.

**Reference:** Ravat, D., Purucker, M. E., & Olsen, N. (2020). Lunar magnetic
field models from Lunar Prospector and SELENE/Kaguya along-track magnetic field
gradients. *JGR Planets*, 125, e2019JE006187.
