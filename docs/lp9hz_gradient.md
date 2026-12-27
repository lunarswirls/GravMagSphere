# Whole-mission 9 Hz gradient inversion onto a spherical dipole grid

> **Manuscript validation** uses [nested whole-pass fits](../data/lp9hz_gradient/README.md#manuscript-validation). The historical model below used all passes to estimate drift before assigning test passes. Its scores are exploratory.
>
> **Historical Reiner Gamma model (2026-12-10)** (`data/lp9hz_gradient/run_full.py`,
> wake passes only; output `data/lp9hz_gradient/output/reiner_gamma_full/`).
>
> * **Setup:** sparse phase-space atoms with every data weight (including
>   three drift classes) searched in the same run.
> * **Score (11 passes excluded from the final fit):** 0.803 nT (Br 0.469 /
>   Bθ 1.028 / Bφ 0.811), against 0.827 for dipoles. Quiet passes 0.741 nT.
> * **Striping:** background index about 1.0.
> * **Full write-up:** `data/lp9hz_gradient/README.md`.

`gravmagpy.lp9hz` ingests the pseudocalibrated native-rate Lunar Prospector
magnetometer archive (`lp_pcal_mag-9hz`, 1998-01-16 to 1999-07-29) for a region.
`gravmagpy.gradient_dipole` fits vector point dipoles on a sphere to that data at
every orbital altitude, using Ravat et al. (2020) style along-track differences.
It searches data weightings for the lowest cross-validated RMSE on held-out
lowest-altitude passes.

This is a regional, Ravat-*style* method. Like `docs/ravat.md`, it does not claim
to reproduce the published model: the source type (vector dipoles rather than
monopoles), data (all altitudes, native-rate) and tuning (automatic CV search
rather than visual choice) differ deliberately.

## 1. Native 9 Hz data to SEL

Each daily product is read through the byte offsets in its PDS4 label (no CDF
library needed). Its `B_SCD` field is in the sun-referenced despun spacecraft
frame: z is the spin axis and x the sunward direction in the spin plane. For
each output sample:

1. **Quality.** Keep samples with `calibration_valid == 1` and no
   `quality_flags` bit set other than 18 (sun pulse estimated, about 40% of
   samples) and 23 (leap second). Bits 0–17, 19–22 and 28 reject.
2. **Spin filter.** Take a centred boxcar over one local spin period (about 5 s,
   roughly 45 samples) at a fixed cadence (default 1 s). The boxcar cancels
   spin-synchronous offset residuals and harmonics. A window needs at least
   90% coverage. The within-window vector RMS departure is stored as
   `brms_nt`, a Brms analogue.
3. **Rotation.** The spin axis comes from the PDS3 orbit-average attitude
   table, held backward up to 48 h. Combine it with the Moon→Sun direction to
   build SCD→ECLIPJ2000, then apply SPICE `pxform` ECLIPJ2000→IAU_MOON (the
   archive SEL convention, as in moonbroom).
4. **Position.** Use `spkpos` of LP (-25) in IAU_MOON from the `lp_ask` SPKs.
5. **Selection.** Keep samples inside the padded region and altitude range, in
   the nightside cone. The cone requires a solar zenith angle of at least
   90°+15° from the Moon centre and a positive downstream coordinate on the
   4°-aberrated anti-sun axis, the same definition as moonbroom
   `select_wake_from_nightside`. A coarse 20 s SPICE pass skips days and
   intervals outside the region before any field arrays are read. The whole
   mission scans in about 10 s for a 12°×13° region.

**Why 1 s cadence:** the one-spin boxcar passes wavelengths longer than about
16 km at 1.6 km/s. Sampling every spin (5 s) aliases that pass band, since the
boxcar still passes 64% at the 0.1 Hz Nyquist. Sampling at 1 s does not.
Consecutive 1 s samples overlap 80%, so they are not independent; see §3.

### Validation against the archived 5 s SEL product

The same boxcar was evaluated at the archive's 5 s times and rotated.

| Day | median \|ΔB\| | per-component RMSE (nT) | median \|B\| | position difference median / p95 |
|---|---|---|---|---|
| 1998-06-01 (100 km) | 0.15 nT | 0.19 / 0.19 / 0.18 | 4.8 nT | 2.8 / 6.5 km |
| 1999-03-01 (30 km) | 0.11 nT | 0.25 / 0.26 / 0.22 | 21.5 nT | 2.9 / 6.2 km |
| 1999-06-15 (30 km) | 0.21 nT | 0.34 / 0.29 / 0.27 | 5.5 nT | 2.9 / 6.9 km |

* The attitude labels contradict themselves on ecliptic vs equatorial angles.
  Treating the angles as J2000 equatorial gives errors of 1.7–3.7 nT, so
  **ECLIPJ2000 is the correct interpretation.**
* The 2–7 km position difference is between the lp_ask SPICE orbit and the
  archive's orbit solution. It is not a time-tag offset: shifting time by
  ±0.5–3 s does not reduce it. The median radial difference is about 0 km, so
  altitudes agree.

## 2. Model

* **Sources:** vector dipoles (mx, my, mz in planet-fixed XYZ, A m²) on a sphere
  of radius `R − depth_km`, in latitude rows `spacing_km` apart with
  longitude spacing ∝ 1/cos(latitude). This is not Leopardi tiling.
* **Data rows**, in local r/θ/φ components:
  * **gradient:** the vector difference between a sample and the sample
    `lag_s` (default 5 s) later on the same pass, later minus earlier, as in
    Ravat §3.1, with no detrending;
  * **vector:** the spin-averaged vector itself.
* **Groups:** altitude band (default edges 0, 25, 60, 100, 250 km) ×
  data type × component. Each group's rows are whitened by an assumed
  component sigma and accumulated into its own normal matrix GᵀG and
  right-hand side Gᵀd.
* **Weights:** `w = w_band · w_type · w_component / n_rows(group)`. Normalizing
  by row count means a unit weight gives every group the same influence.
* **L2 stage:** minimize Σ_g w_g‖G_g m − d_g‖² + α_l2² Σ_j a_j Br_j(m)², where
  Br is evaluated at the reference surface above each dipole and a_j are
  normalized solid-angle weights.
* **L1 stage (optional):** fit the L2 baseline's residual with the smooth-L1
  penalty 2 α_l1² Σ a_j √(Br_j² + ε²) on the correction's surface Br, using
  IRLS/majorize–minimize. α_l1 = 0 disables it.

### Field strength growth with altitude

A potential-field dipole model has a consistent amplitude–altitude relation
built in. Fitting 17–117 km jointly constrains how fast the field may grow
toward the surface: high-altitude bands pin long wavelengths, and low bands
add short ones. `band_metrics.csv` reports, per band and component, the
observed and predicted RMS, their ratio, RMSE and correlation. A ratio well
below 1 at low altitude means under-fitting there; a predicted RMS above the
observed means spurious short-wavelength growth.

## 3. Weight search and cross-validation

* **Folds:** passes with most of their samples in the lowest band are split at
  random into K folds (default 5).
* **Held out:** for each fold, **every sample of those passes, in all bands**,
  leaves the fit. This prevents a pass's external-field offset from leaking
  through its higher-altitude samples. Only the held-out passes'
  lowest-band samples are scored.
* **Cost:** per-component RMSE of the predicted **vector field** against the
  held-out observations, pooled over folds, after removing each held-out
  pass's own best-fit external field (§3a). The scalar cost is
  √(mean of the three component MSEs). `--cost gradient` or `mean` score the
  held-out differences instead.
* **Search variables** (log10), relative to the lowest band, gradient data and
  Br:
  * band weights for the other bands;
  * vector weight (or fixed by `--vector-weight`, where 0 gives a
    gradients-only fit);
  * Bθ and Bφ weights;
  * α_l2.
* **Search procedure:** a neutral scheme, then a Latin hypercube (default 32),
  then bounded Nelder–Mead (default 60 evaluations). Every evaluation is
  saved in `search_history.csv` with per-component vector and gradient RMSE
  and per-fold RMSE.
* **Cost per evaluation:** removing a fold is a subtraction of stored fold
  matrices, so one evaluation costs K Cholesky solves.
* **L1 damping:** α_l1 is then chosen by the same CV over a grid.
* **Final model:** refitted on all data with the selected weights. Report the
  CV numbers as its expected accuracy, not the final fit's own residuals.

### 3a. Per-pass external field (IMF / lobe)

The first run (below) showed held-out passes carrying 3–5 nT per-pass offsets,
with observed RMS of 3–5 nT even at 100 km. These are attributed to the IMF
(or tail-lobe field) draped through the wake. Over one regional pass (about
4 min, about 400 km) that field is modelled as spatially uniform: a constant
SEL vector plus a linear drift in time (`--external linear`, the default), or
the constant vector alone (`--external uniform`). The linear drift was made the
default because it scored better on held-out passes (see results below).

* **Training:** each pass's uniform field is projected out of its whitened
  vector rows (data and kernel) before accumulation. This equals fitting 3
  (or 6) nuisance parameters per pass jointly with the dipoles. A unit test
  checks it against an explicit joint least-squares fit. It keeps the
  precomputed group normal equations valid.
* **Scoring:** held-out passes' IMF cannot be predicted from other passes. Each
  held-out pass's best-fit uniform field is removed from its residual before
  scoring, so the cost measures only the crustal field. Adding arbitrary
  uniform fields to every pass leaves the fit and the cost unchanged (tested).
* **Gradients:** the gradient rows need no nuisance terms. A uniform field
  cancels in Cartesian differences; in the local-frame differences used here
  it leaves about 0.5% of its amplitude, from the 0.26° frame rotation over
  5 s.
* **Mean along-track signal:** the projection also removes any crustal signal
  that looks uniform over a whole pass. At about 400 km pass length that is
  mostly the regional mean, the same information along-track differencing
  discards.
* **Outputs:** `external_fields.csv` lists each pass's fitted uniform field
  (SEL XYZ, nT), for comparison with upstream IMF.
  `band_metrics.csv` adds `vector_external_removed` rows for the crustal fit
  by altitude.

### 3b. Cross-track (east-west) constraint

Polar-orbit tracks run north-south. Structure that changes only from one
track to the next is weakly constrained by along-track differences, and it
appears as north-south stripes. The model therefore adds an east-west
roughness penalty:

    alpha_crosstrack² Σ_k w_k ‖(B(p_k+1) − B(p_k)) / Δx_k‖²

* **Where it's evaluated:** the sum runs over every pair of east-west
  neighbours (p_k, p_k+1) in each latitude row of the grid, at the reference
  surface (configurable altitude). B covers all three local components;
  Δx is the arc length in km, and w is the cell area (normalized).
* **What it applies to:** the total model, so it also enters the L1 stage.
* **Strength:** alpha_crosstrack is the ninth search variable, log10 in
  [−5, 1]. The neutral scheme leaves it effectively off. Held-out passes lie
  between training tracks, so the cross-validation decides how much
  east-west smoothing the data support.
* **Why not data-based cross-track differences:** adjacent orbits are about
  30 km apart, more than the 17–21 km altitude of the lowest passes, and
  every pass carries a different IMF.

**Striping index** (`striping_index`): the ratio of east-west to north-south
RMS horizontal gradient of a map, after subtracting a 30 km Gaussian smooth.
Each component's ratio is divided by its value for an isotropic potential
field: 1 for Br, 1/√3 for Bθ, √3 for Bφ. Bφ is itself an east-west derivative,
so its raw ratio is √3 even without stripes. On this scale 1 is isotropic, as
verified on a synthetic field (1.01, 1.04, 1.00). The `background` variant uses
only pixels below the median smoothed |B|. That keeps a strong anomaly from
dominating; the weak background is where stripes show.

### Outlier screening

The robust Tukey loss of `fit_ravat_l2resl1` cannot be expressed in fixed
normal matrices. Instead, a neutral-weight all-data fit flags rows whose
residual exceeds 4.5 robust (MAD) scales within their band/type/component
group. The normal equations are then rebuilt without them (`screening.csv`).
Held-out scoring uses all held-out samples, including flagged ones.

## 4. Phase-space (position-wavenumber atom) formulation

### Spectral check of the "constant amplitude in phase space" hypothesis

`spectral_check.py` takes the low-altitude passes with the per-pass IMF
(uniform + drift) projected out. It cuts them into 64-sample (about 100 km)
windows, which are detrended and Hann-tapered, and averages power spectra by
altitude band and region: anomaly box 299.5–305.5°E, 5–12°N, against
background ≥1° outside it.

* **Not stationary.** At 18 km the anomaly carries 81×, 35× and 5.6× the
  background power at 100–50, 50–25 and 25–16 km wavelength (Br alone: 219×,
  117×, 72×). The ratio falls with wavenumber, so the spectral *shape* differs
  as well as the amplitude. A single global spectral prior would over-smooth
  Reiner Gamma or under-damp the background.
* **Noise floor varies by epoch.** The 35 km passes (May–Jul 1999) have more
  short-wavelength power than the 18 km passes (Jan–Apr 1999). Continuing
  35 km down to 18 km over-predicts the 18 km power by orders of magnitude for
  λ < 50 km, so that power is not crustal. At 90–115 km the anomaly box has
  *less* power than the background: crustal signal is below the noise.
  Only at λ ≈ 50–100 km are the two altitudes roughly consistent (ratio about
  1–4), and that comparison is confounded by different track sampling.
* Spectra fall to the one-spin boxcar nulls at k ≈ 0.75 and 1.55 rad/km
  (about 8 and 4 km along track). Below λ ≈ 16 km the spectra are filter
  response and noise.

### Atom frame and priors (`gravmagpy.phase_space`)

**Atoms.** The dipole moments are parametrized as m = Φc. Each column of Φ is a
unit-norm Gabor atom on the grid (local east/north km about the grid centre):

* a Gaussian envelope with σ = λ/2, truncated at 3σ;
* times cos or sin of k·x with |k| = 2π/λ, at 4 orientations in [0°, 180°);
* plus one plain Gaussian per position;
* on a lattice spaced σ, for λ ∈ {200, 100, 50, 30} km;
* each pattern applied to the local r, θ and φ moment components.

The forward model is unchanged: exact spherical dipoles.

**Stage A (constant amplitude per scale).** The coefficients get a Gaussian
prior with standard deviation τ_λ = τ0·(λ/100 km)^β. (τ0, β) are chosen on a
grid by the same held-out-pass CV.

**Stage B (sparse).** A smooth-L1 penalty 2s·Σ√((c/τ)² + ε²) is solved by IRLS
(majorize–minimize, so the objective is monotone) from the stage-A solution.
The strength s and ε are searched relative to the RMS of c/τ in stage A.
Stage B is kept only if its CV beats stage A.

**Dual solve.** Both stages are solved in the P-sized dual:
C = Φ·diag(v)·Φᵀ, y = (MC + I)⁻¹ b, m = Cy, c = v·(Φᵀy). This equals the
primal (ΦᵀMΦ + diag(1/v)) c = Φᵀb (tested) without forming the atom-sized
system. One C costs about 1.5 s for 27k atoms × 4,377 parameters (Accelerate
BLAS).

**Shared setup.** Data weights, external-field projection, screening and folds
come from a reference dipole-grid run (`run_phase_space.py --reference`). The
reference model is re-scored on the same folds for a like-for-like comparison.
By default the atom prior *replaces* the dipole-space α_l2 and cross-track
penalties; `--dipole-penalties` keeps them as well.

## Reiner Gamma results

### First run: no external-field model (`--external none`, 2026-12-10)

**Data:** 58,473 samples on 224 nightside passes (17–117 km). Outlier
screening removed 3% of rows (10,425 of 346,257). 1,459 dipoles (4,377
parameters); 5.5 min in total on an M4 Max, including 93 search evaluations.

**Selected weights:**

| | |
|---|---|
| band (<25 / 25–60 / 60–100 / >100 km) | 1 / 4.0 / 9.0 / 0.07 |
| vector : gradient | 0.001 : 1, effectively gradient-only |
| Br : Bθ : Bφ | 1 : 0.60 : 1.32 |
| α_l2 | 0.012 |
| α_l1 | made no difference; see below |

**CV vector RMSE on held-out lowest passes (around 19 km):**

| | Br | Bθ | Bφ | total |
|---|---|---|---|---|
| this model | 6.72 | 4.63 | 6.46 | **6.01 nT** |
| neutral weights | | | | 11.7 nT |
| predicting zero | | | | 6.13 nT |

**The absolute vectors are dominated by per-pass external fields.** The
held-out passes have median per-pass offsets of 3.0 / 3.5 / 4.8 nT
(Br/Bθ/Bφ), and the observed RMS stays at 3–5 nT even at 90–105 km. If the
per-pass mean is removed from both observation and prediction, the model's
held-out RMSE is 2.33 nT against 3.22 nT for zero, explaining 48% of the
variance (52% after removing a linear trend per pass). The raw vector cost
mostly ranks how well schemes avoid fitting offsets, so the search drove the
vector weight to its floor.

**L1 stage:** with a small α_l2 the baseline already fits the data, so the
L1 stage's right-hand side Gᵀ(d − G m2) = α_l2² R m2 is nearly zero and the
correction is negligible.

**Maps:** the main anomaly near 301.5°E, 7.5°N (about 30 nT |B| at 18.7 km)
and the northeast tail near 305°E, 11°N are recovered. Track-parallel N–S
striping remains, as expected from along-track differences with no
cross-track constraint.

### With the per-pass external field (`--external uniform` / `linear`)

| | uniform | linear |
|---|---|---|
| CV RMSE, held-out passes below 25 km (Br / Bθ / Bφ / total, nT) | 1.48 / 1.54 / 2.10 / **1.73** | 1.37 / 1.29 / 1.79 / **1.50** |
| held-out crustal RMS after removing the external field | 3.2 nT | 3.0 nT |
| variance explained on held-out passes | ~70% | ~75% |
| selected vector : gradient weight | 0.003 | 0.012 |

The two CV columns are not directly comparable: the linear model also removes
a per-pass drift from the held-out residual. The first run explained 48% after
pass-mean removal.

### Fitted external fields vs ACE

`compare_ace.py` fetches ACE Level 2 MAG/SWEPAM 64 s data for each visit from
the ACE Science Center and caches it. It propagates ACE ballistically along X
(the LAVA `ace_data_parser` convention; median delay 57 min, range 33–97 min)
and averages the ACE field arriving during each pass ±60 s. It then compares
that with the pass's uniform external field rotated from SEL to GSE.

For 218 of 224 passes with ACE data (uniform run), all with the Moon in solar
wind geometry:

| | r | slope LP/ACE | RMS difference |
|---|---|---|---|
| Bx GSE | 0.94 | 1.04 | 1.6 nT |
| By GSE | 0.95 | 1.04 | 1.4 nT |
| Bz GSE | 0.77 | 0.91 | 2.5 nT |
| \|B\| | 0.89 | 1.02 | 1.5 nT |

The median direction difference is 14°, and the median LP/ACE |B| ratio is
1.08. The fitted per-pass fields are therefore the propagated IMF.

The disagreement grows with ACE's within-pass variability (r = 0.53 between
the two; median |ΔB| is 1.3 nT in the quieter half of passes and 2.7 nT in the
more disturbed half), as expected from ballistic propagation over about
1.4 × 10⁶ km. It also grows toward low altitude:

| altitude | \|B\| ratio | Bz RMS difference |
|---|---|---|
| >100 km | 1.04 | 1.4 nT |
| <25 km | 1.13 | 3.6 nT |

The low passes (Jan–Apr 1999) also had more variable IMF. Unmodelled crustal
field leaking into the uniform term, and wake-field enhancement near the
surface, cannot be separated with this comparison alone.

### Cross-track penalty: first result

Searching alpha_crosstrack (§3b) together with the other weights changed the
results as follows:

| | before | after |
|---|---|---|
| CV RMSE, held-out passes below 25 km | 1.50 nT | 0.95 nT |
| Br CV RMSE | 1.37 nT | 0.54 nT |
| background striping index at 18.7 km (Br / Bθ / Bφ) | 3.19 / 1.60 / 2.60 | 1.64 / 1.28 / 1.39 |

### Refinement with an untouched test set (`refine_crosstrack.py`)

**Setup.**

* **Test passes:** 20% of the lowest-band passes (11 passes) are set aside
  (`test_fraction`, fold `TEST_FOLD`). They are never trained on and never
  in the CV folds.
* **Variants:** each has data weights fixed and α_l2 and α_crosstrack
  searched (10 + 20 evaluations).
* **Selection:** by CV only. The winner gets a full warm-started search of
  all weights.

**Results.** Test is the RMSE of the final model on the 11 test passes.

| variant | CV (nT) | test (nT) | background stripes Br / Bθ / Bφ (18.7 km) | parameters |
|---|---|---|---|---|
| reference weights, gradient @ 0 km | 0.830 | 1.390 | 1.53 / 1.37 / 1.27 | 4377 |
| gradient @ 10 km | 0.834 | 1.390 | 1.54 / 1.32 / 1.35 | 4377 |
| gradient @ 20 km | 0.953 | 1.506 | 2.12 / 1.22 / 2.02 | 4377 |
| curvature @ 0 km | 0.835 | 1.393 | 1.56 / 1.38 / 1.29 | 4377 |
| curvature @ 10 km | 0.832 | 1.388 | 1.42 / 1.22 / 1.32 | 4377 |
| curvature @ 20 km | 0.912 | 1.450 | 1.78 / 1.13 / 1.78 | 4377 |
| grid 12.5 km / 5 km deep | 0.827 | 1.388 | 1.57 / 1.36 / 1.30 | 2796 |
| grid 10 km / 10 km deep | 0.833 | 1.393 | 1.61 / 1.40 / 1.30 | 4362 |
| grid 8.5 km / 5 km deep | 0.846 | 1.394 | 1.60 / 1.42 / 1.26 | 6024 |
| **full search, 12.5 km grid, gradient @ 0 km** | **0.825** | **1.389** | | 2796 |
| sparse phase-space atoms (`run_phase_space.py --test-fraction 0.2`) | 0.815 | **1.382** | 1.06 / 1.21 / 0.83 | 27,324 atoms |

Test RMSE by component: final cross-track model Br 0.487 / Bθ 1.781 /
Bφ 1.542 nT; atoms Br 0.464 / Bθ 1.782 / Bφ 1.530 nT.

**Conclusions.**

* **The method has plateaued.** Apart from evaluating the penalty at 20 km
  (worse), the variants agree within 0.5% on the test set. The 12.5 km grid
  matches the 10 km grid with a third fewer parameters.
* **The test passes are harder than the CV folds** (about 1.39 vs 0.83 nT for
  every variant). Every variant moves together, so this is the test sample,
  not overfitting.
* **The sparse atoms are marginally better** on the test set (Br −5%,
  gradients −4%, overall −0.5%) and are essentially stripe-free.
* **Bθ dominates every model's test error identically (1.78 nT).** Bθ is the
  north-south component, along the tracks. Further gains need a better
  per-pass external-field model in that component, not a different source
  regularization.

### Spline external-field models for Bθ (`compare_external.py`): negative result

**Modes.**

* `spline_theta`: drift plus a cubic B-spline in time on local Bθ only.
* `spline`: drift plus the spline on all components.
* Both project the external field out of the gradient rows as well as the
  vector rows. A time-varying field does not cancel in 5 s differences.

**How models are compared.** Every model is scored with the *same*
constant-plus-drift removal on held-out vectors, plus raw along-track
differences. The model's own spline removal ("self") is listed only to show
the trap: it lowers the score by itself.

**Setup.** 12.5 km cross-track system; α_l2 and α_crosstrack re-searched per
model; same CV folds and 11 test passes.

| external model | CV | test (Br / Bθ / Bφ) | test gradients | self-scored test Bθ | stripes Br / Bθ / Bφ |
|---|---|---|---|---|---|
| linear drift | **0.825** | **1.389** (0.486 / 1.781 / 1.541) | **0.564** | 1.781 | 1.57 / 1.31 / 1.33 |
| spline_theta, 120 s knots | 0.851 | 1.416 (0.515 / 1.814 / 1.569) | 0.568 | 0.891 | 2.13 / 1.37 / 1.89 |
| spline_theta, 60 s | 0.857 | 1.421 (0.528 / 1.827 / 1.561) | 0.567 | 0.640 | 2.31 / 1.50 / 1.89 |
| spline, 120 s | 1.001 | 1.483 (0.902 / 1.871 / 1.510) | 0.605 | 0.901 | 1.87 / 1.37 / 1.57 |
| spline, 60 s | 2.634 | 2.893 (3.569 / 2.826 / 2.093) | 1.396 | 1.793 | 0.55 / 0.79 / 0.53 |

**Interpretation.**

* **The Bθ residual is smooth along track.** A 60–120 s spline removes most of
  it from a pass (self-scored Bθ drops from 1.78 to 0.64–0.89 nT).
* **But removing it in training makes the crustal model worse** everywhere
  else, including Bθ itself and the gradients. Part of that smooth
  along-track Bθ is therefore crustal signal that the dipoles need.
* **Conclusion.** The remaining Bθ error is not something a per-pass
  external term can fix without discarding crustal information. It is either
  external variation inseparable from crustal Bθ at those along-track scales,
  or crustal structure between training tracks. **Linear drift remains the
  default.**

### Btheta diagnostics, quality weighting and a stratified test split

**What drives the Bθ error** (`diagnose_btheta.py`, 53 lowest-band passes,
per-pass held-out error, Spearman rank correlation):

| descriptor | Br | Bθ | Bφ |
|---|---|---|---|
| IMF contrast with neighbouring orbits | +0.11 | +0.18 (p 0.19) | **+0.33 (p 0.016)** |
| IMF drift within the pass | +0.14 | **+0.34 (p 0.012)** | +0.31 |
| detrended within-spin Brms | +0.12 | −0.01 (p 0.94) | −0.27 |

* **Neighbour IMF contrast** shows up in Bφ, as expected: inconsistent
  neighbours create east-west structure, which carries little Bθ.
* **Bθ follows IMF drift during the pass,** on timescales of minutes, which a
  5 s window cannot see.
* **Drift leaking into the gradients is ruled out.** Projecting the drift out
  of the 5 s differences (`project_gradient_drift`) changes test Bθ by
  only 1.781 → 1.769 nT.
* **The earlier 1.39 nT test score was a split artefact.** The random test
  draw contained disturbed passes (median drift 1.68 vs 0.94 nT per 100 s).

**Detrended within-spin Brms.** Plain within-spin RMS is inflated over
anomalies, because the crustal field changes across one 8 km spin window
(0.52 vs 0.30 nT inside vs outside the anomaly box). `spin_boxcar` therefore
also returns the RMS about a straight line in time (`brms_detrended_nt`;
0.26 vs 0.21 nT).

**Quality weighting (`quality_weighting.py`).** Samples are split into 3
classes per altitude band (`quality`, `quality_classes`), each with a
searched weight. The test passes and folds are stratified by per-pass IMF
drift (`stratify`).

| configuration | CV | test (Br / Bθ / Bφ) | test gradients | class weights (quiet → disturbed) |
|---|---|---|---|---|
| A: no quality weighting | 0.985 | 0.950 (0.540 / 1.343 / 0.783) | 0.469 | 1 |
| B: detrended Brms classes | 0.986 | 0.951 (0.546 / 1.337 / 0.794) | 0.482 | 1 / 1.75 / 0.56 |
| C: per-pass drift classes | **0.977** | **0.939** (0.503 / 1.330 / 0.789) | **0.466** | 1 / 0.37 / 0.28 |

**Findings.**

* **The stratified split removes the earlier CV-test gap** (0.98 vs 0.95,
  against 0.83 vs 1.39 before).
* **Brms weighting does nothing.**
* **Drift weighting down-weights disturbed passes as expected** and improves
  the test set by 1.2% overall and 7% in Br. It barely changes Bθ.
* **Bθ is concentrated in the high-drift test passes:** about 2.0 nT there,
  against 0.7–1.2 nT for the rest, in every configuration. It is unexplained
  external variation in those passes' own data, which no crustal model or
  weighting can predict.

### Identifying and excluding disturbed passes (`exclude_disturbed.py`)

**Per-pass disturbance metrics** (none uses held-out errors):

* IMF drift;
* *nonlinear residual*: the RMS misfit after removing the reference crustal
  prediction and the pass's own constant + drift field, in Bθ and in all
  components;
* ACE field variability during the pass.

**Rank correlation with per-pass held-out error:**

| metric | Br | Bθ | Bφ |
|---|---|---|---|
| nonlinear residual, Bθ | +0.58 | **+0.98** | +0.59 |
| nonlinear residual, all components | +0.62 | **+0.93** | +0.79 |
| drift | +0.14 | +0.34 | +0.31 |
| ACE | +0.31 | +0.23 | +0.12 |

The nonlinear residual identifies the bad passes almost perfectly. This is
partly by construction: it is the pass's own misfit to a model that barely
depends on any single pass.

**Excluding the top 10/20/30% of passes from training.** The drift-stratified
split is used, and every configuration is scored on all held-out passes.

| configuration | CV (all held-out) | test |
|---|---|---|
| none | 0.985 | 0.950 |
| drift top 10 / 20 / 30% | 0.985 / 0.988 / 0.996 | 0.946 / 0.945 / 0.936 |
| nonlinear Bθ top 10 / 20 / 30% | 0.987 / 0.990 / 0.997 | 0.959 / 0.951 / 1.010 |
| nonlinear all top 10 / 20 / 30% | 0.987 / **0.979** / 0.980 | 0.934 / 1.004 / 0.984 |
| ACE top 20% | 0.996 | 0.989 |

**The same quiet test passes, scored with and without exclusion.**

* **Bθ is unchanged** (within ±0.03 nT) except for one configuration that is
  worse.
* **Br moves both ways:** for example 0.454 vs 0.529 (drift 30%) but
  0.748 vs 0.576 (nonlinear all 20%).

**Conclusions.**

* **Hard exclusion gives no reliable gain.** CV does not favour it; the one
  CV-preferred variant (nonlinear all 20%) is worse on test; the test changes
  are inconsistent across thresholds.
* **The quiet passes' Bθ error is not caused by disturbed passes in
  training.** Each pass's Bθ error comes from that pass's own external
  variation.
* **Use the nonlinear residual as a per-pass quality flag** (for reporting
  and for interpreting maps), not as an exclusion rule. Soft drift-class
  down-weighting (test 0.939) is the better way to reduce disturbed passes'
  influence.

### Per-pass quality flag (`pass_quality`)

**Rule.** A pass is flagged when its Bθ nonlinear residual exceeds its
altitude band's median by more than 2 robust standard deviations *and* by at
least 25%. Passes under 60 samples get status `short` and are not judged.

**Calibration** (42 passes outside the test set, held-out errors from an
earlier split):

* The rule flags 14% of passes, which hold 54% of the held-out Bθ squared
  error (median 2.1 vs 0.6 nT).
* An all-component residual at z > 2.5 flagged only 2 passes (15% of the
  error).
* A log-scale z flagged none.

**On the adopted model.** 39 of 224 passes are flagged (6 / 13 / 8 / 12 by
band) and 13 are short. One test pass is flagged; it alone carries Bθ
2.87 nT, against 0.94 nT for the 10 quiet test passes.

**Use.** For reporting and for judging map reliability. Excluding flagged
passes from training did not help (see above).

**Outputs.** `pass_quality.csv` (drift, nonlinear residuals, robust z,
status), `pass_flagged` in `predictions.csv`, and test scores split by flag
in the run summary.

## Assumptions and limits

* **Pseudocalibration:** empirical calibration transfer, validated only against
  5 s averages. Native-rate fluctuations are unvalidated; the spin boxcar
  keeps only what the 5 s validation covers.
* **Attitude:** orbit-average spin axis with about 1° stated uncertainty. In a
  20 nT field that is about 0.35 nT of rotation error.
* **Noise model:** the sigma is assumed. Correlations between overlapping
  boxcars and shared difference endpoints are ignored. The row-count
  normalization and the searched weights absorb the overall scaling, but no
  formal uncertainties are produced.
* **External fields:** only a spatially uniform field per pass (optionally
  drifting linearly) is modelled. Wake-boundary gradients, diamagnetic
  compression and induced fields are not. Wake/tail selection follows
  moonbroom's cone; it is not Ravat's §3.1 selection.
* **Scale:** dense regional normal equations. Memory is about
  8·P²·(number of groups + fold groups) bytes with P = 3 × dipoles. The default
  12°×13° region at 10 km spacing (1,459 dipoles) needs about 10 GB. A
  global model would need tiling or a matrix-free solver.

## Run

```bash
python data/lp9hz_gradient/run.py --plot
```

Defaults:

* archive: `/Volumes/T9/moon/lp_mager_pseudocal/data/mag_9hz_pcal`;
* attitude: `~/Projects/moon/LP_mag/sc_info/attitude/DATA`;
* kernels: moonbroom's `lp_ask` SPKs, LSK and DE440s, plus this repo's
  `pck00010.tpc`;
* region: Reiner Gamma (296–308°E, 1–14°N).

The regional dataset is cached as `output/.../dataset_9hz.csv`, with a JSON
provenance file; `--rebuild` rescans the archive.

Outputs:

| File | Contents |
|---|---|
| `dipoles.csv` | moments in XYZ and r/θ/φ |
| `solution.npz` | reloadable with `predict_dipole_grid_field` |
| `search_history.csv` | every weighting scheme evaluated |
| `l1_search.csv` | the α_l1 search |
| `band_metrics.csv` | per-band and per-component metrics |
| `predictions.csv` | every sample, with its fold and whether it was scored |
| `screening.csv` | rows rejected by outlier screening |
| `fit.json` | selected weights, CV scores, timings |
| `maps.npz` | maps at the surface and at the lowest-band altitude |
| `map_*.png`, `search_and_altitude.png` | with `--plot` |

Compare the fitted per-pass external fields with ACE (downloads and caches ACE
MAG/SWEPAM 64 s data from izw1.caltech.edu; NASA CDAWeb was unreachable):

```bash
cd data/lp9hz_gradient && python compare_ace.py output/reiner_gamma_imf_linear
```

This writes `external_vs_ace.csv`, `external_vs_ace_stats.csv`,
`external_vs_ace.png` and `external_vs_ace_passes.png` into the run directory.

Validation:

```bash
PYTHONPATH=src python -m unittest tests.test_lp9hz tests.test_gradient_dipole -v
```

The tests check:

* the Fortran kernel against the potential gradient and against the existing
  `dipole_field` routine;
* that the group/fold normal equations equal a dense weighted least-squares
  solve, including fold subtraction;
* that CV holds out whole lowest-band passes;
* that the search never loses to the neutral scheme;
* that a synthetic recovery shows the expected amplitude growth toward low
  altitude;
* PDS4 label reading, the spin filter and quality bits, and the SCD→SEL
  rotation (when kernels are present).
