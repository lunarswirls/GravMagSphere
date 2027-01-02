# Native high-degree validation

These results apply to Schmidt semi-normalized harmonics, now `spectral` option 2. The original source hashes and timings are preserved. The rerun script uses `solver="spectral"` with `solver_options={"normalization": 2, ...}`.

Results are kept in two folders. `macbook/` holds the archived laptop sweep, which reaches degree 10,000; its full stopping record is in `macbook/limits.json` and `macbook/attempts.csv`. `cluster/` holds the [Kebnekaise runs](#cluster-runs-on-kebnekaise-cluster), which extend the same protocol through degree 28,000 and complete it at the indexing limit, degree 46,339.

Run from the GravMagSphere repository using the existing `gravmagpy` Python environment:

```sh
OMP_NUM_THREADS=8 MPLBACKEND=Agg python diagnostics/native_high_degree/native_high_degree.py
```

New results go to `diagnostics/native_high_degree/output/`. Set `GRAVMAG_NATIVE_DESTINATION` to use another directory.

A single integer argument runs only that degree. With no argument, the script tries 600, 1200, 2800, 4096, 5600, 8192, 10000, 11200, 14000, 18000, and 22000, stopping at the first failed check or resource bound. The limit is 1800 wall seconds for the entire protocol at each degree, including both source-field modes. The estimated workspace ceiling is 32768 MiB. The implementation's default workspace limit is 16384 MiB. The validation explicitly raises it while leaving half of the machine's 64 GiB physical memory outside this estimate.

Each completed degree includes:

- Independent Jacobi-polynomial references at 80 and 160 decimal digits for six selected degree/order/colatitude combinations
- A full-bandwidth vector synthesis/analysis roundtrip with every coefficient populated, including both Fourier directions
- Public gravity and magnetic calculations compared with analytical point-mass and dipole fields at 25 observations

The test thresholds are 2e-9 for scaled individual function differences and maximum coefficient differences, 2e-10 for the relative coefficient norm, and 2e-9 for each relative source-field norm. Actual errors, not just threshold outcomes, are stored in `multiprecision.csv`, `results.csv`, and `summary.csv` in each results folder. All values use Schmidt semi-normalization without the Condon–Shortley phase.

Method references include [Fukushima (2012), extended-exponent arithmetic](https://doi.org/10.1007/s00190-011-0519-2), [Sneeuw (1994), quadrature and least squares](https://doi.org/10.1111/j.1365-246X.1994.tb03995.x), and [Schaeffer (2013), spherical-harmonic transforms](https://doi.org/10.1002/ggge.20071). The manuscript gives the implemented recurrence, vector projection, and degree filter explicitly.

Each `degree_*` directory preserves source input cards, predictions, analytical reference arrays, diagnostic output, selected multiprecision values, and metadata. Completed runs record the compiled executable hash. Random coefficients use the seed 19102026 plus degree. Grids have degree+1 Gauss–Legendre latitudes and a power-of-two longitude count at least 2*degree+1. Coefficient arrays and global grids are regenerated to avoid multi-gigabyte archives.

`process_peak_mib` is the worker's lifetime peak RSS. `child_peak_mib` is its largest child-process peak. They are not a simultaneous process-tree sum. Reported timings are single executions, not repeated performance distributions. The native functions and transforms also have independent regression checks in `tests/test_schmidt.py`. The source checksums in `macbook/source_checksums.csv` identify the implementation evaluated in the laptop sweep. The manuscript package also contains the complete source snapshot.

### Archived laptop sweep (`macbook/`)

![Accuracy and runtime](macbook/native_high_degree.png)

Apple M4 Max, 8 OpenMP threads, 1800 s per degree, 32768 MiB workspace limit. Errors are relative Euclidean norms.

| Degree | Status | Roundtrip | Gravity | Magnetic | Total (min) | Peak RSS (GiB) |
|---:|---|---:|---:|---:|---:|---:|
| 600 | passed | 3.48e-14 | 9.18e-14 | 9.46e-13 | 0.02 | 0.14 |
| 1,200 | passed | 6.97e-14 | 3.50e-13 | 9.69e-13 | 0.07 | 0.22 |
| 2,800 | passed | 1.83e-13 | 1.28e-12 | 1.61e-12 | 0.69 | 0.67 |
| 4,096 | passed | 2.93e-13 | 2.46e-12 | 2.33e-12 | 2.18 | 1.31 |
| 5,600 | passed | 3.91e-13 | 4.61e-12 | 3.85e-12 | 5.18 | 2.34 |
| 8,192 | passed | 5.93e-13 | 5.01e-12 | 8.83e-12 | 15.52 | 4.88 |
| 10,000 | passed | 6.13e-13 | 9.92e-12 | 9.29e-12 | 27.79 | 7.21 |
| 11,200 | 1800 s limit | — | — | — | 30.00 | — |

At degree 11,200 the 1800 s limit expired during the magnetic source test. `macbook/hardware.json` and `macbook/provenance.json` record the machine and software.

## Cluster runs on Kebnekaise (`cluster/`)

[cluster_high_degree.py](cluster_high_degree.py) is `native_high_degree.py` with two environment overrides. `GRAVMAG_NATIVE_TIMEOUT_S` replaces the 1800 s per-degree limit, and zero or less removes it. `GRAVMAG_NATIVE_DEGREES` replaces the sweep degrees with a comma-separated list. Without them it runs the archived protocol. `limits.json` records the limit used, with `null` for none.

Every run used 128 OpenMP threads, GNU Fortran 14.2.0 and a 400 GiB Slurm memory allocation, which was also the workspace limit. The EPYC 9754 runs used one socket of a Zen4 node (Ubuntu 22.04 image, numpy 2.3.1). The EPYC 7763 run used both sockets of a Zen3 node (numpy 2.4.3). The two platforms build different executables from the same source, recorded as `executable_sha256` in each `metadata.json`.

| Degree | Job | Processor | Limit (s) | Status | Roundtrip | Gravity | Magnetic | Total (min) | Peak RSS (GiB) |
|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| 600 | 49016514 | EPYC 9754 | 3600 | passed | 1.80e-13 | 8.74e-14 | 9.47e-13 | 0.04 | 0.15 |
| 1,200 | 49016514 | EPYC 9754 | 3600 | passed | 3.36e-13 | 3.51e-13 | 9.71e-13 | 0.07 | 0.23 |
| 2,800 | 49016514 | EPYC 9754 | 3600 | passed | 9.60e-13 | 1.30e-12 | 1.62e-12 | 0.30 | 0.74 |
| 4,096 | 49016514 | EPYC 9754 | 3600 | passed | 1.38e-12 | 2.45e-12 | 2.32e-12 | 0.74 | 1.43 |
| 5,600 | 49016514 | EPYC 9754 | 3600 | passed | 1.89e-12 | 4.61e-12 | 3.85e-12 | 1.58 | 2.46 |
| 8,192 | 49016514 | EPYC 9754 | 3600 | passed | 2.75e-12 | 5.04e-12 | 8.86e-12 | 4.36 | 5.10 |
| 10,000 | 49016514 | EPYC 9754 | 3600 | passed | 3.29e-12 | 9.95e-12 | 9.29e-12 | 7.51 | 7.43 |
| 11,200 | 49016514 | EPYC 9754 | 3600 | passed | 3.82e-12 | 1.04e-11 | 1.46e-11 | 10.24 | 9.23 |
| 12,800 | 49016514 | EPYC 9754 | 3600 | passed | 4.34e-12 | 1.08e-11 | 1.58e-11 | 14.94 | 11.95 |
| 14,000 | 49016514 | EPYC 9754 | 3600 | passed | 4.65e-12 | 1.13e-11 | 1.56e-11 | 19.17 | 14.22 |
| 16,384 | 49016514 | EPYC 9754 | 3600 | passed | 5.54e-12 | 2.34e-11 | 2.56e-11 | 30.60 | 19.57 |
| 18,000 | 49016514 | EPYC 9754 | 3600 | passed | 6.02e-12 | 2.44e-11 | 2.75e-11 | 40.60 | 23.50 |
| 20,000 | 49016514 | EPYC 9754 | 3600 | per-degree limit | 6.83e-12 | 2.54e-11 | — | 60.00 | 28.88 |
| 20,000 | 49019572 | EPYC 7763 | 10800 | passed | 6.83e-12 | 2.54e-11 | 2.72e-11 | 64.63 | 28.80 |
| 22,000 | 49019572 | EPYC 7763 | 10800 | passed | 7.46e-12 | 2.61e-11 | 2.66e-11 | 85.55 | 34.75 |
| 24,000 | 49019572 | EPYC 7763 | 10800 | passed | 8.07e-12 | 2.70e-11 | 2.99e-11 | 108.33 | 41.26 |
| 26,000 | 49019572 | EPYC 7763 | 10800 | passed | 8.70e-12 | 2.76e-11 | 4.53e-11 | 138.67 | 48.34 |
| 28,000 | 49019572 | EPYC 7763 | 10800 | passed | 9.45e-12 | 2.82e-11 | 4.68e-11 | 179.86 | 55.98 |
| 32,768 | 49019572 | EPYC 7763 | 10800 | Slurm job limit | — | — | — | — | — |
| 46,339 | 49016515 | EPYC 9754 | none | passed | 1.59e-11 | 6.20e-11 | 6.26e-11 | 2,021.57 | 153.00 |

Why each sweep stopped:

- **Job 49016514 (30 December 2026), degree 20,000.** The 3600 s limit expired during the magnetic source test. The function checks, the roundtrip and the gravity test had already passed.
- **Job 49019572 (1 January 2027), degree 32,768.** This job restarted the ladder at degree 20,000 with a 10,800 s limit per degree. Degree 28,000 passed in 10,792 s, 8 s inside that limit. The job's 12 h Slurm allocation then ended 2 h 20 min into degree 32,768, after its multiprecision checks passed and before the roundtrip finished, so `attempts.csv` has no entry for it. Runtime grows roughly as the cube of the degree, which predicts about 4.8 h for 32,768, beyond the 10,800 s limit. Degree 28,000 is therefore the highest degree completed within 3 h per degree on this hardware.
- **Job 49016515 (30 December 2026 to 1 January 2027), degree 46,339.** A separate run with no per-degree limit and a 48 h allocation. All four checks passed. The roundtrip took 17.37 h, the gravity test 8.23 h and the magnetic test 8.08 h. 46,339 is the highest degree the signed 32-bit coefficient indices support.

At degree 20,000 the interrupted EPYC 9754 run and the completed EPYC 7763 run give the same roundtrip and gravity errors to three significant figures.

Earlier attempts that were superseded (their files are not kept). The fix below was in the code copied to Kebnekaise on 30 December 2026 before jobs 49016514 and 49016515 were submitted, and it is in release `2027-01-01` (commit `eb7fca7`), the version the manuscript cites:

- **Job 48966245 (26 December 2026).** `OMP_NUM_THREADS` came from `nproc` in the batch step, which reported 1, so the ladder ran on one thread and stopped at the 3600 s limit at degree 5,600.
- **Job 48973002 (28 December 2026), degree 11,200.** The independent reference failed, not the solver: mpmath's hypergeometric `jacobi` did not converge (`hypsum() failed to converge`). `tests/native_support.py` now evaluates the symmetric Jacobi polynomials with a direct three-term recurrence (commit `eb7fca7`).

### Files

`cluster/` holds the complete output of the three runs in the table: `ladder_zen4_49016514/`, `ladder_zen3_49019572/` (including the partial `degree_32768/`) and `ceiling_zen4_49016515/`. Each run directory has the same layout as a local run. `cluster/summary.csv` combines every attempt above.

[plot_cluster_high_degree.py](plot_cluster_high_degree.py) rebuilds `cluster/summary.csv` and draws `cluster/native_high_degree.pdf`, the manuscript's Figure S1. The figure shows the ladder through degree 28,000, with degrees 20,000 to 28,000 from the EPYC 7763 run as open symbols, and the separate degree-46,339 run. Pass `--manuscript PATH/TO/figures` to copy the figure into the manuscript.

```sh
python diagnostics/native_high_degree/plot_cluster_high_degree.py --manuscript ../GravMagSphere-methodology/figures
```

## Strong scaling at degree 10,000

[thread_scaling.sbatch](thread_scaling.sbatch) runs the full validation on one
Kebnekaise Zen4 node. Submit from the checkout root with
`sbatch -A ACCOUNT diagnostics/native_high_degree/thread_scaling.sbatch`.
The [driver](thread_scaling.py) rotates the order of 16, 32, 64 and 128 threads
over three repeats. Each trial uses a nested subset of the allocated CPUs,
the same random coefficients, and the same executable. A failed accuracy
check stops the experiment. The Slurm time limit covers all twelve trials.

Each job writes to `diagnostics/native_high_degree/output/scaling_<job-id>/`.
`trials.csv` records total wall time, individual stage times, relative errors
and peak process memory. `medians.csv` is refreshed after each complete round.
Speedup is the 16-thread median divided by the median for the given thread
count. Relative efficiency is that speedup multiplied by 16 and divided by
the thread count. The total includes worker startup and reference checks, so
it can exceed the sum of the three stage times.
