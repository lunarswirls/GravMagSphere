# Underflow check for the Schmidt sweep

After [the resolution sweep](../README.md#reproduce-the-manuscript-experiments), run the following from the repository root with the same compiler, build environment, and number of OpenMP threads.

```sh
python diagnostics/harmonic_validation/normalization_validation.py --underflow
python -m unittest discover -s tests -p test_schmidt.py -v
```

The audit reads the saved field arrays from `diagnostics/solver_convergence/output/resolution/` or the directory specified by `GRAVMAG_FIELDS`. It compiles a temporary copy of the transform with IEEE flag checks on each OpenMP worker. It leaves the production Fortran files and their warning settings unchanged. The checks count degree/order pairs in which a flag was set during each stage, not individual arithmetic operations. A single pair can raise flags at multiple stages and at multiple latitudes.

The Legendre recurrence stores two scaled states with a shared exponent at each latitude. Only a separate copy is converted to ordinary double precision for projection. Near a pole, a high-order function can round to zero in that copy while the recurrence retains enough information to reach a representable value later. The regression test compares such values, their derivatives, and their quotients by the sine of colatitude against a 120-decimal-digit Jacobi calculation at the first latitude node for degrees 180, 360, 720, and 1440.

The audit computes the projection twice for every degree/order pair. The second path multiplies the basis by 2^960 before conversion, includes one more exponent bin (−3), and divides out the scale after the latitude sum and normalization. This extends the range of tiny contributions without increasing mantissa precision. It checks every complex projection for finiteness and exact numerical equality, uses the second path for synthesis, then compares all Cartesian components with the original executable's saved fields. The scale is specific to these experiments. Applying it to arbitrarily large amplitudes could cause overflow.

The audit writes `output/underflow/audit.csv`. The stage columns are `before_conversion` (including recurrence advancement), `conversion` (Schmidt values), `projection` (weighted Fourier products and sum), and `shifted` (the expanded-range calculation). It stops on an unexpected flag, coefficient difference, or field change. The archived table is [audit.csv](results/audit.csv).

In the 303 archived runs, the original conversion and projection raised underflow in 177 runs, covering every tested case at degrees 180, 360, 720, and 1440. No flags appeared before conversion or in the shifted path. All 59,294,970 complex projections and 44,541 saved field components agreed exactly in double precision. The relative vector errors were unchanged. This check covers the finite-source sweep through degree 1440 only.
