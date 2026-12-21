# Advanced data workflows

Start with the [introductory examples](../examples/README.md) for a small forward model. The cases here use larger source grids or spacecraft observations. Run commands from the repository root.

| Workflow | What it covers | Inputs |
|---|---|---|
| [Earth crust](earth_crust_cases/README.md) | Equivalent sources from a regional anomaly to a 32,400-cell global model | Included input decks and generator |
| [Seafloor spreading](seafloor_spreading_cases/README.md) | Magnetic stripes, transform faults and polygonal bodies | Included synthetic St. Paul models |
| [Lunar Prospector 9 Hz](lp9hz_gradient/README.md) | Along-track gradients and regional magnetic inversion | External observations and SPICE kernels, described in the [method guide](../docs/lp9hz_gradient.md) |
| [Ravat 2020 comparison](ravat2020_full_expansion_comparison.ipynb) | Compare a degree-450 spherical harmonic expansion with the global and Reiner Gamma fields | Local COF and DAT files in `Ravat_etal_2020/` |

## Ravat 2020 local files

Open the notebook from `data/` or the repository root with NumPy, pandas, Matplotlib and pyshtools installed. It reads `LP1999_L1_d450.cof`, `Ravatetal_JGR2020_LunarL1MagneticModelFields_LPgrad.dat` and `Ravatetal2020_LunarL2resL1_ReinerGamma_Brtptot.dat` from `data/Ravat_etal_2020/`. These files are local and excluded from Git. Missing files raise an error without a download attempt. The notebook saves results under `Ravat_etal_2020/comparison_outputs/`.

## Results

Generated results stay in each case's own output directory. For an inversion that can run with synthetic observations, see the [Ravat diagnostic](../diagnostics/README.md#regional-ravat-inversion).
