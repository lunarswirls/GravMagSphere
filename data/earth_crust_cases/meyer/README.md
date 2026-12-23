# Meyer regional crust reconstruction

The [reconstructed field](output/reconstruction/comparison.png) at 450 km
is **positive at all 260 central US sample points**, ranging from +2.48 to
+9.87 nT. Dashed boxes mark the central US sample (33–42°N, 110–85°W).
The broad US high agrees qualitatively with the paper. Differences
remain in the Gulf of Mexico, Caribbean and near the northern edge. The
[coverage tests](coverage.md) show how omitting sources outside the map
can suppress both marine lows.

## Source and reconstruction

I transcribed the [original Göttingen scan of Figure 1](https://gdz.sub.uni-goettingen.de/id/PPN1015067948_0052?tify=%7B%22pages%22%3A%5B78%5D%7D)
from [Meyer et al. (1983), pp. 72–76](https://journal.geophysicsjournal.com/JofG/article/download/166/126#page=2).
[figure1.txt](figure1.txt) contains 20 rows of 40 two-degree cells. Circled
codes fill the unlabeled cells in their region, X represents class 10.
Some coastlines overlap digits, so individual readings may be uncertain.
I found no complete digital file for the 16,200 global cells of CRST-D-07-11.
Only the 800 mapped cells enter this run. No synthetic exterior was added.

Figure 2 supplies the depths and magnetization codes. Table 1 supplies the
magnetizations at 50,000 nT. Following equations 2–4, the script evaluates
the original IGRF-1 field at each block center at epoch 1965.0, scales the
magnetization by local intensity divided by 50,000 nT and multiplies by
the spherical sector volume. There are 956 nonzero blocks after excluding
water and zero-magnetization layers. The reconstruction and the 450 km
comparison apply the paper's 70° angular cutoff at each observer. The maximum change from including all
available cells at 450 km is 0.008 nT.

| 450 km quantity | Reconstructed range | Published contour levels |
|---|---:|---:|
| ΔF | −3.79 to +11.75 nT | −3 to +8 nT |
| Downward Z | −2.43 to +13.22 nT | −4 to +9 nT |

## Check against the published maps

The [contour comparison](output/reconstruction/contour_levels.csv) uses the
outermost labeled contours in [Meyer et al. (1983), pp. 75–76, Figs. 3–4](https://journal.geophysicsjournal.com/JofG/article/download/166/126#page=5).
Those contours do not specify the extrema. Of 3,321 samples, 318 exceed
+8 nT in ΔF and 226 exceed +9 nT in downward Z.

The [regional sign check](output/reconstruction/regional_signs.csv) tests
the broad positive and negative areas described on page 75. The sampling
windows are our selections. The paper describes Z directly and reports
a similar pattern shifted south for ΔF. Each count gives the number of grid
points with the expected sign within the same window for both fields.
These counts describe the reconstruction. Both marine windows straddle
the published ΔF zero contour, so a fully negative box would overstate
the extent of the low. The [meridian profiles](output/coverage/profiles.png)
compare zero crossings directly.

| Sample area | Expected sign | Downward Z | ΔF |
|---|---|---:|---:|
| Central US | Positive | 260/260 | 260/260 |
| Western Atlantic | Negative | 36/36 | 36/36 |
| Gulf of Mexico | Negative | 15/20 | 0/20 |
| Caribbean | Negative | 0/18 | 0/18 |

Removing the outermost 2° ring changes
ΔF by 1.82 nT RMS across the grid and 0.19 nT RMS in the central US sample,
which stays positive throughout. This check cannot bound the contribution
from the missing global sources.

## Input and verification

The [regional input](meyer_north_central_america_reconstruction.in) contains
956 magnetized blocks across 800 cells in North and Central America.
The [shared generator](../generate_earth_crust_cases.py)
reads [block_moments.csv](block_moments.csv) offline. It divides each moment
by the solver's midpoint volume so the solver recovers the spherical sector
moment with one dipole per block. Use a radius of **6371.2 km**. The native
400 km solver run includes all 956 blocks on a 1° grid of 3,321 observers.

Follow the [shared setup](../README.md), then run these commands from
`data/earth_crust_cases/meyer/`. Download the IGRF-1 coefficients once.

```sh
mkdir -p reference
curl -fsSL https://www.ngdc.noaa.gov/IAGA/vmod/prevmodels/IGRFGEN1.DAT -o reference/IGRFGEN1.DAT
python run_benchmark.py
python meyer_reconstruction.py
```

The benchmark writes [baseline maps](output/comparison.png) and
[summary statistics](output/summary.csv). The reconstruction script
verifies the input's source positions and moments against
the Figure 1 reconstruction and compares ΔF and downward Z at 450 km to
within 10⁻⁸ nT. It writes the [dipole moments](output/reconstruction/dipoles.csv)
and [400 and 450 km results](output/reconstruction/summary.csv).
To regenerate both `block_moments.csv` and the input after editing the
transcription, run `python meyer_reconstruction.py --rebuild`.

## Sensitivity to the inducing field

For the optional sensitivity test, download two additional coefficient files
once into this case's `reference/` and run

```sh
curl -fsSL https://www.ngdc.noaa.gov/IAGA/vmod/prevmodels/IGRFGEN3.DAT -o reference/IGRFGEN3.DAT
curl -fsSL https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf14coeffs.txt -o reference/igrf14coeffs.txt
python meyer_induction.py
```

The [four maps](output/induction.png) hold the mapped crustal classes and
depths fixed. The first uses the input file. For each alternative, the
script recalculates magnetization from Table 1 and uses the same reference
field for ΔF at 450 km. All four runs give positive ΔF throughout the central
US sample. Relative to IGRF-1, the grid-wide RMS change is 0.008 nT for
DGRF 1965, 0.142 nT for IGRF-3 1980 and 0.141 nT for DGRF 1980.
The [summary](output/induction.csv) and [grids](output/induction.npz)
include ΔF and downward Z.

## Standalone spectral solver

From the repository root, run

```sh
./examples/build_gravmag_tools.sh
./examples/gravmag_sphere_spectral 6371.2 data/earth_crust_cases/meyer/meyer_north_central_america_reconstruction.in "" 5 1 7 13 0.05 4 1 1 1 0
```
