# Mayhew North American equivalent layer

The [reconstructed model](output/reconstruction/comparison.png) gives a
**+20.28 nT** total-field maximum over Kentucky–Tennessee at 36°N, 85°W and
320 km altitude. Dashed boxes mark the Kentucky–Tennessee sample
(35–39°N, 88–83°W). Omitting the 261 flagged entries lowers the maximum
in this window to +13.71 nT. The full-grid change is 1.00 nT
RMS. This omission test also removes real magnetic sources, so it measures
sensitivity and does not provide an uncertainty interval.

## Check against the final report

The [Table 1 check](output/reconstruction/table1_checks.csv) tests nine
signed source contrasts against readings from the [NASA scan](https://ntrs.nasa.gov/api/citations/19830006295/downloads/19830006295.pdf#page=41)
on PDF pages 47, 54, 57, 58 and 61. All nine match at the printed precision.
For example, the entries at (40, 10) and (40, 14) give −0.900 and
+1.167 A/m after converting from tenths of A/m. These spot checks leave
uncertainty in the rest of the transcription.

The [320 km rerun](output/reconstruction/summary.csv) spans −11.25 to
+20.28 nT in ΔF. [Figure 6 and its caption](https://ntrs.nasa.gov/api/citations/19830006295/downloads/19830006295.pdf#page=20)
use the earlier 136 km array. Table 1 describes the final contrast map in
Figure 9. The Kentucky–Tennessee high is a spatial check. The report supplies
no directly comparable 320 km grid for a pointwise test of Table 1.

## Run the reconstructed input

[mayhew_north_america_equivalent_layer.in](mayhew_north_america_equivalent_layer.in)
contains one source for each of the 1,460 defined Table 1 positions. Card 5
holds the signed contrast in A/m and the planet-fixed angles of the 1980
main field. Card 7 sets the angular widths to give 100 × 100 km at the
midpoint of each 40 km layer. Use one dipole per cell.

**Pass 6391.2 km to the spectral executable.** The card format requires
positive thickness and nonnegative depths. This choice puts the midpoint
of the 0–40 km depth range at 6371.2 km, the physical Earth radius.
The input retains the original 2° output grid at 400 km above Earth.
Card 2 encodes 380 km above the solver datum. For a different physical
altitude, subtract 20 km when setting Card 2.

Follow the [shared setup](../README.md), then run these commands from
`data/earth_crust_cases/mayhew/`. Download the IGRF-3 coefficients once.

```sh
mkdir -p reference
curl -fsSL https://www.ngdc.noaa.gov/IAGA/vmod/prevmodels/IGRFGEN3.DAT -o reference/IGRFGEN3.DAT
python run_benchmark.py
python mayhew_reconstruction.py
```

The [benchmark plot](output/comparison.png) shows the default hybrid field
at 400 km and the midpoint sum at 320 km. The last command independently
recomputes the source moments from the signed contrasts and NOAA IGRF-3,
checks each position and moment in the input, then compares both ΔF and
downward Z on the 320 km grid. It also runs the flagged-source omission test.

## Source and reconstruction

[Mayhew's NASA final report, Table 1](https://ntrs.nasa.gov/api/citations/19830006295/downloads/19830006295.pdf#page=41)
gives the model plotted in Figure 9. Section 2.2 describes the inversion of
pseudodata from a 136 km array on two offset 200 km grids, followed by averaging.
The table is the final gridded contrast model. The
[1982 paper, Figures 2 and 3](https://ntrs.nasa.gov/api/citations/19820016697/downloads/19820016697.pdf#page=6)
shows a separate 136 km field model and an earlier magnetization map based
on staggered 222 km inversions. The original inversion coefficients for
those two figures were not recovered. Agreement in spatial features is
the appropriate comparison here.

* [table1.csv](table1.csv) includes all 60 × 32 positions in printed order.
  The first 74 entries are on PDF page 42. Each of pages 43–64 has 83
  entries and the remaining 20 are on page 65. The 460 entries with value
  999 carry no source. Zero is a valid contrast.
* I read the scanned numbers using digit classifiers trained on the same
  typeface in the coordinate columns, with separate minus-sign detection
  and manual checks of outliers and obscured digits. The `check` flag marks
  low-confidence readings, weak signs, manual corrections or a printed rule
  through the sign area. `ocr` denotes the remaining readings. Both groups
  may contain errors. The local review sheets show the flagged cells beside
  their scan fragments ([1](reference/check_1.png),
  [2](reference/check_2.png), [3](reference/check_3.png)).
  These sheets are transcription records from the original scan, separate
  from the model script's outputs.
* Latitude and longitude are reconstructed by fitting an inverse Albers
  equal-area projection to the table's OCR coordinates with a robust loss.
  For one-based indices, use x = (i − 30.0003011)/63.7820561 and
  y = (101.657739 − j)/63.7820561. Longitude east is 264.999743° plus
  atan2(x,y)/n converted to degrees, wrapped at 180°. The Albers constants
  are n = 0.575049595, C = 1.31783636 and eccentricity 0.002991655.
  Coordinates are estimates. The printed spacing of 0.52434 inches at
  1:7,500,000 is approximately 100 km.
* The column `delta_m_tenths_apm` retains the printed units. Multiply by
  0.1 to get signed A/m and by (100 km)² × 40 km in SI units to get
  dipole moments. Positions are at the Earth's surface. Negative contrasts
  reverse the direction. I used the 1980.0 main field of NOAA's IGRF-3 for
  both orientation and ΔF, an approximation to the historical processing.
  The two added columns `igrf3_inc_deg` and `igrf3_dec_deg` are derived
  from that field at each site (positive down and east of north). They
  let the shared generator reproduce the cards offline. They are separate
  from the published magnetization values.

The [source moments](output/reconstruction/dipoles.csv) are read back by
the solver. The [summary](output/reconstruction/summary.csv) gives regional
ΔF ranges of −11.25 to +20.28 nT at 320 km and −7.35 to +11.99 nT at 400 km.
Both runs use the same half-degree grid as the earlier 320 km test.

## Standalone spectral solver

From the repository root, run

```sh
./examples/build_gravmag_tools.sh
./examples/gravmag_sphere_spectral 6391.2 data/earth_crust_cases/mayhew/mayhew_north_america_equivalent_layer.in "" 12 1 15 31 0.05 4 1 1 1 0
```
