# Seafloor spreading magnetic test cases

These inputs provide progressively more complex finite-volume magnetic models for an Earth-radius sphere. Run them with `rsphere_km=6371.2`.

## Check the three cases

Run `python data/seafloor_spreading_cases/check_cases.py` from the repository root.
Append an input stem such as `st_paul_symmetric_stripes` to check a single case.
The script saves each volume solution in `output/<stem>_quadrature.txt`, grid and
body statistics in `output/<stem>_summary.csv` and `output/<stem>_bodies.csv`, and
the map in `figs/<stem>_quadrature_bxyz.png`. Existing unsuffixed tables are left alone.

For each grid point the script sums the Cartesian vectors from all bodies before
computing the magnitude. It checks grid coordinates, body IDs and magnitudes,
then increases the Gauss–Legendre orders (radius, latitude, longitude) from
(6, 32, 80) to (8, 40, 104) for the shallow reference block and from (5, 32, 32)
to (6, 40, 40) for the two stripe models. All runs use one subdivision.
The maximum vector change was 1.73 × 10⁻⁶ nT for the reference block and below
8 × 10⁻⁸ nT for the other two cases. The RMS differences use direct
summation at refinement 2 against the finer volume integral. The check fails if
the quadrature change exceeds 10⁻⁵ nT or the direct vector differs by more than
2 nT for any body or the total. These are numerical regression thresholds for
these grids. The stripe models' spectral results come from separate default runs.

## Cases

### `st_paul_reference_body.in`

Run `python data/seafloor_spreading_cases/check_cases.py st_paul_reference_body`
to regenerate the spherical field and the Figure A1a–d comparison.

[Sichler & Hékinian (2002), Appendix A, paragraph 32](https://doi.org/10.1029/2001JB000401)
describes a synthetic prism extending 10 km east–west and 4 km north–south,
with a uniform 10 A/m magnetization at depths of 1–2 km. The replacement input
uses those dimensions on the sphere, centered at 0°N, 0°E. The 40 × 20 km
observation window has 250 m spacing. The center corresponds to (20, 10) km in
[Figure A1a](https://archimer.ifremer.fr/doc/00000/10223/9585.pdf#page=10).

The caption refers to [Table 1a](https://archimer.ifremer.fr/doc/00000/10223/9585.pdf#page=7),
which aligns the magnetization with the field at inclination −16.21° and
declination −18.05°. Paragraph 32 instead gives −16.2° and −8.05°. The input
uses Table 1a. At the model origin global X, Y, Z point up, east, north.
For local inclination I positive down and declination D east of north, the unit
vector is (−sin I, cos I sin D, cos I cos D). Its global angles on card 5 are
65.92158581° and −46.82451778°.

The spherical solution has a peak |B| of 1304.355 nT and agrees with direct
summation to 0.240 nT RMS. Figure A1a shows the **signed projection** onto
the field direction. It ranges from −1147.70 to +768.05 nT on our 250 m grid.
The main field intensity is unnecessary for this linear projection.

#### Comparison with Figure A1

`sichler_a1.py` independently integrates the flat rectangular cells with
10-point Gauss–Legendre quadrature along each axis. The forward calculation uses
41 × 21 observations at 1 km spacing. The spherical and flat projections of the
documented block agree within 0.77 nT at these nodes.

The alternative model treats x = 15…25 and y = 8…12 km as **inclusive cell
centers** on a 1 km grid with a single 0.5 km layer, the cell thickness used
elsewhere in the paper. These 55 cells occupy 11 × 5 × 0.5 km. This is a
hypothesis about the published implementation. The input file retains the
dimensions from paragraph 32.

| Flat model | Field direction | Signed anomaly (nT) | Contour RMS (nT) |
|---|---|---:|---:|
| 10 × 4 × 1 km | Table 1a | −1124 to +736 | 17.75 |
| 10 × 4 × 1 km | Paragraph 32 | −1194 to +738 | 21.62 |
| 11 × 5 × 0.5 km | Table 1a | −654 to +511 | 1.51 |
| 11 × 5 × 0.5 km | Paragraph 32 | −685 to +496 | 13.55 |

The RMS compares bilinearly interpolated predictions with 18 approximate
positions read manually from the −60, −20, +20, +60 and +100 nT contours.
The points were used to investigate the geometry, so the RMS describes the
fit to those points only. The original numerical grid was unavailable.
The ±660 nT limits in the figure are display limits. The CSV and NPZ outputs
retain the full modeled range.

The inversion uses equation A1 with zero prior mean, independent uncertainties
of 6.1 nT and 10 A/m, and one unknown per source cell. The documented model
uses 40 × 20 cells centered at half kilometers. The alternative uses 41 × 21
cells centered at integer kilometers. Both use the same Gaussian noise draw
(NumPy seed 2002). The original noise realization is unknown.

| Recovered magnetization (A/m) | Clean, A1b | Noisy, A1d |
|---|---:|---:|
| Published extrema | −0.9 to 10.4 | −2.3 to 11.7 |
| Documented block | −0.02 to 10.02 | −2.54 to 11.48 |
| Inferred cell model | −0.72 to 10.18 | −4.13 to 12.95 |

The clean anomaly and inversion favor the inferred cell model. The noisy
extrema differ, particularly for the inferred cells.

- `figs/sichler_a1_contours.png` overlays the sampled contours on both solutions.
- `figs/sichler_a1_block.png` and `figs/sichler_a1_cells.png` show the clean and
  noisy maps with the corresponding inversions.
- `output/sichler_a1_*` includes the signed spherical grid, sampled contour
  predictions, comparison statistics and both sets of flat model arrays.
  NPZ arrays store the clean case first and noisy case second. The coordinate
  arrays describe the source centers. Field nodes run from 0 to 40 km east
  and 0 to 20 km north in 1 km steps.

### `st_paul_symmetric_stripes.in`

The 16 bodies occupy a 0.5 km thick layer. The full spreading rate of
31.47 km/Myr rounds the 31.471 km/Myr in Sichler et al., Table 1. Nominal
distances use 15.735 km/Myr per flank. The solver uses the angular boundaries
in the input file, which give slightly different distances at radius 6371.2 km.

| Boundary | Model age (Ma) | Nominal (km) | Input (°) | Modeled (km) |
|---|---:|---:|---:|---:|
| Brunhes base | 0.781 | 12.289 | 0.1104 | 12.276 |
| Jaramillo top | 0.988 | 15.546 | 0.1397 | 15.534 |
| Jaramillo base | 1.072 | 16.868 | 0.1515 | 16.847 |
| Cobb Mountain top | 1.173 | 18.457 | 0.1658 | 18.437 |
| Cobb Mountain base | 1.185 | 18.646 | 0.1675 | 18.626 |
| Olduvai top | 1.778 | 27.977 | 0.2513 | 27.944 |
| Olduvai base | 1.945 | 30.605 | 0.2749 | 30.568 |
| Matuyama/Gauss | 2.595 | 40.832 | 0.3668 | 40.788 |

The first seven ages follow [IODP Table T5](https://publications.iodp.org/proceedings/318/102/102_t5.htm).
The model omits the Réunion interval (2.128–2.148 Ma) and uses 2.595 Ma for the
outer boundary, where the table gives 2.581 Ma. The central Brunhes band spans
24.55 km, close to the 24 km in Sichler et al., Figure A1f. The 189 m Cobb
Mountain stripes test thin volumes. Both polarities have magnitude 10 A/m.

The 49 × 169 grid peaks at **345.237 nT** and |B| mirrors across the axis to
within 10⁻⁷ nT. The direct sum differs by 0.112 nT RMS. The default spectral
run activates hybrid evaluation and peaks at 347.216 nT.

### `st_paul_segmented_transform_alteration.in`

An 18-body stress case combining:

- two 12 km long ridge segments
- a 0.08 degree right step across a transform gap
- symmetric normal and reversed stripes through the Jaramillo interval
- an irregular transferred sliver representing ridge propagation or a ridge jump
- an overlapping 8 A/m opposite-polarity correction body that reduces a local normal stripe from 10 to 2 A/m

The 4 km wide correction is inspired by the reduced-magnetization zone at the TAG hydrothermal field. Its 14-point closed outline contains 13 unique vertices and activates the solver's complex-polygon classification at the default 12-vertex threshold.

The 81 × 105 grid peaks at **346.451 nT**. The direct sum differs by 0.090 nT
RMS. The default hybrid spectral run peaks at 348.420 nT. Body 17, the
transferred Jaramillo sliver, contributes a peak of 81.911 nT on its own.

## References

- Sichler et al. (2002), St. Paul Fracture Zone model: <https://doi.org/10.1029/2001JB000401>
- IODP Expedition 318 geomagnetic polarity table: <https://publications.iodp.org/proceedings/318/102/102_t5.htm>
- Tivey et al. (2003), TAG reduced-magnetization zone: <https://doi.org/10.1029/2002JB001967>
- van Hinsbergen et al. (2013), transferred blocks from ridge jumps and propagation: <https://doi.org/10.1093/GJI/GGT162>

These are synthetic solver tests. The two stripe cases use constant depth in place of bathymetry-following surfaces.

## Running

Run from the repository root.

```bash
./examples/build_gravmag_tools.sh
mkdir -p data/seafloor_spreading_cases/output

./examples/gravmag_sphere_gauss_legendre 6371.2 \
  data/seafloor_spreading_cases/st_paul_reference_body.in \
  data/seafloor_spreading_cases/output/st_paul_reference_body_quadrature.txt 8 40 104 1

./examples/gravmag_sphere_direct_sum 6371.2 \
  data/seafloor_spreading_cases/st_paul_symmetric_stripes.in \
  data/seafloor_spreading_cases/output/st_paul_symmetric_stripes_xyz.txt 1

./examples/gravmag_sphere_spectral 6371.2 \
  data/seafloor_spreading_cases/st_paul_segmented_transform_alteration.in \
  data/seafloor_spreading_cases/output/st_paul_segmented_transform_alteration_xyz.txt
```

The segmented case is intended to exercise collective multi-body accumulation, polygon-edge correction, and automatic hybrid evaluation.

## Plotting

`plot_bxyz.py` reads the source geometry from a `.in` file, sums `Bx`, `By`, and `Bz` across bodies at each grid point in direct or Gauss–Legendre output, recomputes `Btot` from the summed vector, and overlays the source outlines on four field panels. It also accepts collective spectral output, which already contains one row per observation point.

```bash
PYTHONPATH=src python \
  data/seafloor_spreading_cases/plot_bxyz.py \
  data/seafloor_spreading_cases/st_paul_symmetric_stripes.in \
  data/seafloor_spreading_cases/output/st_paul_symmetric_stripes_xyz.txt \
  data/seafloor_spreading_cases/figs/st_paul_symmetric_stripes_bxyz.png
```

The image path is optional. When omitted, the script writes `<output_stem>_bxyz.png` in the source `.in` directory's `figs/` subfolder. Numeric solver defaults use that same input directory's `output/` folder. Explicit paths override defaults; see [output path conventions](../../docs/output_paths.md).
