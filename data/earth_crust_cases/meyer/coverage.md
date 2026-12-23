# What suppresses the Gulf and Caribbean lows?

**Missing sources outside Figure 1 can explain the sign errors.** The
regional calculation stops at 10°N. The paper includes sources within
70° of each observer, including magnetized crust beneath South America.
The Caribbean is especially sensitive to this southern boundary. In the
Gulf, the regional minimum is already very close to zero. A smaller
contribution from a wider area changes its sign.

The [regional input](meyer_north_central_america_reconstruction.in) still
contains only the 800 mapped cells. All extensions below are hypothetical.
They test a mechanism and cannot identify the original global distribution.

![Regional and extended field profiles at 450 km](output/coverage/profiles.png)

## Two locations inside the published lows

I sampled the meridians labeled 90°W and 70°W in
[Meyer et al. (1983), Figures 3 and 4](https://journal.geophysicsjournal.com/JofG/article/download/166/126#page=6).
The two locations below fall inside the negative ΔF contours. The numbers
are calculated ΔF in nT at 450 km.

| Sources included | Gulf, 23°N 90°W | Caribbean, 13°N 70°W |
|---|---:|---:|
| Regional only | +0.03 | +2.32 |
| Regional plus South American land only, class 5 | −0.15 | −1.39 |
| Regional plus all exterior cells except that land, classes 5 and 8 | −0.60 | +1.58 |
| Regional plus all exterior cells, classes 5 and 8 | −0.78 | −2.13 |
| Regional plus all exterior cells as ocean, class 8 | −0.30 | +1.14 |

At the Caribbean location, adding just the South American land changes ΔF
by −3.71 nT. Excluding that land leaves the anomaly positive even with the
rest of the extension in place. At the Gulf location, this same land
changes ΔF by only −0.18 nT. Even an all-ocean exterior makes the Gulf
minimum negative. Each scenario recomputes the full scalar intensity from
the vector sum.

## Checking the positions of the lows

The earlier [sample boxes](output/reconstruction/regional_signs.csv) use the
same latitudes for downward Z and ΔF. Page 75 describes a southward shift
in ΔF. The Gulf window extends north of the ΔF low, and the Caribbean window
misses much of its southern part. I read the dotted zero contours against
the 10° graticule in the [original scan, page 76](https://gdz.sub.uni-goettingen.de/id/PPN1015067948_0052?tify=%7B%22pages%22%3A%5B82%5D%7D)
and rounded to approximately half a degree. Computed crossings interpolate
linearly between 1° samples. Read the differences as approximate positional
checks, since the printed lines and interpolation limit precision.

| Profile | Published crossings, °N | Regional, °N | Class 5 land and class 8 sea, °N |
|---|---|---|---|
| Gulf ΔF at 90°W | 21.5, 24.5 | None | 21.4, 24.9 |
| Gulf Z at 90°W | 21.5, 27.5 | 22.9, 26.1 | 21.7, 27.5 |
| Caribbean ΔF at 70°W | 15 | None | 15.2 |
| Caribbean Z at 70°W | 17 | None | 17.4 |

The class 5 extension places all six crossings within about 0.5° of these
readings. This is a sensitivity result selected from several scenarios.
It does not establish a fit to the full maps. For example, at 10°N, 70°W
this extension predicts −4.10 nT in ΔF, beyond the lowest labeled contour
of −3 nT. Other land classes also restore both negative lobes but change
their amplitude and extent.

## Controls and reproduction

- Figure 1 assigns class 6 across much of both seas. [Figure 2 and Table 1](https://journal.geophysicsjournal.com/JofG/article/download/166/126#page=3)
  specify a nonmagnetic 0–10 km layer and **M8** from 10–20 km, with
  1.3 A/m at 50,000 nT. The reconstruction uses that assignment.
- Dropping the 70° cutoff on the regional sources changes ΔF by at most
  0.008 nT over the map. All four [inducing field tests](output/induction.csv)
  leave both original ΔF sample windows positive. Their largest pointwise
  change in either window is 0.104 nT relative to IGRF-1.
- The extension tests keep IGRF-1 (1965), the layer rules, the 70° cutoff
  and all 956 regional moments fixed. GMT 6.7.0 with low-resolution GSHHG
  determines land at the 15,400 missing 2° cell centers. Class 8 represents
  water-covered oceanic crust. Separate tests use class 2, 5 or 3 for all
  exterior land, or class 8 everywhere outside. The South American subset
  selects exterior land centers between 56°S and 10°N, 82°W and 34°W.
  This coarse geographic selection includes 383 cells before the cutoff.
- The script checks the regional calculation against the saved map and
  verifies that the two complementary exterior contributions sum correctly
  in downward Z. It writes no source deck.

From this directory, follow the [coefficient setup](README.md) and run
the following with GMT and GSHHG installed.

```sh
python meyer_reconstruction.py
python meyer_coverage.py
```

The [profile samples](output/coverage/profiles.csv) and
[scenario statistics](output/coverage/sensitivity.csv) are under
`output/coverage/`. In the CSVs, `exterior_5` uses class 5 land and class 8
ocean. `south_only` and `without_south` split its exterior cells into two
complementary groups. Both include the original regional model.

## Search for CRST-D-07-11

The [1983 publication](https://journal.geophysicsjournal.com/JofG/article/download/166/126#page=2)
defines 16,200 horizontal cells, with two potential layers per cell.
Its North and Central America map supplies 800 class assignments. I found
no downloadable original 90 × 180 class grid or equivalent block list in
the journal material, [DataCite](https://api.datacite.org/dois?query=%22CRST-D-07-11%22),
[Zenodo](https://zenodo.org/api/records?q=%22CRST-D-07-11%22) or
[Göttingen Research Online](https://data.goettingen-research-online.de/).
I also searched by author, Magsat, crustal susceptibility and magnetization.
A [NASA account](https://ntrs.nasa.gov/citations/19860003420) describes
a revised model and degree-50 field analysis. A field expansion cannot
uniquely supply the missing class assignments.

The [University of Göttingen archive](https://www.sub.uni-goettingen.de/sammlungen/erkunden/universitaetsarchiv-goettingen)
and the [GEOZENTRUM Hannover archive](https://www.lbeg.niedersachsen.de/startseite/wir_uber_uns_service/bibliothek_archive_infomaterialien/bibliothek_archiv/-598.html)
are leads based on the author affiliations. Their holdings are unconfirmed.
The most useful archival item would be the 1983 **CRST-D-07-11** 2° crustal
type grid, with latitude order and longitude convention, or the corresponding
block positions and 1965 induced moments. The authors are J. Meyer,
J.-H. Hufen, M. Siebert and A. Hahn.
