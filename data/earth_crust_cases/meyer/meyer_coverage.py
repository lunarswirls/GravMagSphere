"""Diagnose regional truncation using hypothetical exterior classes at 450 km."""
from io import StringIO
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from meyer_reconstruction import HERE, block_sources, sources
from gravmagpy.earth_crust import anomaly, igrf

OUT = HERE / "output" / "coverage"
# Keep the original sample boxes, plus meridians crossing the two published lows.
LON = np.r_[np.arange(-93., -88.), np.arange(-75., -69.)]
LAT = np.arange(10., 31.)
REGIONS = {"Gulf": (-90, 23, 26, -93, -89), "Caribbean": (-70, 14, 16, -75, -70)}
# Approximate dotted zero crossings read from the 10° graticule on p. 76.
# The Caribbean negative lobe reaches the southern edge of the printed map.
CROSSINGS = {("Gulf", "delta_f"): (21.5, 24.5), ("Gulf", "z_down"): (21.5, 27.5),
             ("Caribbean", "delta_f"): (15.,), ("Caribbean", "z_down"): (17.,)}


def exterior_cells():
    """Sample GSHHG land at 2° cell centers. Water and land are scenario inputs only."""
    with TemporaryDirectory() as work:
        subprocess.run(["gmt", "grdlandmask", "-Rg", "-I2", "-rp", "-Dl", "-N0/1", "-Gmask.nc"],
                       cwd=work, check=True)
        data = subprocess.check_output(["gmt", "grd2xyz", "mask.nc"], cwd=work, text=True)
    lon, lat, land = np.loadtxt(StringIO(data)).T
    lon = (lon + 180) % 360 - 180
    outside = (lon < -140) | (lon > -60) | (lat < 10) | (lat > 50)
    assert outside.sum() == 15400 and len(lon) == 16200
    return lon[outside], lat[outside], land[outside].astype(bool)


def scenarios(model, regional):
    yield "regional", regional
    lon, lat, land = exterior_cells()
    # Broad geographic selection of nearby South American land south of the map.
    south = land & (lat < 10) & (lat > -56) & (lon > -82) & (lon < -34)
    for k in (8, 2, 5, 3):
        kinds = np.where(land, k, 8)
        extra = block_sources(model, lon, lat, kinds)
        yield f"exterior_{k}", pd.concat([regional, extra], ignore_index=True)
        if k == 5:
            # Classes 5 and 8 each give a single nonzero layer per cell.
            np.testing.assert_array_equal(extra.lat_deg, lat)
            np.testing.assert_array_equal(extra.lon_deg, lon)
            yield "south_only", pd.concat([regional, extra[south]], ignore_index=True)
            yield "without_south", pd.concat([regional, extra[~south]], ignore_index=True)


def crossings(lat, field):
    idx = np.flatnonzero(np.diff(np.signbit(field)))
    return lat[idx] - field[idx] * np.diff(lat)[idx] / np.diff(field)[idx]


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    model = igrf(HERE, 1965)
    regional, _ = sources(model)
    rows, profiles = [], []
    vertical = {}
    for label, blocks in scenarios(model, regional):
        fields = anomaly(model, LON, LAT, 450, blocks, cutoff_deg=70)
        vertical[label] = fields["z_down"]
        for key in ("delta_f", "z_down"):
            if label == "regional":
                with np.load(HERE / "output" / "reconstruction" / "field_450km.npz") as baseline:
                    ix = np.ix_(np.isin(baseline["lat"], LAT), np.isin(baseline["lon"], LON))
                    np.testing.assert_allclose(fields[key], baseline[key][ix], rtol=0, atol=1e-8)
            for region, (lon, low, high, west, east) in REGIONS.items():
                box = fields[key][np.ix_((LAT >= low) & (LAT <= high), (LON >= west) & (LON <= east))]
                lat_mask = (LAT >= 20) if region == "Gulf" else (LAT <= 20)
                lat = LAT[lat_mask]
                profile = fields[key][lat_mask, np.flatnonzero(LON == lon)[0]]
                cross = crossings(lat, profile)
                rows.append(dict(scenario=label, region=region, field=key, box_mean_nt=box.mean(),
                                 negative=int((box < 0).sum()), points=box.size, meridian_deg=lon,
                                 min_profile_nt=profile.min(), min_lat_deg=lat[profile.argmin()],
                                 zero_latitudes=" ".join(f"{z:.2f}" for z in cross),
                                 paper_zero_approx=" ".join(map(str, CROSSINGS[region, key]))))
                profiles.extend(dict(scenario=label, region=region, field=key, lon_deg=lon,
                                     lat_deg=y, value_nt=v) for y, v in zip(lat, profile))
        print(label, len(blocks), "blocks", flush=True)
    # Z is linear in source moment. The two subsets must sum to the full extension
    # after subtracting their shared regional field. ΔF uses the nonlinear norm.
    np.testing.assert_allclose(vertical["south_only"] + vertical["without_south"],
                               vertical["regional"] + vertical["exterior_5"], atol=1e-10, rtol=0)
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "sensitivity.csv", index=False)
    profiles = pd.DataFrame(profiles)
    profiles.to_csv(OUT / "profiles.csv", index=False)
    plot(profiles)


def plot(profiles):
    from gravmagpy.earth_crust.plotting import INK, subplot_title
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(12, 8.5))
    axes = fig.subplots(2, 2, sharex="col")
    fig.subplots_adjust(left=.085, right=.97, top=.835, bottom=.08, hspace=.2, wspace=.16)
    fig.suptitle("Meyer source coverage at 450 km", fontsize=17, weight="semibold", color=INK, y=.975)
    colors = {"regional": "#152e41", "exterior_8": "#808a95", "exterior_2": "#4278bd",
              "exterior_5": "#008570", "exterior_3": "#b05220"}
    for col, (region, (lon, low, high, _, _)) in enumerate(REGIONS.items()):
        for row, key in enumerate(("delta_f", "z_down")):
            ax = axes[row, col]
            ax.axvspan(low, high, color="#e5edf2", lw=0)
            ax.axhline(0, color="#9babb4", lw=1)
            for x in CROSSINGS[region, key]:
                ax.axvline(x, color="#7d3664", ls=":", lw=1.5)
            subset = profiles[(profiles.region == region) & (profiles.field == key)]
            for name, color in colors.items():
                curve = subset[subset.scenario == name]
                ax.plot(curve.lat_deg, curve.value_nt, color=color, lw=2.5 if name=="regional" else 1.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(subset.lat_deg.min(), subset.lat_deg.max())
            ax.set_ylabel("ΔF (nT)" if not row else "Downward Z (nT)")
            if not row:
                name = "Gulf of Mexico" if region == "Gulf" else "Caribbean Sea"
                subplot_title(ax, f"{name} ({abs(lon)}°W)")
            else:
                ax.set_xlabel("Latitude (°N)")
    handles = [Line2D([], [], color=color, lw=2.5, label=label)
               for color, label in zip(colors.values(), ("Regional", "All ocean", "Land class 2", "Land class 5", "Land class 3"))]
    handles += [Patch(color="#e5edf2", label="Sample"),
                Line2D([], [], color="#7d3664", ls=":", label="Published zero")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52,.935), ncol=7,
               frameon=False, handlelength=2, columnspacing=1.3)
    fig.savefig(OUT / "profiles.png", dpi=180)


if __name__ == "__main__":
    run()
