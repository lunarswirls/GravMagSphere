"""Reconstruct the North and Central America portion of CRST-D-07-11."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(HERE.parent))
from generate_earth_crust_cases import build_meyer_case, write_case
from gravmagpy.earth_crust import EARTH_RADIUS_KM as R, anomaly, igrf, sources as card_sources
from gravmagpy.earth_crust.reconstruction import calculate, magnetic_dipoles, plot_maps
from gravmagpy import read_input


def sources(model):
    rows = (HERE / "figure1.txt").read_text().splitlines()
    types = np.array([[10 if c == "X" else int(c) for c in row.replace(" ", "")]
                      for row in rows if row and not row.startswith("#")])
    assert types.shape == (20, 40) and set(types.ravel()) == set(range(1, 11))
    x, y = np.meshgrid(np.arange(-139., -59., 2.), np.arange(49., 9., -2.))
    return block_sources(model, x, y, types), types


def block_sources(model, x, y, types):
    """Apply the published layer and induction rules to specified 2° cell centers."""
    if x.shape != y.shape or x.shape != types.shape:
        raise ValueError("Cell coordinates and crust types must have the same shape")
    # Figure 2: (top km, base km, Table 1 index). Skip water and zero-M layers.
    layers = {1: [(0,1,1),(1,30,2)], 2: [(0,30,2)], 3: [(0,30,3)],
              4: [(0,15,4),(15,30,2)], 5: [(6,30,3)], 6: [(10,20,8)],
              7: [(5,20,7)], 8: [(5,10,8)], 9: [(2,5,9)], 10: [(8,30,10)]}
    m = np.array([np.nan, 2., .7, 1.5, .5, 0., 0., .7, 1.3, 1.3, .2])
    lon, lat, kind, top, base, index = np.array([
        (lo, la, k, *layer) for lo, la, k in zip(x.flat, y.flat, types.flat)
        for layer in layers[k]]).T
    # Equation 3, spherical sector volume in m³.
    volume = (np.pi/135 * np.sin(np.deg2rad(1)) * np.cos(np.deg2rad(lat))
              * ((R-top)**3 - (R-base)**3) * 1e9)
    table = magnetic_dipoles(model, lon, lat, (top+base)/2, volume, m[index.astype(int)], induced=True)
    table["crust_type"] = kind.astype(int)
    table["M_index"] = index.astype(int)
    table["top_km"], table["base_km"] = top, base
    return table


def check_maps(out, fields):
    """Compare regional signs and contour coverage with Meyer (1983), pp. 75–76."""
    # Sample windows are our selections within the areas described on p. 75.
    windows = [
        ("Central US", 33, 42, -110, -85, 1),
        ("Gulf of Mexico", 23, 26, -93, -89, -1),
        ("Caribbean", 14, 16, -75, -70, -1),
        ("Western Atlantic", 30, 35, -70, -65, -1),
    ]
    lat, lon = fields["lat"], fields["lon"]
    rows, contours = [], []
    for key, figure, low, high in [("z_down", 3, -4, 9), ("delta_f", 4, -3, 8)]:
        a = fields[key]
        contours.append(dict(figure=figure, field=key, lowest_contour_nt=low,
                             highest_contour_nt=high, model_min_nt=a.min(), model_max_nt=a.max(),
                             below_lowest=int((a < low).sum()), above_highest=int((a > high).sum()),
                             points=a.size))
        for name, south, north, west, east, sign in windows:
            part = a[np.ix_((lat >= south) & (lat <= north), (lon >= west) & (lon <= east))]
            rows.append(dict(figure=figure, field=key, region=name, south=south, north=north,
                             west=west, east=east, expected_sign=sign, points=part.size,
                             matching_sign=int((part * sign > 0).sum()),
                             min_nt=part.min(), max_nt=part.max()))
    pd.DataFrame(rows).to_csv(out / "regional_signs.csv", index=False)
    pd.DataFrame(contours).to_csv(out / "contour_levels.csv", index=False)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true",
                        help="refresh block_moments.csv and the .in file from Figure 1 and IGRF-1")
    args = parser.parse_args()
    model = igrf(HERE, 1965)
    table, types = sources(model)
    path = HERE / "meyer_north_central_america_reconstruction.in"
    moments = ["mx_am2", "my_am2", "mz_am2"]
    if args.rebuild:
        columns = ["lat_deg", "lon_deg", "top_km", "base_km", "crust_type", "M_index", *moments]
        table.to_csv(HERE / "block_moments.csv", columns=columns, index=False)
        write_case(path, *build_meyer_case())
    cards = read_input(path)
    deck, _ = card_sources(cards)
    positions = ["lat_deg", "lon_deg", "radius_m"]
    np.testing.assert_allclose(deck[positions], table[positions], rtol=0, atol=1e-9)
    np.testing.assert_allclose(deck[moments], table[moments], rtol=1e-11, atol=50)
    print(len(table), "magnetized blocks")
    lon, lat = np.arange(-140., -59.), np.arange(10., 51.)
    out, fields = calculate(HERE, model, table, lon, lat, (400, 450), cutoff_deg=70)
    check_maps(out, fields)
    from_cards = anomaly(model, lon, lat, 450, deck, cutoff_deg=70)
    for key in ("delta_f", "z_down"):
        np.testing.assert_allclose(from_cards[key], fields[key], atol=1e-8, rtol=0)
    region = np.ix_((lat >= 33) & (lat <= 42), (lon >= -110) & (lon <= -85))
    interior = fields["delta_f"][region]
    print("Central US positive fraction", (interior>0).mean(), interior.min(), interior.max())
    # Remove the outermost ring to probe how truncation affects the interior.
    ring = table.lat_deg.isin([11,49]) | table.lon_deg.isin([-139,-61])
    trimmed = anomaly(model, lon, lat, 450, table[~ring], cutoff_deg=70)
    np.savez_compressed(out / "trimmed_450km.npz", **trimmed)
    change = fields["delta_f"] - trimmed["delta_f"]
    central = change[region]
    print("Ring ΔF RMS (nT), full and interior", np.sqrt((change**2).mean()), np.sqrt((central**2).mean()))
    print("Positive fraction without ring", (interior-central>0).mean())
    full = anomaly(model, lon, lat, 450, table)
    print("Max cutoff change (nT)", np.max(abs(full["delta_f"]-fields["delta_f"])))

    plot(out, fields, types)


def plot(out, fields, types):
    def paint(ax, decorate):
        im = ax.imshow(types, extent=(-140,-60,10,50), origin="upper", aspect="auto",
                       vmin=.5, vmax=10.5, cmap="tab10", interpolation="nearest")
        bar = decorate(ax, im, "Crustal types", "Class")
        bar.set_ticks(range(1,11))

    plot_maps(out, "Meyer regional reconstruction", fields, 450, paint, (-110, -85, 33, 42))


if __name__ == "__main__":
    run()
