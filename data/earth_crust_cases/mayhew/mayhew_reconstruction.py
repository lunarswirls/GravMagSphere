"""Mayhew's final Magsat report, Table 1, with surface dipoles at 100 km spacing."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(HERE.parent))
from generate_earth_crust_cases import mayhew_radius_km
from gravmagpy.earth_crust import anomaly, igrf, sources as card_sources
from gravmagpy.earth_crust.reconstruction import calculate, magnetic_dipoles, plot_maps
from gravmagpy import read_input


def sources(model):
    table = pd.read_csv(HERE / "table1.csv")
    expected = pd.MultiIndex.from_product([range(1, 61), range(1, 33)])
    assert table.set_index(["i", "j"]).index.equals(expected)
    assert table.review.isin(["missing", "ocr", "check"]).all()
    assert ((table.delta_m_tenths_apm == 999.) == (table.review == "missing")).all()
    active = table[table.review != "missing"].reset_index(drop=True)
    # The report's two offset 200 km solutions were averaged on this 100 km grid.
    # Thickness converts apparent contrast to moment. Dipoles lie at the surface.
    volume = np.full(len(active), 100e3**2 * 40e3)
    dipoles = magnetic_dipoles(model, active.lon_deg.to_numpy(), active.lat_deg.to_numpy(),
                               np.zeros(len(active)), volume,
                               active.delta_m_tenths_apm.to_numpy() / 10, induced=False)
    return dipoles.join(active[["i", "j", "review"]])


def check_table(out, table, cards):
    """Spot-check signed card amplitudes against legible entries in the NASA scan."""
    # PDF page, Table 1 indices and printed DELTA-M (tenths of A/m).
    samples = [(47, 13, 26, -1.23), (54, 32, 5, 1.14), (54, 32, 12, 1.03),
               (57, 40, 10, -9.00), (57, 40, 14, 11.67), (58, 42, 14, -1.71),
               (58, 42, 21, -1.40), (61, 50, 9, -4.40), (61, 50, 20, 4.01)]
    checks = pd.DataFrame(samples, columns=["pdf_page", "i", "j", "printed_tenths_apm"])
    amplitudes = table[["i", "j"]].assign(deck_apm=[c["property"][2] for c in cards])
    checks = checks.merge(amplitudes, on=["i", "j"], how="left", validate="one_to_one")
    checks["published_apm"] = checks.printed_tenths_apm / 10
    checks["difference_apm"] = checks.deck_apm - checks.published_apm
    checks.to_csv(out / "table1_checks.csv", index=False, float_format="%.8g")
    np.testing.assert_allclose(checks.deck_apm, checks.published_apm, rtol=0, atol=1e-12)


def run():
    model = igrf(HERE, 1980)
    table = sources(model)
    # Compare every source with the independent reconstruction from IGRF-3.
    cards = read_input(HERE / "mayhew_north_america_equivalent_layer.in")
    deck, _ = card_sources(cards, radius_km=mayhew_radius_km)
    positions = ["lat_deg", "lon_deg", "radius_m"]
    np.testing.assert_allclose(deck[positions], table[positions], atol=1e-9, rtol=0)
    moments = ["mx_am2", "my_am2", "mz_am2"]
    np.testing.assert_allclose(deck[moments], table[moments], atol=2e3, rtol=1e-10)
    print(table.review.value_counts())
    lon, lat = np.arange(-125., -65., .5), np.arange(25., 50.5, .5)
    out, fields = calculate(HERE, model, table, lon, lat, (400, 320))
    check_table(out, table, cards)
    from_cards = anomaly(model, lon, lat, 320, deck)
    for key in ("delta_f", "z_down"):
        np.testing.assert_allclose(from_cards[key], fields[key], atol=1e-8, rtol=0)
    subset = anomaly(model, lon, lat, 320, table[table.review != "check"])
    np.savez_compressed(out / "unflagged_320km.npz", **subset)
    region = np.ix_((lat >= 35) & (lat <= 39), (lon >= -88) & (lon <= -83))
    for label, data in [("all", fields), ("unflagged", subset)]:
        window = data["delta_f"][region]
        print(label, "KY–TN min and max", window.min(), window.max())
    print("Omission RMS (nT)", np.sqrt(np.mean((fields["delta_f"]-subset["delta_f"])**2)))

    plot(out, fields, table, subset)


def plot(out, fields, table, subset):
    def paint(ax, decorate):
        im = ax.scatter(table.lon_deg, table.lat_deg, c=table.magnetization_apm, s=48, marker="s",
                        vmin=-1.65, vmax=1.65, cmap="RdBu_r", linewidths=0)
        decorate(ax, im, "Magnetization contrast", "A/m")

    plot_maps(out, "Mayhew equivalent layer", fields, 320, paint, (-88, -83, 35, 39),
              last=(subset["delta_f"], "ΔF at 320 km without flagged cells"))


if __name__ == "__main__":
    run()
