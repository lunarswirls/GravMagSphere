#!/usr/bin/env python3
"""Along-track spectral test of the 'constant amplitude in phase space' hypothesis.

Each pass has its fitted per-pass external field (uniform + linear drift)
projected out, then is cut into fixed-length along-track windows (linearly
detrended, Hann tapered). Mean power spectra are formed per altitude band and
region (anomaly box vs background).

Test 1, stationarity: anomaly/background power ratio at the same altitude.
A ratio that is flat in wavenumber means one spectral shape with a varying
amplitude; a ratio near 1 means a stationary field.

Test 2, altitude consistency: the higher band's spectrum continued down by
exp(2 k dz) compared with the lower band's. For 1-D profiles through a 2-D
field, the profile wavenumber k_x <= |k|, so this continuation slightly
under-corrects (the expected ratio is somewhat below 1).
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from gravmagpy import load_regional_9hz_dataset  # noqa: E402
from gravmagpy.gradient_dipole import COMPONENTS, prepare_multialtitude_data, project_external  # noqa: E402

BANDS = {"18 km": (15, 25), "35 km": (30, 40), "90-115 km": (80, 120)}
WAVELENGTH_BANDS = [(100, 50), (50, 25), (25, 16)]


def segments(data, residual, length, *, anomaly_box, background_margin_deg):
    """Yield (band, region, altitude, spacing_km, values) windows of contiguous 1 s samples."""
    west, south, east, north = anomaly_box
    xyz = data["xyz_km"]
    lat = np.rad2deg(np.arcsin(xyz[:, 2] / np.linalg.norm(xyz, axis=1)))
    lon = np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360
    passes = data["pass_id"]
    edges = np.flatnonzero(np.r_[True, passes[1:] != passes[:-1], True])
    for start, stop in zip(edges[:-1], edges[1:]):
        gaps = np.flatnonzero(np.abs(np.diff(data["seconds"][start:stop]) - 1.0) > 0.05) + 1
        for a, b in zip(np.r_[0, gaps], np.r_[gaps, stop - start]):
            for s in range(start + a, start + b - length + 1, length):
                window = slice(s, s + length)
                altitude = float(np.median(data["altitude_km"][window]))
                band = next((name for name, (lo, hi) in BANDS.items() if lo <= altitude < hi), None)
                if band is None:
                    continue
                clat, clon = lat[s + length // 2], lon[s + length // 2]
                inside = south <= clat <= north and west <= clon <= east
                far = not (south - background_margin_deg <= clat <= north + background_margin_deg
                           and west - background_margin_deg <= clon <= east + background_margin_deg)
                if not (inside or far):
                    continue
                spacing = float(np.median(np.linalg.norm(np.diff(xyz[window], axis=0), axis=1)))
                yield band, "anomaly" if inside else "background", altitude, spacing, residual[window]


def power_spectra(windows, length):
    taper = np.hanning(length)
    x = np.arange(length) - (length - 1) / 2
    rows = []
    for band, region, altitude, spacing, values in windows:
        # remove mean and slope per component
        coefficients = np.polyfit(x, values, 1)
        detrended = values - (np.outer(x, coefficients[0]) + coefficients[1])
        spectrum = np.fft.rfft(detrended * taper[:, None], axis=0)
        psd = 2 * spacing * np.abs(spectrum) ** 2 / np.sum(taper**2)  # nT^2 per (cycle/km)
        k = 2 * np.pi * np.fft.rfftfreq(length, spacing)
        rows.append((band, region, altitude, k, psd))
    return rows


def summarize(rows):
    table = {}
    for band in BANDS:
        for region in ("anomaly", "background"):
            chosen = [r for r in rows if r[0] == band and r[1] == region]
            if not chosen:
                continue
            k = np.mean([r[3] for r in chosen], axis=0)
            psd = np.mean([r[4] for r in chosen], axis=0)
            table[(band, region)] = dict(k=k, psd=psd, n=len(chosen), altitude=float(np.median([r[2] for r in chosen])))
    return table


def band_mean(entry, values):
    k = entry["k"]
    out = []
    for long_km, short_km in WAVELENGTH_BANDS:
        select = (k >= 2 * np.pi / long_km) & (k < 2 * np.pi / short_km)
        out.append(float(np.mean(values[select])) if select.any() else np.nan)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=str(Path(__file__).resolve().parent / "output/reiner_gamma_imf_linear/dataset_9hz.csv"))
    parser.add_argument("--anomaly-box", nargs=4, type=float, default=(299.5, 5.0, 305.5, 12.0), metavar=("W", "S", "E", "N"))
    parser.add_argument("--background-margin-deg", type=float, default=1.0)
    parser.add_argument("--window", type=int, default=64, help="samples per window (1 s cadence, about 1.6 km each)")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "output/spectral_check"))
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    observations = load_regional_9hz_dataset(args.dataset)
    data = prepare_multialtitude_data(observations, external_field="linear", n_folds=2)
    residual = project_external(data["vector_nt"], data, np.arange(len(data["xyz_km"])))
    rows = power_spectra(segments(data, residual, args.window, anomaly_box=args.anomaly_box,
                                  background_margin_deg=args.background_margin_deg), args.window)
    table = summarize(rows)
    labels = [f"{a}-{b} km" for a, b in WAVELENGTH_BANDS]
    records = []
    print("Mean along-track power (nT^2 per cycle/km), total of 3 components, by wavelength band")
    for (band, region), entry in table.items():
        total = entry["psd"].sum(axis=1)
        values = band_mean(entry, total)
        records.append(dict(altitude_band=band, region=region, windows=entry["n"], median_altitude_km=entry["altitude"],
                            **{f"power_{l}": v for l, v in zip(labels, values)}))
    summary = pd.DataFrame(records)
    print(summary.round(3).to_string(index=False))
    tests = []
    for band in BANDS:
        if (band, "anomaly") in table and (band, "background") in table:
            a, b = table[(band, "anomaly")], table[(band, "background")]
            ratio = a["psd"].sum(axis=1) / b["psd"].sum(axis=1)
            tests.append(dict(test="anomaly / background", altitude_band=band,
                              **dict(zip(labels, band_mean(a, ratio)))))
            for c, component in enumerate(COMPONENTS):
                tests.append(dict(test=f"anomaly / background {component}", altitude_band=band,
                                  **dict(zip(labels, band_mean(a, a["psd"][:, c] / b["psd"][:, c])))))
    for region in ("anomaly", "background"):
        low, high = table.get(("18 km", region)), table.get(("35 km", region))
        if low and high:
            dz = high["altitude"] - low["altitude"]
            continued = high["psd"].sum(axis=1) * np.exp(2 * high["k"] * dz)
            tests.append(dict(test=f"18 km / (35 km continued down {dz:.1f} km)", altitude_band=region,
                              **dict(zip(labels, band_mean(low, low["psd"].sum(axis=1) / continued)))))
    tests = pd.DataFrame(tests)
    print("\nRatios averaged over wavelength bands")
    print(tests.round(2).to_string(index=False))
    summary.to_csv(output / "spectral_power.csv", index=False)
    tests.to_csv(output / "spectral_tests.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), constrained_layout=True)
    for (band, region), entry in table.items():
        style = "-" if region == "anomaly" else "--"
        axes[0].loglog(entry["k"][1:], entry["psd"].sum(axis=1)[1:], style,
                       label=f"{band} {region} (n={entry['n']})")
    axes[0].set_xlabel("along-track wavenumber k (rad/km)")
    axes[0].set_ylabel("PSD (nT² per cycle/km), Br+Bθ+Bφ")
    axes[0].legend(fontsize=7)
    axes[0].set_title("along-track spectra, per-pass IMF removed")
    for band in ("18 km", "35 km"):
        if (band, "anomaly") in table and (band, "background") in table:
            a, b = table[(band, "anomaly")], table[(band, "background")]
            axes[1].semilogy(a["k"][1:], (a["psd"].sum(axis=1) / b["psd"].sum(axis=1))[1:], label=band)
    axes[1].axhline(1, color="k", lw=0.7)
    axes[1].set_xlabel("k (rad/km)")
    axes[1].set_ylabel("anomaly / background power")
    axes[1].set_title("Test 1: stationarity (flat = same shape)")
    axes[1].legend()
    for region in ("anomaly", "background"):
        low, high = table.get(("18 km", region)), table.get(("35 km", region))
        if low and high:
            dz = high["altitude"] - low["altitude"]
            ratio = low["psd"].sum(axis=1) / (high["psd"].sum(axis=1) * np.exp(2 * high["k"] * dz))
            axes[2].semilogy(low["k"][1:], ratio[1:], label=region)
    axes[2].axhline(1, color="k", lw=0.7)
    axes[2].set_xlabel("k (rad/km)")
    axes[2].set_ylabel("PSD(18 km) / continued PSD(35 km)")
    axes[2].set_title("Test 2: altitude consistency (1 = consistent)")
    axes[2].legend()
    for ax in axes:
        ax.axvline(2 * np.pi / 16, color="0.7", lw=0.7, ls=":")
    fig.savefig(output / "spectral_check.png", dpi=140)
    print(f"\noutputs in {output}")


if __name__ == "__main__":
    main()
