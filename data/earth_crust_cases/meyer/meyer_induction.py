"""Test the inducing field at fixed regional Meyer crustal classes and depths."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from gravmagpy.earth_crust import anomaly, dgrf, igrf, sources
from meyer_reconstruction import sources as reconstructed_sources
from gravmagpy.earth_crust.plotting import canvas, panel
from matplotlib.patches import Rectangle
from gravmagpy import read_input

OUTPUT = HERE / "output"


def main():
    OUTPUT.mkdir(exist_ok=True)
    original, _ = sources(read_input(HERE / "meyer_north_central_america_reconstruction.in"))
    lon, lat = np.arange(-140., -59.), np.arange(10., 51.)
    interior = np.ix_((lat >= 33) & (lat <= 42), (lon >= -110) & (lon <= -85))
    cases = [
        ("IGRF-1 · 1965", igrf(HERE, 1965)),
        ("DGRF · 1965", dgrf(HERE, 1965.)),
        ("IGRF-3 · 1980", igrf(HERE, 1980)),
        ("DGRF · 1980", dgrf(HERE, 1980.)),
    ]
    rows, maps, vertical = [], [], []
    for i, (label, model) in enumerate(cases):
        # Recompute induction from Table 1 for each alternative field.
        dipoles = original if i == 0 else reconstructed_sources(model)[0]
        fields = anomaly(model, lon, lat, 450., dipoles, cutoff_deg=70)
        df, z = fields["delta_f"], fields["z_down"]
        maps.append(df)
        vertical.append(z)
        rows.append(dict(case=label, min_dF_nt=df.min(), max_dF_nt=df.max(),
                         min_Z_nt=z.min(), max_Z_nt=z.max(),
                         rms_dF_minus_igrf1_nt=np.sqrt(np.mean((df-maps[0])**2)),
                         interior_positive_pct=100*np.mean(df[interior] > 0)))

    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / "induction.csv", index=False)
    np.savez_compressed(OUTPUT / "induction.npz", lon=lon, lat=lat, case=summary.case.to_numpy(str),
                        delta_f=maps, z_down=vertical)
    print(summary.to_string(index=False, float_format="{:.3f}".format))
    plot(lon, lat, summary.case, maps)


def plot(lon, lat, labels, maps):
    fig, axes = canvas("Meyer ΔF at 450 km by inducing field")
    limit = np.ceil(np.max(np.abs(maps)))
    for ax, label, df in zip(axes, labels, maps):
        model, year = label.split(" · ")
        panel(ax, lon, lat, df, f"{model} ({year})", limit=limit)
        ax.add_patch(Rectangle((-110, 33), 25, 9, fill=False, edgecolor="black", ls="--"))
    fig.savefig(OUTPUT / "induction.png", dpi=180)


if __name__ == "__main__":
    main()
