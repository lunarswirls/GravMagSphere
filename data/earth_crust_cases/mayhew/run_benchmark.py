"""Check the Mayhew input at 400 km and calculate the 320 km anomaly."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(HERE.parent))
from gravmagpy.earth_crust.benchmark import native_grid, save_benchmark
from gravmagpy.earth_crust import anomaly, igrf
from generate_earth_crust_cases import mayhew_radius_km


def run():
    background = igrf(HERE, 1980)
    native, dipoles, _, metrics = native_grid(
        HERE / "mayhew_north_america_equivalent_layer.in",
        degree=12, ny=15, nx=31, radius=mayhew_radius_km)
    lon, lat = np.arange(-125., -65., .5), np.arange(25., 50.5, .5)
    fields = anomaly(background, lon, lat, 320, dipoles)
    kentucky = fields["delta_f"][np.ix_((lat >= 35) & (lat <= 39), (lon >= -88) & (lon <= -83))]
    save_benchmark(HERE, native, fields, metrics, height=320, limit=21,
                   ky_tn_min_nt=kentucky.min(), ky_tn_max_nt=kentucky.max())


if __name__ == "__main__":
    run()
