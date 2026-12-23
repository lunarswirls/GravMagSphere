"""Check the regional Meyer input at 400 km and calculate the 450 km anomalies."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from gravmagpy.earth_crust.benchmark import native_grid, save_benchmark
from gravmagpy.earth_crust import anomaly, igrf


def run():
    background = igrf(HERE, 1965)
    native, dipoles, _, metrics = native_grid(
        HERE / "meyer_north_central_america_reconstruction.in", degree=5, ny=7, nx=13)
    fields = anomaly(background, native["lon"], native["lat"], 450, dipoles, cutoff_deg=70)
    save_benchmark(HERE, native, fields, metrics, height=450, limit=14, show_z=True)


if __name__ == "__main__":
    run()
