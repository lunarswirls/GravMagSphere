"""Check the Bangui disc at 4 km and calculate the Magsat-altitude anomaly."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from gravmagpy.earth_crust.benchmark import native_grid, save_benchmark
from gravmagpy.earth_crust import EARTH_RADIUS_KM as R, anomaly, dgrf
from gravmagpy import build_fortran
from gravmagpy.equivalent import predict_equivalent_field
from gravmagpy.forward import predict_field
from gravmagpy.geometry import spherical_to_cartesian


def bangui_volume(xyz, blocks, orders):
    """Use higher quadrature orders within and immediately around each cell."""
    library = build_fortran("orbital")
    field = np.zeros_like(xyz)
    for block in blocks.to_dict("records"):
        center = spherical_to_cartesian(block["lat_deg"], block["lon_deg"], R)
        zones = np.searchsorted([65, 150], np.linalg.norm(xyz-center, axis=1))
        for zone, order in enumerate(orders):
            mask = zones == zone
            if mask.any():
                field[mask] += predict_field(xyz[mask], [block], radius_km=R,
                                             quadrature_order=order, library=library)
    return field


def run():
    background = dgrf(HERE, 1980.)
    native, dipoles, blocks, metrics = native_grid(
        HERE / "bangui_equivalent_dipoles.in", degree=20, ny=21, nx=41)
    lon, lat = native["lon"], native["lat"]
    x, y = np.meshgrid(lon, lat)
    xyz = spherical_to_cartesian(y.ravel(), x.ravel(), R + metrics["default_km"])
    test = bangui_volume(xyz, blocks, (28, 8, 4))
    refined = bangui_volume(xyz, blocks, (36, 10, 5))
    native["volume_xyz"] = refined
    satellite = spherical_to_cartesian(y.ravel(), x.ravel(), R + 375)
    volume = predict_field(satellite, blocks.to_dict("records"), radius_km=R, quadrature_order=3)
    point = predict_equivalent_field(satellite, dipoles, radius_km=R)
    fields = anomaly(background, lon, lat, 375, dipoles)
    save_benchmark(HERE, native, fields, metrics, height=375, limit=15,
                   volume_peak_nt=np.linalg.norm(refined, axis=1).max(),
                   volume_max_change_nt=np.linalg.norm(refined-test, axis=1).max(),
                   satellite_max_volume_minus_point_nt=np.linalg.norm(volume-point, axis=1).max())


if __name__ == "__main__":
    run()
