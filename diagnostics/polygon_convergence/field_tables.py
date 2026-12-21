"""Read summed XYZ fields on a common observation grid."""

import numpy as np

COMPONENTS = ("bx", "by", "bz", "btot")


def load_xyz_aggregate(path):
    data = np.loadtxt(path, comments="#", ndmin=2)
    if data.shape[1] != 7 or not np.isfinite(data).all():
        raise ValueError(f"Invalid XYZ table in {path}")
    points, index = np.unique(data[:, 1:3], axis=0, return_inverse=True)
    field = np.zeros((len(points), 3))
    np.add.at(field, index.ravel(), data[:, 3:6])
    return dict(lon_deg=points[:, 0], lat_deg=points[:, 1],
                bx=field[:, 0], by=field[:, 1], bz=field[:, 2], btot=np.linalg.norm(field, axis=1))


def align_maps(reference, candidate):
    # Both tables are sorted by longitude and latitude. Allow single precision
    # coordinate rounding while requiring the entire grid in each table.
    for key in ("lon_deg", "lat_deg"):
        a, b = reference[key], candidate[key]
        if a.shape != b.shape or not np.allclose(a, b, atol=2e-5, rtol=0):
            raise ValueError(f"Observation grids differ in {key}")
    return reference["lon_deg"], reference["lat_deg"], reference, candidate
