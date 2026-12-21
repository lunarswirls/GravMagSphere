"""Compare magnetic field components from the same Schmidt coefficients in gravmagpy and pyshtools."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from gravmagpy import predict_gauss_field, spherical_to_cartesian


def compare(degree):
    from pyshtools import SHMagCoeffs

    radius = 1737.4
    rng = np.random.default_rng(42)
    coeffs = np.tril(rng.normal(size=(2, degree + 1, degree + 1)))
    coeffs[:, 0, :] = 0
    coeffs[1, :, 0] = 0
    model = dict(g=coeffs[0], h=coeffs[1], nmax=degree, radius_km=radius)
    reference = SHMagCoeffs.from_array(coeffs, r0=radius * 1000, normalization="schmidt", csphase=1)
    lat, lon, alt = np.meshgrid(np.linspace(-85, 85, 11), np.arange(-180, 180, 15), [0, 18, 30])
    lat, lon, r = lat.ravel(), lon.ravel(), radius + alt.ravel()
    expected = reference.expand(lat=lat, lon=lon, r=r * 1000, lmax_calc=degree)
    actual = predict_gauss_field(spherical_to_cartesian(lat, lon, r), model)["rtp_nt"]
    diff = actual - expected
    return dict(degree=degree, relative_l2=float(np.linalg.norm(diff) / np.linalg.norm(expected)),
                max_abs_rtp_nt=np.abs(diff).max(axis=0).tolist())


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    checks = [compare(degree) for degree in (1, 12, 48)]
    output = Path(__file__).resolve().parent / "output/coefficient_synthesis.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(checks, indent=2) + "\n")
    print(output)
    if not all(row["relative_l2"] < 1e-10 for row in checks):
        raise SystemExit("Schmidt synthesis relative error exceeded tolerance")
