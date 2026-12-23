"""Field models and source conversion for a single Earth crust case."""
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import build_fortran
from ..equivalent import predict_equivalent_field
from ..geometry import spherical_to_cartesian
from ..ravat import spherical_basis

EARTH_RADIUS_KM = 6371.2


def dgrf(folder, year):
    """Read the definitive field for a past epoch from reference/igrf14coeffs.txt."""
    import pyshtools as pysh

    path = Path(folder) / "reference" / "igrf14coeffs.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Download https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/{path.name} to {path}")
    coeff = pysh.shio.read_igrf(str(path), year=year)
    return pysh.SHMagCoeffs.from_array(coeff, r0=EARTH_RADIUS_KM*1000, normalization="schmidt")


def igrf(folder, year):
    """Read the original 1965 or 1980 main field from a historical NOAA release."""
    import pyshtools as pysh

    if year not in (1965, 1980):
        raise ValueError("Historical IGRF releases are supported for 1965 and 1980")
    year = int(year)
    generation, degree = {1965: (1, 8), 1980: (3, 10)}[year]
    name = f"IGRFGEN{generation}.DAT"
    path = Path(folder) / "reference" / name
    if not path.exists():
        raise FileNotFoundError(f"Download https://www.ngdc.noaa.gov/IAGA/vmod/prevmodels/{name} to {path}")
    section = path.read_text().split(f"Main-field model for {year}.0:")[1].split("Secular-variation")[0]
    values = np.array(section.split(), dtype=float)
    if len(values) != degree*(degree+2):
        raise ValueError(f"Unexpected number of coefficients in {path}")
    coeff = np.zeros((2, degree+1, degree+1))
    for n in range(1, degree+1):
        coeff[0,n,0] = values[n*n-1]
        coeff[:,n,1:n+1] = values[n*n:n*n+2*n].reshape(n,2).T
    return pysh.SHMagCoeffs.from_array(coeff, r0=EARTH_RADIUS_KM*1000, normalization="schmidt")


def sources(cards, *, radius_km=EARTH_RADIUS_KM):
    """Match the spectral solver's midpoint volume rule and planet-fixed angles."""
    north, south, east, west, top, bottom = np.array([b["geometry"] for b in cards]).T
    _, _, amplitude, inc, dec = np.array([b["property"] for b in cards]).T
    mag = spherical_to_cartesian(inc, dec, amplitude)
    lat, lon = (north + south)/2, (east + west)/2
    radius = 1000 * (radius_km - (bottom + top)/2)
    volume = (radius**2 * np.cos(np.radians(lat)) * np.radians(north - south)
              * np.radians(east - west) * (bottom - top)*1000)
    dipoles = pd.DataFrame(dict(lat_deg=lat, lon_deg=lon, radius_m=radius))
    dipoles[["mx_am2", "my_am2", "mz_am2"]] = mag * volume[:, None]
    blocks = pd.DataFrame(dict(lat_deg=lat, lon_deg=lon, lat_width_deg=north-south,
                               lon_width_deg=east-west, depth_top_km=top-(radius_km-EARTH_RADIUS_KM), thickness_km=bottom-top))
    blocks[["mx_a_m", "my_a_m", "mz_a_m"]] = mag
    return dipoles, blocks


def anomaly(main, lon, lat, altitude, dipoles, *, cutoff_deg=None):
    """Return ΔF and downward Z in nT on a latitude-by-longitude grid.

    Longitude, latitude and optional angular cutoff are in degrees. Altitude
    is in km above the IGRF sphere. Dipole moments use Cartesian A m².
    """
    if cutoff_deg is not None and not 0 <= cutoff_deg <= 180:
        raise ValueError("cutoff_deg must be between 0 and 180 degrees")
    x, y = np.meshgrid(lon, lat)
    r = np.full(x.size, EARTH_RADIUS_KM + altitude)
    xyz = spherical_to_cartesian(y.ravel(), x.ravel(), r)
    if cutoff_deg is None or cutoff_deg == 180:
        crust = predict_equivalent_field(xyz, dipoles, radius_km=EARTH_RADIUS_KM)
    else:
        # Group observers sharing the same spherical cap.
        directions = spherical_to_cartesian(dipoles.lat_deg, dipoles.lon_deg, 1.)
        cosine = (xyz / r[:, None]) @ directions.T
        keep = cosine >= np.cos(np.radians(cutoff_deg)) - 8*np.finfo(float).eps
        groups, index = np.unique(np.packbits(keep, axis=1), axis=0, return_inverse=True)
        crust = np.zeros_like(xyz)
        library = build_fortran("orbital")
        for i, bits in enumerate(groups):
            mask = index.ravel() == i
            active = np.unpackbits(bits, count=len(dipoles)).astype(bool)
            if active.any():
                crust[mask] = predict_equivalent_field(xyz[mask], dipoles[active], radius_km=EARTH_RADIUS_KM, library=library)
    rtp = np.einsum("nij,nj->ni", spherical_basis(xyz), crust)
    bg = main.expand(lat=y.ravel(), lon=x.ravel(), r=r*1000)
    df = np.linalg.norm(bg + rtp, axis=1) - np.linalg.norm(bg, axis=1)
    return dict(lon=lon, lat=lat, delta_f=df.reshape(x.shape), z_down=-rtp[:, 0].reshape(x.shape))
