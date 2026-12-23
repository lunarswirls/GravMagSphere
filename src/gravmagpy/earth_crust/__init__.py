"""Earth crust field calculations, reconstructions and solver benchmarks.

The field readers use the optional pyshtools dependency. Plotting needs
Matplotlib. Model inputs and reference coefficients are supplied by the caller.
"""

from .fields import EARTH_RADIUS_KM, anomaly, dgrf, igrf, sources
from .reconstruction import magnetic_dipoles

__all__ = ["EARTH_RADIUS_KM", "anomaly", "dgrf", "igrf", "sources", "magnetic_dipoles"]
