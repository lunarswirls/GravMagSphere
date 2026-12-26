"""gravmagpy python frontend for the gravmagsphere solver and inversion toolkit"""

from .data import load_lpmag_csv
from .cards import read_input, write_source_input, run_grid_model
from .forward import predict_field
from .geometry import block_volume, parameter_names, spherical_to_cartesian
from .gravity import gravity_kernel, predict_gravity, fit_density
from .inversion import fit_sources, save_fit
from .equivalent import fit_equivalent_sources, equivalent_source_table, predict_equivalent_field, equivalent_field_grid
from .sphere import block, polygon, equivalent_source_grid, sphere_model, read_model_input, write_model_input, run_sphere_model
from .utils import build_fortran, run_fortran
from .ravat import (along_track_differences, regional_monopole_grid, fit_ravat_l2resl1,
                    predict_ravat_field, save_ravat_fit, load_moonbroom_wake)
from .lp9hz import build_regional_9hz_dataset, load_regional_9hz_dataset, read_pds4_arrays
from .gradient_dipole import (sphere_dipole_grid, prepare_multialtitude_data, fit_multialtitude_dipoles,
                              predict_dipole_grid_field, save_multialtitude_fit, surface_maps)
from .gauss_coefficients import (read_gauss_coefficients, schmidt_legendre, gauss_angular_terms,
                                 gauss_field_from_terms, predict_gauss_field, gauss_potential,
                                 dipole_gauss_coefficients)

__all__ = [
    "gravity_kernel", "predict_gravity", "fit_density",
    "load_lpmag_csv", "predict_field", "fit_sources", "save_fit", "build_fortran", "run_fortran",
    "block_volume", "parameter_names", "spherical_to_cartesian",
    "read_input", "write_source_input", "run_grid_model",
    "block", "polygon", "equivalent_source_grid", "sphere_model", "read_model_input", "write_model_input",
    "run_sphere_model", "fit_equivalent_sources",
    "equivalent_source_table", "predict_equivalent_field", "equivalent_field_grid",
    "along_track_differences", "regional_monopole_grid", "fit_ravat_l2resl1",
    "predict_ravat_field", "save_ravat_fit",
    "load_moonbroom_wake",
    "build_regional_9hz_dataset", "load_regional_9hz_dataset", "read_pds4_arrays",
    "sphere_dipole_grid", "prepare_multialtitude_data", "fit_multialtitude_dipoles",
    "predict_dipole_grid_field", "save_multialtitude_fit", "surface_maps",
    "read_gauss_coefficients", "schmidt_legendre", "gauss_angular_terms", "gauss_field_from_terms",
    "predict_gauss_field", "gauss_potential", "dipole_gauss_coefficients",
]
