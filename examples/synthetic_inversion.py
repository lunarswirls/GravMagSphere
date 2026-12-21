"""Recover a buried dipole from synthetic magnetic observations on a sphere."""

from pathlib import Path

import numpy as np

from gravmagpy import fit_equivalent_sources, predict_equivalent_field, spherical_to_cartesian


def main():
    radius_km = 1737.4
    depth_km = 10
    altitude_km = 5
    output = Path(__file__).resolve().parent / "output" / "synthetic_inversion"

    # Place one dipole under the equator. Its Cartesian moment is in A m².
    moment = np.array([1e12, -2e12, 3e12])
    source = {"lat_deg": 0, "lon_deg": 0, "radius_m": (radius_km - depth_km) * 1000,
              "mx_am2": moment[0], "my_am2": moment[1], "mz_am2": moment[2]}

    # Simulate a survey of 100 locations at constant altitude, without noise.
    angles = np.linspace(-1, 0.8, 10)
    longitude, latitude = np.meshgrid(angles, angles)
    xyz = spherical_to_cartesian(latitude.ravel(), longitude.ravel(), radius_km + altitude_km)
    field = predict_equivalent_field(xyz, [source], radius_km=radius_km)

    # Fit only the moments. The 3 × 3 candidate grid includes the true location.
    observations = {"xyz_km": xyz, "field_nt": field, "radius_km": radius_km}
    fit = fit_equivalent_sources(observations, depth_km=depth_km, spacing_deg=(1, 1),
                                 output_dir=output)

    # Save the synthetic survey so it can also be used with run_dipole_grid_fit.sh.
    np.savetxt(output / "observations.csv",
               np.column_stack((latitude.ravel(), longitude.ravel(), np.full(len(xyz), altitude_km), field)),
               delimiter=",", header="latitude_deg,longitude_deg,altitude_km,bx_nt,by_nt,bz_nt", comments="")

    strongest = np.linalg.norm(fit["moments_a_m2"], axis=1).argmax()
    recovered = fit["source_table"].iloc[strongest]
    print(f"Strongest fitted dipole at {recovered.lat_deg:z.2f}°, {recovered.lon_deg:z.2f}° (latitude, longitude)")
    print("True moment   [A m²]", moment)
    print("Fitted moment [A m²]", fit["moments_a_m2"][strongest])
    print(f"Field RMSE {fit['rmse_nt']:.3g} nT")
    print(f"Saved observations.csv, dipoles.csv and predictions.csv in {output}")


if __name__ == "__main__":
    main()
