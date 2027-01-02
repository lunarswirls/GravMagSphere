"""noise-free orbital source-recovery experiment and the manuscript figure synthetic_validation.pdf

fits one magnetized block to synthetic vector fields at 20 and 40 km and predicts the withheld
80 km altitude. writes the parameters (manuscript Table S4), samples, metrics, fit metadata and
the figure (Figure S3) to examples/output/synthetic_validation/. recovered from the
methodology repository (scripts/prepare_paper.py, commit 1e77d31)
"""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gravmagpy import fit_sources, predict_field, spherical_to_cartesian


destination = Path(__file__).resolve().parent / "output" / "synthetic_validation"
destination.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})

# use distinct quadrature orders and withhold the highest observation altitude
radius = 1737.4
truth = [{"lat_deg": 7.5, "lon_deg": -59.0, "lat_width_deg": 1.2, "lon_width_deg": 1.5,
          "depth_top_km": 8.0, "thickness_km": 6.0, "mx_a_m": 1.5, "my_a_m": -0.7, "mz_a_m": 0.9}]
latitude, longitude = np.meshgrid(np.linspace(5.5, 9.5, 13), np.linspace(-61, -57, 11), indexing="ij")
latitude = np.tile(latitude.ravel(), 3)
longitude = np.tile(longitude.ravel(), 3)
altitude = np.repeat([20.0, 40.0, 80.0], 143)
xyz = spherical_to_cartesian(latitude, longitude, radius + altitude)
field = predict_field(xyz, truth, radius_km=radius, quadrature_order=16)
training = altitude < 80
observations = {"xyz_km": xyz[training], "field_nt": field[training], "sigma_nt": 1.0, "radius_km": radius}
initial = [dict(truth[0], lat_deg=7.7, lon_deg=-58.8, lat_width_deg=1.0,
                lon_width_deg=1.8, depth_top_km=12.0)]
bounds = [{"lat_deg": (6, 9), "lon_deg": (-60.5, -57.5), "lat_width_deg": (0.5, 2),
           "lon_width_deg": (0.5, 2.5), "depth_top_km": (1, 25)}]
fit = fit_sources(observations, initial, bounds, quadrature_order=10)
predicted = predict_field(xyz, fit["sources"], radius_km=radius, quadrature_order=10)
parameters = pd.DataFrame({"parameter": list(truth[0]), "truth": list(truth[0].values()),
                           "initial": list(initial[0].values()), "fitted": list(fit["sources"][0].values())})
parameters["fitted_parameter"] = parameters["parameter"].isin(bounds[0])
parameters.to_csv(destination / "synthetic_parameters.csv", index=False)
samples = pd.DataFrame({"latitude_deg": latitude, "longitude_deg": longitude,
                        "altitude_km": altitude, "training": training})
for index, axis in enumerate(("x", "y", "z")):
    samples[f"position_{axis}_km"] = xyz[:, index]
    samples[f"true_b{axis}_nt"] = field[:, index]
    samples[f"predicted_b{axis}_nt"] = predicted[:, index]
samples.to_csv(destination / "synthetic_samples.csv", index=False)
metrics = pd.DataFrame([
    {"subset": label, "samples": int(np.sum(mask)),
     "component_rmse_nt": float(np.sqrt(np.mean((predicted[mask]-field[mask])**2))),
     "vector_rmse_nt": float(np.sqrt(np.mean(np.sum((predicted[mask]-field[mask])**2, axis=1)))),
     "relative_l2": float(np.linalg.norm(predicted[mask]-field[mask])/np.linalg.norm(field[mask]))}
    for label, mask in (("training_20_40_km", training), ("held_out_80_km", ~training))])
metrics.to_csv(destination / "synthetic_metrics.csv", index=False)
metadata = {key: value for key, value in fit.items() if not isinstance(value, np.ndarray)}
metadata.update({"truth": truth, "initial": initial, "training_altitudes_km": [20, 40],
                 "held_out_altitude_km": 80, "truth_quadrature_order": 16,
                 "noise_nt": 0, "fixed_parameters": [key for key in truth[0] if key not in bounds[0]]})
(destination / "synthetic_fit.json").write_text(json.dumps(metadata, indent=2) + "\n")
if not fit["success"]:
    raise RuntimeError(fit["message"])

# plot a held-out profile and the parameter changes without implying uncertainty estimates
figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
profile = (altitude == 80) & np.isclose(latitude, 7.5)
colors = ("#0072b2", "#d55e00", "#009e73")
for index, (axis, color) in enumerate(zip(("x", "y", "z"), colors)):
    axes[0].plot(longitude[profile], field[profile, index], color=color, label=rf"$b_{axis}$ truth")
    axes[0].plot(longitude[profile], predicted[profile, index], "o", color=color,
                 markersize=4, fillstyle="none")
axes[0].set(xlabel="Longitude (degrees east)", ylabel="Magnetic field (nT)",
            title="(a) Withheld 80 km profile")
axes[0].legend(fontsize=7, frameon=False)
for height, color in zip((20, 40, 80), colors):
    mask = altitude == height
    residual = np.linalg.norm(predicted[mask]-field[mask], axis=1)
    axes[1].semilogy(np.arange(1, 144), np.maximum(residual, 1e-15), color=color,
                     label=f"{height} km" + (" (withheld)" if height == 80 else " (fit)"))
axes[1].set(xlabel="Grid sample index", ylabel="Vector residual magnitude (nT)",
            title="(b) All sample residuals")
axes[1].legend(fontsize=7, frameon=False)
for axis in axes:
    axis.grid(alpha=0.18)
figure.savefig(destination / "synthetic_validation.pdf")
figure.savefig(destination / "synthetic_validation.png", dpi=220)
plt.close(figure)
print(destination / "synthetic_validation.pdf")
