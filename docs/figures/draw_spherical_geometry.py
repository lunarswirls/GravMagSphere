"""draw the manuscript spherical geometry schematic (Figure 1) after von frese et al 1981

writes spherical_geometry.pdf, .svg and .png to docs/figures/output/. pure matplotlib,
no package or data inputs. recovered from the methodology repository (commit 1e77d31)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np


destination = Path(__file__).resolve().parent / "output"
destination.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                     "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
                     "ps.fonttype": 42, "svg.fonttype": "none"})
ink = "#27343d"
source = "#007d99"
observation = "#985126"
grid = "#bfc9cf"
azimuth = np.deg2rad(-70)
elevation = np.deg2rad(20)
view = np.array([np.cos(elevation) * np.cos(azimuth),
                 np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
horizontal = np.array([-np.sin(azimuth), np.cos(azimuth), 0])
vertical = np.cross(view, horizontal)


def cartesian(radius, latitude, longitude):
    latitude, longitude = np.broadcast_arrays(np.deg2rad(latitude), np.deg2rad(longitude))
    return radius * np.stack([np.cos(latitude) * np.cos(longitude),
                               np.cos(latitude) * np.sin(longitude),
                               np.sin(latitude)], axis=-1)


def project(points):
    points = np.asarray(points)
    return np.stack([points @ horizontal, points @ vertical], axis=-1)


def curve(axis, points, **options):
    projected = project(points)
    axis.plot(projected[..., 0], projected[..., 1], **options)


def arrow(axis, start, end, color=ink, width=1.25, size=9, zorder=8, **options):
    axis.annotate("", xy=end, xytext=start,
                  arrowprops={"arrowstyle": "-|>", "color": color, "lw": width,
                              "mutation_scale": size, "shrinkA": 0, "shrinkB": 0,
                              **options}, zorder=zorder)


def text(axis, x, y, label, **options):
    defaults = {"color": ink, "ha": "left", "va": "center", "zorder": 12}
    defaults.update(options)
    return axis.text(x, y, label, **defaults)


def globe(axis):
    axis.add_patch(Circle((0, 0), 1, facecolor="#f7f9fa", edgecolor=grid, lw=0.9, zorder=0))
    for latitude in [-60, -30, 0, 30, 60]:
        points = cartesian(1, latitude, np.linspace(-180, 180, 721))
        visible = points @ view >= 0
        for mask, style, alpha in [(visible, "-", 0.85), (~visible, (0, (2, 4)), 0.4)]:
            segment = np.where(mask[:, None], points, np.nan)
            curve(axis, segment, color=grid, lw=0.7 if latitude else 1.0,
                  ls=style, alpha=alpha, zorder=1)
    for longitude in np.arange(-180, 180, 30):
        points = cartesian(1, np.linspace(-90, 90, 361), longitude)
        visible = points @ view >= 0
        for mask, style, alpha in [(visible, "-", 0.85), (~visible, (0, (2, 4)), 0.4)]:
            curve(axis, np.where(mask[:, None], points, np.nan), color=grid,
                  lw=0.65, ls=style, alpha=alpha, zorder=1)
    arrow(axis, (0, 0), (0, 1.2), color="#89969e", width=0.8, size=7, zorder=2)
    text(axis, -0.08, 1.19, "$z$", ha="right", fontsize=9)
    arrow(axis, (0, 0), (-0.69, -0.724), color="#89969e", width=0.8, size=7, zorder=2)
    text(axis, -0.44, -0.34, "$a$", fontsize=10,
         bbox={"facecolor": "#f7f9fa", "edgecolor": "none", "pad": 0.5})
    axis.plot(0, 0, "o", color=ink, ms=3, zorder=10)
    text(axis, -0.06, 0.0, "$o$", ha="right", fontsize=10)
    text(axis, -1.08, -1.15, "Reference sphere; radius $a$", fontsize=9, color="#586973")


source_position = cartesian(0.84, 20, 2)
observer_position = cartesian(1.85, 52, -1)
source_xy = project(source_position)
observer_xy = project(observer_position)


def geometry(axis):
    # observations along a survey trajectory, drawn as a wide arc through the observer
    # about the sphere centre so that it stays clear of the ray r_ij
    radius = np.hypot(*observer_xy)
    sweep = np.deg2rad(np.linspace(17, 66, 200))
    axis.plot(radius * np.cos(sweep), radius * np.sin(sweep), color=observation, lw=0.8, alpha=0.5, zorder=5)
    stations = np.deg2rad([21, 35, 63])
    axis.scatter(radius * np.cos(stations), radius * np.sin(stations), s=18, marker="D", color=observation,
                 edgecolors="white", linewidths=0.5, zorder=7)
    arrow(axis, (0, 0), source_xy, color=source)
    arrow(axis, (0, 0), observer_xy, color=ink)
    arrow(axis, source_xy, observer_xy, color=observation, width=1.7)
    text(axis, 0.36, -0.015, r"$\boldsymbol{s}_j$", color=source, fontsize=11)
    text(axis, 0.30, 0.63, r"$\boldsymbol{x}_i$", fontsize=11)
    text(axis, 0.955, 0.70, r"$\boldsymbol{r}_{ij}$", color=observation, fontsize=11)
    source_unit = source_position / np.linalg.norm(source_position)
    observer_unit = observer_position / np.linalg.norm(observer_position)
    angle = np.arccos(source_unit @ observer_unit)
    fraction = np.linspace(0, 1, 80)
    arc = (np.sin((1 - fraction) * angle)[:, None] * source_unit
           + np.sin(fraction * angle)[:, None] * observer_unit) / np.sin(angle)
    curve(axis, 0.37 * arc, color=ink, lw=0.85, zorder=8)
    text(axis, 0.36, 0.215, r"$\delta_{ij}$", fontsize=10, ha="center")
    axis.plot(*source_xy, "o", ms=5.2, color=source, markeredgecolor="white", mew=0.8, zorder=11)
    axis.plot(*observer_xy, "D", ms=5.5, color=observation, markeredgecolor="white", mew=0.8, zorder=11)
    # place the source coordinates outside the sphere with a leader to the source point
    axis.annotate(r"$(r_{s,j},\varphi_{s,j},\lambda_{s,j})$", xy=source_xy, xytext=(1.07, -0.02), color=source,
                  fontsize=8.5, va="center", zorder=12,
                  arrowprops={"arrowstyle": "-", "color": source, "lw": 0.8, "shrinkB": 3})
    text(axis, 1.62, 1.47, r"$(r_{o,i},\varphi_{o,i},\lambda_{o,i})$",
         fontsize=8.5, ha="right", color=observation)


figure, axes = plt.subplots(1, 2, figsize=(7.2, 6.05))
figure.subplots_adjust(left=0.02, right=0.99, bottom=0.085, top=0.985, wspace=0.07)
for axis in axes:
    axis.set(xlim=(-1.18, 1.64), ylim=(-2.62, 1.9), aspect="equal")
    axis.axis("off")
    globe(axis)

left, right = axes
text(left, -1.13, 1.79, "(a)  Volume integration", fontsize=11, fontweight="bold")
text(right, -1.13, 1.79, "(b)  Equivalent-source inversion", fontsize=11, fontweight="bold")

# project a spherical source block with curved top and bottom faces
latitude = np.concatenate([np.zeros(45), np.linspace(0, 40, 45),
                           np.full(45, 40), np.linspace(40, 0, 45)])
longitude = np.concatenate([np.linspace(-16, 20, 45), np.full(45, 20),
                            np.linspace(20, -16, 45), np.full(45, -16)])
for radius, alpha in [(0.76, 0.07), (0.92, 0.14)]:
    left.add_patch(Polygon(project(cartesian(radius, latitude, longitude)),
                           facecolor=source, edgecolor=source, lw=0.8,
                           alpha=alpha, zorder=3))
for latitude_corner, longitude_corner in [(0, -16), (0, 20), (40, 20), (40, -16)]:
    curve(left, np.array([cartesian(0.76, latitude_corner, longitude_corner),
                          cartesian(0.92, latitude_corner, longitude_corner)]),
          color=source, lw=0.8, alpha=0.55, zorder=3)
nodes, weights = np.polynomial.legendre.leggauss(3)
radial_nodes, latitude_nodes, longitude_nodes = np.meshgrid(
    0.84 + 0.08 * nodes, 20 + 20 * nodes, 2 + 18 * nodes, indexing="ij")
node_xyz = cartesian(1, latitude_nodes.ravel(), longitude_nodes.ravel()) * radial_nodes.ravel()[:, None]
node_xy = project(node_xyz)
left.scatter(node_xy[:, 0], node_xy[:, 1], s=7, c=source, alpha=0.78, zorder=5)
# align with the closing parenthesis of the panel label, above the z label
text(left, -0.97, 1.47, "Volume $v$ with\n" + r"magnetization $\boldsymbol{m}$", color=source, fontsize=8.5,
     zorder=9)
geometry(left)

# show independent moments at fixed buried positions
for latitude_node in [5, 20, 35]:
    for longitude_node in [-28, 2, 32]:
        if latitude_node == 35 and longitude_node == -28:
            continue
        point = cartesian(0.84, latitude_node, longitude_node)
        position = project(point)
        direction = np.array([0.075 + 0.025 * np.sin(np.deg2rad(longitude_node)),
                               0.08 + 0.06 * np.cos(np.deg2rad(2 * latitude_node))])
        right.plot(*position, "o", color=source, ms=3.1, zorder=5)
        arrow(right, position, position + direction, color=source, width=0.85, size=5, zorder=6)
text(right, -0.97, 1.47, "Fixed points with\n" + r"moments $\boldsymbol{p}_j$", color=source, fontsize=8.5,
     zorder=9)
geometry(right)

# align the forward and inverse formulations under their corresponding geometries
for axis in axes:
    axis.plot([-1.1, 1.56], [-1.33, -1.33], color=grid, lw=0.8)
text(left, -1.08, -1.50, "Prescribed geometry and properties", fontsize=9.2, fontweight="bold")
text(left, -1.08, -1.77, r"$\Delta v_j=r_{s,j}^{\,2}\cos\varphi_{s,j}\,\widetilde w_{r,j}\widetilde w_{\varphi,j}\widetilde w_{\lambda,j}$", fontsize=10)
text(left, -1.08, -2.09, r"$\boldsymbol{g}(\boldsymbol{x}_i)\simeq-g_n\sum_j\rho_j\Delta v_j\,\boldsymbol{r}_{ij}/\|\boldsymbol{r}_{ij}\|^3$", fontsize=10)
text(left, -1.08, -2.40, r"$\boldsymbol{b}(\boldsymbol{x}_i)\simeq\sum_j\boldsymbol{k}_b(\boldsymbol{r}_{ij})\,\boldsymbol{m}_j\Delta v_j$", fontsize=10)
text(right, -1.08, -1.50, "Observed vectors and fixed positions", fontsize=9.2, fontweight="bold")
text(right, -1.08, -1.77, r"$\boldsymbol{g}\boldsymbol{p}\simeq\boldsymbol{d}$", fontsize=10.5)
text(right, -1.08, -2.09, r"$(\boldsymbol{g}^{\mathsf{T}}\boldsymbol{g}+\eta\boldsymbol{i})\boldsymbol{p}=\boldsymbol{g}^{\mathsf{T}}\boldsymbol{d}$", fontsize=10)
text(right, -1.08, -2.40, r"$\boldsymbol{b}(\boldsymbol{x}_*)=\sum_j\boldsymbol{k}_b(\boldsymbol{x}_*-\boldsymbol{s}_j)\boldsymbol{p}_j$", fontsize=10)
figure.text(0.5, 0.062, r"$\boldsymbol{r}_{ij}=\boldsymbol{x}_i-\boldsymbol{s}_j,\qquad\|\boldsymbol{r}_{ij}\|^2=r_{o,i}^2+r_{s,j}^2-2r_{o,i}r_{s,j}\cos\delta_{ij}$",
             ha="center", va="center", fontsize=10, color=ink)
figure.text(0.5, 0.021, r"$\cos\delta_{ij}=\sin\varphi_{o,i}\sin\varphi_{s,j}+\cos\varphi_{o,i}\cos\varphi_{s,j}\cos(\lambda_{o,i}-\lambda_{s,j})$",
             ha="center", va="center", fontsize=9.5, color=ink)

metadata = {"Title": "Spherical geometry for volume integration and equivalent-source inversion",
            "Author": "C. Dany Waller; Shahab Fatemi; Mark Wieczorek",
            "Subject": "Original redrawing after Figure 1 of both von Frese et al. (1981) papers; manuscript notation"}
figure.savefig(destination / "spherical_geometry.pdf", metadata=metadata)
figure.savefig(destination / "spherical_geometry.svg")
figure.savefig(destination / "spherical_geometry.png", dpi=400)
plt.close(figure)
print(destination / "spherical_geometry.pdf")
