"""Interactive field lines in the fitted magnet's local Cartesian frame."""

import numpy as np

from gravmagpy.solid_sources import _footprint, _frame, local_field_nt


def plot_scene(xyz_km, source, radius_km, path):
    import plotly.graph_objects as go

    center, frame = _frame(source, radius_km)
    stations = (xyz_km-center) @ frame.T * 1000
    fig = go.Figure()
    box, a, b, height, start, span = _footprint(source)
    if box:
        x, y = np.array([-a, a, a, -a, -a]), np.array([-b, -b, b, b, -b])
    else:
        angle = np.linspace(start, start+span, 97)
        arc = np.column_stack((np.cos(angle), np.sin(angle)))
        x, y = np.vstack((b*arc, a*arc[::-1], b*arc[0])).T
    # Draw the vertical sides explicitly so a hollow sector retains its hole.
    fig.add_surface(x=np.tile(x, (2, 1)), y=np.tile(y, (2, 1)),
                    z=np.outer([-height/2, height/2], np.ones_like(x)),
                    colorscale="Oranges", showscale=False, opacity=0.7, name="Source")
    fig.add_trace(go.Scatter3d(x=stations[:, 0], y=stations[:, 1], z=stations[:, 2],
                               mode="markers", marker=dict(size=2), name="Observations"))
    # Seed at actual observations so relief and varying flight heights are retained.
    seeds = stations[np.linspace(0, len(stations)-1, min(24, len(stations)), dtype=int)]
    step = np.median(np.linalg.norm(seeds, axis=1))/32

    def trace(sign):
        points = [seeds]
        for _ in range(80):
            field = local_field_nt(points[-1], source)
            norm = np.linalg.norm(field, axis=1, keepdims=True)
            direction = np.divide(field, norm, out=np.zeros_like(field), where=norm > 0)
            points.append(points[-1] + sign*step*direction)
        return points

    lines = np.stack(trace(-1)[:0:-1] + trace(1), axis=1)
    for line in lines:
        fig.add_trace(go.Scatter3d(x=line[:, 0], y=line[:, 1], z=line[:, 2], mode="lines",
                                   line=dict(color="#16788c", width=2), showlegend=False))
    fig.update_scenes(aspectmode="data", xaxis_title="East (m)", yaxis_title="North (m)", zaxis_title="Up (m)")
    fig.write_html(path, auto_open=False)
