#!/usr/bin/env python3
"""Compare the LP 9 Hz all-pass refit with the H&GB wishbone dipoles."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from plot_full_3d import OUTPUT, WAC, crossing_height, field_volume, make_figure, wishbone


def wishbone_solution():
    bodies = wishbone.parse_body_models(wishbone.INPUT_IN)
    return {
        "source_xyz_km": np.array([[b[f"center_{axis}_m"] for axis in "xyz"] for b in bodies]) / 1000,
        "moments": np.array([[b[f"m{axis}_am2"] for axis in "xyz"] for b in bodies]),
    }


def paired_view(lat, lon, wac, heights, models):
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}]*2],
                        horizontal_spacing=0.01,
                        subplot_titles=["LP 9 Hz · Full solution", "Hemingway & Garrick-Bethell (2012) · Wishbone"])
    ceiling = float(np.ceil(np.nanmax(heights)))
    for col, (height, model) in enumerate(zip(heights, models), 1):
        panel = make_figure(lat, lon, wac, height, model["source_xyz_km"])
        panel.layout.scene.zaxis.range = [0, ceiling]
        for trace in panel.data:
            if trace.name == "50 nT surface":
                trace.update(cmax=ceiling, showscale=(col == 2),
                             colorbar=dict(title="Height (km)", len=0.72, thickness=16))
            trace.showlegend = False
            fig.add_trace(trace, row=1, col=col)
        fig.update_scenes(panel.layout.scene.to_plotly_json(), row=1, col=col)
    fig.update_layout(margin=dict(l=0, r=0, b=0, t=48), font=dict(family="Arial", color="#163047"),
                      uirevision="paired")
    return fig


def difference_map(lat, lon, heights):
    lp, ref = heights
    delta = lp - ref
    limit = float(np.ceil(np.nanmax(np.abs(delta))))
    coords = dict(x=lon[0], y=lat[:, 0])
    fig = go.Figure(go.Heatmap(
        **coords, z=delta, colorscale="RdBu_r", zmin=-limit, zmax=limit,
        hoverongaps=False, colorbar=dict(title="Δ km", thickness=16),
        hovertemplate="%{x:.2f}°, %{y:.2f}°<br>LP − Wishbone = %{z:+.2f} km<extra></extra>"))
    for height, name, color in zip(heights, ["LP 9 Hz", "Wishbone"], ["#b43f15", "#154c8b"]):
        fig.add_contour(**coords, z=np.isfinite(height).astype(int), name=name, showlegend=True,
                        contours=dict(start=0.5, end=0.5, size=1, coloring="none"),
                        line=dict(color=color, width=1.5, smoothing=0), showscale=False, hoverinfo="skip")
    fig.update_layout(xaxis_title="Longitude (°)", yaxis_title="Latitude (°)",
                      yaxis=dict(scaleanchor="x", scaleratio=1/np.cos(np.deg2rad(lat.mean()))),
                      plot_bgcolor="#f4f6f8", legend=dict(orientation="h", y=1.1),
                      margin=dict(l=60, t=55, b=55, r=30))
    return fig


# Synchronize after a camera move. Ignore the relayout emitted by the other scene.
LINK = """
const plot = document.getElementById('{plot_id}');
let syncing = false;
plot.on('plotly_relayout', async change => {
    if (syncing) return;
    for (const [from, to] of [['scene.camera', 'scene2.camera'], ['scene2.camera', 'scene.camera']]) {
        if (!change[from]) continue;
        syncing = true;
        try { await Plotly.relayout(plot, {[to]: change[from]}); }
        finally { syncing = false; }
    }
});
document.querySelector('#raw').onchange = e => {
    const raw = e.target.checked;
    Plotly.restyle(plot, {visible: [!raw, raw, !raw, raw]}, [1, 2, 5, 6]);
};
document.querySelector('#sources').onchange = e =>
    Plotly.restyle(plot, {visible: e.target.checked}, [3, 7]);
"""


def write_comparison(lat, lon, wac, heights, models):
    config = dict(responsive=True, displaylogo=False)
    pair = paired_view(lat, lon, wac, heights, models).to_html(
        full_html=False, include_plotlyjs=True, post_script=LINK, config=config, div_id="pair")
    difference = difference_map(lat, lon, heights).to_html(
        full_html=False, include_plotlyjs=False, config=config, div_id="difference")
    lp, ref = heights
    delta = lp - ref
    rows = []
    for name, height in zip(["LP 9 Hz", "Wishbone"], heights):
        i = np.unravel_index(np.nanargmax(height), height.shape)
        rows.append(f"<tr><th>{name}</th><td>{height[i]:.2f} km</td>"
                    f"<td>{lon[i]:.2f}°</td><td>{lat[i]:.2f}°</td></tr>")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reiner Gamma | 50 nT comparison</title>
<style>
body {{margin:auto; max-width:1560px; padding:24px 3%; font:16px/1.5 system-ui; color:#163047}}
h1,h2 {{line-height:1.2; margin:0 0 12px}} p {{margin:8px 0 16px}}
header,section {{display:flex; align-items:center; justify-content:space-between; gap:24px; flex-wrap:wrap}}
label {{white-space:nowrap; margin-right:18px}} input {{accent-color:#126c74}}
.views {{height:clamp(460px,43vw,740px); min-width:850px}} .scroll {{overflow:auto}}
section {{border-top:1px solid #cad6db; padding-top:24px}}
.map {{flex:1 1 540px; min-width:0; height:600px}} article {{flex:1 1 340px; max-width:580px}}
table {{width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums}}
th,td {{text-align:right; padding:9px 3px; border-bottom:1px solid #cad6db}} th:first-child {{text-align:left}}
</style></head><body>
<header><h1>Reiner Gamma · 50 nT surface</h1>
<div><label><input id="raw" type="checkbox"> Raw heights</label>
<label><input id="sources" type="checkbox" checked> Source centers</label></div></header>
<p>Rotate or zoom either view to move both. Black dots mark source projections on the LROC WAC image.
The default view smooths the surface and tapers its edges.</p>
<div class="scroll"><div class="views">{pair}</div></div>
<section><article><h2>Height difference</h2>
<p>The LP 9 Hz peak is <b>{np.nanmax(lp)-np.nanmax(ref):.2f} km higher</b>.
Across the {np.isfinite(delta).sum():,} grid points where both models reach 50 nT,
the mean difference is <b>{np.nanmean(delta):+.2f} km</b>.</p>
<table><thead><tr><th>Model</th><th>Peak</th><th>Longitude</th><th>Latitude</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p>Red marks where LP 9 Hz reaches 50 nT higher, blue where Wishbone reaches it higher.
Outlines show each footprint. Blank areas lack a crossing in one or both models.</p>
<p>The map and statistics use the highest unsmoothed crossing at each location,
interpolated at 1 km steps from 0 to 30 km. Small features near the ground can reflect
the LP source grid. Both models use equivalent dipoles, including all {len(models[0]['moments']):,}
LP sources and the {len(models[1]['moments'])} sources from the Wishbone example.</p></article>
<div class="map">{difference}</div></section></body></html>"""
    path = OUTPUT / "reiner_gamma_full_vs_wishbone_50nt_3d.html"
    path.write_text(page, encoding="utf-8")
    print(path)


def main():
    with np.load(WAC) as patch, np.load(OUTPUT / "solution.npz") as fit:
        lat, lon, wac = patch["lat"], patch["lon"], patch["wac_norm"]
        models = [dict(fit), wishbone_solution()]
    heights = [crossing_height(field_volume(model, lat, lon)) for model in models]
    write_comparison(lat, lon, wac, heights, models)


if __name__ == "__main__":
    main()
