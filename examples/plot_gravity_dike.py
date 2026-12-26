"""Render density sections and an independent prediction profile from gravity_dike.py."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon


def plot(directory):
    root = Path(directory)
    with np.load(root/'density.npz') as data:
        sections = {key: data[key][:, 9:11].mean(axis=1)
                    for key in ('input', 'full_uniform', 'full_weighted')}
        e, z = data['east_edges_m'], data['depth_edges_m']
    stations = np.genfromtxt(root/'stations.csv', names=True, delimiter=',')
    rows = stations[(stations['north_m'] == 450) & (stations['training'] == 0)]
    if not len(rows):
        raise ValueError("the profile at 450 m north must be withheld")
    # Trace the true staircase edges without interpolating across the cells.
    left, right = [], []
    for i, layer in enumerate(sections['input']):
        idx = np.flatnonzero(layer)
        if idx.size:
            left.extend((e[idx[0]], y) for y in z[i:i+2])
            right.extend((e[idx[-1]+1], y) for y in z[i:i+2])
    navy = '#19334b'
    style = {'font.size': 9, 'text.color': navy, 'axes.titleweight': 'bold', 'axes.titlesize': 10,
             'axes.labelcolor': navy, 'axes.edgecolor': '#8296a7', 'axes.linewidth': .75,
             'xtick.color': navy, 'ytick.color': navy, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
             'xtick.major.size': 3, 'ytick.major.size': 3, 'pdf.fonttype': 42}
    with plt.rc_context(style):
        fig, ax = plt.subplots(2, 2, figsize=(7.55, 5.42))
        fig.subplots_adjust(left=.085, right=.972, top=.934, bottom=.226, hspace=.53, wspace=.23)
        for a, title, key in [(ax[0, 0], '(a)  Input density contrast', 'input'),
                              (ax[1, 0], '(c)  Uniform weighting', 'full_uniform'),
                              (ax[1, 1], '(d)  Depth weighting', 'full_weighted')]:
            im = a.imshow(sections[key], extent=(e[0], e[-1], z[-1], z[0]), origin='upper',
                          cmap='viridis', vmin=0., vmax=1100., interpolation='nearest')
            a.set(ylim=(500, 0), yticks=np.arange(0, 501, 100), ylabel='Depth (m)', aspect='equal')
            a.set_title(title, loc='left', pad=6)
            if key != 'input':
                a.add_patch(Polygon(left+right[::-1], fc='none', ec='white', lw=1.1, ls=(0, (3, 2))))
        b = ax[0, 1]
        b.set_title('(b)  Withheld profile at 450 m north', loc='left', pad=6)
        for key, label, color, ls in [('split_uniform_mgal', 'Uniform', '#bd5514', '--'),
                                     ('split_weighted_mgal', 'Depth weighted', '#006d91', '-')]:
            b.plot(rows['east_m'], rows[key]-rows['observed_mgal'], ls=ls, lw=1.6, marker='o',
                   markersize=3, color=color, label=label)
        b.set_ylabel('Residual (mGal)')
        b.set_box_aspect(.5)
        b.grid(lw=.5, color='#d7e1e9')
        b.axhline(0, lw=.7, color=navy, zorder=0)
        b.legend(fontsize=7.6, frameon=False, loc='lower left', handletextpad=.5, borderaxespad=.25)
        b.spines[['top', 'right']].set_visible(False)
        for a in ax.flat:
            a.set(xlim=(0, 1000), xticks=np.arange(0, 1001, 200), xlabel='Easting (m)')
            a.xaxis.labelpad = 2
            a.yaxis.labelpad = 2
        bar = fig.colorbar(im, cax=fig.add_axes([.233, .098, .59, .025]), orientation='horizontal',
                           ticks=np.arange(0, 1101, 200))
        bar.set_label('Density contrast (kg m$^{-3}$)', labelpad=1)
        for ext in ['png', 'pdf']:
            fig.savefig(root/('gravity_dike.'+ext), dpi=300, bbox_inches='tight', pad_inches=.055)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=Path(__file__).parent/'output'/'gravity_dike')
    plot(parser.parse_args().directory)
