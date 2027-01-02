"""summarize the Kebnekaise high-degree runs and draw the manuscript Schmidt figure

reads the archived cluster runs in diagnostics/native_high_degree/cluster/, writes
cluster/summary.csv with every ladder attempt through degree 32768 and the separate
degree-46339 run, and draws the figure. The figure shows the ladder through degree 28000
and the separate run at the indexing limit. Degrees 600-18000 ran on one AMD EPYC 9754
processor (3600 s per degree) and degrees 20000-28000 on two AMD EPYC 7763 processors
(10800 s per degree), so those are drawn with open symbols.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

if sys.argv[1:] in (['--help'], ['-h']):
    print(f'usage: python {Path(__file__).name} [--manuscript FIGURES_DIR]\n'
          'summarize the Kebnekaise high-degree runs and draw native_high_degree.pdf/png\n'
          'with --manuscript, also copy the figure into that directory')
    raise SystemExit(0)

os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

here = Path(__file__).resolve().parent
archive = here/'cluster'
# run directory, processor, per-degree limit (s), highest degree that enters the figure
RUNS = [('ladder_zen4_49016514', 'AMD EPYC 9754 (1 socket, 128 threads)', 3600, 18000),
        ('ladder_zen3_49019572', 'AMD EPYC 7763 (2 sockets, 128 threads)', 10800, 28000),
        ('ceiling_zen4_49016515', 'AMD EPYC 9754 (1 socket, 128 threads)', None, 46339)]
# attempts that ended without a per-degree verdict, with the reason taken from the job logs
NOTES = {('ladder_zen4_49016514', 20000): 'per-degree limit (3600 s) reached during the magnetic source test',
         ('ladder_zen3_49019572', 32768): 'Slurm 12 h job allocation ended 2 h 20 min into the degree, '
                                          'after the multiprecision checks and before the roundtrip finished'}
COLORS = {'roundtrip': '#3b3f4f', 'gravity': '#0072b2', 'magnetic': '#d55e00'}
MARKERS = {'roundtrip': 'o', 'gravity': 's', 'magnetic': '^'}
CHECKS = {'roundtrip': 'full_bandwidth_vector_roundtrip', 'gravity': 'gravity_source', 'magnetic': 'magnetic_source'}


def summarize():
    rows = []
    for run, processor, limit, _ in RUNS:
        attempts = pd.read_csv(archive/run/'attempts.csv')
        logged = {int(path.stem.split('_')[1]) for path in (archive/run).glob('degree_*.log')}
        for degree in sorted(set(attempts.degree) | logged):
            record = attempts[attempts.degree == degree]
            status = record.status.iloc[0] if len(record) else 'job_time_limit'
            row = {'run': run, 'job_id': run.rsplit('_', 1)[1], 'processor': processor,
                   'per_degree_limit_s': limit, 'degree': degree, 'status': status,
                   'total_s': record.elapsed_s.iloc[0] if len(record) and status != 'job_time_limit' else None}
            results = archive/run/f'degree_{degree}'/'results.csv'
            if results.exists():
                table = pd.read_csv(results).set_index('check')
                for name, check in CHECKS.items():
                    if check in table.index:
                        row[f'{name}_relative_l2'] = table.loc[check, 'relative_l2']
                        row[f'{name}_s'] = table.loc[check, 'elapsed_s']
                row['peak_process_gib'] = table.process_peak_mib.max()/1024
            metadata = archive/run/f'degree_{degree}'/'metadata.json'
            if metadata.exists():
                row['executable_sha256'] = json.loads(metadata.read_text())['executable_sha256']
            row['note'] = NOTES.get((run, degree), '')
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(archive/'summary.csv', index=False)
    return summary


def plot(summary, destination):
    passed = summary[summary.status == 'passed']
    keep = []
    for run, _, _, highest in RUNS:
        keep.append(passed[(passed.run == run) & (passed.degree <= highest)])
    ladder_zen4, ladder_zen3, ceiling = keep

    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for panel, (axis, quantity) in enumerate(zip(axes, ('relative_l2', 's'))):
        for name in CHECKS:
            column = f'{name}_{quantity}'
            style = dict(color=COLORS[name], marker=MARKERS[name], markersize=4.5, markeredgecolor='white',
                         markeredgewidth=0.5)
            axis.plot(ladder_zen4.degree, ladder_zen4[column], lw=1.4, **style)
            # dotted lines mark the change of processor and time limit from degree 20000
            link = pd.concat([ladder_zen4.tail(1), ladder_zen3])
            axis.plot(link.degree, link[column], ls=':', lw=1.0, color=COLORS[name])
            axis.plot(ladder_zen3.degree, ladder_zen3[column], ls='none', **{**style, 'markerfacecolor': 'white',
                      'markeredgecolor': COLORS[name], 'markeredgewidth': 1.0})
        # gravity and magnetism overlap at the indexing limit, so gravity is a hollow frame
        axis.plot(ceiling.degree, ceiling[f'roundtrip_{quantity}'], ls='none', color=COLORS['roundtrip'],
                  marker='o', markersize=4.5, markeredgecolor='white', markeredgewidth=0.5)
        axis.plot(ceiling.degree, ceiling[f'gravity_{quantity}'], ls='none', marker='s', markersize=10,
                  markerfacecolor='none', markeredgecolor=COLORS['gravity'], markeredgewidth=1.4)
        axis.plot(ceiling.degree, ceiling[f'magnetic_{quantity}'], ls='none', color=COLORS['magnetic'],
                  marker='^', markersize=4.5, markeredgecolor='white', markeredgewidth=0.5)
        if panel == 1:
            axis.plot(ladder_zen4.degree, ladder_zen4.total_s, 'k--', lw=1.2)
            link = pd.concat([ladder_zen4.tail(1), ladder_zen3])
            axis.plot(link.degree, link.total_s, 'k:', lw=1.0)
            axis.plot(ladder_zen3.degree, ladder_zen3.total_s, ls='none', marker='o', color='k', markersize=3,
                      markerfacecolor='white', markeredgewidth=0.8)
            axis.plot(ceiling.degree, ceiling.total_s, ls='none', marker='_', color='k', markersize=12,
                      markeredgewidth=2)
        axis.set_xscale('log')
        axis.set_yscale('log')
        axis.set_xlim(500, 62000)
        axis.axvspan(36000, 62000, color='#e8eef4', alpha=0.8, lw=0)
        ticks = [600, 1200, 2800, 5600, 20000, 46339]
        axis.set_xticks(ticks, [f'{tick:,}' for tick in ticks])
        axis.minorticks_off()
        axis.grid(True, color='#d9dde3', lw=0.6)
        axis.set_axisbelow(True)
        axis.set_xlabel('Maximum degree')
    axes[0].set_ylim(5e-14, 1.5e-10)
    axes[0].set_ylabel('Relative $L_2$ difference')
    axes[0].set_title('(a) Numerical accuracy', loc='left')
    axes[1].set_ylabel('Wall time (s)')
    axes[1].set_title('(b) Runtime with 128 threads', loc='left')
    handles = [Line2D([], [], color=COLORS[name], marker=MARKERS[name], markersize=4.5, markeredgecolor='white',
                      label=label) for name, label in (('roundtrip', 'Vector roundtrip'), ('gravity', 'Gravity'),
                                                        ('magnetic', 'Magnetism'))]
    handles.append(Line2D([], [], color='k', ls='--', label='Complete protocol'))
    figure.legend(handles=handles, loc='lower center', ncol=4, frameon=True, fancybox=True)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    paths = [destination/'native_high_degree.pdf', destination/'native_high_degree.png']
    figure.savefig(paths[0])
    figure.savefig(paths[1], dpi=200)
    plt.close(figure)
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manuscript', type=Path, help='manuscript figures directory to copy the figure into')
    arguments = parser.parse_args()
    summary = summarize()
    paths = plot(summary, archive)
    if arguments.manuscript:
        for path in paths:
            shutil.copy2(path, arguments.manuscript/path.name)
    print(summary[['job_id', 'degree', 'status', 'per_degree_limit_s', 'total_s', 'roundtrip_relative_l2',
                   'gravity_relative_l2', 'magnetic_relative_l2', 'peak_process_gib']].to_string(index=False))
