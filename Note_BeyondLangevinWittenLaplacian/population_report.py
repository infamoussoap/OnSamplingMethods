"""Summarize matched-population experiments with sliced W₁ scores."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

from plot_results import COLORS, NAMES, draw_curve, set_style, summarize


DEFAULT_TARGETS = ('2d-mixture', 'quartic')
SYNTHETIC_TARGETS = (*DEFAULT_TARGETS, '20d', '50d')


def read_results(root, targets):
    sizes = sorted(int(path.name[1:]) for path in root.glob('n*')
                   if path.is_dir() and path.name[1:].isdigit()
                   and all((path / target / 'metadata.json').is_file()
                           for target in targets))
    if not sizes:
        raise ValueError('No completed runs found for the selected targets')

    summaries = {}
    for size in sizes:
        groups = {target: summarize(root / f'n{size}' / target)
                  for target in targets}
        for target, group in groups.items():
            info = group['metadata']
            if (info.get('scoring') != 'population' or
                    info['particles'] != size or info['replicas'] != size):
                raise ValueError(f'Wrong score count for {target}, n={size}')

        summaries[size] = groups

    return sizes, summaries


def write_tables(sizes, summaries, targets, root):
    report = [
        '# Matched-population benchmark', '',
        'Methods share the initial positions at each population size. '
        'TPIS hands off to identity-preconditioned MAKLA. PT-MAKLA uses '
        'ten temperatures during burn-in. PT-MAKLA arms labeled identity '
        'switch to the same plain MAKLA kernel as TPIS. The other PT-MAKLA '
        'arms retain their fitted preconditioner and step size. Scores '
        'use the current positions from all chains.',
        '',
        'Times are median CPU wall-clock seconds per repetition. The iid '
        'column gives the sliced reference distance for the same score '
        'count. All checkpoint scores and intervals are in '
        '[scores.csv](scores.csv).', '',
    ]
    rows = []

    for target in targets:
        report.extend([
            f'## {NAMES[target]}', '',
            '| Population | Method | Mean sliced W₁ | Mean mass TV | '
            'IID W₁ | Burn-in (s) | Sampling (s) | Total (s) |',
            '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ])

        for size in sizes:
            group = summaries[size][target]
            iid = group['metadata']['iid_w1']
            checkpoints = list(group['checkpoints'].values())
            for point in checkpoints:
                for method, result in point['methods'].items():
                    w1 = result.get('sliced_w1', {})
                    tv = result.get('mass_tv', {})
                    rows.append({
                        'target': target, 'population': size, 'method': method,
                        'sampling_iterations': point['sampling_iterations'],
                        'sliced_w1': w1.get('mean'),
                        'sliced_w1_lower': w1.get('ci', [None, None])[0],
                        'sliced_w1_upper': w1.get('ci', [None, None])[1],
                        'mass_tv': tv.get('mean'), 'iid_w1': iid,
                        'burnin_seconds': result['median_burnin_seconds'],
                        'sampling_seconds': result['median_sampling_seconds'],
                        'total_seconds': result['median_seconds'],
                        'finite_runs': result['finite_runs'],
                        'all_regions_runs': result.get('all_regions_runs'),
                        'cold_acceptance': result.get(
                            'median_cold_acceptance'),
                    })
            for method, result in checkpoints[-1]['methods'].items():
                numbers = [result.get(k, {}).get('mean')
                           for k in ('sliced_w1', 'mass_tv')]
                numbers.extend([iid, result['median_burnin_seconds'],
                                result['median_sampling_seconds'],
                                result['median_seconds']])
                values = [f'{v:.3f}' if v is not None else '—'
                          for v in numbers]
                report.append(f'| {size:,} | {method} | '
                              + ' | '.join(values) + ' |')

        report.append('')

    with (root / 'scores.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / 'report.md').write_text('\n'.join(report).rstrip() + '\n')


def plot_final(sizes, summaries, targets, output):
    fig, axes = plt.subplots(len(targets), 2, squeeze=False,
                             figsize=(8.5, max(3.2, 2.8 * len(targets))),
                             layout='constrained')
    for (score, clock), target in zip(axes, targets):
        groups = [summaries[size][target] for size in sizes]
        endpoints = [list(g['checkpoints'].values())[-1] for g in groups]
        for method in endpoints[0]['methods']:
            color = COLORS[method]
            results = [p['methods'][method] for p in endpoints]
            values = [r.get('sliced_w1', {}).get('mean', np.nan)
                      for r in results]
            bounds = [r.get('sliced_w1', {}).get('ci', [np.nan, np.nan])
                      for r in results]
            score.plot(sizes, values, color=color, marker='o', ms=4,
                       label=method)
            score.fill_between(sizes, *np.asarray(bounds).T, color=color,
                               alpha=.13)
            seconds = [r['median_seconds'] for r in results]
            clock.plot(sizes, seconds, color=color, marker='o', ms=4)

        iid = [g['metadata']['iid_w1'] for g in groups]
        score.plot(sizes, iid, color='0.45', linestyle=':', label='IID')
        score.set(ylabel='Mean sliced Wasserstein distance', ylim=(0, None))
        score.set_title(NAMES[target], loc='left', fontweight='bold')
        clock.set(ylabel='Median total time (s)', yscale='log')
        for ax in (score, clock):
            ax.set(xscale='log', xticks=sizes,
                   xticklabels=[f'{n:,}' for n in sizes])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    columns = 5 if len(labels) <= 5 else 4
    fig.legend(handles, labels, ncol=columns, loc='outside upper center')
    fig.supxlabel('Population size')
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_checkpoints(sizes, summaries, targets, output):
    height = max(3.1, 2.5 * len(targets))
    fig, axes = plt.subplots(len(targets), len(sizes),
                             figsize=(3 * len(sizes), height),
                             layout='constrained', squeeze=False)
    for row, target in enumerate(targets):
        for ax, size in zip(axes[row], sizes):
            group = summaries[size][target]
            draw_curve(ax, group, 'sliced_w1', iterations=True)
            iid = group['metadata']['iid_w1']
            ax.axhline(iid, color='0.45', linestyle=':', linewidth=1)
            ax.set(ylim=(0, None), xticks=np.arange(1000, 5001, 1000))
            ax.ticklabel_format(axis='x', style='plain')
            if row == 0:
                ax.set_title(f'{size:,} chains', fontweight='bold')

        axes[row, 0].set_ylabel(f'{NAMES[target]}\nMean sliced W₁')

    handles, labels = axes[0, 0].get_legend_handles_labels()
    columns = 4 if len(labels) <= 4 else 3
    fig.legend(handles, labels, ncol=columns, loc='outside upper center')
    fig.supxlabel('Post-burn-in sampling iterations')
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--target', choices=SYNTHETIC_TARGETS, action='append')
    args = parser.parse_args()
    targets = tuple(dict.fromkeys(args.target or DEFAULT_TARGETS))
    sizes, summaries = read_results(args.run, targets)
    set_style()
    write_tables(sizes, summaries, targets, args.run)
    plot_final(sizes, summaries, targets,
               args.run / 'population_comparison.png')
    plot_checkpoints(sizes, summaries, targets,
                     args.run / 'sampling_checkpoints.png')


if __name__ == '__main__':
    main()
