"""Summarize a fresh benchmark run and render figures from its outputs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from benchmark import METHODS, TARGETS, jax, lj, np
from figure3_targets import FourChannelQuartic, gaussian_mixture_2d


COLORS = ('#5B41A1', '#B34272', '#007A7D', '#B65415')
NAMES = {
    '2d-mixture': '2D Gaussian mixture', 'quartic': '2D modified quartic',
    '20d': '20D Gaussian mixture', '50d': '50D Gaussian mixture',
    'lj7': 'Seven-atom Lennard–Jones',
}


def summarize(directory):
    info = json.loads((directory / 'metadata.json').read_text())
    with (directory / 'runs.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))

    repeats = info['repeats']
    fixed = info.get('schedule', 'runtime') == 'iteration'
    rng = np.random.default_rng(info['seed'] + 3)
    resamples = rng.integers(repeats, size=(5000, repeats))
    keys = ('sliced_w1', 'mass_tv', 'median_energy', 'below_minus_12',
            'disconnected', 'mass_1', 'mass_2', 'mass_3', 'mass_4')
    metrics = [key for key in keys if key in rows[0]]
    groups = {}

    for checkpoint, endpoint in enumerate(info['checkpoints'], 1):
        current = {method: sorted(
            (r for r in rows if r['method'] == method
             and int(r['checkpoint']) == checkpoint),
            key=lambda r: int(r['repetition'])) for method in METHODS}
        summary = {}

        for method, group in current.items():
            if [int(r['repetition']) for r in group] != list(
                    range(1, repeats + 1)):
                raise ValueError(f'Missing or duplicate rows for {method}')

            seconds = np.array([float(r['elapsed_seconds']) for r in group])
            burnin = np.array([float(r['warmup_seconds']) for r in group])
            sampling = np.array([float(r.get('sampling_seconds')
                                       or seconds[i] - burnin[i])
                                 for i, r in enumerate(group)])
            ok = np.array([r['finite'] == 'True' for r in group])
            result = {'median_seconds': float(np.median(seconds)),
                      'median_burnin_seconds': float(np.median(burnin)),
                      'median_sampling_seconds': float(np.median(sampling)),
                      'burnin_seconds_iqr': np.quantile(
                          burnin, [.25, .75]).tolist(),
                      'sampling_seconds_iqr': np.quantile(
                          sampling, [.25, .75]).tolist(),
                      'finite_runs': int(ok.sum()),
                      'median_cold_sweeps': float(np.median(
                          [int(r['cold_sweeps']) for r in group]))}

            if not fixed:
                relative = result['median_seconds'] / endpoint
                result['relative_overrun'] = relative - 1

            for key in ('hot_beta', 'final_step', 'ancestors'):
                if group[0].get(key):
                    values = [float(r[key]) for r in group]
                    result[f'median_{key}'] = float(np.median(values))

            if 'regions_visited' in group[0]:
                regions = len(info['reference_masses'])
                result['all_regions_runs'] = sum(
                    int(r['regions_visited']) == regions for r, valid
                    in zip(group, ok) if valid)

            if info['target'] == 'lj7':
                result['reached_minus_12_runs'] = sum(
                    float(r['below_minus_12']) > 0 for r, valid
                    in zip(group, ok) if valid)

            for metric in metrics:
                values = np.array([float(r[metric]) if valid else np.nan
                                   for r, valid in zip(group, ok)])
                have = np.isfinite(values)
                if not have.any():
                    continue

                samples = values[resamples]
                counts = np.isfinite(samples).sum(axis=1)
                observed = counts > 0
                means = np.nansum(samples[observed], axis=1) / counts[observed]
                result[metric] = {'mean': float(values[have].mean()),
                                  'ci': np.quantile(means, [.025, .975])
                                  .tolist()}

                if method != 'TPIS-E':
                    baseline = np.array([
                        float(r[metric]) if r[metric] else np.nan
                        for r in current['TPIS-E']])
                    paired = (values - baseline)[resamples]
                    counts = np.isfinite(paired).sum(axis=1)
                    observed = counts > 0
                    if observed.any():
                        mean = (np.nansum(paired[observed], axis=1)
                                / counts[observed])
                        result[metric]['paired_difference_ci'] = (
                            np.quantile(mean, [.025, .975]).tolist())

            summary[method] = result

        unit = 'sampling_iterations' if fixed else 'budget_seconds'
        groups[checkpoint] = {unit: endpoint, 'methods': summary}

    return {'metadata': info, 'checkpoints': groups}


def set_style():
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True,
                         'grid.alpha': 0.22, 'grid.linewidth': 0.6})


def draw_curve(ax, summary, metric):
    for method, color in zip(METHODS, COLORS):
        rows = [g['methods'][method]
                for g in summary['checkpoints'].values()]
        rows = [r for r in rows if metric in r]
        if rows:
            t = [r['median_seconds'] for r in rows]
            mean = [r[metric]['mean'] for r in rows]
            lo, hi = np.array([r[metric]['ci'] for r in rows]).T
            ax.plot(t, mean, label=method, marker='o', ms=3.5, color=color)
            ax.fill_between(t, lo, hi, color=color, alpha=0.13)

    if summary['metadata'].get('schedule') == 'iteration':
        ax.set_xscale('log')


def write_report(summaries, output):
    lines = [
        '# Benchmark report', '',
        'TPIS burn-in includes hot exploration and any remaining burn-in '
        'at the cold temperature. PT-MAKLA burn-in includes adaptation '
        'and settling. Compilation, diagnostics and file output are '
        'outside the timed blocks.', '',
    ]

    for name, summary in summaries.items():
        info = summary['metadata']
        final = list(summary['checkpoints'].values())[-1]
        fixed = info.get('schedule') == 'iteration'
        lines.extend([f'## {NAMES[name]}', ''])
        if fixed:
            count = final['sampling_iterations']
            burnin_steps = info['pt_warmup']
            lines.append(f'{info["repeats"]} paired runs, {burnin_steps:,}'
                         f' burn-in iterations and {count:,} sampling'
                         ' iterations per method.')
        else:
            budget = final['budget_seconds']
            lines.append(f'{info["repeats"]} paired runs with a final time'
                         f' budget of {budget:.3f} s.')

        lines.extend([
            'Times are median CPU wall-clock seconds over repetitions. '
            'Total is the median of the per-run totals.', '',
            '| Method | Burn-in (s) | Sampling (s) | Total (s) | Finite |',
            '| --- | ---: | ---: | ---: | ---: |'])
        for method, values in final['methods'].items():
            burnin = values['median_burnin_seconds']
            sampling = values['median_sampling_seconds']
            total = values['median_seconds']
            finite = f'{values["finite_runs"]}/{info["repeats"]}'
            lines.append(f'| {method} | {burnin:.3f} | {sampling:.3f} | '
                         f'{total:.3f} | {finite} |')

        lines.append('')
        if name == 'lj7':
            keys = ('median_energy', 'below_minus_12', 'disconnected')
            labels = 'Mean run median energy | Below −12 | Disconnected'
        else:
            keys = ('sliced_w1', 'mass_tv')
            labels = 'Mean sliced W₁ | Mean mass TV'

        lines.extend([f'| Method | {labels} |',
                      '| --- |' + ' ---: |' * len(keys)])
        for method, values in final['methods'].items():
            fields = []
            for key in keys:
                mean = values.get(key, {}).get('mean')
                if mean is None:
                    fields.append('—')
                elif key in ('below_minus_12', 'disconnected'):
                    fields.append(f'{mean:.2%}')
                else:
                    fields.append(f'{mean:.3f}')

            lines.append(f'| {method} | ' + ' | '.join(fields) + ' |')
        lines.extend(['', ''])

    output.write_text('\n'.join(lines).rstrip() + '\n')

def plot_synthetic(summaries, output):
    names = [name for name in TARGETS if name in summaries and name != 'lj7']
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 5.9), layout='constrained')

    for ax, name in zip(axes.flat, names):
        summary = summaries[name]
        draw_curve(ax, summary, 'sliced_w1')
        iid = summary['metadata']['iid_w1']
        ax.axhline(iid, color='0.5', linestyle=':', linewidth=1)
        ax.set_title(NAMES[name], loc='left', fontweight='bold')
        ax.set_ylim(bottom=0)

    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=4)
    fig.supxlabel('Median elapsed CPU wall time (s)')
    fig.supylabel('Mean sliced Wasserstein distance')
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_2d(data, output):
    names = [name for name in ('2d-mixture', 'quartic')
             if (data / name / 'final_draws.npz').exists()]
    fig, axes = plt.subplots(len(names), 4, figsize=(9.5, 3.3 * len(names)),
                             layout='constrained', squeeze=False)

    for row, name in enumerate(names):
        mixture = name == '2d-mixture'
        target = gaussian_mixture_2d() if mixture else FourChannelQuartic()
        bounds = (-1, 13, -1, 13) if mixture else (-4, 4, -3.5, 3.5)
        x = np.linspace(*bounds[:2], 220)
        y = np.linspace(*bounds[2:], 220)
        X, Y = np.meshgrid(x, y)
        inputs = np.column_stack((X.ravel(), Y.ravel()))
        energy = np.asarray(-jax.jit(jax.vmap(target.log_density))(inputs))
        levels = energy.min() + np.array([0.6, 1.5, 3, 5, 8, 12])
        with np.load(data / name / 'final_draws.npz') as saved:
            for ax, method, color in zip(axes[row], METHODS, COLORS):
                points = saved[method][:, ::12, :].reshape(-1, 2)
                ax.contour(X, Y, energy.reshape(X.shape), levels=levels,
                           colors='#596271', linewidths=0.5, alpha=0.65)
                ax.scatter(*points.T, s=3.5, color=color, alpha=0.24,
                           linewidths=0, rasterized=True)
                ax.set(xlim=bounds[:2], ylim=bounds[2:], aspect='equal')
                ax.grid(False)
                if row == 0:
                    ax.set_title(method, fontweight='bold')
            axes[row, 0].set_ylabel(NAMES[name])

    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_region_masses(summaries, output):
    names = [name for name in TARGETS if name in summaries and name != 'lj7']
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 5.9), layout='constrained')

    for ax, name in zip(axes.flat, names):
        summary = summaries[name]
        reference = summary['metadata']['reference_masses']
        final = list(summary['checkpoints'].values())[-1]['methods']
        regions = np.arange(1, len(reference) + 1)

        for i, (method, color) in enumerate(zip(METHODS, COLORS)):
            offset = (i - 1.5) * 0.17
            means = [final[method].get(f'mass_{r}', {}).get('mean', np.nan)
                     for r in regions]
            ax.bar(regions + offset, means, width=0.16, label=method,
                   color=color)

        ax.scatter(regions, reference, color='#202635', marker='_', s=230,
                   linewidths=2.2, label='Reference', zorder=4)
        ax.set(title=NAMES[name], xticks=regions, ylim=(0, 1))
        ax.set_axisbelow(True)

    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=5)
    fig.supxlabel('Mixture component or quartic region')
    fig.supylabel('Fraction of draws')
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_lj(directory, summary, output):
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 3), sharex=True, sharey=True,
                             layout='constrained')
    bins = np.arange(-12.75, -5.0 + 0.125, 0.25)
    energy = jax.jit(jax.vmap(lj.potential))

    with np.load(directory / 'final_draws.npz') as saved:
        for ax, method, color in zip(axes, METHODS, COLORS):
            draws = saved[method].reshape(-1, 11)
            values = np.asarray(energy(draws))
            heights = np.histogram(values, bins)[0] / (len(draws) * 0.25)
            ax.stairs(heights, bins, fill=True, color=color, alpha=0.75)
            ax.axvline(lj.GLOBAL_MINIMUM, ls='--', lw=1, color='#283441')
            ax.set(xlim=(bins[0], bins[-1]), title=method)
            omitted = (~np.isfinite(values)
                       | (values < bins[0]) | (values > bins[-1])).mean()
            if omitted > 0.0005:
                ax.text(.97, .96, f'{omitted:.1%} off scale',
                        ha='right', va='top', transform=ax.transAxes)
    fig.supxlabel(r'Potential energy $V$')
    fig.supylabel('Probability density')
    fig.savefig(output / 'lj_energy.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.2), layout='constrained')
    for ax, metric, label in zip(axes, ('below_minus_12', 'disconnected'),
                                 (r'Fraction with $V < -12$',
                                  'Disconnected fraction')):
        draw_curve(ax, summary, metric)
        ax.set(xlabel='Median elapsed CPU wall time (s)', ylabel=label)
        ax.set_ylim(bottom=0, top=1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc='outside upper center')
    fig.savefig(output / 'lj_runtime.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    jax.config.update('jax_enable_x64', True)
    summaries = {name: summarize(args.run / name) for name in TARGETS
                 if (args.run / name / 'metadata.json').exists()}
    if not summaries:
        parser.error('No benchmark output found in the supplied directory')

    set_style()
    output = args.run / 'figures'
    output.mkdir(exist_ok=True)
    if any(name != 'lj7' for name in summaries):
        plot_synthetic(summaries, output / 'synthetic_runtime.png')
        plot_region_masses(summaries, output / 'region_masses.png')
    if any(n in summaries for n in ('2d-mixture', 'quartic')):
        plot_2d(args.run, output / 'samples_2d.png')
    if 'lj7' in summaries:
        plot_lj(args.run / 'lj7', summaries['lj7'], output)
    result = json.dumps(summaries, indent=2, allow_nan=False) + '\n'
    (args.run / 'summary.json').write_text(result)
    write_report(summaries, args.run / 'report.md')


if __name__ == '__main__':
    main()
