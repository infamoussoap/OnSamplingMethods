"""Run the four samplers from scratch and time both phases."""

import argparse
import csv
import json
import os
import platform
from pathlib import Path
from time import perf_counter

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import loadmat

import lennard_jones as lj
from figure3_targets import (FourChannelQuartic, gaussian_mixture_2d,
                             quartic_region)
from gaussian_mixture import GaussianMixture20D, GaussianMixture50D
from pt_makla import PTMAKLABCSS2
from tpis import make_tpis


ROOT = Path(__file__).resolve().parent
TARGETS = {
    '2d-mixture': ('Init_2D_4C_GM.mat', 2499, .001, .0012, .2),
    'quartic': ('Init_2D_entropic.mat', 299, .001, .0005, .1),
    '20d': ('Init_20D_3C_GM.mat', 299, .01, .02, .1),
    '50d': ('Init_50D_3C_GM.mat', 399, .05, .06, .1),
    'lj7': ('Init_LJ7.mat', 299, .001 / 20, .001 / 20, 3 / 20),
}
METHODS = ('PT-MAKLA fixed', 'PT-MAKLA tuned', 'TPIS-E', 'TPIS-FK')
REPLICAS = 10
SCORE_COUNT = 1000
PT_CHUNK = 250
TPIS_CHUNK = 24


def load_starts(file, repeats):
    arrays = loadmat(ROOT / 'data' / file, variable_names=['X0all', 'Y0all'])
    x = arrays['X0all'][:, :, :repeats].transpose(2, 0, 1)
    u = arrays['Y0all'][:, :, :repeats].transpose(2, 1, 0)

    if x.shape != u.shape or x.shape[:2] != (repeats, SCORE_COUNT):
        raise ValueError(f'Unexpected released inputs in {file}')

    return jax.block_until_ready((jnp.asarray(x), jnp.asarray(u)))


def clip_chart(x):
    limits = x[:, [0, 2]]
    return x.at[:, [0, 2]].set(jnp.where(limits > 0, limits, 0.01))


def inside_chart(x):
    return (x[:, 0] > 0) & (x[:, 2] > 0)


def synthetic_metrics(target, name, seed):
    rng = np.random.default_rng(seed)
    points = target.sample(rng, 52_000)
    reference, iid, region_ref = np.split(points, [1000, 2000])
    directions = rng.normal(size=(points.shape[-1], 64))
    directions /= np.linalg.norm(directions, axis=0)
    projected = np.sort(reference @ directions, axis=0)
    iid_projected = np.sort(iid @ directions, axis=0)
    iid_w1 = float(np.abs(iid_projected - projected).mean())

    if name == 'quartic':
        label, regions = quartic_region, 3
    else:
        def label(x):
            offsets = x[:, None, :] - target.means
            q = np.einsum('nki,kij,nkj->nk', offsets, precision, offsets,
                          optimize=True)
            return np.argmax(weights - q / 2, axis=1)

        precision = np.asarray(target.precisions)
        weights = np.asarray(target.log_weights)
        regions = len(weights)

    reference_counts = np.bincount(label(region_ref), minlength=regions)
    masses = reference_counts / len(region_ref)

    def evaluate(draws):
        estimate = np.bincount(label(draws), minlength=regions) / len(draws)
        w1 = np.abs(np.sort(draws @ directions, axis=0) - projected).mean()
        return {'sliced_w1': float(w1),
                'mass_tv': float(np.abs(estimate - masses).sum() / 2),
                'regions_visited': int(np.count_nonzero(estimate)),
                **{f'mass_{i + 1}': float(p) for i, p in enumerate(estimate)}}

    return evaluate, {'iid_w1': iid_w1, 'reference_masses': masses.tolist()}


@jax.jit
def lj_observables(draws):
    r2 = jax.vmap(lj.squared_distances)(draws)
    r6 = r2**-3
    return (4 * r6 * (r6 - 1)).sum(axis=1), r2


def lj_metrics(draws):
    energy, r2 = map(np.asarray, lj_observables(draws))
    adjacency = np.zeros((len(draws), lj.ATOMS, lj.ATOMS), dtype=bool)
    contacts = r2 < 4
    adjacency[:, lj.PAIR_I, lj.PAIR_J] = contacts
    adjacency[:, lj.PAIR_J, lj.PAIR_I] = contacts
    reached = np.zeros((len(draws), lj.ATOMS), dtype=bool)
    reached[:, 0] = True

    for _ in range(lj.ATOMS - 1):
        reached |= (adjacency & reached[:, None, :]).any(axis=2)

    return {'median_energy': float(np.median(energy)),
            'below_minus_12': float(np.mean(energy < -12)),
            'disconnected': float(np.mean(~reached.all(axis=1)))}


def time_call(call, *args, **kwargs):
    start = perf_counter()
    result = call(*args, **kwargs)
    jax.block_until_ready(result)
    return result, perf_counter() - start


def run_pt(sampler, key, positions, tuned, step, args, checkpoints):
    warmup, elapsed = time_call(
        sampler.warmup, key, positions, steps=args.burnin,
        settle=min(1000, args.burnin // 5), step_size=step,
        hot_beta=args.hot_beta, tune_hot_beta=tuned)
    state, tuning, _ = warmup
    warmup_seconds = elapsed
    settings = {'hot_beta': float(tuning['beta'][-1]),
                'final_step': tuning['step_size']}
    history, measured = [], []
    sweeps = 0

    for end in checkpoints:
        minimum = SCORE_COUNT if args.matched_runtime else end
        budget = end if args.matched_runtime else 0.0
        while sweeps < minimum or elapsed < budget:
            steps = PT_CHUNK if args.matched_runtime else minimum - sweeps
            (state, trace), duration = time_call(
                sampler.sample, state, tuning, steps)
            history.append(np.asarray(trace['positions'])[:, 0])
            sweeps += steps
            elapsed += duration

        cold = np.concatenate(history)
        indices = np.rint(np.linspace(0, len(cold) - 1, SCORE_COUNT))
        draws = cold[indices.astype(int)]
        measured.append((draws, elapsed, warmup_seconds, sweeps, settings))

    return measured


def run_tpis(sampler, key, x, u, args, explore_steps, checkpoints):
    explore, advance = sampler
    (state, ancestors), elapsed = time_call(explore, key, x, u)

    if not args.matched_runtime and args.burnin > explore_steps:
        remaining = args.burnin - explore_steps
        state, duration = time_call(advance, state, remaining)
        elapsed += duration

    warmup_seconds = elapsed
    settings = {'ancestors': int(ancestors)}
    measured = []
    sweeps = 0

    for end in checkpoints:
        minimum = 1 if args.matched_runtime else end
        budget = end if args.matched_runtime else 0.0
        while sweeps < minimum or elapsed < budget:
            steps = TPIS_CHUNK if args.matched_runtime else minimum - sweeps
            state, duration = time_call(advance, state, steps)
            elapsed += duration
            sweeps += steps

        measured.append((np.asarray(state[1]), elapsed, warmup_seconds,
                         sweeps, settings))

    return measured


def prepare_checkpoints(run, rng, name, args):
    if args.matched_runtime:
        checkpoints = [0.0]
    else:
        halfway = max(SCORE_COUNT, (args.sampling + 1) // 2)
        checkpoints = sorted({SCORE_COUNT, halfway, args.sampling})

    print(f'{name}: compiling sampler kernels', flush=True)
    pilot = {}

    for i, method in enumerate(METHODS):
        key = jax.random.fold_in(rng, 10000 + i)
        compile_points = checkpoints
        if not args.matched_runtime and method in METHODS[2:]:
            compile_points = [1]
        run(method, 0, key, compile_points)

        if args.matched_runtime:
            times = []
            for rep in range(min(args.repeats, 3)):
                key = jax.random.fold_in(rng, 11000 + 4 * rep + i)
                times.append(run(method, rep, key, checkpoints)[0][1])

            pilot[method] = times
            print(f'{name}: {method} pilot {np.median(times):.3f} s',
                  flush=True)

    if args.matched_runtime:
        base = 1.15 * max(np.median(t) for t in pilot.values())
        checkpoints = [float(base * m) for m in args.budget_multipliers]

    kind = 'time budgets (s)' if args.matched_runtime else 'sampling sweeps'
    print(f'{name}: {kind} {np.round(checkpoints, 3)}', flush=True)
    return checkpoints, pilot


def run_target(name, args, output):
    file, explore, step, weight, beta = TARGETS[name]
    positions, tangents = load_starts(file, args.repeats)
    seed = args.seed + 113 * list(TARGETS).index(name)
    split = np.random.default_rng(seed + 1)
    indices = np.array([split.choice(SCORE_COUNT, REPLICAS, replace=False)
                        for _ in range(args.repeats)])
    pt_starts = jax.block_until_ready(
        positions[jnp.arange(args.repeats)[:, None], indices])

    if name == 'lj7':
        log_density = lj.log_density
        evaluate, reference = lj_metrics, {}
        pt = PTMAKLABCSS2(log_density, allowed=inside_chart)
        clip, initial_step = clip_chart, 5e-5
    else:
        create = {'2d-mixture': gaussian_mixture_2d,
                  'quartic': FourChannelQuartic,
                  '20d': lambda: GaussianMixture20D(20261202),
                  '50d': GaussianMixture50D}
        target = create[name]()
        evaluate, reference = synthetic_metrics(target, name, seed + 2)
        log_density = target.log_density
        pt = PTMAKLABCSS2(log_density)
        clip, initial_step = lambda x: x, 0.3

    tpis = {method: make_tpis(log_density, method[5:], name, explore, step,
                             weight, beta, clip)
            for method in METHODS[2:]}
    rng = jax.random.key(seed)

    def run(method, index, key, checkpoints):
        if method in METHODS[:2]:
            tuned = method == METHODS[1]
            return run_pt(pt, key, pt_starts[index], tuned, initial_step,
                          args, checkpoints)

        return run_tpis(tpis[method], key, positions[index], tangents[index],
                        args, explore, checkpoints)

    checkpoints, pilot = prepare_checkpoints(run, rng, name, args)
    rows, final = [], {method: [] for method in METHODS}

    for rep in range(args.repeats):
        for method in np.roll(METHODS, rep % len(METHODS)):
            key = jax.random.fold_in(rng, 4 * rep + METHODS.index(method))
            measurements = run(method, rep, key, checkpoints)
            final[method].append(measurements[-1][0])
            burnin = args.burnin
            if args.matched_runtime and method in METHODS[2:]:
                burnin = explore

            for j, (draws, elapsed, warmup, sweeps, tuning) in enumerate(
                    measurements):
                finite = bool(np.isfinite(draws).all())
                metrics = evaluate(draws) if finite else {}
                finite = finite and all(np.isfinite(list(metrics.values())))
                row = {'repetition': rep + 1, 'method': str(method),
                       'checkpoint': j + 1, 'burnin_steps': burnin,
                       'elapsed_seconds': elapsed, 'warmup_seconds': warmup,
                       'sampling_seconds': elapsed - warmup,
                       'cold_sweeps': sweeps, 'finite': finite,
                       **tuning, **(metrics if finite else {})}
                if args.matched_runtime:
                    row['budget_seconds'] = checkpoints[j]

                rows.append(row)

        print(f'{name}: repetition {rep + 1}/{args.repeats}', flush=True)

    dest = output / name
    dest.mkdir()
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (dest / 'runs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    np.savez_compressed(dest / 'final_draws.npz',
                        **{str(k): np.stack(v) for k, v in final.items()})
    metadata = {'target': name, 'seed': seed, 'repeats': args.repeats,
                'particles': SCORE_COUNT, 'replicas': REPLICAS,
                'schedule': 'runtime' if args.matched_runtime else 'iteration',
                'pt_warmup': args.burnin, 'pt_initial_step': initial_step,
                'tpis_burnin': (explore if args.matched_runtime else
                                args.burnin),
                'pt_initial_hot_beta': args.hot_beta,
                'checkpoints': checkpoints, 'pilot_seconds': pilot,
                'explore_steps': explore, 'tpis_step': step,
                'tpis_weight_step': weight, 'tpis_relative_beta': beta,
                'pt_start_indices_zero_based': indices.tolist(),
                'system': platform.platform(), 'jax': jax.__version__,
                'numpy': np.__version__, 'device': str(jax.devices()[0]),
                **reference}
    (dest / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--target', choices=TARGETS, action='append')
    parser.add_argument('--seed', default=20261202, type=int)
    parser.add_argument('--repeats', default=30, type=int)
    parser.add_argument('--burnin', '--pt-warmup', type=int)
    parser.add_argument('--sampling', type=int)
    parser.add_argument('--matched-runtime', action='store_true')
    parser.add_argument('--hot-beta', default=0.05, type=float)
    parser.add_argument('--budget-multipliers', default=(1, 1.5, 2.0),
                        type=float, nargs='+')
    args = parser.parse_args()

    if args.burnin is None:
        args.burnin = 10_000 if args.matched_runtime else 3_000
    if args.matched_runtime and args.sampling is not None:
        parser.error('Use --sampling with the fixed-iteration schedule')
    if args.sampling is None:
        args.sampling = 5_000

    names = list(dict.fromkeys(args.target or TARGETS))
    m = args.budget_multipliers
    if not (1 <= args.repeats <= 30 and args.burnin >= 10
            and 1e-4 <= args.hot_beta < .9 and m[0] >= 1
            and np.isfinite(m).all() and (np.diff(m) > 0).all()):
        parser.error('Invalid repetition count, PT setup or time budgets')
    if not args.matched_runtime:
        if args.burnin < max(TARGETS[n][1] for n in names):
            parser.error('Burn-in must cover the full TPIS hot phase')
        if args.sampling < SCORE_COUNT:
            parser.error(f'Sampling must be at least {SCORE_COUNT}')

    jax.config.update('jax_enable_x64', True)
    args.output.mkdir(parents=True, exist_ok=False)

    for name in names:
        run_target(name, args, args.output)


if __name__ == '__main__':
    main()
