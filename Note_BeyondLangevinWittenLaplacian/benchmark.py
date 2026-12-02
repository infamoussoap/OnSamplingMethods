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
from makla import make_cold_runner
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
CASE_STUDY_METHODS = (*METHODS[:2],
                      *(f'{method} → {kernel}' for method in METHODS[2:]
                        for kernel in ('ULA', 'MAKLA')))
PT_IDENTITY = {'PT-MAKLA fixed → identity': METHODS[0],
               'PT-MAKLA tuned → identity': METHODS[1]}
REPLICAS = 10
SCORE_COUNT = 1000
CHECKPOINT_INTERVAL = 1000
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


def synthetic_metrics(target, name, seed, count=SCORE_COUNT):
    rng = np.random.default_rng(seed)
    points = target.sample(rng, 52_000)
    reference, iid, region_ref = np.split(points, [1000, 2000])
    directions = rng.normal(size=(points.shape[-1], 64))
    directions /= np.linalg.norm(directions, axis=0)
    projected = np.sort(reference @ directions, axis=0)

    edges = np.union1d(np.linspace(0, 1, count + 1),
                      np.linspace(0, 1, len(reference) + 1))
    centers = (edges[1:] + edges[:-1]) / 2
    width = np.diff(edges)
    sample_indices = (centers * count).astype(int)
    reference_quantiles = projected[(centers * len(reference)).astype(int)]

    def sliced_w1(draws):
        quantiles = np.sort(draws @ directions, axis=0)[sample_indices]
        distance = np.abs(quantiles - reference_quantiles).mean(axis=1)
        return float(width @ distance)

    iid_w1 = sliced_w1(iid[:count])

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
        if len(draws) != count:
            raise ValueError(f'Expected {count} evaluation positions')
        estimate = np.bincount(label(draws), minlength=regions) / len(draws)
        return {'sliced_w1': sliced_w1(draws),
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

    settings = {'ancestors': int(ancestors)}
    return ula_handoff(advance, state, elapsed, settings, checkpoints,
                       args.matched_runtime)


def ula_handoff(advance, state, elapsed, settings, checkpoints,
                matched_runtime=False):
    warmup_seconds = elapsed
    measured = []
    sweeps = 0

    for end in checkpoints:
        minimum = 1 if matched_runtime else end
        budget = end if matched_runtime else 0.0
        while sweeps < minimum or elapsed < budget:
            steps = TPIS_CHUNK if matched_runtime else minimum - sweeps
            state, duration = time_call(advance, state, steps)
            elapsed += duration
            sweeps += steps

        measured.append((np.asarray(state[1]), elapsed, warmup_seconds,
                         sweeps, settings))

    return measured


def cold_handoff(cold, key, x, factor, step, elapsed, checkpoints, settings,
                 record_first):
    initialize, advance = cold
    state, initial_seconds = time_call(initialize, key, x)
    warmup = elapsed
    elapsed += initial_seconds
    measured, history = [], []
    sweeps = 0
    acceptance = np.zeros(len(x), dtype=np.int64)

    for end in checkpoints:
        steps = end - sweeps
        (state, trace, accepted), duration = time_call(
            advance, state, factor, step, steps, record_first)
        elapsed += duration
        sweeps = end
        acceptance += np.asarray(accepted)

        if record_first:
            history.append(np.asarray(trace))
            scores = np.concatenate(history)
            indices = np.rint(np.linspace(0, len(scores) - 1, SCORE_COUNT))
            scores = scores[indices.astype(int)]
        else:
            scores = np.asarray(state[1])

        diagnostic = {**settings, 'cold_acceptance': acceptance.mean() / end}
        if record_first:
            diagnostic['scored_chain_acceptance'] = acceptance[0] / end

        measured.append((scores, elapsed, warmup, sweeps, diagnostic))

    return measured


def prepare_checkpoints(run, rng, name, args, methods):
    if args.matched_runtime:
        checkpoints = [0.0]
    elif args.makla_handoff:
        every = range(CHECKPOINT_INTERVAL, args.sampling + 1,
                      CHECKPOINT_INTERVAL)
        checkpoints = sorted({*every, args.sampling})
    else:
        halfway = max(SCORE_COUNT, (args.sampling + 1) // 2)
        checkpoints = sorted({SCORE_COUNT, halfway, args.sampling})

    print(f'{name}: compiling sampler kernels', flush=True)
    pilot = {}

    for i, method in enumerate(methods):
        key = jax.random.fold_in(rng, 10000 + i)
        compile_points = checkpoints
        if not (args.matched_runtime or args.makla_handoff) and (
                method in METHODS[2:]):
            compile_points = [1]
        if args.makla_handoff:
            compile_points = [checkpoints[0]]
            remainder = args.sampling % CHECKPOINT_INTERVAL
            if remainder:
                compile_points.append(checkpoints[0] + remainder)
        run(method, 0, key, compile_points)

        if args.matched_runtime:
            times = []
            for rep in range(min(args.repeats, 3)):
                key = jax.random.fold_in(rng, 11000 + 4 * rep + i)
                times.append(run(method, rep, key, checkpoints)[method][0][1])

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
    methods = METHODS
    if args.pt_identity == 'only':
        methods = tuple(PT_IDENTITY)
    elif args.pt_identity == 'include':
        methods = (*METHODS, *PT_IDENTITY)
    output_methods = CASE_STUDY_METHODS if args.case_study else methods
    if args.makla_handoff:
        explore = args.tpis_burnin or args.burnin
    total_repeats = args.repeat_offset + args.repeats
    positions, tangents = load_starts(file, total_repeats)
    positions = positions[args.repeat_offset:]
    tangents = tangents[args.repeat_offset:]
    seed = args.seed + 113 * list(TARGETS).index(name)
    split = np.random.default_rng(seed + 1)
    rep_indices = jnp.arange(args.repeats)[:, None]

    if args.population is None:
        indices = np.array([split.choice(SCORE_COUNT, REPLICAS, replace=False)
                            for _ in range(total_repeats)])
        indices = indices[args.repeat_offset:]
        pt_starts = jax.block_until_ready(positions[rep_indices, indices])
    else:
        indices = np.array([split.permutation(SCORE_COUNT)[:args.population]
                            for _ in range(total_repeats)])
        indices = indices[args.repeat_offset:]
        positions, tangents = jax.block_until_ready((
            positions[rep_indices, indices], tangents[rep_indices, indices]))
        pt_starts = positions

    particles = positions.shape[1]
    replicas = pt_starts.shape[1]
    ladders = replicas // REPLICAS

    batch_value_grad = None
    allowed = None
    if name == 'lj7':
        log_density = lj.log_density
        evaluate, reference = lj_metrics, {}
        allowed = inside_chart
        clip, initial_step = clip_chart, 5e-5
    else:
        create = {'2d-mixture': gaussian_mixture_2d,
                  'quartic': FourChannelQuartic,
                  '20d': lambda: GaussianMixture20D(20261202),
                  '50d': GaussianMixture50D}
        target = create[name]()
        evaluate, reference = synthetic_metrics(target, name, seed + 2,
                                                particles)
        log_density = target.log_density
        clip, initial_step = lambda x: x, 0.3
        if name != 'quartic':
            batch_value_grad = target.batch_value_grad

    pt = PTMAKLABCSS2(log_density, allowed=allowed, ladders=ladders)
    tpis = {method: make_tpis(log_density, method[5:], name, explore, step,
                             weight, beta, clip)
            for method in METHODS[2:] if method in methods}
    rng = jax.random.key(seed)
    if args.makla_handoff:
        cold = make_cold_runner(log_density, allowed, batch_value_grad)
        cold_step = float(np.sqrt(2 * step))

    def run_handoff(method, index, key, checkpoints):
        parent = PT_IDENTITY.get(method, method)
        if parent in METHODS[:2]:
            (state, fitted, _), elapsed = time_call(
                pt.warmup, key, pt_starts[index], steps=args.burnin,
                settle=min(1000, args.burnin // 5), step_size=initial_step,
                hot_beta=args.hot_beta, tune_hot_beta=parent == METHODS[1])
            identity = method in PT_IDENTITY
            factor = None if identity else fitted['factor']
            sampling_step = cold_step if identity else fitted['step_size']
            settings = {'hot_beta': float(fitted['beta'][-1]),
                        'final_step': sampling_step,
                        'sampling_metric': 'identity' if identity else 'fit'}
            return cold_handoff(
                cold, state[0], state[1], factor, sampling_step,
                elapsed, checkpoints, settings,
                record_first=args.population is None)

        (state, ancestors), elapsed = time_call(
            tpis[method][0], key, positions[index], tangents[index])
        settings = {'ancestors': int(ancestors), 'final_step': cold_step,
                    'sampling_metric': 'identity'}
        return cold_handoff(
            cold, *state, None, cold_step, elapsed, checkpoints, settings,
            record_first=False)

    def run(method, index, key, checkpoints, reverse=False):
        if args.case_study and method in METHODS[2:]:
            explore_hot, advance = tpis[method]
            (state, ancestors), elapsed = time_call(
                explore_hot, key, positions[index], tangents[index])
            settings = {'ancestors': int(ancestors)}
            kernels = ('MAKLA', 'ULA') if reverse else ('ULA', 'MAKLA')
            result = {}
            for kernel in kernels:
                step_size = step if kernel == 'ULA' else cold_step
                details = {**settings, 'final_step': step_size,
                           'sampling_metric': 'identity'}
                if kernel == 'ULA':
                    measured = ula_handoff(advance, state, elapsed, details,
                                           checkpoints)
                else:
                    measured = cold_handoff(
                        cold, *state, None, cold_step, elapsed, checkpoints,
                        details, record_first=False)

                result[f'{method} → {kernel}'] = measured

            return result

        if method in METHODS[:2] and (
                args.pt_tempered_sampling or not args.makla_handoff):
            tuned = method == METHODS[1]
            measured = run_pt(pt, key, pt_starts[index], tuned, initial_step,
                              args, checkpoints)
        elif args.makla_handoff:
            measured = run_handoff(method, index, key, checkpoints)
        else:
            measured = run_tpis(tpis[method], key, positions[index],
                                tangents[index], args, explore, checkpoints)

        return {method: measured}

    checkpoints, pilot = prepare_checkpoints(run, rng, name, args, methods)
    tpis_burnin = (explore if args.matched_runtime or args.makla_handoff
                   else args.burnin)
    rows, final = [], {method: [] for method in output_methods}

    for rep in range(args.repeats):
        repetition = args.repeat_offset + rep
        for method in np.roll(methods, repetition % len(methods)):
            parent = PT_IDENTITY.get(method, method)
            key = jax.random.fold_in(rng, len(METHODS) * repetition
                                     + METHODS.index(parent))
            branches = run(method, rep, key, checkpoints,
                           reverse=repetition % 2)
            burnin = tpis_burnin if method in METHODS[2:] else args.burnin

            for label, measurements in branches.items():
                final[label].append(measurements[-1][0])
                for j, (draws, elapsed, warmup, sweeps, tuning) in enumerate(
                        measurements):
                    finite = bool(np.isfinite(draws).all())
                    metrics = evaluate(draws) if finite else {}
                    finite_scores = np.isfinite(list(metrics.values())).all()
                    finite = finite and finite_scores
                    row = {'repetition': repetition + 1, 'method': str(label),
                           'checkpoint': j + 1, 'burnin_steps': burnin,
                           'elapsed_seconds': elapsed,
                           'warmup_seconds': warmup,
                           'sampling_seconds': elapsed - warmup,
                           'cold_sweeps': sweeps, 'finite': finite,
                           **tuning, **(metrics if finite else {})}
                    if args.matched_runtime:
                        row['budget_seconds'] = checkpoints[j]

                    rows.append(row)

        print(f'{name}: repetition {repetition + 1}/{total_repeats}',
              flush=True)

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
                'repeat_offset': args.repeat_offset,
                'methods': list(output_methods),
                'particles': particles, 'replicas': replicas,
                'pt_ladders': ladders, 'pt_temperatures': REPLICAS,
                'schedule': 'runtime' if args.matched_runtime else 'iteration',
                'pt_warmup': args.burnin, 'pt_initial_step': initial_step,
                'tpis_burnin': tpis_burnin,
                'pt_initial_hot_beta': args.hot_beta,
                'checkpoints': checkpoints, 'pilot_seconds': pilot,
                'explore_steps': explore, 'tpis_step': step,
                'tpis_weight_step': weight, 'tpis_relative_beta': beta,
                'pt_start_indices_zero_based': indices.tolist(),
                'system': platform.platform(), 'jax': jax.__version__,
                'numpy': np.__version__, 'device': str(jax.devices()[0]),
                **reference}
    if args.case_study:
        metadata.update(tpis_sampling=['ULA', 'MAKLA'],
                        shared_tpis_warmup=True)
    if args.makla_handoff:
        metadata.update(handoff='cold-makla', plain_makla_step=cold_step)
        if args.pt_tempered_sampling:
            metadata['pt_sampling'] = 'tempered'
        if args.population is None:
            metadata['scored_pt_chain_zero_based'] = 0
        else:
            metadata.update(scoring='population', shared_starts=True)
    (dest / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--target', choices=TARGETS, action='append')
    parser.add_argument('--case-study', action='store_true',
                        help='frozen PT and both TPIS-to-ULA/MAKLA handoffs')
    parser.add_argument('--seed', default=20261202, type=int)
    parser.add_argument('--repeats', default=30, type=int)
    parser.add_argument('--repeat-offset', default=0, type=int,
                        help='skip this many starting ensembles and seeds')
    parser.add_argument('--burnin', '--pt-warmup', type=int)
    parser.add_argument('--tpis-burnin', type=int,
                        help='hot TPIS sweeps before the MAKLA handoff')
    parser.add_argument('--sampling', type=int)
    parser.add_argument('--matched-runtime', action='store_true')
    parser.add_argument('--makla-handoff', action='store_true')
    parser.add_argument('--pt-tempered-sampling', action='store_true',
                        help='keep the single PT ladder active after warm-up')
    parser.add_argument('--population', type=int,
                        help='match TPIS particles and PT chains')
    parser.add_argument('--pt-identity', choices=('include', 'only'),
                        help='run identity MAKLA after PT-MAKLA burn-in')
    parser.add_argument('--hot-beta', default=0.05, type=float)
    parser.add_argument('--budget-multipliers', default=(1, 1.5, 2.0),
                        type=float, nargs='+')
    args = parser.parse_args()

    if args.case_study:
        args.makla_handoff = args.pt_tempered_sampling = True
        if args.burnin is None:
            args.burnin = 10_000
        if args.tpis_burnin is None:
            args.tpis_burnin = 1_000
        if args.sampling is None:
            args.sampling = 20_000

    if args.burnin is None:
        args.burnin = 1_000 if args.makla_handoff else 3_000
        if args.matched_runtime:
            args.burnin = 10_000
    if args.matched_runtime and args.makla_handoff:
        parser.error('The MAKLA handoff uses fixed iteration counts')
    if args.tpis_burnin is not None and (
            not args.makla_handoff or args.tpis_burnin < 1):
        parser.error('--tpis-burnin requires a positive MAKLA handoff length')
    if args.pt_tempered_sampling and (not args.makla_handoff
                                      or args.population is not None):
        parser.error('--pt-tempered-sampling requires a single PT ladder '
                     'with --makla-handoff and no --population')
    if args.pt_identity and args.population is None:
        parser.error('The PT identity handoff requires --population')
    if args.population is not None and (
            not args.makla_handoff or not REPLICAS <= args.population
            <= SCORE_COUNT or args.population % REPLICAS):
        parser.error('Matched populations require --makla-handoff and a '
                     'multiple of 10 from 10 to 1000')
    if args.matched_runtime and args.sampling is not None:
        parser.error('Use --sampling with the fixed-iteration schedule')
    if args.sampling is None:
        args.sampling = 5_000

    names = list(dict.fromkeys(args.target or TARGETS))
    m = args.budget_multipliers
    if not (args.repeat_offset >= 0
            and 1 <= args.repeats <= 30 - args.repeat_offset):
        parser.error('Repetitions must fit within the 30 released ensembles')
    if not (args.burnin >= 10
            and 1e-4 <= args.hot_beta < .9 and m[0] >= 1
            and np.isfinite(m).all() and (np.diff(m) > 0).all()):
        parser.error('Invalid PT setup or time budgets')
    if not args.matched_runtime:
        if not args.makla_handoff and (
                args.burnin < max(TARGETS[n][1] for n in names)):
            parser.error('Burn-in must cover the full TPIS hot phase')
        if args.sampling < SCORE_COUNT:
            parser.error(f'Sampling must be at least {SCORE_COUNT}')

    jax.config.update('jax_enable_x64', True)
    args.output.mkdir(parents=True, exist_ok=False)

    for name in names:
        run_target(name, args, args.output)


if __name__ == '__main__':
    main()
