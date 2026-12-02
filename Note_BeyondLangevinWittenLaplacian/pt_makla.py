"""Parallel-tempered MAKLA with a shared BCSS-2 preconditioner and step."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def make_pt_runner(log_density, friction, target_accept, allowed):
    def potential(x):
        return -log_density(x)

    b1 = (3 - np.sqrt(3)) / 6
    b, a = (b1, 1 - 2 * b1, b1), (0.5, 0.5)
    grad = jax.vmap(jax.grad(potential))
    value_grad = jax.vmap(jax.value_and_grad(potential))

    @jax.jit
    def initialize(key, positions):
        key, momentum_key = jax.random.split(key)
        energy, g = value_grad(positions)
        momentum = jax.random.normal(momentum_key, positions.shape,
                                     dtype=positions.dtype)
        return (key, positions, momentum, energy, g,
                jnp.arange(len(positions)), jnp.asarray(0))

    def sweep(state, beta, L, step):
        key, x, v, U, g, replicas, parity = state
        key, jitter, mh, ou, swap = jax.random.split(key, 5)
        jitter = jax.random.uniform(jitter, (2,), dtype=x.dtype)
        dt = step * jnp.where(jitter[0] < 0.75, 1.0, 1.0 - jitter[1]**(1 / 3))
        tempered_beta = beta[:, None]

        y = x
        u = v - b[0] * dt * tempered_beta * (g @ L)
        for a_i, b_i in zip(a[:-1], b[1:-1]):
            y = y + a_i * dt * (u @ L.T)
            u = u - b_i * dt * tempered_beta * (grad(y) @ L)

        y = y + a[-1] * dt * (u @ L.T)
        new_U, new_g = value_grad(y)
        u = u - b[-1] * dt * tempered_beta * (new_g @ L)
        delta = beta * (new_U - U) + 0.5 * ((u**2 - v**2).sum(axis=1))
        valid = jnp.isfinite(delta) & allowed(y)
        probability = jnp.where(valid,
                                jnp.exp(jnp.minimum(0.0, -delta)), 0.0)
        accepted = jax.random.uniform(mh, beta.shape) < probability
        x = jnp.where(accepted[:, None], y, x)
        v = jnp.where(accepted[:, None], u, -v)
        U = jnp.where(accepted, new_U, U)
        g = jnp.where(accepted[:, None], new_g, g)

        gh = friction * dt
        noise = jax.random.normal(ou, v.shape, dtype=v.dtype)
        v = jnp.exp(-gh) * v + jnp.sqrt(-jnp.expm1(-2.0 * gh)) * noise

        edge = jnp.arange(len(beta) - 1)
        attempted = edge % 2 == parity
        log_ratio = (beta[:-1] - beta[1:]) * (U[:-1] - U[1:])
        threshold = jnp.log(jax.random.uniform(swap, edge.shape))
        exchanged = attempted & (threshold < log_ratio)
        offset = exchanged.astype(edge.dtype)
        permutation = jnp.arange(len(beta)) + jnp.pad(offset, (0, 1))
        permutation -= jnp.pad(offset, (1, 0))

        state = (key, x[permutation], v[permutation], U[permutation],
                 g[permutation], replicas[permutation], 1 - parity)
        record = (state[1], accepted, attempted, exchanged, state[5], dt)
        return state, record, probability

    @partial(jax.jit, static_argnames=('steps', 'tune'))
    def block(state, beta, L, step, steps, tune=False):
        log_step = jnp.log(step)
        weights = beta / beta.sum()

        def advance(carry, i):
            state, log_step, average = carry
            state, record, probability = sweep(state, beta, L,
                                               jnp.exp(log_step))

            if tune:
                gain = 2 / (i + 10)**0.6
                error = weights @ probability - target_accept
                log_step = jnp.clip(log_step + gain * error, -30.0, 10.0)
                average += jnp.where(i >= steps // 2, log_step, 0.0)

            return (state, log_step, average), record

        carry = (state, log_step, jnp.zeros_like(log_step))
        (state, _, average), trace = jax.lax.scan(advance, carry,
                                                 jnp.arange(steps))
        tuned_step = jnp.exp(average / (steps - steps // 2)) if tune else step
        return state, trace, tuned_step

    return initialize, block


def update_ladder(beta, rates, gain, target, hot_bounds=None):
    """ Adjust log-temperature gaps using adjacent swap rates. """
    log_gaps = np.log(-np.diff(np.log(beta)))
    average = rates.mean()
    log_gaps += gain * (rates - average)
    shares = np.exp(log_gaps - log_gaps.max())
    hot = beta[-1]

    if hot_bounds is not None:
        span = -np.log(hot) * np.exp(gain * (average - target))
        hot = np.clip(np.exp(-span), *hot_bounds)

    beta = np.r_[1.0, np.exp(np.log(hot) * np.cumsum(shares) / shares.sum())]
    beta[-1] = hot
    return beta


def window_covariance(draws, beta, ridge):
    """ Average the temperature-rescaled covariance of each slot. """
    centered = draws - draws.mean(axis=0)
    cov = np.einsum('tki,tkj,k->ij', centered, centered, beta,
                    optimize=True) / ((len(draws) - 1) * len(beta))
    return cov + ridge * np.eye(draws.shape[-1])


class PTMAKLABCSS2:
    """ One-chain-per-temperature PT with a finite adaptive warmup. """

    def __init__(self, log_density, friction=0.1, target_accept=0.9,
                 target_swap=0.30, ridge=0.001, allowed=None):
        if not (0 < target_accept < 1 and 0 < target_swap < 1
                and friction > 0 and ridge > 0):
            raise ValueError('Use positive friction and ridge and valid rates')

        self.target_swap = target_swap
        self.ridge = ridge
        if allowed is None:
            allowed = lambda x: jnp.ones(len(x), dtype=bool)

        self.initialize, self.block = make_pt_runner(
            log_density, friction, target_accept, allowed)

    def warmup(self, key, positions, steps=10_000, window=1000, settle=1000,
               step_size=0.3, hot_beta=0.05, tune_hot_beta=False,
               hot_beta_bounds=(1e-4, 0.9)):
        """ Adapt the shared metric, nominal step size, and ladder.

            Parameters
            ----------
            key : jax.Array
                JAX random key.
            positions : (K, d) array_like
                Initial positions for K temperature slots, cold first.
            steps, window, settle : int
                Total warmup sweeps, target window length, and final fixed
                sweeps. The adaptive part uses at least two windows.
            step_size, hot_beta : float
                Initial nominal step size and hottest inverse temperature.
            tune_hot_beta : bool
                Adapt the hottest endpoint as well as the interior ladder.
            hot_beta_bounds : tuple of float
                Lower and upper endpoint bounds when tuning the hottest slot.

            Returns
            -------
            state : tuple
                Final ensemble state for `sample`.
            tuning : dict
                Frozen beta ladder, shared covariance factor and step size.
            history : list of dict
                Warmup parameters and acceptance rates by window.
        """
        positions = jnp.asarray(positions, dtype=float)
        adaptive_steps = steps - settle

        if positions.ndim != 2 or min(positions.shape[0] - 1,
                                      positions.shape[1]) < 1:
            raise ValueError('Expected at least two initial chain positions')
        if not (0 < hot_beta < 1 and np.isfinite(step_size) and step_size > 0
                and adaptive_steps >= 4 and window >= 2 and settle >= 0):
            raise ValueError('Invalid ladder, step size or warmup lengths')
        if tune_hot_beta and not (0 < hot_beta_bounds[0] <= hot_beta
                                  <= hot_beta_bounds[1] < 1):
            raise ValueError('Initial hot beta must lie in the tuning bounds')

        beta = np.geomspace(1.0, hot_beta, len(positions))
        covariance = np.eye(positions.shape[1])
        L = covariance.copy()
        state = self.initialize(key, positions)
        requested = (adaptive_steps + window - 1) // window
        count = max(2, min(adaptive_steps // 2, requested))
        width, extra = divmod(adaptive_steps, count)
        bounds = hot_beta_bounds if tune_hot_beta else None
        history = []

        for index in range(count):
            length = width + int(index < extra)
            state, record, step_size = self.block(state, beta, L, step_size,
                                                 length, tune=True)
            draws, accepted, attempted, exchanged, _, _ = map(np.asarray,
                                                                record)
            step_size = float(step_size)
            rates = exchanged.sum(axis=0) / attempted.sum(axis=0)
            history.append({'steps': length, 'beta': beta.tolist(),
                            'step_size': step_size,
                            'acceptance': accepted.mean(axis=0).tolist(),
                            'swap_acceptance': rates.tolist()})

            if index < count - 1:
                gain = 1 / np.sqrt(index + 2)
                estimate = window_covariance(draws, beta, self.ridge)
                covariance += gain * (estimate - covariance)
                L = np.linalg.cholesky(covariance)
                beta = update_ladder(beta, rates, gain, self.target_swap,
                                     bounds)

        tuning = {'beta': jnp.asarray(beta), 'factor': jnp.asarray(L),
                  'step_size': step_size}

        if settle:
            state, trace = self.sample(state, tuning, settle)
            jax.block_until_ready(trace['positions'])

        return state, tuning, history

    def sample(self, state, tuning, steps):
        """ Run fixed-kernel sweeps with the fitted parameters.

            Returns the next ensemble state and traces for every slot. The
            untempered draws are `trace['positions'][:, 0]`.
        """
        if steps < 1:
            raise ValueError('Sampling requires at least one sweep')

        state, record, _ = self.block(state, tuning['beta'], tuning['factor'],
                                      tuning['step_size'], steps)
        names = ('positions', 'accepted', 'swap_attempted', 'swap_accepted',
                 'replica', 'randomized_step')
        return state, dict(zip(names, record))
