"""Shared BCSS-2 Metropolis-adjusted kinetic Langevin transition."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def make_makla_core(log_density, friction, allowed, batch_value_grad=None):
    """ Build initialization and local moves for a batch of replicas. """
    if allowed is None:
        allowed = lambda x: jnp.ones(len(x), dtype=bool)

    if batch_value_grad is None:
        def potential(x):
            return -log_density(x)

        value_grad = jax.vmap(jax.value_and_grad(potential))
        grad = jax.vmap(jax.grad(potential))
    else:
        value_grad = batch_value_grad

        def grad(x):
            return value_grad(x)[1]

    b1 = (3 - np.sqrt(3)) / 6
    b2 = 1 - 2 * b1

    def initialize(key, x):
        key, momentum_key = jax.random.split(key)
        U, g = value_grad(x)
        v = jax.random.normal(momentum_key, x.shape, dtype=x.dtype)
        return key, x, v, U, g

    def kick(g, L):
        return g if L is None else g @ L

    def drift(v, L):
        return v if L is None else v @ L.T

    def local_move(x, v, U, g, beta, L, dt, mh, ou):
        scale = dt * jnp.asarray(beta)[..., None]
        u = v - b1 * scale * kick(g, L)
        y = x + 0.5 * dt * drift(u, L)
        u -= b2 * scale * kick(grad(y), L)
        y += 0.5 * dt * drift(u, L)
        new_U, new_g = value_grad(y)
        u -= b1 * scale * kick(new_g, L)

        delta = beta * (new_U - U) + 0.5 * ((u**2 - v**2).sum(axis=1))
        valid = jnp.isfinite(delta) & allowed(y)
        probability = jnp.where(valid,
                                jnp.exp(jnp.minimum(0.0, -delta)), 0.0)
        accepted = jax.random.uniform(mh, probability.shape) < probability
        x = jnp.where(accepted[:, None], y, x)
        v = jnp.where(accepted[:, None], u, -v)
        U = jnp.where(accepted, new_U, U)
        g = jnp.where(accepted[:, None], new_g, g)

        gh = friction * dt
        noise = jax.random.normal(ou, v.shape, dtype=v.dtype)
        v = jnp.exp(-gh) * v + jnp.sqrt(-jnp.expm1(-2.0 * gh)) * noise
        return x, v, U, g, accepted, probability

    return initialize, local_move


def make_cold_runner(log_density, allowed, batch_value_grad=None):
    """ Compile fixed-step, untempered moves on independent cold chains. """
    initialize, local = make_makla_core(log_density, 0.1, allowed,
                                        batch_value_grad)

    @partial(jax.jit, static_argnames=('steps', 'record_first'))
    def advance(state, L, step, steps, record_first=False):
        counts = jnp.zeros(len(state[1]), dtype=jnp.int64)

        def sweep(carry, _):
            (key, x, v, U, g), total = carry
            key, mh, ou = jax.random.split(key, 3)
            x, v, U, g, accepted, _ = local(
                x, v, U, g, 1.0, L, step, mh, ou)
            return ((key, x, v, U, g), total + accepted), (
                x[0] if record_first else None)

        (state, counts), trace = jax.lax.scan(
            sweep, (state, counts), None, length=steps)
        return state, trace, counts

    return jax.jit(initialize), advance
