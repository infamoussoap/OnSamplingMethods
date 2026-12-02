"""JAX implementation of the released TPIS exploration and Langevin phases."""

import jax
import jax.numpy as jnp


def systematic_resample(key, log_weights):
    cumulative = jnp.cumsum(jax.nn.softmax(log_weights)).at[-1].set(1.0)
    points = jnp.arange(cumulative.size) + jax.random.uniform(key)
    return jnp.searchsorted(cumulative, points / cumulative.size, side='right')


def make_tpis(log_density, variant, target, explore_steps, chunk, step,
              weight_step, beta, clip):
    """ Build compiled exploration and cold chunks for a released target.

        Parameters
        ----------
        log_density : callable
            Scalar cold log density for a position of shape (d,).
        variant : {'E', 'FK'}
            Exponential or Feynman--Kac particle weights.
        target : str
            Target key selecting the update order in the released script.
        explore_steps, chunk : int
            Lengths of the hot phase and of one timed cold block.
        step, weight_step, beta : float
            Euler and reaction steps in cold-potential units and relative
            exploratory inverse temperature.
        clip : callable
            Apply the target's boundary convention to (n, d) positions.

        Returns
        -------
        explore, advance : callable
            Compiled hot and cold phases. The hot phase takes a PRNG key
            and (n, d) positions and tangent vectors from the release.
    """
    grad = jax.grad(lambda x: -log_density(x))
    batch_grad = jax.vmap(grad)
    hvp = jax.vmap(lambda x, u: jax.jvp(grad, (x,), (u,))[1])

    def move(x, key, inverse_temp):
        noise = jax.random.normal(key, x.shape, dtype=x.dtype)
        return clip(x - step * batch_grad(x)
                    + jnp.sqrt(2 * step / inverse_temp) * noise)

    def normalize(u):
        norm = jnp.maximum(jnp.finfo(u.dtype).tiny,
                           jnp.linalg.norm(u, axis=1))
        return u / norm[:, None], norm

    def hot_step(_, state):
        key, x, u, previous, ancestors = state
        key, noise, resample = jax.random.split(key, 3)

        if variant == 'FK' and target == '50d':
            u, norm = normalize(u)
            selected = systematic_resample(resample, jnp.log(norm))
            x, u = x[selected], u[selected]
            return (key, move(x, noise, beta), u - step * hvp(x, u), x,
                    ancestors[selected])

        if variant == 'FK':
            u, norm = normalize(u - step * hvp(x, u))
            selected = systematic_resample(resample, jnp.log(norm))
            return (key, move(x, noise, beta)[selected], u[selected],
                    previous, ancestors[selected])

        if target == 'lj7':
            curvature = (u * hvp(previous, u)).sum(axis=1)
            selected = systematic_resample(resample, -weight_step * curvature)
            x, u = x[selected], u[selected]
            u, _ = normalize(u - step * hvp(x, u))
        else:
            at = x if target == '50d' else previous
            u, _ = normalize(u - step * hvp(at, u))
            curvature = (u * hvp(at, u)).sum(axis=1)
            selected = systematic_resample(resample, -weight_step * curvature)
            x, u = x[selected], u[selected]

        return key, move(x, noise, beta), u, x, ancestors[selected]

    @jax.jit
    def explore(key, x, u):
        state = (key, x, u, x, jnp.arange(len(x)))
        key, x, _, _, ancestors = jax.lax.fori_loop(
            0, explore_steps, hot_step, state)
        occupied = (jnp.bincount(ancestors, length=len(x)) > 0).sum()
        return (key, x), occupied

    def cold_step(_, state):
        key, x = state
        key, noise = jax.random.split(key)
        return key, move(x, noise, 1.0)

    @jax.jit
    def advance(state):
        return jax.lax.fori_loop(0, chunk, cold_step, state)

    return explore, advance
