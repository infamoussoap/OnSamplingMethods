"""Seven planar Lennard–Jones atoms in reduced Cartesian coordinates."""

import jax.numpy as jnp
import numpy as np


ATOMS = 7
PAIR_I, PAIR_J = np.triu_indices(ATOMS, 1)
BETA = 20
GLOBAL_MINIMUM = -12.535


def atom_coordinates(q):
    """ Map an 11-vector to positions with atoms 1 and 2 on the x-axis. """
    fixed = jnp.zeros(4, dtype=q.dtype).at[2].set(q[0])
    return jnp.concatenate((fixed, q[1:])).reshape(ATOMS, 2)


def squared_distances(q):
    x = atom_coordinates(q)
    return ((x[PAIR_I] - x[PAIR_J])**2).sum(axis=1)


def potential(q):
    """ Evaluate the Lennard–Jones potential with sigma = epsilon = 1. """
    inverse_r6 = squared_distances(q)**-3
    return 4 * (inverse_r6 * (inverse_r6 - 1)).sum()


def log_density(q):
    return -BETA * potential(q)
