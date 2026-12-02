"""The two targets and starting distributions used in Figure 3."""

import jax.numpy as jnp
import numpy as np

from gaussian_mixture import GaussianMixture


def gaussian_mixture_2d():
    weights = np.array([1/3, 1/6, 1/3, 1/6])
    means = np.array([[3, 3], [9, 10], [2, 2], [10, 4]])
    corr = np.array([-0.8377, 0.8377, -0.8377, -0.6701])
    covariance = np.repeat(np.eye(2)[None, :, :], 4, axis=0)
    covariance[:, 0, 1] = covariance[:, 1, 0] = corr
    covariance *= np.array([0.7, 0.7, 0.7, 2.0])[:, None, None]
    return GaussianMixture(weights, means, covariance)


class FourChannelQuartic:
    """ The modified double well from the MATLAB release. """

    def __init__(self):
        self.centers = jnp.array([-1.2, -0.4, 0.4, 1.2])
        y = jnp.linspace(-2, 2, 50_001)
        side_energy = y**2 + 8 * self.gates(y).sum(axis=-1)
        self.strength = 32 - side_energy.min() + self.centers**2

    def gates(self, y):
        y = jnp.asarray(y)
        return jnp.exp(-(y[..., None] - self.centers)**2 / 0.02)

    def potential(self, x, y):
        R = jnp.exp(-x**2 / (2 * 0.84**2))
        G = self.gates(y)
        double_well = (6 / 16) * (x**2 - 4)**2
        return (double_well + y**2 + R * (18 - G @ self.strength)
                + 8 * G.sum(-1))

    def log_density(self, x):
        return -self.potential(x[0], x[1])

    def sample(self, rng, size, cells=2000):
        """ Sample midpoint grid masses with uniform within-cell jitter. """
        width = 10 / cells
        coordinates = -5 + width * (np.arange(cells) + 0.5)
        V = self.potential(coordinates[None, :], coordinates[:, None])
        mass = np.exp(-np.asarray(V).ravel())
        indices = rng.choice(mass.size, size, p=mass / mass.sum())
        columns, rows = indices % cells, indices // cells
        centers = coordinates[np.column_stack((columns, rows))]
        return centers + width * rng.uniform(-0.5, 0.5, size=(size, 2))


def quartic_region(x):
    return (x[..., 0] >= -1).astype(int) + (x[..., 0] >= 1).astype(int)
