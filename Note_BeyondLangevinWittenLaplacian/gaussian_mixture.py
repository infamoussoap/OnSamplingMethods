"""The three-component 20D and 50D targets from Pathiraja and Parpas."""

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp


class GaussianMixture:
    """ A target density and iid sampler for a full-covariance mixture. """

    def __init__(self, weights, means, covariances):
        self.weights = weights
        self.means = means
        self.covariances = covariances
        self.cholesky = np.linalg.cholesky(covariances)
        self.precisions = jnp.asarray(np.linalg.inv(covariances))
        log_det = np.linalg.slogdet(covariances)[1]
        log_normalizer = 0.5 * means.shape[1] * np.log(2 * np.pi)
        self.log_weights = jnp.asarray(np.log(weights) - 0.5 * log_det
                                       - log_normalizer)

    def log_components(self, x):
        centered = x - self.means
        q = jnp.einsum('ki,kij,kj->k', centered, self.precisions, centered)
        return self.log_weights - 0.5 * q

    def log_density(self, x):
        return logsumexp(self.log_components(x))

    def batch_value_grad(self, x):
        """ Evaluate the cold potential and gradient for (n, d) points. """
        centered = x[:, None] - self.means
        precision = (self.precisions + self.precisions.swapaxes(-1, -2)) / 2
        g = jnp.einsum('kij,nkj->nki', precision, centered)
        terms = self.log_weights - 0.5 * (centered * g).sum(axis=-1)
        shift = terms.max(axis=1)
        weights = jnp.exp(terms - shift[:, None])
        normalizer = weights.sum(axis=1)
        gradient = (weights[..., None] * g).sum(axis=1) / normalizer[:, None]
        return -shift - jnp.log(normalizer), gradient

    def sample(self, rng, size):
        labels = rng.choice(len(self.weights), size, p=self.weights)
        z = rng.standard_normal((size, self.means.shape[1]))
        return self.means[labels] + np.einsum('nij,nj->ni',
                                             self.cholesky[labels], z)


def lifted_parameters(seed, dim):
    weights = np.array([0.45, 0.45, 0.10])
    i = np.arange(1, dim - 1)
    delta = 2 * (-1.0)**i / np.sqrt(i)
    first_two = np.array([[-4, 0], [4, 0], [0, 3]])
    shifts = np.array([2, -2, 1])[:, None] * delta
    means = np.column_stack((first_two, shifts))

    diagonal = np.full((3, dim), 0.8)
    diagonal[:, :2] = [[0.6, 0.4], [0.6, 0.4], [2, 0.5]]
    A = np.random.default_rng(seed).standard_normal((3, dim, dim))
    covariances = (diagonal[:, :, None] * np.eye(dim)
                   + 0.05 / dim * (A @ A.swapaxes(1, 2)))
    return weights, means, covariances


class GaussianMixture20D(GaussianMixture):
    """ The released 20D target with seeded covariance perturbations. """

    def __init__(self, seed):
        super().__init__(*lifted_parameters(seed, 20))


class GaussianMixture50D(GaussianMixture):
    """ The 50D extension with a fixed NumPy covariance realization. """

    def __init__(self, seed=2026):
        super().__init__(*lifted_parameters(seed, 50))
