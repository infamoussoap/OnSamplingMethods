"""Vectorized underdamped Langevin samplers for a multivariate Student-t.

The target is a zero-location multivariate Student-t distribution with degrees
of freedom ``nu > 2`` and user-supplied covariance matrix ``covariance``. Its
scale matrix is

    scale = ((nu - 2) / nu) * covariance,

so the target covariance is exactly ``covariance`` rather than the Student-t
scale matrix.

All chains are updated simultaneously. For the adaptive sampler, every chain
uses the same step size and the same preconditioning matrix. The matrix is
estimated from the pooled states of all chains using a batch Welford recursion.

Preconditioner convention
-------------------------
The supplied symmetric positive-definite matrix P is used in

    H(x, p) = U(x) + 0.5 * p.T @ P @ p,

where

    U(x) = 0.5 * (nu + d) * log(1 + x.T @ scale^{-1} @ x / nu).

Thus p ~ N(0, P^{-1}) and the A flow is

    x <- x + t P p.

Using the target covariance as P is a reasonable global preconditioner. Near
the mode, the inverse Hessian is ``((nu - 2) / (nu + d)) * covariance``.

Array shapes
------------
Positions and momenta have shape ``(n_chains, dimension)`` internally.
Returned samples and momenta have shape
``(n_samples, n_chains, dimension)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray
from tqdm.auto import tqdm


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass
class SamplingResult:
    """Output from a vectorized sampler run."""

    samples: FloatArray
    momenta: FloatArray
    step_sizes: FloatArray
    final_step_size: float
    final_preconditioner: FloatArray
    accepted: Optional[BoolArray] = None
    accept_probabilities: Optional[FloatArray] = None
    metric_update_iterations: list[int] = field(default_factory=list)
    metric_update_values: list[FloatArray] = field(default_factory=list)

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def n_chains(self) -> int:
        return int(self.samples.shape[1])

    @property
    def dimension(self) -> int:
        return int(self.samples.shape[2])

    @property
    def acceptance_rate(self) -> Optional[float]:
        """Acceptance rate pooled over samples and chains."""
        if self.accepted is None:
            return None
        return float(np.mean(self.accepted))

    @property
    def acceptance_rate_per_chain(self) -> Optional[FloatArray]:
        """Acceptance rate for each chain."""
        if self.accepted is None:
            return None
        return np.mean(self.accepted, axis=0)

    def pooled_mean(self) -> FloatArray:
        """Mean after pooling retained draws from all chains."""
        return self.samples.reshape(-1, self.dimension).mean(axis=0)

    def pooled_covariance(self) -> FloatArray:
        """Empirical covariance after pooling retained draws from all chains."""
        pooled = self.samples.reshape(-1, self.dimension)
        return np.cov(pooled, rowvar=False)


class _OnlineCovariance:
    """Multivariate Welford recursion supporting vectorized batch updates."""

    def __init__(self, dimension: int) -> None:
        self.n = 0
        self.mean = np.zeros(dimension, dtype=float)
        self.m2 = np.zeros((dimension, dimension), dtype=float)

    def update_batch(self, x: FloatArray) -> None:
        """Add a batch with shape ``(batch_size, dimension)``."""
        if x.ndim != 2 or x.shape[1] != self.mean.size:
            raise ValueError(
                f"x must have shape (batch_size, {self.mean.size})."
            )
        if x.shape[0] == 0:
            return

        batch_n = x.shape[0]
        batch_mean = np.mean(x, axis=0)
        centered = x - batch_mean
        batch_m2 = centered.T @ centered

        if self.n == 0:
            self.n = batch_n
            self.mean = batch_mean.copy()
            self.m2 = batch_m2
            return

        old_n = self.n
        new_n = old_n + batch_n
        delta = batch_mean - self.mean

        self.mean += delta * (batch_n / new_n)
        self.m2 += (
            batch_m2
            + np.outer(delta, delta) * (old_n * batch_n / new_n)
        )
        self.n = new_n

    def covariance(self) -> FloatArray:
        if self.n < 2:
            raise ValueError("At least two pooled states are required.")
        return self.m2 / (self.n - 1)


class _DualAveraging:
    """Nesterov dual averaging for one shared step size."""

    def __init__(
        self,
        initial_step_size: float,
        target_accept: float,
        *,
        gamma: float = 0.05,
        t0: float = 10.0,
        kappa: float = 0.75,
        min_step_size: float = 1e-6,
        max_step_size: float = 10.0,
    ) -> None:
        if not 0.0 < target_accept < 1.0:
            raise ValueError("target_accept must lie strictly between 0 and 1.")
        if initial_step_size <= 0.0:
            raise ValueError("initial_step_size must be positive.")

        self.target_accept = float(target_accept)
        self.gamma = float(gamma)
        self.t0 = float(t0)
        self.kappa = float(kappa)
        self.min_log_h = float(np.log(min_step_size))
        self.max_log_h = float(np.log(max_step_size))
        self.mu = float(np.log(10.0 * initial_step_size))
        self.log_h = float(np.log(initial_step_size))
        self.log_h_bar = self.log_h
        self.h_bar = 0.0
        self.iteration = 0

    def update(self, mean_accept_probability: float) -> float:
        self.iteration += 1
        t = self.iteration
        weight = 1.0 / (t + self.t0)
        self.h_bar = (1.0 - weight) * self.h_bar + weight * (
            self.target_accept - mean_accept_probability
        )

        raw_log_h = self.mu - np.sqrt(t) * self.h_bar / self.gamma
        self.log_h = float(np.clip(raw_log_h, self.min_log_h, self.max_log_h))

        averaging_weight = t ** (-self.kappa)
        self.log_h_bar = (
            averaging_weight * self.log_h
            + (1.0 - averaging_weight) * self.log_h_bar
        )
        return float(np.exp(self.log_h))

    def final_step_size(self) -> float:
        return float(
            np.exp(np.clip(self.log_h_bar, self.min_log_h, self.max_log_h))
        )


class StudentTOBABABO:
    """Vectorized OBABABO samplers for a zero-location Student-t target."""

    _B1 = (3.0 - np.sqrt(3.0)) / 6.0
    _B2 = 1.0 - 2.0 * _B1
    _A1 = 0.5
    _A2 = 0.5

    def __init__(
        self,
        covariance: ArrayLike,
        preconditioner: ArrayLike,
        *,
        degrees_of_freedom: float = 5.0,
        n_chains: int = 4,
        friction: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        self.covariance = self._validate_spd(covariance, "covariance")
        self.dimension = self.covariance.shape[0]

        self.degrees_of_freedom = float(degrees_of_freedom)
        if not np.isfinite(self.degrees_of_freedom):
            raise ValueError("degrees_of_freedom must be finite.")
        if self.degrees_of_freedom <= 2.0:
            raise ValueError(
                "degrees_of_freedom must exceed 2 because covariance is "
                "interpreted as the target covariance matrix."
            )

        # For a multivariate Student-t with scale S and nu degrees of freedom,
        # Cov(X) = nu / (nu - 2) * S. Therefore S is chosen so that the
        # user-supplied covariance is the actual target covariance.
        self.scale_matrix = (
            (self.degrees_of_freedom - 2.0)
            / self.degrees_of_freedom
            * self.covariance
        )
        self._scale_cholesky = np.linalg.cholesky(self.scale_matrix)

        if not isinstance(n_chains, (int, np.integer)) or n_chains <= 0:
            raise ValueError("n_chains must be a positive integer.")
        self.n_chains = int(n_chains)

        self.friction = float(friction)
        if self.friction <= 0.0:
            raise ValueError("friction must be positive.")

        self.rng = np.random.default_rng(seed)
        self._set_preconditioner(preconditioner)

    @staticmethod
    def _validate_spd(matrix: ArrayLike, name: str) -> FloatArray:
        value = np.asarray(matrix, dtype=float)
        if value.ndim != 2 or value.shape[0] != value.shape[1]:
            raise ValueError(f"{name} must be a square matrix.")
        value = 0.5 * (value + value.T)
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} contains non-finite values.")
        try:
            np.linalg.cholesky(value)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"{name} must be symmetric positive definite.") from exc
        return value

    def _set_preconditioner(self, preconditioner: ArrayLike) -> None:
        value = self._validate_spd(preconditioner, "preconditioner")
        if value.shape != (self.dimension, self.dimension):
            raise ValueError(
                "preconditioner must have the same dimensions as covariance."
            )
        self.preconditioner = value
        self._preconditioner_cholesky = np.linalg.cholesky(value)

    def _initial_state(self, value: ArrayLike, name: str) -> FloatArray:
        """Broadcast a scalar or one vector across chains, or accept all chains."""
        array = np.asarray(value, dtype=float)

        if array.ndim == 0:
            return np.full(
                (self.n_chains, self.dimension), float(array), dtype=float
            )

        if array.shape == (self.dimension,):
            return np.broadcast_to(
                array, (self.n_chains, self.dimension)
            ).copy()

        if array.shape == (self.n_chains, self.dimension):
            return array.copy()

        raise ValueError(
            f"{name} must be scalar, have shape ({self.dimension},), or have "
            f"shape ({self.n_chains}, {self.dimension})."
        )

    def _initial_position(self, x0: ArrayLike) -> FloatArray:
        return self._initial_state(x0, "x0")

    def _initial_momentum(self, p0: Optional[ArrayLike]) -> FloatArray:
        if p0 is None:
            return self._draw_stationary_momentum()
        return self._initial_state(p0, "p0")

    def _draw_stationary_momentum(self) -> FloatArray:
        """Draw independent momenta from N(0, P^{-1}) for all chains."""
        z = self.rng.normal(size=(self.n_chains, self.dimension))
        return np.linalg.solve(self._preconditioner_cholesky.T, z.T).T

    def _scale_precision_action(self, x: FloatArray) -> FloatArray:
        """Return ``x @ scale_matrix^{-1}`` in row-vector storage."""
        y = np.linalg.solve(self._scale_cholesky, x.T)
        return np.linalg.solve(self._scale_cholesky.T, y).T

    def _gradient_potential(self, x: FloatArray) -> FloatArray:
        """Gradient of the negative log Student-t density."""
        precision_x = self._scale_precision_action(x)
        mahalanobis_squared = np.einsum("nd,nd->n", x, precision_x)
        multiplier = (
            self.degrees_of_freedom + self.dimension
        ) / (self.degrees_of_freedom + mahalanobis_squared)
        return multiplier[:, None] * precision_x

    def _potential_energy(self, x: FloatArray) -> FloatArray:
        """Negative log target density, up to an additive constant."""
        precision_x = self._scale_precision_action(x)
        mahalanobis_squared = np.einsum("nd,nd->n", x, precision_x)
        return 0.5 * (self.degrees_of_freedom + self.dimension) * np.log1p(
            mahalanobis_squared / self.degrees_of_freedom
        )

    def _kinetic_energy(self, p: FloatArray) -> FloatArray:
        preconditioned_p = p @ self.preconditioner
        return 0.5 * np.einsum("nd,nd->n", p, preconditioned_p)

    def _hamiltonian(self, x: FloatArray, p: FloatArray) -> FloatArray:
        return self._potential_energy(x) + self._kinetic_energy(p)

    def _o_half_step(self, p: FloatArray, step_size: float) -> FloatArray:
        eta = np.exp(-0.5 * self.friction * step_size)
        noise_scale = np.sqrt(max(0.0, 1.0 - eta * eta))
        return eta * p + noise_scale * self._draw_stationary_momentum()

    def _a_step(
        self, x: FloatArray, p: FloatArray, duration: float
    ) -> FloatArray:
        return x + duration * (p @ self.preconditioner)

    def _b_step(
        self, x: FloatArray, p: FloatArray, duration: float
    ) -> FloatArray:
        return p - duration * self._gradient_potential(x)

    def _babab(
        self, x: FloatArray, p: FloatArray, step_size: float
    ) -> tuple[FloatArray, FloatArray]:
        p = self._b_step(x, p, self._B1 * step_size)
        x = self._a_step(x, p, self._A1 * step_size)
        p = self._b_step(x, p, self._B2 * step_size)
        x = self._a_step(x, p, self._A2 * step_size)
        p = self._b_step(x, p, self._B1 * step_size)
        return x, p

    def _unadjusted_step(
        self, x: FloatArray, p: FloatArray, step_size: float
    ) -> tuple[FloatArray, FloatArray]:
        p = self._o_half_step(p, step_size)
        x, p = self._babab(x, p, step_size)
        p = self._o_half_step(p, step_size)
        return x, p

    def _metropolis_step(
        self, x: FloatArray, p: FloatArray, step_size: float
    ) -> tuple[FloatArray, FloatArray, BoolArray, FloatArray]:
        """Perform independent accept/reject decisions for all chains."""
        # The O step is exact, so only the BABAB energy error is corrected.
        p_before_babab = self._o_half_step(p, step_size)
        initial_energy = self._hamiltonian(x, p_before_babab)

        proposed_x, proposed_p = self._babab(x, p_before_babab, step_size)
        proposed_energy = self._hamiltonian(proposed_x, proposed_p)
        energy_error = proposed_energy - initial_energy

        finite = np.isfinite(energy_error)
        log_acceptance = np.where(finite, np.minimum(0.0, -energy_error), -np.inf)
        accept_probability = np.exp(log_acceptance)
        accepted = np.log(self.rng.uniform(size=self.n_chains)) < log_acceptance

        x = np.where(accepted[:, None], proposed_x, x)
        p = np.where(accepted[:, None], proposed_p, -p_before_babab)

        # The second exact O half-step is applied after accept/reject.
        p = self._o_half_step(p, step_size)
        return x, p, accepted, accept_probability

    @staticmethod
    def _regularize_covariance(
        covariance: FloatArray,
        *,
        shrinkage: float,
        jitter: float,
        min_eigenvalue: float,
        max_eigenvalue: float,
    ) -> FloatArray:
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError("metric_shrinkage must lie in [0, 1].")
        if jitter < 0.0:
            raise ValueError("metric_jitter cannot be negative.")
        if min_eigenvalue <= 0.0:
            raise ValueError("metric_min_eigenvalue must be positive.")
        if max_eigenvalue < min_eigenvalue:
            raise ValueError(
                "metric_max_eigenvalue must be at least metric_min_eigenvalue."
            )

        dimension = covariance.shape[0]
        scale = float(np.trace(covariance) / dimension)
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0

        identity = np.eye(dimension)
        regularized = (
            (1.0 - shrinkage) * covariance
            + shrinkage * scale * identity
            + jitter * identity
        )
        eigenvalues, eigenvectors = np.linalg.eigh(regularized)
        eigenvalues = np.clip(eigenvalues, min_eigenvalue, max_eigenvalue)
        return (eigenvectors * eigenvalues) @ eigenvectors.T

    def sample_unadjusted(
        self,
        n_samples: int,
        step_size: float,
        *,
        n_warmup: int = 0,
        x0: ArrayLike = 0.0,
        p0: Optional[ArrayLike] = None,
        progress: bool = True,
    ) -> SamplingResult:
        """Run vectorized unadjusted OBABABO with a fixed preconditioner."""
        self._validate_run_inputs(n_samples, n_warmup, step_size)
        x = self._initial_position(x0)
        p = self._initial_momentum(p0)

        samples = np.empty(
            (n_samples, self.n_chains, self.dimension), dtype=float
        )
        momenta = np.empty_like(samples)
        step_sizes = np.full(n_samples, step_size, dtype=float)

        iterations = tqdm(
            range(n_warmup + n_samples),
            desc=f"Unadjusted OBABABO ({self.n_chains} chains)",
            unit="iter",
            disable=not progress,
        )
        for iteration in iterations:
            x, p = self._unadjusted_step(x, p, step_size)
            if iteration >= n_warmup:
                index = iteration - n_warmup
                samples[index] = x
                momenta[index] = p

        return SamplingResult(
            samples=samples,
            momenta=momenta,
            step_sizes=step_sizes,
            final_step_size=float(step_size),
            final_preconditioner=self.preconditioner.copy(),
        )

    def sample_metropolis_fixed(
        self,
        n_samples: int,
        step_size: float,
        *,
        n_warmup: int = 0,
        adapt_steps: Optional[int] = None,
        target_accept: float = 0.9,
        adapt_step_size: bool = True,
        x0: ArrayLike = 0.0,
        p0: Optional[ArrayLike] = None,
        progress: bool = True,
    ) -> SamplingResult:
        """Run adjusted OBABABO with one fixed preconditioner for all chains.

        If enabled, one shared step size is adapted using the mean acceptance
        probability across all chains at each warmup iteration.
        """
        self._validate_run_inputs(n_samples, n_warmup, step_size)
        adapt_steps = self._resolve_adapt_steps(
            n_warmup, adapt_steps, adapt_step_size
        )

        x = self._initial_position(x0)
        p = self._initial_momentum(p0)
        h = float(step_size)
        dual = _DualAveraging(h, target_accept) if adapt_steps > 0 else None

        samples = np.empty(
            (n_samples, self.n_chains, self.dimension), dtype=float
        )
        momenta = np.empty_like(samples)
        accepted = np.empty((n_samples, self.n_chains), dtype=bool)
        accept_probabilities = np.empty(
            (n_samples, self.n_chains), dtype=float
        )
        step_sizes = np.empty(n_samples, dtype=float)

        iterations = tqdm(
            range(n_warmup + n_samples),
            desc=f"Metropolis OBABABO, fixed P ({self.n_chains} chains)",
            unit="iter",
            disable=not progress,
        )
        accepted_count = 0
        proposal_count = 0

        for iteration in iterations:
            h_used = h
            x, p, did_accept, accept_probability = self._metropolis_step(
                x, p, h_used
            )

            accepted_count += int(np.sum(did_accept))
            proposal_count += self.n_chains

            if iteration < adapt_steps:
                assert dual is not None
                h = dual.update(float(np.mean(accept_probability)))
                if iteration + 1 == adapt_steps:
                    h = dual.final_step_size()

            # Force a visible live update of the shared step size and the
            # cumulative acceptance rate pooled over all chains.
            iterations.set_postfix(
                {
                    "step_size": f"{h:.3e}",
                    "acceptance_rate": f"{accepted_count / proposal_count:.3f}",
                },
                refresh=True,
            )

            if iteration >= n_warmup:
                index = iteration - n_warmup
                samples[index] = x
                momenta[index] = p
                accepted[index] = did_accept
                accept_probabilities[index] = accept_probability
                step_sizes[index] = h_used

        return SamplingResult(
            samples=samples,
            momenta=momenta,
            accepted=accepted,
            accept_probabilities=accept_probabilities,
            step_sizes=step_sizes,
            final_step_size=float(h),
            final_preconditioner=self.preconditioner.copy(),
        )

    def sample_metropolis_adaptive(
        self,
        n_samples: int,
        step_size: float,
        *,
        n_warmup: int,
        adapt_steps: Optional[int] = None,
        target_accept: float = 0.9,
        x0: ArrayLike = 0.0,
        p0: Optional[ArrayLike] = None,
        metric_update_interval: int = 25,
        metric_adapt_start: int = 50,
        metric_adapt_end_buffer: int = 50,
        metric_shrinkage: float = 0.05,
        metric_jitter: float = 1e-8,
        metric_min_eigenvalue: float = 1e-8,
        metric_max_eigenvalue: float = 1e8,
        progress: bool = True,
    ) -> SamplingResult:
        """Run adjusted OBABABO with shared finite adaptation.

        During the first ``adapt_steps`` warmup iterations:

        * one shared step size is adapted from the mean acceptance probability;
        * every chain position is added to one pooled covariance estimator;
        * every chain uses the same periodically updated preconditioner;
        * all momenta are redrawn whenever the shared preconditioner changes.

        Both the step size and preconditioner are frozen before retained
        samples are generated.
        """
        self._validate_run_inputs(n_samples, n_warmup, step_size)
        adapt_steps = self._resolve_adapt_steps(n_warmup, adapt_steps, True)
        if adapt_steps == 0:
            raise ValueError("Adaptive sampling requires at least one warmup step.")
        if metric_update_interval <= 0:
            raise ValueError("metric_update_interval must be positive.")
        if metric_adapt_start < 1:
            raise ValueError("metric_adapt_start must be positive.")
        if metric_adapt_end_buffer < 0:
            raise ValueError("metric_adapt_end_buffer cannot be negative.")

        x = self._initial_position(x0)
        p = self._initial_momentum(p0)
        h = float(step_size)
        dual = _DualAveraging(h, target_accept)
        covariance_estimator = _OnlineCovariance(self.dimension)

        samples = np.empty(
            (n_samples, self.n_chains, self.dimension), dtype=float
        )
        momenta = np.empty_like(samples)
        accepted = np.empty((n_samples, self.n_chains), dtype=bool)
        accept_probabilities = np.empty(
            (n_samples, self.n_chains), dtype=float
        )
        step_sizes = np.empty(n_samples, dtype=float)
        metric_update_iterations: list[int] = []
        metric_update_values: list[FloatArray] = []

        metric_adapt_end = max(
            metric_adapt_start,
            adapt_steps - metric_adapt_end_buffer,
        )
        metric_adapt_end = min(metric_adapt_end, adapt_steps)

        iterations = tqdm(
            range(n_warmup + n_samples),
            desc=f"Metropolis OBABABO, adaptive P ({self.n_chains} chains)",
            unit="iter",
            disable=not progress,
        )
        accepted_count = 0
        proposal_count = 0

        for iteration in iterations:
            h_used = h
            x, p, did_accept, accept_probability = self._metropolis_step(
                x, p, h_used
            )

            accepted_count += int(np.sum(did_accept))
            proposal_count += self.n_chains

            if iteration < adapt_steps:
                # Add all chains from this iteration to one shared estimator.
                covariance_estimator.update_batch(x)

                # Tune one shared step size using the ensemble mean acceptance.
                h = dual.update(float(np.mean(accept_probability)))

                completed = iteration + 1
                should_update_metric = (
                    completed >= metric_adapt_start
                    and completed <= metric_adapt_end
                    and completed % metric_update_interval == 0
                    and covariance_estimator.n >= 2
                )
                if should_update_metric:
                    empirical_covariance = covariance_estimator.covariance()
                    shared_preconditioner = self._regularize_covariance(
                        empirical_covariance,
                        shrinkage=metric_shrinkage,
                        jitter=metric_jitter,
                        min_eigenvalue=metric_min_eigenvalue,
                        max_eigenvalue=metric_max_eigenvalue,
                    )
                    self._set_preconditioner(shared_preconditioner)

                    # The invariant momentum covariance changes to P^{-1}.
                    # Redraw every chain from the same updated momentum law.
                    p = self._draw_stationary_momentum()
                    metric_update_iterations.append(completed)
                    metric_update_values.append(self.preconditioner.copy())

                if completed == adapt_steps:
                    h = dual.final_step_size()

            # Force a visible live update of the shared step size and the
            # cumulative acceptance rate pooled over all chains.
            iterations.set_postfix(
                {
                    "step_size": f"{h:.3e}",
                    "acceptance_rate": f"{accepted_count / proposal_count:.3f}",
                },
                refresh=True,
            )

            if iteration >= n_warmup:
                index = iteration - n_warmup
                samples[index] = x
                momenta[index] = p
                accepted[index] = did_accept
                accept_probabilities[index] = accept_probability
                step_sizes[index] = h_used

        return SamplingResult(
            samples=samples,
            momenta=momenta,
            accepted=accepted,
            accept_probabilities=accept_probabilities,
            step_sizes=step_sizes,
            final_step_size=float(h),
            final_preconditioner=self.preconditioner.copy(),
            metric_update_iterations=metric_update_iterations,
            metric_update_values=metric_update_values,
        )

    @staticmethod
    def _validate_run_inputs(
        n_samples: int, n_warmup: int, step_size: float
    ) -> None:
        if not isinstance(n_samples, (int, np.integer)) or n_samples <= 0:
            raise ValueError("n_samples must be a positive integer.")
        if not isinstance(n_warmup, (int, np.integer)) or n_warmup < 0:
            raise ValueError("n_warmup must be a nonnegative integer.")
        if step_size <= 0.0:
            raise ValueError("step_size must be positive.")

    @staticmethod
    def _resolve_adapt_steps(
        n_warmup: int,
        adapt_steps: Optional[int],
        adaptation_enabled: bool,
    ) -> int:
        if not adaptation_enabled:
            return 0
        value = n_warmup if adapt_steps is None else adapt_steps
        if not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError("adapt_steps must be a nonnegative integer.")
        if value > n_warmup:
            raise ValueError("adapt_steps cannot exceed n_warmup.")
        return int(value)


if __name__ == "__main__":
    covariance = np.array([[1.0, 0.8], [0.8, 2.0]])
    initial_preconditioner = np.eye(2)

    sampler = StudentTOBABABO(
        covariance,
        initial_preconditioner,
        degrees_of_freedom=5.0,
        n_chains=8,
        friction=1.0,
        seed=123,
    )

    # Chain-specific starting positions can also be supplied with shape
    # (n_chains, dimension). A scalar is broadcast across every chain.
    result = sampler.sample_metropolis_adaptive(
        n_samples=10_000,
        n_warmup=2_000,
        step_size=0.25,
        target_accept=0.9,
        x0=0.0,
    )

    print("degrees of freedom:", sampler.degrees_of_freedom)
    print("target scale matrix:\n", sampler.scale_matrix)
    print("target covariance:\n", sampler.covariance)
    print("samples shape:", result.samples.shape)
    print("pooled acceptance rate:", result.acceptance_rate)
    print("acceptance rate per chain:", result.acceptance_rate_per_chain)
    print("final step size:", result.final_step_size)
    print("final shared preconditioner:\n", result.final_preconditioner)
    print("pooled sample mean:", result.pooled_mean())
    print("pooled sample covariance:\n", result.pooled_covariance())
