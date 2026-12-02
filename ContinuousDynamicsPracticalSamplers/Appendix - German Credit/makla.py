"""Momentum-persistent, one-step OBABABO MAKLA for German Credit.

This script targets the centred hierarchical logistic-regression posterior used
for the German Credit experiment in Gorinova, Moore and Hoffman (ICML 2020):

    log_tau_zero ~ Normal(0, 10)
    log_tau_i    ~ Normal(log_tau_zero, 1)
    beta_i       ~ Normal(0, exp(log_tau_i))
    y_n          ~ Bernoulli(logit^{-1}(x_n^T beta)).

The state ordering is

    z = (log_tau_zero, log_tau_1, ..., log_tau_p, beta_1, ..., beta_p).

The data preprocessing matches the published NumPyro reproduction: an
intercept, sample-standardised numerical columns, and full one-hot encoding of
all categorical columns. For the original UCI data this gives p = 62 and a
125-dimensional posterior.

The implementation retains the original sampler's:

* one shared dense position preconditioner, adapted from all chains during burn-in;
* synchronized soft resets of the dense covariance and Robbins--Monro clocks;
* exactly one OBABABO step per proposal (L = 1);
* continuous gradient-dependent truncated-normal step size;
* exact endpoint step-density correction in the Metropolis ratio;
* two O updates with eta(h) = exp(-gamma h);
* BCSS-2 BABAB Hamiltonian splitting;
* terminal momentum retention on acceptance;
* momentum involution on rejection;
* Robbins--Monro adaptation of log(h_star);
* pooled, batched Welford covariance adaptation with shrinkage and conditioning;
* cached current potential, gradient, and preconditioned force scale;
* vectorised evolution of multiple chains.

If --data is omitted, the original symbolic UCI file is downloaded and cached.
A local german.data file or the UCI ZIP archive can instead be supplied through
--data. Only NumPy and tqdm are required beyond the Python standard library.
"""

from __future__ import annotations

import argparse
from io import BytesIO
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from time import perf_counter
import urllib.request
import zipfile
import numpy as np
from numpy.typing import NDArray
from tqdm.auto import trange

Array = NDArray[np.float64]

_SQRT_THREE = np.sqrt(3.0)
_B1 = (3.0 - _SQRT_THREE) / 6.0
_B2 = 1.0 - 2.0 * _B1
_A1 = 0.5
_A2 = 0.5
_STD_NORMAL = NormalDist()
_LOG_2PI = float(np.log(2.0 * np.pi))


@dataclass(frozen=True)
class GermanCreditData:
    """Preprocessed German Credit design matrix and binary response."""

    design: Array                 # shape (n_observations, n_features)
    response: Array               # shape (n_observations,), values in {0, 1}
    feature_names: tuple[str, ...]
    numeric_means: Array
    numeric_sds: Array

    @property
    def n_observations(self) -> int:
        return int(self.design.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.design.shape[1])


@dataclass(frozen=True)
class GermanCreditConfig:
    """Prior scales for the centred hierarchical logistic model."""

    global_log_scale_sd: float = 10.0
    local_log_scale_sd: float = 1.0

    def validate(self) -> None:
        if self.global_log_scale_sd <= 0.0:
            raise ValueError("global_log_scale_sd must be positive.")
        if self.local_log_scale_sd <= 0.0:
            raise ValueError("local_log_scale_sd must be positive.")


_UCI_GERMAN_CREDIT_ZIP = (
    "https://archive.ics.uci.edu/static/public/144/"
    "statlog+german+credit+data.zip"
)
# Zero-based original columns treated as numerical in the paper/tutorial.
_NUMERIC_COLUMNS = (1, 4, 7, 10, 12, 15, 17)


def _read_german_credit_text(path: Path) -> str:
    """Read german.data from a plain file or a UCI ZIP archive."""

    if not path.exists():
        raise FileNotFoundError(f"German Credit data file not found: {path}")

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [
                name for name in archive.namelist()
                if name.lower().endswith("german.data")
            ]
            if not names:
                raise ValueError(
                    f"No member ending in 'german.data' was found in {path}."
                )
            return archive.read(names[0]).decode("utf-8")
    return path.read_text(encoding="utf-8")


def _download_german_credit(cache_dir: Path) -> Path:
    """Download and cache the original symbolic UCI german.data file."""

    cache_dir.mkdir(parents=True, exist_ok=True)
    data_path = cache_dir / "german.data"
    if data_path.exists():
        return data_path

    try:
        with urllib.request.urlopen(_UCI_GERMAN_CREDIT_ZIP, timeout=60) as response:
            payload = response.read()
        with zipfile.ZipFile(BytesIO(payload)) as archive:
            names = [
                name for name in archive.namelist()
                if name.lower().endswith("german.data")
            ]
            if not names:
                raise RuntimeError("The UCI archive did not contain german.data.")
            data_path.write_bytes(archive.read(names[0]))
    except Exception as exc:
        raise RuntimeError(
            "Could not download the German Credit data. Supply the original "
            "UCI german.data file explicitly with --data PATH."
        ) from exc
    return data_path


def load_german_credit(
    data_path: Path | None = None,
    *,
    cache_dir: Path | None = None,
) -> GermanCreditData:
    """Load and preprocess the original symbolic Statlog German Credit data.

    Preprocessing follows the published NumPyro example:

    * prepend an intercept;
    * standardise numerical columns using the sample standard deviation
      (ddof=1, matching pandas ``Series.std``);
    * sort each categorical column's observed levels and retain a complete
      one-hot block, without dropping a reference category;
    * encode the UCI class label as 1 for good credit and 0 for bad credit.
    """

    if data_path is None:
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "german_credit_makla"
        data_path = _download_german_credit(cache_dir)

    text = _read_german_credit_text(Path(data_path))
    rows = [line.split() for line in text.splitlines() if line.strip()]
    if not rows:
        raise ValueError("The German Credit data file is empty.")
    bad_widths = [i + 1 for i, row in enumerate(rows) if len(row) != 21]
    if bad_widths:
        preview = bad_widths[:5]
        raise ValueError(
            "Expected 21 whitespace-separated fields per row (20 predictors "
            f"and one class label); malformed rows include {preview}."
        )

    raw = np.asarray(rows, dtype=str)
    raw_x = raw[:, :20]
    labels = raw[:, 20]
    if not np.all(np.isin(labels, ("1", "2"))):
        raise ValueError("Expected UCI class labels 1 (good) or 2 (bad).")
    response = (labels == "1").astype(np.float64)

    numeric_parts: list[Array] = [np.ones((raw.shape[0], 1), dtype=np.float64)]
    numeric_names = ["intercept"]
    numeric_means: list[float] = []
    numeric_sds: list[float] = []
    for column_index in _NUMERIC_COLUMNS:
        values = raw_x[:, column_index].astype(np.float64)
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1))
        if not np.isfinite(sd) or sd <= 0.0:
            raise ValueError(
                f"Numerical Attribute{column_index + 1} has zero/non-finite sd."
            )
        numeric_parts.append(((values - mean) / sd)[:, None])
        numeric_names.append(f"Attribute{column_index + 1}")
        numeric_means.append(mean)
        numeric_sds.append(sd)

    categorical_parts: list[Array] = []
    categorical_names: list[str] = []
    numeric_set = set(_NUMERIC_COLUMNS)
    for column_index in range(20):
        if column_index in numeric_set:
            continue
        values = raw_x[:, column_index]
        levels = np.unique(values)
        level_to_index = {level: i for i, level in enumerate(levels)}
        indices = np.fromiter(
            (level_to_index[value] for value in values),
            dtype=np.int64,
            count=values.size,
        )
        one_hot = np.eye(levels.size, dtype=np.float64)[indices]
        categorical_parts.append(one_hot)
        categorical_names.extend(
            f"Attribute{column_index + 1}={level}" for level in levels
        )

    design = np.concatenate(numeric_parts + categorical_parts, axis=1)
    feature_names = tuple(numeric_names + categorical_names)
    if design.shape[1] != len(feature_names):
        raise RuntimeError("Internal feature-name/design mismatch.")
    if raw.shape[0] == 1000 and design.shape[1] != 62:
        raise ValueError(
            "The original 1000-row UCI data should produce 62 features under "
            f"the paper's preprocessing, but produced {design.shape[1]}."
        )

    return GermanCreditData(
        design=np.ascontiguousarray(design, dtype=np.float64),
        response=np.ascontiguousarray(response, dtype=np.float64),
        feature_names=feature_names,
        numeric_means=np.asarray(numeric_means, dtype=np.float64),
        numeric_sds=np.asarray(numeric_sds, dtype=np.float64),
    )


@dataclass(frozen=True)
class SamplerConfig:
    """Fixed and burn-in parameters for dense-preconditioned MAKLA.

    Conditional on the current position, the scalar step size remains
    state-dependent:

        log(h) | x ~ TruncatedNormal(log(h_ref(x)), log_step_sd^2,
                                     log(min_h), log(h_star)),

        h_ref(x) = h_star
                   / (1 + (g_M(x) / g_star)^2)^(gradient_power / 2),

    where g_M(x) = ||L.T grad U(x)|| / sqrt(d) and L L.T is the shared dense
    position preconditioner.  The matrix is adapted only during burn-in using
    all chains and is fixed for settling and sampling.
    """

    log_step_sd: float = 0.5
    gradient_power: float = 1.0
    boundary_persistence: float = 1.0
    gamma: float = 0.1

    # Robbins--Monro adaptation of theta = log(h_star).
    initial_h: float = 0.02
    target_acceptance: float = 0.99
    n_adapt: int = 5_000
    rm_initial_gain: float = 0.5
    rm_offset: float = 10.0
    rm_exponent: float = 0.6
    min_h: float = 1.0e-5
    max_h: float = 0.25
    polyak_start_fraction: float = 0.5

    # Shared dense covariance adaptation. Samples are accumulated every
    # iteration, but the O(d^3) factorisation is performed only periodically.
    metric_update_every: int = 25
    metric_min_samples: int = 250
    metric_shrinkage: float = 0.05
    metric_regularization: float = 1.0e-6
    metric_max_condition: float = 1.0e6

    # A soft reset retains the current h_star and dense matrix, but restarts
    # both adaptation accumulators. Set reset_every=None to disable resets.
    # When final_reset is not None, resets may occur only after at most
    # final_reset completed adaptation iterations. Adaptation itself continues
    # until n_adapt, but without any further resets.
    reset_every: int | None = 1_000
    reset_counter: int = 10
    final_reset: int | None = None

    # Fixed-kernel burn-in after h_star, g_star and the matrix are frozen.
    settling_steps: int = 1_000

    def validate(self) -> None:
        if self.log_step_sd <= 0.0:
            raise ValueError("log_step_sd must be positive.")
        if self.gradient_power < 0.0:
            raise ValueError("gradient_power must be nonnegative.")
        if not (0.0 <= self.boundary_persistence <= 1.0):
            raise ValueError("boundary_persistence must lie in [0, 1].")
        if self.gamma <= 0.0:
            raise ValueError("gamma must be positive.")
        if self.initial_h <= 0.0:
            raise ValueError("initial_h must be positive.")
        if not (0.0 < self.target_acceptance < 1.0):
            raise ValueError("target_acceptance must lie strictly between 0 and 1.")
        if self.n_adapt < 1:
            raise ValueError("n_adapt must be positive.")
        if self.rm_initial_gain <= 0.0:
            raise ValueError("rm_initial_gain must be positive.")
        if self.rm_offset < 0.0:
            raise ValueError("rm_offset must be nonnegative.")
        if not (0.5 < self.rm_exponent <= 1.0):
            raise ValueError("rm_exponent must lie in (0.5, 1].")
        if not (0.0 < self.min_h < self.max_h):
            raise ValueError("Require 0 < min_h < max_h.")
        if not (self.min_h <= self.initial_h <= self.max_h):
            raise ValueError("initial_h must lie in [min_h, max_h].")
        if not (0.0 <= self.polyak_start_fraction < 1.0):
            raise ValueError("polyak_start_fraction must lie in [0, 1).")
        if self.metric_update_every < 1:
            raise ValueError("metric_update_every must be positive.")
        if self.metric_min_samples < 2:
            raise ValueError("metric_min_samples must be at least 2.")
        if not (0.0 <= self.metric_shrinkage <= 1.0):
            raise ValueError("metric_shrinkage must lie in [0, 1].")
        if self.metric_regularization <= 0.0:
            raise ValueError("metric_regularization must be positive.")
        if self.metric_max_condition <= 1.0:
            raise ValueError("metric_max_condition must exceed 1.")
        if self.reset_every is not None and self.reset_every < 1:
            raise ValueError("reset_every must be positive or None.")
        if self.reset_counter < 1:
            raise ValueError("reset_counter must be positive.")
        if self.final_reset is not None:
            if not (0 <= self.final_reset <= self.n_adapt):
                raise ValueError(
                    "final_reset must lie in [0, n_adapt] or be None."
                )
        if self.settling_steps < 0:
            raise ValueError("settling_steps must be nonnegative.")


@dataclass
class ChainState:
    """Cached phase-space state for a batch of chains."""

    position: Array       # shape (n_chains, dimension)
    velocity: Array       # shape (n_chains, dimension)
    potential: Array      # shape (n_chains,)
    gradient: Array       # shape (n_chains, dimension)
    force_scale: Array    # ||L.T gradient|| / sqrt(d), shape (n_chains,)


@dataclass
class ProposalStats:
    accepted: NDArray[np.bool_]
    acceptance_probability: Array
    log_acceptance: Array
    log_step_size: Array
    step_size: Array
    reference_step_size: Array
    numerical_log_ratio: Array
    step_density_log_ratio: Array
    invalid: NDArray[np.bool_]
    raw_force_scale: Array


@dataclass(frozen=True)
class TunedKernel:
    h_star: float
    g_star: float
    log_step_sd: float
    gradient_power: float
    min_h: float
    target_acceptance: float
    preconditioner: Array
    preconditioner_cholesky: Array


@dataclass
class SamplingResult:
    samples: Array
    velocities: Array
    acceptance_probability: Array
    accepted: NDArray[np.bool_]
    log_step_size: Array
    step_size: Array
    reference_step_size: Array
    numerical_log_ratio: Array
    step_density_log_ratio: Array
    invalid: NDArray[np.bool_]
    tuned_kernel: TunedKernel
    tuning_history: dict[str, Array]
    total_runtime_seconds: float
    burnin_runtime_seconds: float
    sampling_runtime_seconds: float
    total_gradient_evaluations: int
    burnin_gradient_evaluations: int
    sampling_gradient_evaluations: int


class GermanCreditPosterior:
    """Centred German Credit posterior and its analytic gradient."""

    def __init__(self, data: GermanCreditData, config: GermanCreditConfig):
        config.validate()
        if data.design.ndim != 2:
            raise ValueError("data.design must be a matrix.")
        if data.response.shape != (data.design.shape[0],):
            raise ValueError("data.response has incompatible shape.")
        if not np.all(np.isin(data.response, (0.0, 1.0))):
            raise ValueError("data.response must contain only 0 and 1.")
        if not np.all(np.isfinite(data.design)):
            raise ValueError("data.design contains non-finite values.")
        self.data = data
        self.config = config
        self.n_features = data.n_features
        self.dimension = 1 + 2 * self.n_features
        self.log_tau_slice = slice(1, 1 + self.n_features)
        self.beta_slice = slice(1 + self.n_features, self.dimension)

    def unpack(self, z: Array) -> tuple[Array, Array, Array]:
        """Return log_tau_zero, log_tau_i and beta from one or many states."""

        z = np.asarray(z, dtype=np.float64)
        if z.shape[-1] != self.dimension:
            raise ValueError(
                f"Expected final dimension {self.dimension}, got {z.shape[-1]}."
            )
        return z[..., 0], z[..., self.log_tau_slice], z[..., self.beta_slice]

    def potential_and_grad(self, z: Array) -> tuple[Array, Array]:
        """Evaluate the unnormalised negative log posterior and gradient.

        Normalising constants independent of the state are omitted. Non-finite
        evaluations are intentionally returned as inf/nan and rejected by the
        Metropolis step; the target is never clipped or otherwise modified.
        """

        z = np.asarray(z, dtype=np.float64)
        log_tau_zero, log_tau_i, beta = self.unpack(z)
        x = self.data.design
        y = self.data.response
        global_variance = self.config.global_log_scale_sd**2
        local_variance = self.config.local_log_scale_sd**2

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            local_precision = np.exp(-2.0 * log_tau_i)
            centred_log_tau = log_tau_i - log_tau_zero[..., None]
            logits = np.matmul(beta, x.T)

            # Bernoulli negative log likelihood:
            # sum(log(1 + exp(eta_n)) - y_n eta_n), evaluated stably.
            negative_log_likelihood = np.sum(
                np.logaddexp(0.0, logits) - logits * y,
                axis=-1,
            )
            potential = (
                0.5 * log_tau_zero * log_tau_zero / global_variance
                + 0.5 * np.sum(
                    centred_log_tau * centred_log_tau / local_variance,
                    axis=-1,
                )
                + np.sum(log_tau_i, axis=-1)
                + 0.5 * np.sum(beta * beta * local_precision, axis=-1)
                + negative_log_likelihood
            )

            probability = np.exp(-np.logaddexp(0.0, -logits))
            residual = probability - y

            gradient = np.empty_like(z)
            gradient[..., 0] = (
                log_tau_zero / global_variance
                - np.sum(centred_log_tau, axis=-1) / local_variance
            )
            gradient[..., self.log_tau_slice] = (
                centred_log_tau / local_variance
                + 1.0
                - beta * beta * local_precision
            )
            gradient[..., self.beta_slice] = (
                beta * local_precision + np.matmul(residual, x)
            )

        return potential, gradient

    def ridge_logistic_start(
        self,
        *,
        ridge_precision: float = 1.0,
        max_iterations: int = 50,
        tolerance: float = 1.0e-9,
    ) -> Array:
        """Compute a stable ridge-logistic warm start using damped Newton steps."""

        if ridge_precision <= 0.0:
            raise ValueError("ridge_precision must be positive.")
        x = self.data.design
        y = self.data.response
        p = self.n_features
        beta = np.zeros(p, dtype=np.float64)
        identity = np.eye(p, dtype=np.float64)

        def objective(value: Array) -> float:
            logits = x @ value
            return float(
                np.sum(np.logaddexp(0.0, logits) - y * logits)
                + 0.5 * ridge_precision * np.dot(value, value)
            )

        current = objective(beta)
        for _ in range(max_iterations):
            logits = x @ beta
            probability = np.exp(-np.logaddexp(0.0, -logits))
            weights = probability * (1.0 - probability)
            gradient = x.T @ (probability - y) + ridge_precision * beta
            hessian = (x.T * weights) @ x + ridge_precision * identity
            try:
                direction = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                direction = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
            if np.linalg.norm(direction, ord=np.inf) <= tolerance:
                break

            step = 1.0
            directional_derivative = float(np.dot(gradient, direction))
            accepted = False
            while step >= 2.0**-20:
                candidate = beta - step * direction
                candidate_objective = objective(candidate)
                if candidate_objective <= current - 1.0e-4 * step * directional_derivative:
                    beta = candidate
                    current = candidate_objective
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break
        return beta



class DenseCovarianceAdapter:
    """Numerically stable pooled covariance estimator for vectorised chains.

    Each call to ``update`` treats its rows as one batch and combines the batch
    statistics with the existing running mean and centred sum of squares using
    the parallel Welford formula. This avoids Python loops over chains or
    dimensions and delegates the expensive operations to NumPy/BLAS.
    """

    def __init__(
        self,
        dimension: int,
        *,
        shrinkage: float,
        regularization: float,
        max_condition: float,
    ) -> None:
        self.dimension = int(dimension)
        self.shrinkage = float(shrinkage)
        self.regularization = float(regularization)
        self.max_condition = float(max_condition)
        self.count = 0
        self.mean = np.zeros(self.dimension, dtype=np.float64)
        self.m2 = np.zeros((self.dimension, self.dimension), dtype=np.float64)

    def reset(self, samples: Array | None = None) -> None:
        self.count = 0
        self.mean.fill(0.0)
        self.m2.fill(0.0)
        if samples is not None:
            self.update(samples)

    def update(self, samples: Array) -> None:
        samples = np.asarray(samples, dtype=np.float64)
        if samples.ndim != 2 or samples.shape[1] != self.dimension:
            raise ValueError("Covariance samples have incompatible shape.")
        if samples.shape[0] == 0:
            return
        if not np.all(np.isfinite(samples)):
            raise ValueError("Covariance samples contain non-finite values.")

        batch_count = int(samples.shape[0])
        batch_mean = np.mean(samples, axis=0)
        centred = samples - batch_mean
        batch_m2 = centred.T @ centred

        if self.count == 0:
            self.count = batch_count
            self.mean[...] = batch_mean
            self.m2[...] = batch_m2
            return

        old_count = self.count
        total = old_count + batch_count
        delta = batch_mean - self.mean
        self.mean += delta * (batch_count / total)
        self.m2 += (
            batch_m2
            + np.outer(delta, delta) * (old_count * batch_count / total)
        )
        self.count = total

    def covariance(self) -> Array:
        if self.count < 2:
            return np.eye(self.dimension, dtype=np.float64)

        covariance = self.m2 / (self.count - 1.0)
        covariance = 0.5 * (covariance + covariance.T)
        average_variance = float(np.trace(covariance) / self.dimension)
        if not np.isfinite(average_variance) or average_variance <= 0.0:
            return np.eye(self.dimension, dtype=np.float64)

        identity_scale = average_variance * np.eye(
            self.dimension, dtype=np.float64
        )
        covariance = (
            (1.0 - self.shrinkage) * covariance
            + self.shrinkage * identity_scale
        )

        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        largest = max(float(eigenvalues[-1]), average_variance)
        floor = max(
            self.regularization * average_variance,
            largest / self.max_condition,
            np.finfo(np.float64).tiny,
        )
        eigenvalues = np.maximum(eigenvalues, floor)
        covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
        return 0.5 * (covariance + covariance.T)


def factor_preconditioner(preconditioner: Array) -> Array:
    """Return a stable lower Cholesky factor of a dense SPD matrix."""

    preconditioner = np.asarray(preconditioner, dtype=np.float64)
    if preconditioner.ndim != 2 or preconditioner.shape[0] != preconditioner.shape[1]:
        raise ValueError("preconditioner must be square.")
    preconditioner = 0.5 * (preconditioner + preconditioner.T)
    scale = max(float(np.trace(preconditioner) / preconditioner.shape[0]), 1.0)
    jitter = 0.0
    identity = np.eye(preconditioner.shape[0], dtype=np.float64)
    for _ in range(8):
        try:
            return np.linalg.cholesky(preconditioner + jitter * identity)
        except np.linalg.LinAlgError:
            jitter = scale * (1.0e-12 if jitter == 0.0 else 10.0 * jitter / scale)
    raise np.linalg.LinAlgError("Could not factor the dense preconditioner.")


def raw_force_scale(
    gradient: Array,
    preconditioner_cholesky: Array | None = None,
) -> Array:
    """Return ||L.T grad Phi|| / sqrt(d) for each chain.

    Arrays store states as rows, so ``gradient @ L`` represents L.T grad for
    each chain. Passing no factor recovers the original identity dynamics.
    """

    gradient = np.asarray(gradient, dtype=np.float64)
    dimension = gradient.shape[-1]
    transformed = (
        gradient
        if preconditioner_cholesky is None
        else gradient @ preconditioner_cholesky
    )
    with np.errstate(over="ignore", invalid="ignore"):
        return np.linalg.norm(transformed, axis=-1) / np.sqrt(dimension)


def _stable_transformed_score(raw_scale: Array, g_star: float) -> Array:
    """Compute log(1 + (raw_scale / g_star)^2) without avoidable overflow."""

    if not np.isfinite(g_star) or g_star <= 0.0:
        raise ValueError("g_star must be finite and positive.")

    scaled = raw_scale / g_star
    # log(1 + s^2) = logaddexp(0, 2 log |s|), stable for large s.
    with np.errstate(divide="ignore", invalid="ignore"):
        log_abs = np.log(np.abs(scaled))
    transformed = np.logaddexp(0.0, 2.0 * log_abs)
    transformed = np.where(scaled == 0.0, 0.0, transformed)
    return transformed


def reference_log_step_size(
    force_scale: Array,
    *,
    h_star: float,
    g_star: float,
    gradient_power: float,
    min_h: float,
) -> Array:
    """Return the gradient-dependent centre of the log-step distribution.

    The reference scale is

        h_ref(x) = h_star / (1 + (g(x) / g_star)^2)^(gradient_power / 2).

    It is clipped only to the support [min_h, h_star].
    """

    if not (np.isfinite(h_star) and h_star > 0.0):
        raise ValueError("h_star must be finite and positive.")
    if gradient_power < 0.0:
        raise ValueError("gradient_power must be nonnegative.")

    log_lower = float(np.log(min_h))
    log_upper = float(np.log(h_star))
    score = _stable_transformed_score(force_scale, g_star)
    log_reference = log_upper - 0.5 * gradient_power * score
    return np.clip(log_reference, log_lower, log_upper)


def _standard_normal_cdf(values: Array) -> Array:
    """Accurate standard-normal CDF using Python's standard library."""

    values = np.asarray(values, dtype=np.float64)
    flat = np.fromiter(
        (_STD_NORMAL.cdf(float(value)) for value in values.ravel()),
        dtype=np.float64,
        count=values.size,
    )
    return flat.reshape(values.shape)


def _standard_normal_ppf(probabilities: Array) -> Array:
    """Accurate standard-normal inverse CDF using the standard library."""

    probabilities = np.asarray(probabilities, dtype=np.float64)
    lower = np.nextafter(0.0, 1.0)
    upper = np.nextafter(1.0, 0.0)
    clipped = np.clip(probabilities, lower, upper)
    flat = np.fromiter(
        (_STD_NORMAL.inv_cdf(float(probability)) for probability in clipped.ravel()),
        dtype=np.float64,
        count=clipped.size,
    )
    return flat.reshape(clipped.shape)


def _truncated_normal_bounds(
    mean: Array,
    sd: float,
    lower: float,
    upper: float,
) -> tuple[Array, Array, Array, Array, Array]:
    """Return standardised bounds, CDF bounds, and normalising constants."""

    mean = np.asarray(mean, dtype=np.float64)
    if sd <= 0.0:
        raise ValueError("sd must be positive.")
    if upper < lower:
        raise ValueError("upper must be at least lower.")

    a = (lower - mean) / sd
    b = (upper - mean) / sd
    cdf_a = _standard_normal_cdf(a)
    cdf_b = _standard_normal_cdf(b)
    normaliser = cdf_b - cdf_a
    normaliser = np.maximum(normaliser, np.finfo(np.float64).tiny)
    return a, b, cdf_a, cdf_b, normaliser


def sample_truncated_normal(
    rng: np.random.Generator,
    mean: Array,
    sd: float,
    lower: float,
    upper: float,
) -> Array:
    """Draw independent truncated-normal values with row-specific means."""

    mean = np.asarray(mean, dtype=np.float64)
    if np.isclose(upper, lower, rtol=0.0, atol=1.0e-15):
        return np.full_like(mean, lower)

    _, _, cdf_a, _, normaliser = _truncated_normal_bounds(
        mean, sd, lower, upper
    )
    probabilities = cdf_a + rng.random(mean.shape) * normaliser
    draws = mean + sd * _standard_normal_ppf(probabilities)
    # Protect against one-ulp excursions introduced by the inverse CDF.
    return np.clip(draws, lower, upper)


def truncated_normal_logpdf(
    values: Array,
    mean: Array,
    sd: float,
    lower: float,
    upper: float,
) -> Array:
    """Evaluate a row-wise truncated-normal log density."""

    values = np.asarray(values, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    if np.isclose(upper, lower, rtol=0.0, atol=1.0e-15):
        return np.where(np.isclose(values, lower), 0.0, -np.inf)

    _, _, _, _, normaliser = _truncated_normal_bounds(mean, sd, lower, upper)
    standardised = (values - mean) / sd
    log_density = (
        -0.5 * standardised * standardised
        - np.log(sd)
        - 0.5 * _LOG_2PI
        - np.log(normaliser)
    )
    inside = (values >= lower) & (values <= upper)
    return np.where(inside, log_density, -np.inf)


def initialize_chains(
    target: GermanCreditPosterior,
    rng: np.random.Generator,
    n_chains: int,
) -> ChainState:
    """Initialise chains near a ridge-logistic solution with mild dispersion."""

    if n_chains < 1:
        raise ValueError("n_chains must be positive.")

    p = target.n_features
    dimension = target.dimension
    beta_base = target.ridge_logistic_start()

    # Choose local scales comparable to the ridge coefficients, with a floor
    # that avoids beginning deep in an extremely narrow funnel neck.
    scale_floor = 0.10
    log_tau_base = 0.5 * np.log(beta_base * beta_base + scale_floor**2)
    global_precision = 1.0 / target.config.global_log_scale_sd**2
    local_precision = 1.0 / target.config.local_log_scale_sd**2
    log_tau_zero_base = float(
        local_precision * np.sum(log_tau_base)
        / (global_precision + p * local_precision)
    )

    position = np.empty((n_chains, dimension), dtype=np.float64)
    for chain in range(n_chains):
        if n_chains == 1:
            offset = 0.0
        else:
            offset = -0.25 + 0.50 * chain / (n_chains - 1)
        log_tau_zero = log_tau_zero_base + offset
        log_tau_i = log_tau_base + offset + 0.05 * rng.normal(size=p)
        beta = beta_base + 0.05 * np.exp(log_tau_i) * rng.normal(size=p)
        position[chain, 0] = log_tau_zero
        position[chain, target.log_tau_slice] = log_tau_i
        position[chain, target.beta_slice] = beta

    velocity = rng.normal(size=(n_chains, dimension))
    potential, gradient = target.potential_and_grad(position)

    if not (
        np.all(np.isfinite(position))
        and np.all(np.isfinite(velocity))
        and np.all(np.isfinite(potential))
        and np.all(np.isfinite(gradient))
    ):
        raise RuntimeError("Initial German Credit chain state is not finite.")

    force_scale = raw_force_scale(gradient)
    return ChainState(
        position=position,
        velocity=velocity,
        potential=potential,
        gradient=gradient,
        force_scale=force_scale,
    )



def persistent_makla_step(
    state: ChainState,
    target: GermanCreditPosterior,
    rng: np.random.Generator,
    *,
    h_star: float,
    g_star: float,
    preconditioner_cholesky: Array,
    config: SamplerConfig,
) -> tuple[ChainState, ProposalStats]:
    """Advance all chains by one dense-preconditioned OBABABO proposal.

    Let C = L L.T be the shared position preconditioner and let v have the
    standard Gaussian kinetic energy K(v)=||v||^2/2. In row-array notation,

        B: v <- v - b h (grad U(x) @ L),
        A: x <- x + a h (v @ L.T).

    This is the ordinary BABAB map in whitened coordinates. The same realised
    state-dependent scalar h is held fixed through the proposal, and the exact
    endpoint step-density correction is retained.
    """

    n_chains, dimension = state.position.shape
    L = np.asarray(preconditioner_cholesky, dtype=np.float64)
    if L.shape != (dimension, dimension):
        raise ValueError("preconditioner_cholesky has incompatible shape.")
    alpha = config.boundary_persistence

    if alpha == 1.0:
        refreshed_velocity = state.velocity
    else:
        boundary_noise = rng.normal(size=(n_chains, dimension))
        refreshed_velocity = (
            alpha * state.velocity
            + np.sqrt(max(0.0, 1.0 - alpha * alpha)) * boundary_noise
        )

    log_lower = float(np.log(config.min_h))
    log_upper = float(np.log(h_star))
    start_log_reference = reference_log_step_size(
        state.force_scale,
        h_star=h_star,
        g_star=g_star,
        gradient_power=config.gradient_power,
        min_h=config.min_h,
    )
    log_step_size = sample_truncated_normal(
        rng,
        start_log_reference,
        config.log_step_sd,
        log_lower,
        log_upper,
    )
    step_size = np.exp(log_step_size)
    start_log_density = truncated_normal_logpdf(
        log_step_size,
        start_log_reference,
        config.log_step_sd,
        log_lower,
        log_upper,
    )
    reference_step_size = np.exp(start_log_reference)

    eta = np.exp(-config.gamma * step_size)
    velocity_column = np.sqrt(np.maximum(0.0, 1.0 - eta))[:, None]
    noise_column = np.sqrt(np.maximum(0.0, eta))[:, None]
    h_column = step_size[:, None]

    noise_left = rng.normal(size=(n_chains, dimension))
    noise_right = rng.normal(size=(n_chains, dimension))
    phi0 = state.potential
    grad0 = state.gradient

    with np.errstate(over="ignore", invalid="ignore"):
        v0 = velocity_column * refreshed_velocity + noise_column * noise_left
        energy0 = phi0 + 0.5 * np.sum(v0 * v0, axis=1)

        transformed_grad0 = grad0 @ L
        v1 = v0 - _B1 * h_column * transformed_grad0
        x1 = state.position + _A1 * h_column * (v1 @ L.T)

    phi1, grad1 = target.potential_and_grad(x1)
    first_finite = (
        np.isfinite(phi0)
        & np.all(np.isfinite(grad0), axis=1)
        & np.all(np.isfinite(refreshed_velocity), axis=1)
        & np.all(np.isfinite(v0), axis=1)
        & np.isfinite(energy0)
        & np.all(np.isfinite(v1), axis=1)
        & np.all(np.isfinite(x1), axis=1)
        & np.isfinite(phi1)
        & np.all(np.isfinite(grad1), axis=1)
    )

    with np.errstate(over="ignore", invalid="ignore"):
        transformed_grad1 = grad1 @ L
        v2 = v1 - _B2 * h_column * transformed_grad1
        x2 = x1 + _A2 * h_column * (v2 @ L.T)

    phi2, grad2 = target.potential_and_grad(x2)
    second_finite = (
        first_finite
        & np.all(np.isfinite(v2), axis=1)
        & np.all(np.isfinite(x2), axis=1)
        & np.isfinite(phi2)
        & np.all(np.isfinite(grad2), axis=1)
    )

    with np.errstate(over="ignore", invalid="ignore"):
        transformed_grad2 = grad2 @ L
        v3 = v2 - _B1 * h_column * transformed_grad2
        energy1 = phi2 + 0.5 * np.sum(v3 * v3, axis=1)
        local_error = energy1 - energy0
        candidate_velocity = velocity_column * v3 + noise_column * noise_right

    valid = (
        second_finite
        & np.all(np.isfinite(v3), axis=1)
        & np.isfinite(energy1)
        & np.isfinite(local_error)
        & np.all(np.isfinite(candidate_velocity), axis=1)
    )

    candidate_force_scale_raw = raw_force_scale(grad2, L)
    candidate_force_scale = np.where(
        valid, candidate_force_scale_raw, state.force_scale
    )
    endpoint_log_reference = reference_log_step_size(
        candidate_force_scale,
        h_star=h_star,
        g_star=g_star,
        gradient_power=config.gradient_power,
        min_h=config.min_h,
    )
    endpoint_log_density = truncated_normal_logpdf(
        log_step_size,
        endpoint_log_reference,
        config.log_step_sd,
        log_lower,
        log_upper,
    )

    numerical_log_ratio = np.where(valid, -local_error, 0.0)
    step_density_log_ratio = endpoint_log_density - start_log_density
    log_acceptance = np.where(
        valid, numerical_log_ratio + step_density_log_ratio, -np.inf
    )

    acceptance_probability = np.exp(np.minimum(0.0, log_acceptance))
    accepted = np.log(rng.random(n_chains)) <= np.minimum(0.0, log_acceptance)

    next_state = ChainState(
        position=np.where(accepted[:, None], x2, state.position),
        velocity=np.where(
            accepted[:, None], candidate_velocity, -refreshed_velocity
        ),
        potential=np.where(accepted, phi2, state.potential),
        gradient=np.where(accepted[:, None], grad2, state.gradient),
        force_scale=np.where(accepted, candidate_force_scale, state.force_scale),
    )
    stats = ProposalStats(
        accepted=accepted,
        acceptance_probability=acceptance_probability,
        log_acceptance=log_acceptance,
        log_step_size=log_step_size,
        step_size=step_size,
        reference_step_size=reference_step_size,
        numerical_log_ratio=numerical_log_ratio,
        step_density_log_ratio=step_density_log_ratio,
        invalid=~valid,
        raw_force_scale=state.force_scale,
    )
    return next_state, stats


def tune_step_scale_robbins_monro(
    state: ChainState,
    target: GermanCreditPosterior,
    rng: np.random.Generator,
    config: SamplerConfig,
    *,
    show_progress: bool = True,
) -> tuple[ChainState, TunedKernel, dict[str, Array]]:
    """Jointly adapt h_star and one pooled dense preconditioner during burn-in.

    The running covariance uses every chain state. Positions are collected in
    short blocks and merged with a parallel Welford update, while Cholesky
    factorisations occur only every ``metric_update_every`` iterations.

    At each eligible ``reset_every`` boundary, both adaptation clocks are
    softly reset: the current h_star and matrix are retained, the Robbins--Monro
    counter is set to ``reset_counter``, and the covariance accumulator restarts
    from the current chain population. If ``final_reset`` is supplied, no reset
    occurs after that many completed adaptation iterations; step-size and dense
    covariance adaptation nevertheless continue until ``n_adapt``. No adaptation
    occurs after this function returns.
    """

    config.validate()
    n_chains, dimension = state.position.shape
    preconditioner = np.eye(dimension, dtype=np.float64)
    L = np.eye(dimension, dtype=np.float64)
    current_metric_trace = float(dimension)
    current_metric_condition = 1.0
    state.force_scale = raw_force_scale(state.gradient, L)

    adapter = DenseCovarianceAdapter(
        dimension,
        shrinkage=config.metric_shrinkage,
        regularization=config.metric_regularization,
        max_condition=config.metric_max_condition,
    )
    adapter.reset(state.position)
    metric_buffer: list[Array] = []

    finite_initial_force = state.force_scale[
        np.isfinite(state.force_scale) & (state.force_scale > 0.0)
    ]
    if finite_initial_force.size == 0:
        raise RuntimeError("Cannot initialise the gradient reference scale.")
    search_g_star = float(np.median(finite_initial_force))

    log_h_min = float(np.log(config.min_h))
    log_h_max = float(np.log(config.max_h))
    theta = float(np.clip(np.log(config.initial_h), log_h_min, log_h_max))
    rm_iteration = 0
    last_reset = 0
    final_reset_iteration = (
        config.n_adapt if config.final_reset is None else config.final_reset
    )

    h_history = np.empty(config.n_adapt, dtype=np.float64)
    theta_history = np.empty(config.n_adapt, dtype=np.float64)
    acceptance_history = np.empty(config.n_adapt, dtype=np.float64)
    threshold_history = np.empty(config.n_adapt, dtype=np.float64)
    residual_history = np.empty(config.n_adapt, dtype=np.float64)
    gain_history = np.empty(config.n_adapt, dtype=np.float64)
    invalid_history = np.empty(config.n_adapt, dtype=np.float64)
    mean_step_history = np.empty(config.n_adapt, dtype=np.float64)
    mean_reference_history = np.empty(config.n_adapt, dtype=np.float64)
    force_history = np.empty((config.n_adapt, n_chains), dtype=np.float64)
    metric_trace_history = np.empty(config.n_adapt, dtype=np.float64)
    metric_condition_history = np.empty(config.n_adapt, dtype=np.float64)
    metric_count_history = np.empty(config.n_adapt, dtype=np.int64)
    metric_updated_history = np.zeros(config.n_adapt, dtype=np.bool_)
    reset_history = np.zeros(config.n_adapt, dtype=np.bool_)

    def flush_metric_buffer() -> bool:
        nonlocal preconditioner, L, search_g_star
        nonlocal current_metric_trace, current_metric_condition
        if not metric_buffer:
            return False
        batch = np.concatenate(metric_buffer, axis=0)
        metric_buffer.clear()
        adapter.update(batch)
        if adapter.count < config.metric_min_samples:
            return False

        preconditioner = adapter.covariance()
        L = factor_preconditioner(preconditioner)
        eigenvalues = np.linalg.eigvalsh(preconditioner)
        current_metric_trace = float(np.sum(eigenvalues))
        current_metric_condition = float(eigenvalues[-1] / eigenvalues[0])
        state.force_scale = raw_force_scale(state.gradient, L)
        finite = state.force_scale[
            np.isfinite(state.force_scale) & (state.force_scale > 0.0)
        ]
        if finite.size:
            search_g_star = float(np.median(finite))
        return True

    iterator = trange(
        config.n_adapt,
        desc="Adapting h_star and dense metric",
        disable=not show_progress,
        leave=True,
    )

    for n in iterator:
        if (
            n > 0
            and config.reset_every is not None
            and n <= final_reset_iteration
            and n % config.reset_every == 0
        ):
            flush_metric_buffer()
            adapter.reset(state.position)
            metric_buffer.clear()
            rm_iteration = config.reset_counter
            last_reset = n
            reset_history[n] = True

        h_star = float(np.exp(theta))
        state, stats = persistent_makla_step(
            state,
            target,
            rng,
            h_star=h_star,
            g_star=search_g_star,
            preconditioner_cholesky=L,
            config=config,
        )

        # Store all chains; one batched matrix multiplication updates the
        # covariance when the buffer is flushed.
        metric_buffer.append(state.position.copy())
        metric_updated = False
        if len(metric_buffer) >= config.metric_update_every:
            metric_updated = flush_metric_buffer()

        acceptance = float(np.mean(stats.acceptance_probability))
        threshold = config.target_acceptance
        residual = acceptance - threshold
        gain = config.rm_initial_gain / (
            config.rm_offset + rm_iteration + 1.0
        ) ** config.rm_exponent
        theta = float(np.clip(theta + gain * residual, log_h_min, log_h_max))
        rm_iteration += 1

        metric_condition = current_metric_condition
        h_history[n] = h_star
        theta_history[n] = theta
        acceptance_history[n] = acceptance
        threshold_history[n] = threshold
        residual_history[n] = residual
        gain_history[n] = gain
        invalid_history[n] = float(np.mean(stats.invalid))
        mean_step_history[n] = float(np.mean(stats.step_size))
        mean_reference_history[n] = float(np.mean(stats.reference_step_size))
        force_history[n] = state.force_scale
        metric_trace_history[n] = current_metric_trace
        metric_condition_history[n] = metric_condition
        metric_count_history[n] = adapter.count
        metric_updated_history[n] = metric_updated

        if (n + 1) % 25 == 0 or n + 1 == config.n_adapt:
            iterator.set_postfix(
                h_star=f"{h_star:.5g}",
                mean_h=f"{mean_step_history[n]:.5g}",
                acc=f"{acceptance:.5f}",
                cond=f"{metric_condition:.3g}",
            )

    # Include the final partial block, then freeze the matrix permanently.
    flush_metric_buffer()
    state.force_scale = raw_force_scale(state.gradient, L)

    final_segment_length = config.n_adapt - last_reset
    average_start = last_reset + int(
        np.floor(config.polyak_start_fraction * final_segment_length)
    )
    average_start = min(average_start, config.n_adapt - 1)
    theta_polyak = float(np.mean(theta_history[average_start:]))
    h_star = float(np.exp(theta_polyak))

    force_values = force_history[average_start:].reshape(-1)
    finite_force = force_values[np.isfinite(force_values) & (force_values > 0.0)]
    if finite_force.size:
        g_star = float(np.median(finite_force))
    else:
        finite_current = state.force_scale[
            np.isfinite(state.force_scale) & (state.force_scale > 0.0)
        ]
        g_star = float(np.median(finite_current))

    tuned = TunedKernel(
        h_star=h_star,
        g_star=g_star,
        log_step_sd=config.log_step_sd,
        gradient_power=config.gradient_power,
        min_h=config.min_h,
        target_acceptance=config.target_acceptance,
        preconditioner=preconditioner.copy(),
        preconditioner_cholesky=L.copy(),
    )
    history = {
        "h_star": h_history,
        "theta": theta_history,
        "acceptance": acceptance_history,
        "threshold": threshold_history,
        "residual": residual_history,
        "gain": gain_history,
        "invalid_rate": invalid_history,
        "mean_step_size": mean_step_history,
        "mean_reference_step_size": mean_reference_history,
        "force_scale": force_history,
        "metric_trace": metric_trace_history,
        "metric_condition": metric_condition_history,
        "metric_sample_count": metric_count_history,
        "metric_updated": metric_updated_history,
        "reset": reset_history,
        "final_reset": np.asarray([final_reset_iteration], dtype=np.int64),
        "polyak_start": np.asarray([average_start], dtype=np.int64),
        "polyak_h_star": np.asarray([h_star], dtype=np.float64),
        "target_acceptance": np.asarray(
            [config.target_acceptance], dtype=np.float64
        ),
    }
    return state, tuned, history


def run_sampler(
    *,
    target: GermanCreditPosterior,
    config: SamplerConfig,
    n_chains: int = 8,
    n_samples: int = 5_000,
    thinning: int = 1,
    seed: int = 20260726,
    show_progress: bool = True,
) -> SamplingResult:
    """Tune and run vectorised one-step persistent MAKLA chains."""

    if n_samples < 1:
        raise ValueError("n_samples must be positive.")
    if thinning < 1:
        raise ValueError("thinning must be positive.")

    total_start = perf_counter()
    rng = np.random.default_rng(seed)
    state = initialize_chains(target, rng, n_chains)
    state, tuned, history = tune_step_scale_robbins_monro(
        state, target, rng, config, show_progress=show_progress
    )

    # Let the chain settle after the final h_star and g_star are frozen.
    if config.settling_steps > 0:
        iterator = trange(
            config.settling_steps,
            desc="Fixed-kernel burn-in",
            disable=not show_progress,
            leave=True,
        )
        mean_acc = 0.0
        mean_h = 0.0
        for i in iterator:
            state, stats = persistent_makla_step(
                state,
                target,
                rng,
                h_star=tuned.h_star,
                g_star=tuned.g_star,
                preconditioner_cholesky=tuned.preconditioner_cholesky,
                config=config,
            )
            mean_acc += (
                float(np.mean(stats.acceptance_probability)) - mean_acc
            ) / (i + 1)
            mean_h += (float(np.mean(stats.step_size)) - mean_h) / (i + 1)
            if (i + 1) % 50 == 0 or i + 1 == config.settling_steps:
                iterator.set_postfix(
                    mean_acc=f"{mean_acc:.5f}", mean_h=f"{mean_h:.5g}"
                )

    burnin_end = perf_counter()
    burnin_runtime_seconds = burnin_end - total_start

    # One batched initial target evaluation gives one gradient per chain.
    # Every one-step OBABABO proposal evaluates the target gradient twice,
    # once at each intermediate position x1 and x2.
    burnin_iterations = config.n_adapt + config.settling_steps
    burnin_gradient_evaluations = n_chains * (1 + 2 * burnin_iterations)

    dimension = target.dimension
    samples = np.empty((n_samples, n_chains, dimension), dtype=np.float64)
    velocities = np.empty_like(samples)
    acceptance_probability = np.empty((n_samples, n_chains), dtype=np.float64)
    accepted = np.empty((n_samples, n_chains), dtype=np.bool_)
    log_step_size = np.empty((n_samples, n_chains), dtype=np.float64)
    step_size = np.empty((n_samples, n_chains), dtype=np.float64)
    reference_step_size = np.empty((n_samples, n_chains), dtype=np.float64)
    numerical_log_ratio = np.empty((n_samples, n_chains), dtype=np.float64)
    step_density_log_ratio = np.empty((n_samples, n_chains), dtype=np.float64)
    invalid = np.empty((n_samples, n_chains), dtype=np.bool_)

    total_iterations = n_samples * thinning
    iterator = trange(
        total_iterations,
        desc="Sampling",
        disable=not show_progress,
        leave=True,
    )
    saved = 0
    running_acceptance = 0.0
    running_invalid = 0.0
    running_step_size = 0.0

    for iteration in iterator:
        state, stats = persistent_makla_step(
            state,
            target,
            rng,
            h_star=tuned.h_star,
            g_star=tuned.g_star,
            preconditioner_cholesky=tuned.preconditioner_cholesky,
            config=config,
        )

        batch_acc = float(np.mean(stats.acceptance_probability))
        batch_invalid = float(np.mean(stats.invalid))
        batch_step = float(np.mean(stats.step_size))
        running_acceptance += (batch_acc - running_acceptance) / (iteration + 1)
        running_invalid += (batch_invalid - running_invalid) / (iteration + 1)
        running_step_size += (batch_step - running_step_size) / (iteration + 1)

        if (iteration + 1) % thinning == 0:
            samples[saved] = state.position
            velocities[saved] = state.velocity
            acceptance_probability[saved] = stats.acceptance_probability
            accepted[saved] = stats.accepted
            log_step_size[saved] = stats.log_step_size
            step_size[saved] = stats.step_size
            reference_step_size[saved] = stats.reference_step_size
            numerical_log_ratio[saved] = stats.numerical_log_ratio
            step_density_log_ratio[saved] = stats.step_density_log_ratio
            invalid[saved] = stats.invalid
            saved += 1

        if (iteration + 1) % 100 == 0 or iteration + 1 == total_iterations:
            iterator.set_postfix(
                mean_acc=f"{running_acceptance:.5f}",
                mean_h=f"{running_step_size:.5g}",
                invalid=f"{running_invalid:.3g}",
            )

    total_end = perf_counter()
    sampling_runtime_seconds = total_end - burnin_end
    total_runtime_seconds = total_end - total_start

    sampling_gradient_evaluations = 2 * n_chains * total_iterations
    total_gradient_evaluations = (
        burnin_gradient_evaluations + sampling_gradient_evaluations
    )

    return SamplingResult(
        samples=samples,
        velocities=velocities,
        acceptance_probability=acceptance_probability,
        accepted=accepted,
        log_step_size=log_step_size,
        step_size=step_size,
        reference_step_size=reference_step_size,
        numerical_log_ratio=numerical_log_ratio,
        step_density_log_ratio=step_density_log_ratio,
        invalid=invalid,
        tuned_kernel=tuned,
        tuning_history=history,
        total_runtime_seconds=total_runtime_seconds,
        burnin_runtime_seconds=burnin_runtime_seconds,
        sampling_runtime_seconds=sampling_runtime_seconds,
        total_gradient_evaluations=total_gradient_evaluations,
        burnin_gradient_evaluations=burnin_gradient_evaluations,
        sampling_gradient_evaluations=sampling_gradient_evaluations,
    )


def summarise_result(
    result: SamplingResult,
    target: GermanCreditPosterior,
) -> str:
    """Return a compact sampler and posterior summary."""

    flat = result.samples.reshape(-1, result.samples.shape[-1])
    log_tau_zero = flat[:, 0]
    log_tau_i = flat[:, target.log_tau_slice]
    beta = flat[:, target.beta_slice]
    mean_beta = np.mean(beta, axis=0)
    mean_probability = np.exp(
        -np.logaddexp(0.0, -(target.data.design @ mean_beta))
    )
    predicted = mean_probability >= 0.5
    accuracy = float(np.mean(predicted == target.data.response))
    brier = float(np.mean((mean_probability - target.data.response) ** 2))

    step_quantiles = np.quantile(result.step_size, [0.01, 0.1, 0.5, 0.9, 0.99])
    reference_quantiles = np.quantile(
        result.reference_step_size, [0.01, 0.5, 0.99]
    )
    top = np.argsort(np.abs(mean_beta))[::-1][:10]
    top_lines = [
        f"  {target.data.feature_names[index]}: {mean_beta[index]:+.5f}"
        for index in top
    ]

    lines = [
        "German Credit dense-preconditioned continuous-step MAKLA summary",
        "------------------------------------------------------------",
        f"observations: {target.data.n_observations}",
        f"features: {target.n_features}",
        f"posterior dimension: {target.dimension}",
        f"total runtime (s): {result.total_runtime_seconds:.6f}",
        f"burn-in runtime (s): {result.burnin_runtime_seconds:.6f}",
        f"sampling runtime (s): {result.sampling_runtime_seconds:.6f}",
        f"total gradient evaluations: {result.total_gradient_evaluations}",
        f"burn-in gradient evaluations: {result.burnin_gradient_evaluations}",
        f"sampling gradient evaluations: {result.sampling_gradient_evaluations}",
        f"h_star: {result.tuned_kernel.h_star:.8g}",
        f"min_h: {result.tuned_kernel.min_h:.8g}",
        f"log-step sd: {result.tuned_kernel.log_step_sd:.6g}",
        f"gradient power: {result.tuned_kernel.gradient_power:.6g}",
        f"g_star: {result.tuned_kernel.g_star:.8g}",
        f"target acceptance: {result.tuned_kernel.target_acceptance:.6f}",
        f"preconditioner trace: {np.trace(result.tuned_kernel.preconditioner):.8g}",
        f"preconditioner condition number: {np.linalg.cond(result.tuned_kernel.preconditioner):.8g}",
        f"mean conditional acceptance: {np.mean(result.acceptance_probability):.6f}",
        f"realised acceptance: {np.mean(result.accepted):.6f}",
        f"invalid proposal rate: {np.mean(result.invalid):.6g}",
        f"mean sampled step size: {np.mean(result.step_size):.8g}",
        f"step-size 1%, 10%, 50%, 90%, 99%: {step_quantiles}",
        f"reference-step 1%, 50%, 99%: {reference_quantiles}",
        f"log_tau_zero mean: {np.mean(log_tau_zero):.5f}",
        f"log_tau_zero sd: {np.std(log_tau_zero, ddof=1):.5f}",
        f"local log_tau 1%, 50%, 99%: {np.quantile(log_tau_i, [0.01, 0.5, 0.99])}",
        f"plug-in training accuracy: {accuracy:.5f}",
        f"plug-in training Brier score: {brier:.6f}",
        f"mean numerical log-ratio: {np.mean(result.numerical_log_ratio):.6g}",
        f"mean step-density log-ratio: {np.mean(result.step_density_log_ratio):.6g}",
        "largest posterior-mean coefficients:",
        *top_lines,
    ]
    return "\n".join(lines)


def save_result(
    path: Path,
    result: SamplingResult,
    target: GermanCreditPosterior,
) -> None:
    """Save samples, diagnostics, data metadata and tuning information."""

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        samples=result.samples,
        velocities=result.velocities,
        acceptance_probability=result.acceptance_probability,
        accepted=result.accepted,
        log_step_size=result.log_step_size,
        step_size=result.step_size,
        reference_step_size=result.reference_step_size,
        numerical_log_ratio=result.numerical_log_ratio,
        step_density_log_ratio=result.step_density_log_ratio,
        invalid=result.invalid,
        total_runtime_seconds=np.asarray(
            [result.total_runtime_seconds], dtype=np.float64
        ),
        burnin_runtime_seconds=np.asarray(
            [result.burnin_runtime_seconds], dtype=np.float64
        ),
        sampling_runtime_seconds=np.asarray(
            [result.sampling_runtime_seconds], dtype=np.float64
        ),
        total_gradient_evaluations=np.asarray(
            [result.total_gradient_evaluations], dtype=np.int64
        ),
        burnin_gradient_evaluations=np.asarray(
            [result.burnin_gradient_evaluations], dtype=np.int64
        ),
        sampling_gradient_evaluations=np.asarray(
            [result.sampling_gradient_evaluations], dtype=np.int64
        ),
        h_star=result.tuned_kernel.h_star,
        g_star=result.tuned_kernel.g_star,
        log_step_sd=result.tuned_kernel.log_step_sd,
        gradient_power=result.tuned_kernel.gradient_power,
        min_h=result.tuned_kernel.min_h,
        target_acceptance=result.tuned_kernel.target_acceptance,
        preconditioner=result.tuned_kernel.preconditioner,
        preconditioner_cholesky=result.tuned_kernel.preconditioner_cholesky,
        tuning_h_star=result.tuning_history["h_star"],
        tuning_theta=result.tuning_history["theta"],
        tuning_acceptance=result.tuning_history["acceptance"],
        tuning_threshold=result.tuning_history["threshold"],
        tuning_residual=result.tuning_history["residual"],
        tuning_gain=result.tuning_history["gain"],
        tuning_invalid_rate=result.tuning_history["invalid_rate"],
        tuning_mean_step_size=result.tuning_history["mean_step_size"],
        tuning_mean_reference_step_size=result.tuning_history[
            "mean_reference_step_size"
        ],
        tuning_polyak_start=result.tuning_history["polyak_start"],
        tuning_polyak_h_star=result.tuning_history["polyak_h_star"],
        tuning_target_acceptance=result.tuning_history["target_acceptance"],
        tuning_force_scale=result.tuning_history["force_scale"],
        tuning_metric_trace=result.tuning_history["metric_trace"],
        tuning_metric_condition=result.tuning_history["metric_condition"],
        tuning_metric_sample_count=result.tuning_history["metric_sample_count"],
        tuning_metric_updated=result.tuning_history["metric_updated"],
        tuning_reset=result.tuning_history["reset"],
        tuning_final_reset=result.tuning_history["final_reset"],
        design=target.data.design,
        response=target.data.response,
        feature_names=np.asarray(target.data.feature_names, dtype=str),
        numeric_means=target.data.numeric_means,
        numeric_sds=target.data.numeric_sds,
        n_features=np.asarray([target.n_features], dtype=np.int64),
        posterior_dimension=np.asarray([target.dimension], dtype=np.int64),
        log_tau_zero_index=np.asarray([0], dtype=np.int64),
        log_tau_start=np.asarray([target.log_tau_slice.start], dtype=np.int64),
        log_tau_stop=np.asarray([target.log_tau_slice.stop], dtype=np.int64),
        beta_start=np.asarray([target.beta_slice.start], dtype=np.int64),
        beta_stop=np.asarray([target.beta_slice.stop], dtype=np.int64),
        global_log_scale_sd=np.asarray(
            [target.config.global_log_scale_sd], dtype=np.float64
        ),
        local_log_scale_sd=np.asarray(
            [target.config.local_log_scale_sd], dtype=np.float64
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run dense-preconditioned persistent one-step OBABABO MAKLA with a "
            "continuous truncated-normal log step size on the centred German Credit "
            "hierarchical logistic posterior."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help=(
            "Path to the original UCI german.data file or its ZIP archive. "
            "When omitted, the data are downloaded and cached."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "german_credit_makla",
    )
    parser.add_argument("--global-log-scale-sd", type=float, default=10.0)
    parser.add_argument("--local-log-scale-sd", type=float, default=1.0)
    parser.add_argument("--n-chains", type=int, default=8)
    parser.add_argument("--n-samples", type=int, default=5_000)
    parser.add_argument("--thinning", type=int, default=1)
    parser.add_argument("--log-step-sd", type=float, default=0.5)
    parser.add_argument("--gradient-power", type=float, default=1.0)
    parser.add_argument("--initial-h", type=float, default=0.02)
    parser.add_argument("--target-acceptance", type=float, default=0.99)
    parser.add_argument("--n-adapt", type=int, default=5_000)
    parser.add_argument("--rm-initial-gain", type=float, default=0.5)
    parser.add_argument("--rm-offset", type=float, default=10.0)
    parser.add_argument("--rm-exponent", type=float, default=0.6)
    parser.add_argument("--min-h", type=float, default=1.0e-5)
    parser.add_argument("--max-h", type=float, default=0.25)
    parser.add_argument("--polyak-start-fraction", type=float, default=0.5)
    parser.add_argument("--metric-update-every", type=int, default=25)
    parser.add_argument("--metric-min-samples", type=int, default=250)
    parser.add_argument("--metric-shrinkage", type=float, default=0.05)
    parser.add_argument("--metric-regularization", type=float, default=1.0e-6)
    parser.add_argument("--metric-max-condition", type=float, default=1.0e6)
    parser.add_argument(
        "--reset-every",
        type=int,
        default=1_000,
        help="Soft-reset interval; use 0 to disable adaptation resets.",
    )
    parser.add_argument("--reset-counter", type=int, default=10)
    parser.add_argument(
        "--final-adapt",
        type=int,
        default=None,
        help=(
            "Last completed burn-in iteration at which a soft reset may occur. "
            "Omit to allow resets throughout adaptation; use 0 to disable all "
            "resets while retaining covariance and step-size adaptation."
        ),
    )
    parser.add_argument("--settling-steps", type=int, default=1_000)
    parser.add_argument("--boundary-persistence", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "german_credit_dense_preconditioned_makla.npz"
        ),
    )
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_german_credit(args.data, cache_dir=args.cache_dir)
    target = GermanCreditPosterior(
        data,
        GermanCreditConfig(
            global_log_scale_sd=args.global_log_scale_sd,
            local_log_scale_sd=args.local_log_scale_sd,
        ),
    )
    config = SamplerConfig(
        log_step_sd=args.log_step_sd,
        gradient_power=args.gradient_power,
        initial_h=args.initial_h,
        target_acceptance=args.target_acceptance,
        n_adapt=args.n_adapt,
        rm_initial_gain=args.rm_initial_gain,
        rm_offset=args.rm_offset,
        rm_exponent=args.rm_exponent,
        min_h=args.min_h,
        max_h=args.max_h,
        polyak_start_fraction=args.polyak_start_fraction,
        metric_update_every=args.metric_update_every,
        metric_min_samples=args.metric_min_samples,
        metric_shrinkage=args.metric_shrinkage,
        metric_regularization=args.metric_regularization,
        metric_max_condition=args.metric_max_condition,
        reset_every=None if args.reset_every == 0 else args.reset_every,
        reset_counter=args.reset_counter,
        final_reset=args.final_reset,
        settling_steps=args.settling_steps,
        boundary_persistence=args.boundary_persistence,
        gamma=args.gamma,
    )

    result = run_sampler(
        target=target,
        config=config,
        n_chains=args.n_chains,
        n_samples=args.n_samples,
        thinning=args.thinning,
        seed=args.seed,
        show_progress=not args.no_progress,
    )
    save_result(args.output, result, target)
    print()
    print(summarise_result(result, target))
    print(f"\nSaved output to {args.output.resolve()}")

if __name__ == "__main__":
    main()
