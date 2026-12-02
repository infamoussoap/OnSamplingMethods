"""Momentum-persistent, one-step OBABABO MAKLA for Minnesota radon.

This script targets the centred full hierarchical-scale radon posterior

    mu, a, b       ~ Normal(0, coefficient_prior_sd)
    log_tau        ~ Normal(0, log_tau_prior_sd)
    log_sigma      ~ Normal(0, log_sigma_prior_sd)
    m_c            ~ Normal(mu + a * u_c, exp(log_tau))
    log(r_i + 0.1) ~ Normal(m_{county[i]} + b * floor_i, exp(log_sigma)).

The single unknown scale tau controls all county effects m_1, ..., m_C.  The
state is deliberately centred so that small tau produces the hierarchical
funnel of interest.  Its ordering is

    z = (log_tau, log_sigma, mu, a, b, m_1, ..., m_C).

The Minnesota preprocessing follows the public implementation associated with
Gorinova, Moore and Hoffman (2020): duplicate household IDs are removed,
log-radon is log(activity + 0.1), floor is 0 for basement and 1 for first floor,
and u_c is log county uranium (Uppm), with nonpositive values mapped to zero.
For Minnesota this gives N = 919 observations, C = 85 counties, and a
90-dimensional posterior.

The implementation retains the original sampler's dense pooled covariance
adaptation, synchronized soft resets, one-step OBABABO proposals, continuous
state-dependent truncated-normal step sizes, exact endpoint density correction,
momentum persistence, and phase-specific runtime and gradient counts.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from time import perf_counter
import urllib.request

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

_RADON_BASE_URL = (
    "https://raw.githubusercontent.com/mgorinova/autoreparam/master/data"
)
_RADON_FILES = ("srrs2.dat", "cty.dat")


@dataclass(frozen=True)
class RadonData:
    """Preprocessed Minnesota household and county data."""

    log_radon: Array        # shape (N,)
    floor: Array            # shape (N,), 0 basement, 1 first floor
    county: NDArray[np.int64]  # shape (N,), zero-based county indices
    uranium: Array          # shape (C,), log Uppm
    county_names: tuple[str, ...]

    @property
    def n_observations(self) -> int:
        return int(self.log_radon.size)

    @property
    def n_counties(self) -> int:
        return int(self.uranium.size)


@dataclass(frozen=True)
class RadonConfig:
    """Prior scales for the centred full hierarchical-scale model."""

    coefficient_prior_sd: float = 1.0
    log_tau_prior_sd: float = 1.0
    log_sigma_prior_sd: float = 1.0

    def validate(self) -> None:
        if self.coefficient_prior_sd <= 0.0:
            raise ValueError("coefficient_prior_sd must be positive.")
        if self.log_tau_prior_sd <= 0.0:
            raise ValueError("log_tau_prior_sd must be positive.")
        if self.log_sigma_prior_sd <= 0.0:
            raise ValueError("log_sigma_prior_sd must be positive.")


def _download_radon_file(filename: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / filename
    if path.exists():
        return path
    try:
        urllib.request.urlretrieve(f"{_RADON_BASE_URL}/{filename}", path)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download {filename}. Supply --srrs and --cty explicitly."
        ) from exc
    return path


def _clean_csv_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"Missing CSV header in {path}.")
        for row in reader:
            yield {
                str(key).strip(): str(value).strip()
                for key, value in row.items()
            }


def load_radon(
    srrs_path: Path | None = None,
    cty_path: Path | None = None,
    *,
    cache_dir: Path | None = None,
    state: str = "MN",
) -> RadonData:
    """Load and preprocess the household radon and county uranium files."""

    state = state.strip().upper()
    if not state:
        raise ValueError("state must be nonempty.")

    sibling_data = Path(__file__).with_name("data")
    if cache_dir is None:
        cache_dir = Path.home() / ".cache" / "radon_makla"

    if srrs_path is None:
        bundled = sibling_data / "srrs2.dat"
        srrs_path = bundled if bundled.exists() else _download_radon_file(
            "srrs2.dat", cache_dir
        )
    if cty_path is None:
        bundled = sibling_data / "cty.dat"
        cty_path = bundled if bundled.exists() else _download_radon_file(
            "cty.dat", cache_dir
        )

    srrs_path = Path(srrs_path)
    cty_path = Path(cty_path)
    if not srrs_path.exists():
        raise FileNotFoundError(f"Household radon file not found: {srrs_path}")
    if not cty_path.exists():
        raise FileNotFoundError(f"County uranium file not found: {cty_path}")

    uranium_by_fips: dict[int, float] = {}
    for row in _clean_csv_rows(cty_path):
        if row.get("st", "").upper() != state:
            continue
        fips = int(row["stfips"]) * 1000 + int(row["ctfips"])
        uranium_by_fips[fips] = float(row["Uppm"])

    if not uranium_by_fips:
        raise ValueError(f"No county uranium data found for state {state!r}.")

    observations: list[tuple[str, int, float, float]] = []
    seen_ids: set[int] = set()
    for row in _clean_csv_rows(srrs_path):
        if row.get("state", "").upper() != state:
            continue
        household_id = int(row["idnum"])
        if household_id in seen_ids:
            continue
        seen_ids.add(household_id)
        fips = int(row["stfips"]) * 1000 + int(row["cntyfips"])
        if fips not in uranium_by_fips:
            continue
        activity = float(row["activity"])
        floor = float(row["floor"])
        if activity < 0.0:
            raise ValueError("Radon activity must be nonnegative.")
        if floor not in (0.0, 1.0):
            raise ValueError(f"Expected floor in {{0,1}}, found {floor}.")
        observations.append((row["county"].strip(), fips, activity, floor))

    if not observations:
        raise ValueError(f"No usable household observations found for {state!r}.")

    county_lookup: dict[str, int] = {}
    county_names: list[str] = []
    county_fips: list[int] = []
    county_index = np.empty(len(observations), dtype=np.int64)
    log_radon = np.empty(len(observations), dtype=np.float64)
    floor_values = np.empty(len(observations), dtype=np.float64)

    for i, (name, fips, activity, floor) in enumerate(observations):
        if name not in county_lookup:
            county_lookup[name] = len(county_names)
            county_names.append(name)
            county_fips.append(fips)
        county_index[i] = county_lookup[name]
        log_radon[i] = np.log(activity + 0.1)
        floor_values[i] = floor

    uranium = np.asarray(
        [
            np.log(uranium_by_fips[fips])
            if uranium_by_fips[fips] > 0.0
            else 0.0
            for fips in county_fips
        ],
        dtype=np.float64,
    )

    data = RadonData(
        log_radon=np.ascontiguousarray(log_radon),
        floor=np.ascontiguousarray(floor_values),
        county=np.ascontiguousarray(county_index),
        uranium=np.ascontiguousarray(uranium),
        county_names=tuple(county_names),
    )
    if state == "MN" and (data.n_observations, data.n_counties) != (919, 85):
        raise ValueError(
            "The canonical Minnesota data should contain 919 observations and "
            f"85 counties after preprocessing, found {data.n_observations} and "
            f"{data.n_counties}."
        )
    return data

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



class RadonPosterior:
    """Centred full hierarchical-scale radon posterior and analytic gradient."""

    def __init__(self, data: RadonData, config: RadonConfig):
        config.validate()
        if data.log_radon.ndim != 1:
            raise ValueError("data.log_radon must be a vector.")
        n = data.log_radon.size
        if data.floor.shape != (n,) or data.county.shape != (n,):
            raise ValueError("Observation-level arrays have incompatible shapes.")
        if data.uranium.ndim != 1:
            raise ValueError("data.uranium must be a vector.")
        if len(data.county_names) != data.uranium.size:
            raise ValueError("county_names and uranium have inconsistent lengths.")
        if np.any(data.county < 0) or np.any(data.county >= data.uranium.size):
            raise ValueError("County indices are out of range.")
        if not (
            np.all(np.isfinite(data.log_radon))
            and np.all(np.isfinite(data.floor))
            and np.all(np.isfinite(data.uranium))
        ):
            raise ValueError("Radon data contain non-finite values.")

        self.data = data
        self.config = config
        self.n_counties = data.n_counties
        self.dimension = 5 + self.n_counties
        self.log_tau_index = 0
        self.log_sigma_index = 1
        self.mu_index = 2
        self.a_index = 3
        self.b_index = 4
        self.county_effect_slice = slice(5, self.dimension)
        self._county_indicator = np.eye(self.n_counties, dtype=np.float64)[
            data.county
        ]
        self._county_counts = np.bincount(
            data.county, minlength=self.n_counties
        ).astype(np.float64)

    def unpack(self, z: Array) -> tuple[Array, Array, Array, Array, Array, Array]:
        z = np.asarray(z, dtype=np.float64)
        if z.shape[-1] != self.dimension:
            raise ValueError(
                f"Expected final dimension {self.dimension}, got {z.shape[-1]}."
            )
        return (
            z[..., self.log_tau_index],
            z[..., self.log_sigma_index],
            z[..., self.mu_index],
            z[..., self.a_index],
            z[..., self.b_index],
            z[..., self.county_effect_slice],
        )

    def potential_and_grad(self, z: Array) -> tuple[Array, Array]:
        """Evaluate the unnormalised negative log posterior and gradient."""

        z = np.asarray(z, dtype=np.float64)
        log_tau, log_sigma, mu, a, b, county_effect = self.unpack(z)
        u = self.data.uranium
        x = self.data.floor
        y = self.data.log_radon
        county = self.data.county
        coefficient_variance = self.config.coefficient_prior_sd**2
        log_tau_variance = self.config.log_tau_prior_sd**2
        log_sigma_variance = self.config.log_sigma_prior_sd**2

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            tau_precision = np.exp(-2.0 * log_tau)
            sigma_precision = np.exp(-2.0 * log_sigma)
            county_mean = mu[..., None] + a[..., None] * u
            county_residual = county_effect - county_mean
            fitted = county_effect[..., county] + b[..., None] * x
            observation_residual = fitted - y

            potential = (
                0.5 * log_tau * log_tau / log_tau_variance
                + 0.5 * log_sigma * log_sigma / log_sigma_variance
                + 0.5 * (mu * mu + a * a + b * b) / coefficient_variance
                + self.n_counties * log_tau
                + 0.5
                * tau_precision
                * np.sum(county_residual * county_residual, axis=-1)
                + self.data.n_observations * log_sigma
                + 0.5
                * sigma_precision
                * np.sum(observation_residual * observation_residual, axis=-1)
            )

            gradient = np.empty_like(z)
            gradient[..., self.log_tau_index] = (
                log_tau / log_tau_variance
                + self.n_counties
                - tau_precision
                * np.sum(county_residual * county_residual, axis=-1)
            )
            gradient[..., self.log_sigma_index] = (
                log_sigma / log_sigma_variance
                + self.data.n_observations
                - sigma_precision
                * np.sum(observation_residual * observation_residual, axis=-1)
            )
            gradient[..., self.mu_index] = (
                mu / coefficient_variance
                - tau_precision * np.sum(county_residual, axis=-1)
            )
            gradient[..., self.a_index] = (
                a / coefficient_variance
                - tau_precision * np.sum(county_residual * u, axis=-1)
            )
            gradient[..., self.b_index] = (
                b / coefficient_variance
                + sigma_precision
                * np.sum(observation_residual * x, axis=-1)
            )
            county_observation_gradient = np.matmul(
                observation_residual, self._county_indicator
            )
            gradient[..., self.county_effect_slice] = (
                tau_precision[..., None] * county_residual
                + sigma_precision[..., None] * county_observation_gradient
            )

        return potential, gradient

    def stable_start(self, *, iterations: int = 25) -> Array:
        """Construct a stable approximate posterior centre by block updates."""

        y = self.data.log_radon
        x = self.data.floor
        u = self.data.uranium
        county = self.data.county
        indicator = self._county_indicator
        counts = self._county_counts
        coefficient_precision = 1.0 / self.config.coefficient_prior_sd**2

        design = np.column_stack(
            [np.ones(y.size), u[county], x]
        )
        ridge = coefficient_precision * np.eye(3)
        fixed = np.linalg.solve(design.T @ design + ridge, design.T @ y)
        mu, a, b = map(float, fixed)
        county_effect = mu + a * u

        for _ in range(iterations):
            adjusted = y - b * x
            county_sum = adjusted @ indicator
            prior_mean = mu + a * u
            county_effect = (prior_mean + county_sum) / (1.0 + counts)

            county_design = np.column_stack([np.ones(self.n_counties), u])
            fixed_ma = np.linalg.solve(
                county_design.T @ county_design
                + coefficient_precision * np.eye(2),
                county_design.T @ county_effect,
            )
            mu, a = map(float, fixed_ma)
            residual_without_b = y - county_effect[county]
            b = float(
                np.dot(x, residual_without_b)
                / (np.dot(x, x) + coefficient_precision)
            )

        county_deviation = county_effect - (mu + a * u)
        observation_residual = y - county_effect[county] - b * x
        tau = max(float(np.sqrt(np.mean(county_deviation**2))), 0.10)
        sigma = max(float(np.sqrt(np.mean(observation_residual**2))), 0.10)

        start = np.empty(self.dimension, dtype=np.float64)
        start[self.log_tau_index] = np.log(tau)
        start[self.log_sigma_index] = np.log(sigma)
        start[self.mu_index] = mu
        start[self.a_index] = a
        start[self.b_index] = b
        start[self.county_effect_slice] = county_effect
        return start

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
    target: RadonPosterior,
    rng: np.random.Generator,
    n_chains: int,
) -> ChainState:
    """Initialise chains near a stable approximate posterior centre."""

    if n_chains < 1:
        raise ValueError("n_chains must be positive.")

    base = target.stable_start()
    position = np.repeat(base[None, :], n_chains, axis=0)
    for chain in range(n_chains):
        offset = 0.0 if n_chains == 1 else -0.20 + 0.40 * chain / (n_chains - 1)
        position[chain, target.log_tau_index] += offset
        position[chain, target.log_sigma_index] += 0.25 * offset
        position[chain, target.mu_index : target.b_index + 1] += (
            0.03 * rng.normal(size=3)
        )
        scale = np.exp(position[chain, target.log_tau_index])
        position[chain, target.county_effect_slice] += (
            0.05 * scale * rng.normal(size=target.n_counties)
        )

    velocity = rng.normal(size=(n_chains, target.dimension))
    potential, gradient = target.potential_and_grad(position)
    if not (
        np.all(np.isfinite(position))
        and np.all(np.isfinite(velocity))
        and np.all(np.isfinite(potential))
        and np.all(np.isfinite(gradient))
    ):
        raise RuntimeError("Initial radon chain state is not finite.")

    return ChainState(
        position=position,
        velocity=velocity,
        potential=potential,
        gradient=gradient,
        force_scale=raw_force_scale(gradient),
    )

def persistent_makla_step(
    state: ChainState,
    target: RadonPosterior,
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
    target: RadonPosterior,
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
    target: RadonPosterior,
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



def summarise_result(result: SamplingResult, target: RadonPosterior) -> str:
    """Return a compact sampler and posterior summary."""

    flat = result.samples.reshape(-1, result.samples.shape[-1])
    log_tau = flat[:, target.log_tau_index]
    log_sigma = flat[:, target.log_sigma_index]
    mu = flat[:, target.mu_index]
    a = flat[:, target.a_index]
    b = flat[:, target.b_index]
    county_effect = flat[:, target.county_effect_slice]
    posterior_mean = np.mean(flat, axis=0)
    _, _, mu_hat, a_hat, b_hat, m_hat = target.unpack(posterior_mean)
    fitted = m_hat[target.data.county] + b_hat * target.data.floor
    rmse = float(np.sqrt(np.mean((target.data.log_radon - fitted) ** 2)))

    step_quantiles = np.quantile(result.step_size, [0.01, 0.1, 0.5, 0.9, 0.99])
    county_sd = np.std(county_effect, axis=0, ddof=1)
    lines = [
        "Minnesota radon full-scale centred MAKLA summary",
        "-------------------------------------------------",
        f"observations: {target.data.n_observations}",
        f"counties: {target.n_counties}",
        f"posterior dimension: {target.dimension}",
        f"total runtime (s): {result.total_runtime_seconds:.6f}",
        f"burn-in runtime (s): {result.burnin_runtime_seconds:.6f}",
        f"sampling runtime (s): {result.sampling_runtime_seconds:.6f}",
        f"total gradient evaluations: {result.total_gradient_evaluations}",
        f"burn-in gradient evaluations: {result.burnin_gradient_evaluations}",
        f"sampling gradient evaluations: {result.sampling_gradient_evaluations}",
        f"h_star: {result.tuned_kernel.h_star:.8g}",
        f"g_star: {result.tuned_kernel.g_star:.8g}",
        f"target acceptance: {result.tuned_kernel.target_acceptance:.6f}",
        f"preconditioner condition number: {np.linalg.cond(result.tuned_kernel.preconditioner):.8g}",
        f"mean conditional acceptance: {np.mean(result.acceptance_probability):.6f}",
        f"realised acceptance: {np.mean(result.accepted):.6f}",
        f"invalid proposal rate: {np.mean(result.invalid):.6g}",
        f"step-size 1%, 10%, 50%, 90%, 99%: {step_quantiles}",
        f"log_tau mean (sd): {np.mean(log_tau):.5f} ({np.std(log_tau, ddof=1):.5f})",
        f"tau mean: {np.mean(np.exp(log_tau)):.5f}",
        f"log_sigma mean (sd): {np.mean(log_sigma):.5f} ({np.std(log_sigma, ddof=1):.5f})",
        f"sigma mean: {np.mean(np.exp(log_sigma)):.5f}",
        f"mu mean: {np.mean(mu):.5f}",
        f"uranium slope a mean: {np.mean(a):.5f}",
        f"floor slope b mean: {np.mean(b):.5f}",
        f"county-effect posterior-sd min/median/max: {np.min(county_sd):.5f} / {np.median(county_sd):.5f} / {np.max(county_sd):.5f}",
        f"posterior-mean fitted RMSE: {rmse:.5f}",
        f"mean numerical log-ratio: {np.mean(result.numerical_log_ratio):.6g}",
        f"mean step-density log-ratio: {np.mean(result.step_density_log_ratio):.6g}",
    ]
    return "\n".join(lines)


def save_result(path: Path, result: SamplingResult, target: RadonPosterior) -> None:
    """Save samples, diagnostics, data metadata, and tuning information."""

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
        total_runtime_seconds=np.asarray([result.total_runtime_seconds]),
        burnin_runtime_seconds=np.asarray([result.burnin_runtime_seconds]),
        sampling_runtime_seconds=np.asarray([result.sampling_runtime_seconds]),
        total_gradient_evaluations=np.asarray([result.total_gradient_evaluations], dtype=np.int64),
        burnin_gradient_evaluations=np.asarray([result.burnin_gradient_evaluations], dtype=np.int64),
        sampling_gradient_evaluations=np.asarray([result.sampling_gradient_evaluations], dtype=np.int64),
        h_star=result.tuned_kernel.h_star,
        g_star=result.tuned_kernel.g_star,
        log_step_sd=result.tuned_kernel.log_step_sd,
        gradient_power=result.tuned_kernel.gradient_power,
        min_h=result.tuned_kernel.min_h,
        target_acceptance=result.tuned_kernel.target_acceptance,
        preconditioner=result.tuned_kernel.preconditioner,
        preconditioner_cholesky=result.tuned_kernel.preconditioner_cholesky,
        **{f"tuning_{key}": value for key, value in result.tuning_history.items()},
        log_radon=target.data.log_radon,
        floor=target.data.floor,
        county=target.data.county,
        uranium=target.data.uranium,
        county_names=np.asarray(target.data.county_names, dtype=str),
        n_counties=np.asarray([target.n_counties], dtype=np.int64),
        posterior_dimension=np.asarray([target.dimension], dtype=np.int64),
        log_tau_index=np.asarray([target.log_tau_index], dtype=np.int64),
        log_sigma_index=np.asarray([target.log_sigma_index], dtype=np.int64),
        mu_index=np.asarray([target.mu_index], dtype=np.int64),
        a_index=np.asarray([target.a_index], dtype=np.int64),
        b_index=np.asarray([target.b_index], dtype=np.int64),
        county_effect_start=np.asarray([target.county_effect_slice.start], dtype=np.int64),
        county_effect_stop=np.asarray([target.county_effect_slice.stop], dtype=np.int64),
        coefficient_prior_sd=np.asarray([target.config.coefficient_prior_sd]),
        log_tau_prior_sd=np.asarray([target.config.log_tau_prior_sd]),
        log_sigma_prior_sd=np.asarray([target.config.log_sigma_prior_sd]),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run dense-preconditioned persistent one-step OBABABO MAKLA on "
            "the centred full hierarchical-scale Minnesota radon posterior."
        )
    )
    parser.add_argument("--srrs", type=Path, default=None)
    parser.add_argument("--cty", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "radon_makla")
    parser.add_argument("--state", type=str, default="MN")
    parser.add_argument("--coefficient-prior-sd", type=float, default=1.0)
    parser.add_argument("--log-tau-prior-sd", type=float, default=1.0)
    parser.add_argument("--log-sigma-prior-sd", type=float, default=1.0)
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
    parser.add_argument("--reset-every", type=int, default=1_000, help="Use 0 to disable resets.")
    parser.add_argument("--reset-counter", type=int, default=10)
    parser.add_argument("--final-adapt", type=int, default=None)
    parser.add_argument("--settling-steps", type=int, default=1_000)
    parser.add_argument("--boundary-persistence", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument("--output", type=Path, default=Path("radon_full_scale_makla.npz"))
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_radon(
        args.srrs,
        args.cty,
        cache_dir=args.cache_dir,
        state=args.state,
    )
    target = RadonPosterior(
        data,
        RadonConfig(
            coefficient_prior_sd=args.coefficient_prior_sd,
            log_tau_prior_sd=args.log_tau_prior_sd,
            log_sigma_prior_sd=args.log_sigma_prior_sd,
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
        final_reset=args.final_adapt,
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
