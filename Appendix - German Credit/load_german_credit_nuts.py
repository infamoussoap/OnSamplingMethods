"""Load CmdStanR German Credit NUTS output into a SamplingResult subclass.

The R script stores ordinary CmdStan CSV files plus run_metadata.json. This
loader requires only NumPy and the classes in makla.py; it does not require R,
CmdStanR, pandas, or cmdstanpy.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import warnings
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

try:
    from makla import GermanCreditPosterior, SamplingResult, TunedKernel
except ImportError as exc:  # pragma: no cover - command-line guidance
    raise ImportError(
        "Place this script beside makla.py, or add the directory containing "
        "makla.py to PYTHONPATH."
    ) from exc

Array = NDArray[np.float64]


@dataclass
class NUTSSamplingResult(SamplingResult):
    """SamplingResult plus phase-specific NUTS cost information.

    ``burnin_runtime_seconds`` and ``sampling_runtime_seconds`` are sums of
    per-chain CmdStan times. For parallel chains, the corresponding wall-time
    approximations are the maxima of the per-chain phase times.
    """

    burnin_runtime_seconds: float
    sampling_runtime_seconds: float
    burnin_wall_runtime_approx_seconds: float
    sampling_wall_runtime_approx_seconds: float
    total_wall_runtime_seconds: float
    burnin_gradient_evaluations: int
    sampling_gradient_evaluations: int
    sampler_metadata: dict[str, Any]


_ARRAY_NAME = re.compile(r"^(?P<name>log_tau|beta)(?:\.|\[)(?P<index>\d+)\]?$")


def _read_cmdstan_csv(path: Path) -> tuple[list[str], Array]:
    header: list[str] | None = None
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        for raw_line in stream:
            if not raw_line.strip() or raw_line.startswith("#"):
                continue
            fields = next(csv.reader([raw_line]))
            if header is None:
                header = fields
            else:
                rows.append([float(value) for value in fields])
    if header is None:
        raise ValueError(f"No CSV header found in {path}.")
    values = np.asarray(rows, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(header):
        raise ValueError(f"Malformed CmdStan CSV data in {path}.")
    return header, values



def _read_inverse_metric(
    path: Path,
    dimension: int,
    metric_name: str,
) -> Array:
    """Read one chain's adapted inverse mass matrix from its CmdStan CSV.

    CmdStan writes the post-warmup inverse metric in the adaptation-comment
    section. For ``unit_e`` there is no adapted matrix, so the identity is
    returned directly.
    """

    if metric_name == "unit_e":
        return np.eye(dimension, dtype=np.float64)

    lines = path.read_text(encoding="utf-8").splitlines()
    comments = [
        line.lstrip()[1:].strip()
        for line in lines
        if line.lstrip().startswith("#")
    ]

    diagonal_label = "Diagonal elements of inverse mass matrix:"
    dense_label = "Elements of inverse mass matrix:"

    if metric_name == "diag_e":
        try:
            start = comments.index(diagonal_label) + 1
        except ValueError as exc:
            raise ValueError(
                f"Could not find the adapted diagonal inverse metric in {path.name}."
            ) from exc

        values: list[float] = []
        for payload in comments[start:]:
            try:
                values.extend(float(value.strip()) for value in payload.split(","))
            except ValueError:
                if values:
                    break
                continue
            if len(values) >= dimension:
                break
        if len(values) != dimension:
            raise ValueError(
                f"Expected {dimension} diagonal metric entries in {path.name}, "
                f"found {len(values)}."
            )
        metric = np.diag(np.asarray(values, dtype=np.float64))

    elif metric_name == "dense_e":
        try:
            start = comments.index(dense_label) + 1
        except ValueError as exc:
            raise ValueError(
                f"Could not find the adapted dense inverse metric in {path.name}."
            ) from exc

        rows: list[list[float]] = []
        for payload in comments[start:]:
            try:
                row = [float(value.strip()) for value in payload.split(",")]
            except ValueError:
                if rows:
                    break
                continue
            if len(row) == dimension:
                rows.append(row)
            elif rows:
                break
            if len(rows) == dimension:
                break
        if len(rows) != dimension:
            raise ValueError(
                f"Expected a {dimension}x{dimension} dense metric in {path.name}, "
                f"found {len(rows)} complete rows."
            )
        metric = np.asarray(rows, dtype=np.float64)

    else:
        raise ValueError(f"Unsupported CmdStan metric {metric_name!r}.")

    metric = 0.5 * (metric + metric.T)
    if not np.all(np.isfinite(metric)):
        raise ValueError(f"The inverse metric in {path.name} is not finite.")
    eigenvalues = np.linalg.eigvalsh(metric)
    if eigenvalues[0] <= 0.0:
        raise ValueError(
            f"The inverse metric in {path.name} is not positive definite; "
            f"smallest eigenvalue is {eigenvalues[0]:.6g}."
        )
    return metric


def _stable_cholesky(matrix: Array) -> Array:
    """Return a Cholesky factor after removing roundoff asymmetry."""

    matrix = 0.5 * (matrix + matrix.T)
    try:
        return np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        floor = max(
            np.finfo(np.float64).eps * max(1.0, float(eigenvalues[-1])) * matrix.shape[0],
            1.0e-12,
        )
        repaired = (eigenvectors * np.maximum(eigenvalues, floor)) @ eigenvectors.T
        return np.linalg.cholesky(0.5 * (repaired + repaired.T))


def _make_tuned_kernel(
    *,
    median_step: float,
    adapt_delta: float,
    representative_metric: Array,
) -> TunedKernel:
    """Construct either the original or dense-preconditioned TunedKernel."""

    kwargs: dict[str, Any] = {
        "h_star": median_step,
        "g_star": np.nan,
        "log_step_sd": 0.0,
        "gradient_power": 0.0,
        "min_h": 0.0,
        "target_acceptance": adapt_delta,
    }
    tuned_fields = {field.name for field in fields(TunedKernel)}
    if "preconditioner" in tuned_fields:
        kwargs["preconditioner"] = representative_metric
    if "preconditioner_cholesky" in tuned_fields:
        kwargs["preconditioner_cholesky"] = _stable_cholesky(
            representative_metric
        )
    return TunedKernel(**kwargs)


def _column_index(header: list[str], name: str) -> int:
    try:
        return header.index(name)
    except ValueError as exc:
        raise KeyError(f"Missing CmdStan column {name!r}.") from exc


def _ordered_parameter_columns(header: list[str], p: int) -> list[int]:
    scalar = [_column_index(header, "log_tau_zero")]
    found: dict[str, dict[int, int]] = {"log_tau": {}, "beta": {}}
    for column, name in enumerate(header):
        match = _ARRAY_NAME.match(name)
        if match:
            found[match.group("name")][int(match.group("index"))] = column

    for variable in ("log_tau", "beta"):
        missing = [i for i in range(1, p + 1) if i not in found[variable]]
        if missing:
            raise KeyError(
                f"Missing {variable} indices in CmdStan output: {missing[:10]}"
            )
    return scalar + [found["log_tau"][i] for i in range(1, p + 1)] + [
        found["beta"][i] for i in range(1, p + 1)
    ]


def _stack_column(
    chains: list[Array],
    column: int,
    start: int,
    stop: int,
) -> Array:
    return np.stack([chain[start:stop, column] for chain in chains], axis=1)


def load_german_credit_nuts(
    result_dir: str | Path,
    target: GermanCreditPosterior | None = None,
) -> NUTSSamplingResult:
    """Load R/CmdStan output, preserving Python's state ordering."""

    result_dir = Path(result_dir)
    metadata_path = result_dir / "run_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    run = metadata["cmdstan"]
    source = metadata["source_metadata"]
    p = int(source["n_features"])
    dimension = int(source["posterior_dimension"])
    n_warmup = int(run["iter_warmup"])
    n_sampling = int(run["iter_sampling"])
    n_chains = int(run["chains"])

    if dimension != 1 + 2 * p:
        raise ValueError("Exported posterior dimension is inconsistent.")
    if target is not None:
        if not isinstance(target, GermanCreditPosterior):
            raise TypeError("target must be a GermanCreditPosterior.")
        if target.n_features != p or target.dimension != dimension:
            raise ValueError("The supplied target does not match the saved run.")

    csv_names = metadata["output"]["csv_files"]
    if isinstance(csv_names, str):
        csv_names = [csv_names]
    csv_paths = [result_dir / name for name in csv_names]
    if len(csv_paths) != n_chains:
        raise ValueError(
            f"Expected {n_chains} chain CSV files, found {len(csv_paths)}."
        )

    headers: list[list[str]] = []
    chain_values: list[Array] = []
    for path in csv_paths:
        header, values = _read_cmdstan_csv(path)
        headers.append(header)
        chain_values.append(values)
    header = headers[0]
    if any(other != header for other in headers[1:]):
        raise ValueError("CmdStan CSV headers differ between chains.")

    expected_rows = n_warmup + n_sampling
    for path, values in zip(csv_paths, chain_values):
        if values.shape[0] != expected_rows:
            raise ValueError(
                f"{path.name} has {values.shape[0]} draws; expected {expected_rows}. "
                "The bridge requires thin=1 and save_warmup=TRUE."
            )

    parameter_columns = _ordered_parameter_columns(header, p)
    samples = np.stack(
        [chain[n_warmup:, parameter_columns] for chain in chain_values],
        axis=1,
    )
    if samples.shape != (n_sampling, n_chains, dimension):
        raise RuntimeError(f"Unexpected sample shape: {samples.shape}")

    accept_column = _column_index(header, "accept_stat__")
    step_column = _column_index(header, "stepsize__")
    divergent_column = _column_index(header, "divergent__")
    leapfrog_column = _column_index(header, "n_leapfrog__")

    acceptance_probability = _stack_column(
        chain_values, accept_column, n_warmup, expected_rows
    )
    step_size = _stack_column(chain_values, step_column, n_warmup, expected_rows)
    invalid = _stack_column(
        chain_values, divergent_column, n_warmup, expected_rows
    ).astype(np.bool_)

    warmup_leapfrog = _stack_column(chain_values, leapfrog_column, 0, n_warmup)
    sampling_leapfrog = _stack_column(
        chain_values, leapfrog_column, n_warmup, expected_rows
    )
    burnin_gradients_from_csv = int(np.rint(np.sum(warmup_leapfrog)))
    sampling_gradients_from_csv = int(np.rint(np.sum(sampling_leapfrog)))

    saved_cost = metadata["gradient_evaluations"]
    burnin_gradients = int(round(float(saved_cost["burnin_total"])))
    sampling_gradients = int(round(float(saved_cost["sampling_total"])))
    if burnin_gradients != burnin_gradients_from_csv:
        raise ValueError("Burn-in gradient count disagrees with CmdStan CSV data.")
    if sampling_gradients != sampling_gradients_from_csv:
        raise ValueError("Sampling gradient count disagrees with CmdStan CSV data.")

    timing = metadata["timing"]
    adapt_delta = float(run["adapt_delta"])
    median_step = float(np.median(step_size))

    metric_name = str(run.get("metric", "unit_e"))
    try:
        chain_inverse_metrics = np.stack(
            [
                _read_inverse_metric(path, dimension, metric_name)
                for path in csv_paths
            ],
            axis=0,
        )
    except ValueError as exc:
        # Matrix fields are required only by the dense-preconditioned MAKLA
        # TunedKernel. Falling back keeps older result directories loadable,
        # while the warning makes the missing NUTS metric explicit.
        warnings.warn(
            f"{exc} Falling back to identity matrices in tuned_kernel.",
            RuntimeWarning,
            stacklevel=2,
        )
        chain_inverse_metrics = np.repeat(
            np.eye(dimension, dtype=np.float64)[None, :, :],
            n_chains,
            axis=0,
        )

    # CmdStan adapts one metric per chain, whereas TunedKernel stores a single
    # matrix. Preserve all chain-specific matrices in tuning_history and use
    # their arithmetic mean as a representative SPD matrix in tuned_kernel.
    representative_metric = np.mean(chain_inverse_metrics, axis=0)
    representative_metric = 0.5 * (
        representative_metric + representative_metric.T
    )

    # NUTS has no single proposal-level accepted/rejected indicator and does
    # not expose velocities or MAKLA-specific local error terms. NaNs prevent
    # those placeholders from being mistaken for genuine diagnostics.
    unavailable_vector = np.full((n_sampling, n_chains), np.nan)
    unavailable_state = np.full_like(samples, np.nan)

    tuning_history: dict[str, Array] = {
        "warmup_n_leapfrog": warmup_leapfrog,
        "sampling_n_leapfrog": sampling_leapfrog,
        "burnin_runtime_seconds": np.asarray(
            [float(timing["burnin_chain_sum_seconds"])]
        ),
        "sampling_runtime_seconds": np.asarray(
            [float(timing["sampling_chain_sum_seconds"])]
        ),
        "burnin_gradient_evaluations": np.asarray(
            [burnin_gradients], dtype=np.int64
        ),
        "sampling_gradient_evaluations": np.asarray(
            [sampling_gradients], dtype=np.int64
        ),
        "chain_inverse_metrics": chain_inverse_metrics,
        "representative_inverse_metric": representative_metric,
    }

    return NUTSSamplingResult(
        samples=np.ascontiguousarray(samples),
        velocities=unavailable_state,
        acceptance_probability=acceptance_probability,
        accepted=unavailable_vector,
        log_step_size=np.log(step_size),
        step_size=step_size,
        reference_step_size=step_size.copy(),
        numerical_log_ratio=unavailable_vector.copy(),
        step_density_log_ratio=unavailable_vector.copy(),
        invalid=invalid,
        tuned_kernel=_make_tuned_kernel(
            median_step=median_step,
            adapt_delta=adapt_delta,
            representative_metric=representative_metric,
        ),
        tuning_history=tuning_history,
        burnin_runtime_seconds=float(timing["burnin_chain_sum_seconds"]),
        sampling_runtime_seconds=float(timing["sampling_chain_sum_seconds"]),
        burnin_wall_runtime_approx_seconds=float(
            timing["burnin_wall_approx_seconds"]
        ),
        sampling_wall_runtime_approx_seconds=float(
            timing["sampling_wall_approx_seconds"]
        ),
        total_wall_runtime_seconds=float(timing["total_wall_seconds"]),
        burnin_gradient_evaluations=burnin_gradients,
        sampling_gradient_evaluations=sampling_gradients,
        sampler_metadata=metadata,
        total_runtime_seconds=None,
        total_gradient_evaluations=None,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = load_german_credit_nuts(args.result_dir)
    print(f"samples shape: {result.samples.shape}")
    print(f"burn-in seconds (chain sum): {result.burnin_runtime_seconds:.6g}")
    print(f"sampling seconds (chain sum): {result.sampling_runtime_seconds:.6g}")
    print(f"burn-in gradient evaluations: {result.burnin_gradient_evaluations}")
    print(f"sampling gradient evaluations: {result.sampling_gradient_evaluations}")


if __name__ == "__main__":
    main()
