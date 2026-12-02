"""Load CmdStanR radon NUTS output into the MAKLA SamplingResult interface."""

from __future__ import annotations

import argparse
import csv
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

try:
    from makla import RadonPosterior, SamplingResult, TunedKernel
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Place this script beside makla.py, or add that directory to PYTHONPATH."
    ) from exc

Array = NDArray[np.float64]


@dataclass
class NUTSSamplingResult(SamplingResult):
    """SamplingResult plus wall-time approximations and raw CmdStan metadata."""

    burnin_wall_runtime_approx_seconds: float
    sampling_wall_runtime_approx_seconds: float
    total_wall_runtime_seconds: float
    sampler_metadata: dict[str, Any]


_ARRAY_NAME = re.compile(r"^m(?:\.|\[)(?P<index>\d+)\]?$")


def _read_cmdstan_csv(path: Path) -> tuple[list[str], Array]:
    header: list[str] | None = None
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        for raw_line in stream:
            if not raw_line.strip() or raw_line.startswith("#"):
                continue
            values = next(csv.reader([raw_line]))
            if header is None:
                header = values
            else:
                rows.append([float(value) for value in values])
    if header is None:
        raise ValueError(f"No CSV header found in {path}.")
    data = np.asarray(rows, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != len(header):
        raise ValueError(f"Malformed CmdStan CSV data in {path}.")
    return header, data


def _column_index(header: list[str], name: str) -> int:
    try:
        return header.index(name)
    except ValueError as exc:
        raise KeyError(f"Missing CmdStan column {name!r}.") from exc


def _ordered_parameter_columns(header: list[str], n_counties: int) -> list[int]:
    columns = [
        _column_index(header, "log_tau"),
        _column_index(header, "log_sigma"),
        _column_index(header, "mu"),
        _column_index(header, "a"),
        _column_index(header, "b"),
    ]
    found: dict[int, int] = {}
    for column, name in enumerate(header):
        match = _ARRAY_NAME.match(name)
        if match:
            found[int(match.group("index"))] = column
    missing = [i for i in range(1, n_counties + 1) if i not in found]
    if missing:
        raise KeyError(f"Missing m indices in CmdStan output: {missing[:10]}")
    return columns + [found[i] for i in range(1, n_counties + 1)]


def _stack_column(chains: list[Array], column: int, start: int, stop: int) -> Array:
    return np.stack([chain[start:stop, column] for chain in chains], axis=1)


def _read_inverse_metric(path: Path, dimension: int, metric_name: str) -> Array:
    if metric_name == "unit_e":
        return np.eye(dimension, dtype=np.float64)

    comments = [
        line.lstrip()[1:].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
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
                f"Expected {dimension} diagonal entries in {path.name}, found {len(values)}."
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
                f"found {len(rows)} rows."
            )
        metric = np.asarray(rows, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported CmdStan metric {metric_name!r}.")

    metric = 0.5 * (metric + metric.T)
    if not np.all(np.isfinite(metric)):
        raise ValueError(f"The inverse metric in {path.name} is not finite.")
    if np.linalg.eigvalsh(metric)[0] <= 0.0:
        raise ValueError(f"The inverse metric in {path.name} is not positive definite.")
    return metric


def _stable_cholesky(matrix: Array) -> Array:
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


def load_radon_nuts(
    result_dir: str | Path,
    target: RadonPosterior | None = None,
) -> NUTSSamplingResult:
    """Load R/CmdStan output while preserving the Python state ordering."""

    result_dir = Path(result_dir)
    metadata_path = result_dir / "run_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    run = metadata["cmdstan"]
    source = metadata["source_metadata"]
    n_counties = int(source["n_counties"])
    dimension = int(source["posterior_dimension"])
    n_warmup = int(run["iter_warmup"])
    n_sampling = int(run["iter_sampling"])
    n_chains = int(run["chains"])
    if int(run.get("thin", 1)) != 1:
        raise ValueError("This loader requires thin=1 so every transition is retained.")
    if dimension != 5 + n_counties:
        raise ValueError("Exported posterior dimension is inconsistent.")
    if target is not None:
        if not isinstance(target, RadonPosterior):
            raise TypeError("target must be a RadonPosterior.")
        if target.n_counties != n_counties or target.dimension != dimension:
            raise ValueError("The supplied target does not match the saved run.")

    csv_names = metadata["output"]["csv_files"]
    if isinstance(csv_names, str):
        csv_names = [csv_names]
    csv_paths = [result_dir / name for name in csv_names]
    if len(csv_paths) != n_chains:
        raise ValueError(f"Expected {n_chains} chain CSV files, found {len(csv_paths)}.")

    headers: list[list[str]] = []
    chains: list[Array] = []
    for path in csv_paths:
        header, values = _read_cmdstan_csv(path)
        headers.append(header)
        chains.append(values)
    header = headers[0]
    if any(other != header for other in headers[1:]):
        raise ValueError("CmdStan CSV headers differ between chains.")

    expected_rows = n_warmup + n_sampling
    for path, values in zip(csv_paths, chains):
        if values.shape[0] != expected_rows:
            raise ValueError(
                f"{path.name} has {values.shape[0]} draws; expected {expected_rows}. "
                "The bridge requires save_warmup=TRUE and thin=1."
            )

    parameter_columns = _ordered_parameter_columns(header, n_counties)
    samples = np.stack(
        [chain[n_warmup:, parameter_columns] for chain in chains], axis=1
    )
    if samples.shape != (n_sampling, n_chains, dimension):
        raise RuntimeError(f"Unexpected sample shape: {samples.shape}")

    accept_column = _column_index(header, "accept_stat__")
    step_column = _column_index(header, "stepsize__")
    divergent_column = _column_index(header, "divergent__")
    leapfrog_column = _column_index(header, "n_leapfrog__")

    acceptance_probability = _stack_column(chains, accept_column, n_warmup, expected_rows)
    step_size = _stack_column(chains, step_column, n_warmup, expected_rows)
    invalid = _stack_column(chains, divergent_column, n_warmup, expected_rows).astype(np.bool_)
    warmup_leapfrog = _stack_column(chains, leapfrog_column, 0, n_warmup)
    sampling_leapfrog = _stack_column(chains, leapfrog_column, n_warmup, expected_rows)

    burnin_gradients_csv = int(np.rint(np.sum(warmup_leapfrog)))
    sampling_gradients_csv = int(np.rint(np.sum(sampling_leapfrog)))
    saved_cost = metadata["gradient_evaluations"]
    burnin_gradients = int(round(float(saved_cost["burnin_total"])))
    sampling_gradients = int(round(float(saved_cost["sampling_total"])))
    if burnin_gradients != burnin_gradients_csv:
        raise ValueError("Burn-in gradient count disagrees with CmdStan CSV data.")
    if sampling_gradients != sampling_gradients_csv:
        raise ValueError("Sampling gradient count disagrees with CmdStan CSV data.")

    timing = metadata["timing"]
    metric_name = str(run.get("metric", "unit_e"))
    try:
        chain_inverse_metrics = np.stack(
            [_read_inverse_metric(path, dimension, metric_name) for path in csv_paths],
            axis=0,
        )
    except ValueError as exc:
        warnings.warn(
            f"{exc} Falling back to identity matrices in tuned_kernel.",
            RuntimeWarning,
            stacklevel=2,
        )
        chain_inverse_metrics = np.repeat(
            np.eye(dimension, dtype=np.float64)[None, :, :], n_chains, axis=0
        )

    representative_metric = np.mean(chain_inverse_metrics, axis=0)
    representative_metric = 0.5 * (representative_metric + representative_metric.T)
    median_step = float(np.median(step_size))
    tuned = TunedKernel(
        h_star=median_step,
        g_star=np.nan,
        log_step_sd=0.0,
        gradient_power=0.0,
        min_h=0.0,
        target_acceptance=float(run["adapt_delta"]),
        preconditioner=representative_metric,
        preconditioner_cholesky=_stable_cholesky(representative_metric),
    )

    unavailable_vector = np.full((n_sampling, n_chains), np.nan)
    unavailable_state = np.full_like(samples, np.nan)
    burnin_runtime = float(timing["burnin_chain_sum_seconds"])
    sampling_runtime = float(timing["sampling_chain_sum_seconds"])
    total_gradients = burnin_gradients + sampling_gradients

    tuning_history: dict[str, Array] = {
        "warmup_n_leapfrog": warmup_leapfrog,
        "sampling_n_leapfrog": sampling_leapfrog,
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
        tuned_kernel=tuned,
        tuning_history=tuning_history,
        total_runtime_seconds=burnin_runtime + sampling_runtime,
        burnin_runtime_seconds=burnin_runtime,
        sampling_runtime_seconds=sampling_runtime,
        total_gradient_evaluations=total_gradients,
        burnin_gradient_evaluations=burnin_gradients,
        sampling_gradient_evaluations=sampling_gradients,
        burnin_wall_runtime_approx_seconds=float(timing["burnin_wall_approx_seconds"]),
        sampling_wall_runtime_approx_seconds=float(timing["sampling_wall_approx_seconds"]),
        total_wall_runtime_seconds=float(timing["total_wall_seconds"]),
        sampler_metadata=metadata,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    return parser.parse_args()


def main() -> None:
    result = load_radon_nuts(_parse_args().result_dir)
    print(f"samples shape: {result.samples.shape}")
    print(f"burn-in seconds (chain sum): {result.burnin_runtime_seconds:.6g}")
    print(f"sampling seconds (chain sum): {result.sampling_runtime_seconds:.6g}")
    print(f"burn-in gradient evaluations: {result.burnin_gradient_evaluations}")
    print(f"sampling gradient evaluations: {result.sampling_gradient_evaluations}")


if __name__ == "__main__":
    main()
