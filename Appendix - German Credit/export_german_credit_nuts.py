"""Export a GermanCreditPosterior for CmdStan/CmdStanR.

The exported Stan parameter order is identical to the Python state order:

    (log_tau_zero, log_tau[1:P], beta[1:P]).

Example
-------
from pathlib import Path
from makla import GermanCreditConfig, GermanCreditPosterior, load_german_credit
from export_german_credit_nuts import export_german_credit_nuts

data = load_german_credit()
target = GermanCreditPosterior(data, GermanCreditConfig())
export_german_credit_nuts(target, Path("german_credit_stan_data"))
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

try:
    from makla import GermanCreditConfig, GermanCreditPosterior, load_german_credit
except ImportError as exc:  # pragma: no cover - command-line guidance
    raise ImportError(
        "Place this script beside makla.py, or add the directory containing "
        "makla.py to PYTHONPATH."
    ) from exc


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _stable_initial_values(target: GermanCreditPosterior) -> dict[str, Any]:
    """Match the stable ridge-logistic centre used by the Python sampler."""

    beta = target.ridge_logistic_start()
    scale_floor = 0.10
    log_tau = 0.5 * np.log(beta * beta + scale_floor**2)

    p = target.n_features
    global_precision = 1.0 / target.config.global_log_scale_sd**2
    local_precision = 1.0 / target.config.local_log_scale_sd**2
    log_tau_zero = float(
        local_precision * np.sum(log_tau)
        / (global_precision + p * local_precision)
    )

    return {
        "log_tau_zero": log_tau_zero,
        "log_tau": log_tau.tolist(),
        "beta": beta.tolist(),
    }


def export_german_credit_nuts(
    target: GermanCreditPosterior,
    output_dir: str | Path,
    *,
    stan_source: str | Path | None = None,
) -> dict[str, Path]:
    """Write Stan data, stable initial values, and ordering metadata."""

    if not isinstance(target, GermanCreditPosterior):
        raise TypeError("target must be an instance of GermanCreditPosterior.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x = np.asarray(target.data.design, dtype=np.float64)
    y = np.asarray(target.data.response, dtype=np.float64)
    if x.shape != (target.data.n_observations, target.n_features):
        raise ValueError("The target design matrix has an inconsistent shape.")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("The response must contain only 0 and 1.")

    data_path = output_dir / "german_credit_data.json"
    init_path = output_dir / "german_credit_init.json"
    metadata_path = output_dir / "german_credit_metadata.json"
    stan_path = output_dir / "german_credit.stan"

    stan_data = {
        "N": int(x.shape[0]),
        "P": int(x.shape[1]),
        "X": x.tolist(),
        "y": y.astype(np.int64).tolist(),
        "global_log_scale_sd": float(target.config.global_log_scale_sd),
        "local_log_scale_sd": float(target.config.local_log_scale_sd),
    }
    _write_json(data_path, stan_data)
    _write_json(init_path, _stable_initial_values(target))

    state_names = (
        ["log_tau_zero"]
        + [f"log_tau[{i}]" for i in range(1, target.n_features + 1)]
        + [f"beta[{i}]" for i in range(1, target.n_features + 1)]
    )
    metadata = {
        "schema_version": 1,
        "model": "centred_hierarchical_german_credit_logistic",
        "n_observations": int(target.data.n_observations),
        "n_features": int(target.n_features),
        "posterior_dimension": int(target.dimension),
        "state_order": state_names,
        "feature_names": list(target.data.feature_names),
        "numeric_means": np.asarray(target.data.numeric_means).tolist(),
        "numeric_sds": np.asarray(target.data.numeric_sds).tolist(),
        "global_log_scale_sd": float(target.config.global_log_scale_sd),
        "local_log_scale_sd": float(target.config.local_log_scale_sd),
    }
    _write_json(metadata_path, metadata)

    if stan_source is None:
        stan_source = Path(__file__).with_name("german_credit.stan")
    stan_source = Path(stan_source)
    if not stan_source.exists():
        raise FileNotFoundError(f"Stan source not found: {stan_source}")
    if stan_source.resolve() != stan_path.resolve():
        shutil.copyfile(stan_source, stan_path)

    return {
        "data": data_path,
        "init": init_path,
        "metadata": metadata_path,
        "stan": stan_path,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("german_credit_stan_data"))
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--global-log-scale-sd", type=float, default=10.0)
    parser.add_argument("--local-log-scale-sd", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    data = load_german_credit(args.data, cache_dir=args.cache_dir)
    target = GermanCreditPosterior(
        data,
        GermanCreditConfig(
            global_log_scale_sd=args.global_log_scale_sd,
            local_log_scale_sd=args.local_log_scale_sd,
        ),
    )
    paths = export_german_credit_nuts(target, args.output_dir)
    for name, path in paths.items():
        print(f"{name}: {path.resolve()}")


if __name__ == "__main__":
    main()
