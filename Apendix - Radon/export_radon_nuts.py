"""Export a centred full hierarchical-scale radon posterior for CmdStanR.

The Stan parameter order matches the Python state order:

    (log_tau, log_sigma, mu, a, b, m[1:C]).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

try:
    from makla import RadonConfig, RadonPosterior, load_radon
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Place this script beside makla.py, or add that directory to PYTHONPATH."
    ) from exc


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _stable_initial_values(target: RadonPosterior) -> dict[str, Any]:
    z = target.stable_start()
    log_tau, log_sigma, mu, a, b, m = target.unpack(z)
    return {
        "log_tau": float(log_tau),
        "log_sigma": float(log_sigma),
        "mu": float(mu),
        "a": float(a),
        "b": float(b),
        "m": np.asarray(m, dtype=np.float64).tolist(),
    }


def export_radon_nuts(
    target: RadonPosterior,
    output_dir: str | Path,
    *,
    stan_source: str | Path | None = None,
) -> dict[str, Path]:
    """Write Stan data, stable initial values, and ordering metadata."""

    if not isinstance(target, RadonPosterior):
        raise TypeError("target must be an instance of RadonPosterior.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = output_dir / "radon_data.json"
    init_path = output_dir / "radon_init.json"
    metadata_path = output_dir / "radon_metadata.json"
    stan_path = output_dir / "radon.stan"

    data = target.data
    stan_data = {
        "N": data.n_observations,
        "C": data.n_counties,
        "county": (data.county + 1).astype(np.int64).tolist(),
        "u": data.uranium.tolist(),
        "x": data.floor.tolist(),
        "y": data.log_radon.tolist(),
        "coefficient_prior_sd": float(target.config.coefficient_prior_sd),
        "log_tau_prior_sd": float(target.config.log_tau_prior_sd),
        "log_sigma_prior_sd": float(target.config.log_sigma_prior_sd),
    }
    _write_json(data_path, stan_data)
    _write_json(init_path, _stable_initial_values(target))

    state_order = ["log_tau", "log_sigma", "mu", "a", "b"] + [
        f"m[{i}]" for i in range(1, data.n_counties + 1)
    ]
    metadata = {
        "schema_version": 1,
        "model": "centred_full_hierarchical_scale_radon",
        "state": "MN",
        "n_observations": data.n_observations,
        "n_counties": data.n_counties,
        "posterior_dimension": target.dimension,
        "state_order": state_order,
        "county_names": list(data.county_names),
        "preprocessing": {
            "response": "log(activity + 0.1)",
            "floor": "0=basement, 1=first floor",
            "uranium": "log(Uppm), with nonpositive Uppm mapped to 0",
            "duplicates": "drop duplicate idnum values",
        },
        "coefficient_prior_sd": float(target.config.coefficient_prior_sd),
        "log_tau_prior_sd": float(target.config.log_tau_prior_sd),
        "log_sigma_prior_sd": float(target.config.log_sigma_prior_sd),
    }
    _write_json(metadata_path, metadata)

    if stan_source is None:
        stan_source = Path(__file__).with_name("radon.stan")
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
    parser.add_argument("--output-dir", type=Path, default=Path("radon_stan_data"))
    parser.add_argument("--srrs", type=Path, default=None)
    parser.add_argument("--cty", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--coefficient-prior-sd", type=float, default=1.0)
    parser.add_argument("--log-tau-prior-sd", type=float, default=1.0)
    parser.add_argument("--log-sigma-prior-sd", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    data = load_radon(args.srrs, args.cty, cache_dir=args.cache_dir)
    target = RadonPosterior(
        data,
        RadonConfig(
            coefficient_prior_sd=args.coefficient_prior_sd,
            log_tau_prior_sd=args.log_tau_prior_sd,
            log_sigma_prior_sd=args.log_sigma_prior_sd,
        ),
    )
    paths = export_radon_nuts(target, args.output_dir)
    for name, path in paths.items():
        print(f"{name}: {path.resolve()}")


if __name__ == "__main__":
    main()
