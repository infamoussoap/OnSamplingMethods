"""Export the non-centred full hierarchical-scale radon model for CmdStanR.

The Stan sampling coordinates are

    (log_tau, log_sigma, mu, a, b, z_m[1:C]),

where

    m_c = mu + a * u_c + exp(log_tau) * z_m[c].

The exporter also records the centred reporting order

    (log_tau, log_sigma, mu, a, b, m[1:C]),

which is the state order used by ``RadonPosterior`` and the MAKLA output.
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
    """Convert the centred stable start into non-centred Stan coordinates."""

    state = np.asarray(target.stable_start(), dtype=np.float64)
    log_tau, log_sigma, mu, a, b, m = target.unpack(state)

    tau = float(np.exp(log_tau))
    if not np.isfinite(tau) or tau <= 0.0:
        raise RuntimeError("The stable start produced an invalid hierarchical scale.")

    county_mean = float(mu) + float(a) * np.asarray(
        target.data.uranium,
        dtype=np.float64,
    )
    z_m = (np.asarray(m, dtype=np.float64) - county_mean) / tau

    if not np.all(np.isfinite(z_m)):
        raise RuntimeError("The non-centred initial county effects are not finite.")

    return {
        "log_tau": float(log_tau),
        "log_sigma": float(log_sigma),
        "mu": float(mu),
        "a": float(a),
        "b": float(b),
        "z_m": z_m.tolist(),
    }


def export_radon_noncentred_nuts(
    target: RadonPosterior,
    output_dir: str | Path,
    *,
    stan_source: str | Path | None = None,
) -> dict[str, Path]:
    """Write data, initial values, metadata, and the non-centred Stan model."""

    if not isinstance(target, RadonPosterior):
        raise TypeError("target must be an instance of RadonPosterior.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = output_dir / "radon_data.json"
    init_path = output_dir / "radon_noncentred_init.json"
    metadata_path = output_dir / "radon_noncentred_metadata.json"
    stan_path = output_dir / "radon_noncentred.stan"

    data = target.data
    stan_data = {
        "N": int(data.n_observations),
        "C": int(data.n_counties),
        "county": (np.asarray(data.county, dtype=np.int64) + 1).tolist(),
        "u": np.asarray(data.uranium, dtype=np.float64).tolist(),
        "x": np.asarray(data.floor, dtype=np.float64).tolist(),
        "y": np.asarray(data.log_radon, dtype=np.float64).tolist(),
        "coefficient_prior_sd": float(target.config.coefficient_prior_sd),
        "log_tau_prior_sd": float(target.config.log_tau_prior_sd),
        "log_sigma_prior_sd": float(target.config.log_sigma_prior_sd),
    }
    _write_json(data_path, stan_data)
    _write_json(init_path, _stable_initial_values(target))

    sampled_state_order = [
        "log_tau",
        "log_sigma",
        "mu",
        "a",
        "b",
    ] + [f"z_m[{i}]" for i in range(1, data.n_counties + 1)]

    centred_state_order = [
        "log_tau",
        "log_sigma",
        "mu",
        "a",
        "b",
    ] + [f"m[{i}]" for i in range(1, data.n_counties + 1)]

    metadata = {
        "schema_version": 1,
        "model": "noncentred_full_hierarchical_scale_radon",
        "parameterisation": "noncentred",
        "n_observations": int(data.n_observations),
        "n_counties": int(data.n_counties),
        "posterior_dimension": int(target.dimension),
        "sampled_state_order": sampled_state_order,
        "centred_reporting_order": centred_state_order,
        "county_names": list(data.county_names),
        "transformation": "m = mu + a * u + exp(log_tau) * z_m",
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
        stan_source = Path(__file__).with_name("radon_noncentred.stan")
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("radon_noncentred_stan_data"),
    )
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
    paths = export_radon_noncentred_nuts(target, args.output_dir)
    for name, path in paths.items():
        print(f"{name}: {path.resolve()}")


if __name__ == "__main__":
    main()
