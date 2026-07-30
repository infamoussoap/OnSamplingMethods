from __future__ import annotations

import numpy as np
import arviz as az
import xarray as xr
import pandas as pd

from makla import RadonPosterior, SamplingResult


def compute_arviz_diagnostics(
    result: SamplingResult,
    target: RadonPosterior,
) -> pd.DataFrame:
    """Compute bulk ESS, tail ESS, and rank-normalized split R-hat."""

    samples = np.asarray(result.samples, dtype=np.float64)
    if samples.ndim != 3:
        raise ValueError(
            "result.samples must have shape (n_draws, n_chains, dimension)."
        )
    n_draws, n_chains, dimension = samples.shape
    if n_chains < 2:
        raise ValueError("R-hat requires at least two chains.")
    if dimension != target.dimension:
        raise ValueError(
            f"Expected dimension {target.dimension}, found {dimension}."
        )
    if not np.all(np.isfinite(samples)):
        raise ValueError("result.samples contains non-finite values.")

    draws = np.transpose(samples, (1, 0, 2))
    county_names = np.asarray(target.data.county_names, dtype=str)
    posterior = xr.Dataset(
        data_vars={
            "log_tau": (("chain", "draw"), draws[:, :, target.log_tau_index]),
            "log_sigma": (("chain", "draw"), draws[:, :, target.log_sigma_index]),
            "mu": (("chain", "draw"), draws[:, :, target.mu_index]),
            "a": (("chain", "draw"), draws[:, :, target.a_index]),
            "b": (("chain", "draw"), draws[:, :, target.b_index]),
            "m": (
                ("chain", "draw", "county"),
                draws[:, :, target.county_effect_slice],
            ),
        },
        coords={
            "chain": np.arange(n_chains),
            "draw": np.arange(n_draws),
            "county": county_names,
        },
    )

    diagnostics = az.summary(
        posterior,
        var_names=["log_tau", "log_sigma", "mu", "a", "b", "m"],
        kind="diagnostics",
        round_to=9,
    )
    requested = ["ess_bulk", "ess_tail", "r_hat"]
    missing = [column for column in requested if column not in diagnostics.columns]
    if missing:
        raise RuntimeError(
            "ArviZ did not return the expected columns: " + ", ".join(missing)
        )
    diagnostics = diagnostics.loc[:, requested].copy()
    if len(diagnostics) != target.dimension:
        raise RuntimeError(
            f"Expected {target.dimension} rows, ArviZ returned {len(diagnostics)}."
        )
    diagnostics.insert(0, "state_index", np.arange(target.dimension, dtype=int))
    diagnostics.index.name = "parameter"
    return diagnostics
