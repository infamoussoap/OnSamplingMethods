from __future__ import annotations

import numpy as np

import arviz as az
import xarray as xr
import pandas as pd

from makla import SamplingResult, SamplingResult



def compute_arviz_diagnostics(
    result: SamplingResult,
    target: GermanCreditPosterior,
) -> pd.DataFrame:
    """Compute bulk ESS, tail ESS, and rank-normalized split R-hat.

    Parameters
    ----------
    result:
        Sampling result whose samples have shape

            (n_draws, n_chains, posterior_dimension).

    target:
        German Credit posterior object containing the state slices and
        feature names.

    Returns
    -------
    pandas.DataFrame
        One row per scalar parameter, containing ``ess_bulk``,
        ``ess_tail``, and ``r_hat``.
    """

    samples = np.asarray(result.samples, dtype=np.float64)

    if samples.ndim != 3:
        raise ValueError(
            "result.samples must have shape "
            "(n_draws, n_chains, posterior_dimension)."
        )

    n_draws, n_chains, dimension = samples.shape

    if n_chains < 2:
        raise ValueError("R-hat requires at least two chains.")

    if dimension != target.dimension:
        raise ValueError(
            f"Expected posterior dimension {target.dimension}, "
            f"but result.samples has dimension {dimension}."
        )

    if not np.all(np.isfinite(samples)):
        raise ValueError("result.samples contains non-finite values.")

    # Convert from the sampler's ordering
    #
    #     (draw, chain, parameter)
    #
    # to ArviZ/xarray ordering
    #
    #     (chain, draw, parameter).
    draws = np.transpose(samples, (1, 0, 2))

    feature_names = np.asarray(target.data.feature_names, dtype=str)

    posterior = xr.Dataset(
        data_vars={
            "log_tau_zero": (
                ("chain", "draw"),
                draws[:, :, 0],
            ),
            "log_tau": (
                ("chain", "draw", "feature"),
                draws[:, :, target.log_tau_slice],
            ),
            "beta": (
                ("chain", "draw", "feature"),
                draws[:, :, target.beta_slice],
            ),
        },
        coords={
            "chain": np.arange(n_chains),
            "draw": np.arange(n_draws),
            "feature": feature_names,
        },
    )

    diagnostics = az.summary(
        posterior,
        var_names=["log_tau_zero", "log_tau", "beta"],
        kind="diagnostics",
        round_to=9,
    )

    # Depending on the ArviZ version, summary may include additional
    # diagnostic columns such as MCSE. Retain only the requested quantities.
    requested_columns = ["ess_bulk", "ess_tail", "r_hat"]
    missing_columns = [
        column
        for column in requested_columns
        if column not in diagnostics.columns
    ]

    if missing_columns:
        raise RuntimeError(
            "ArviZ did not return the expected diagnostic columns: "
            + ", ".join(missing_columns)
        )

    diagnostics = diagnostics.loc[:, requested_columns].copy()

    expected_rows = target.dimension
    if len(diagnostics) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} parameter rows, "
            f"but ArviZ returned {len(diagnostics)}."
        )

    # State layout:
    #   0                              -> log_tau_zero
    #   target.log_tau_slice           -> log_tau
    #   target.beta_slice              -> beta
    diagnostics.insert(
        0,
        "state_index",
        np.arange(target.dimension, dtype=int),
    )

    diagnostics.index.name = "parameter"

    return diagnostics
