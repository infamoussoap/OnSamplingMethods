import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def load_funnel_result(path):
    path = Path(path)

    draws = pd.read_csv(path / "draws.csv.gz")
    diagnostics = pd.read_csv(path / "diagnostics.csv.gz")

    with open(path / "metadata.json") as f:
        metadata = json.load(f)

    x_cols = sorted(
        (c for c in draws if re.fullmatch(r"x\[\d+\]", c)),
        key=lambda c: int(re.search(r"\d+", c).group()),
    )
    parameter_cols = ["v", *x_cols]
    chains = sorted(draws[".chain"].unique())

    samples = np.stack(
        [
            draws.loc[draws[".chain"] == chain]
            .sort_values(".iteration")[parameter_cols]
            .to_numpy()
            for chain in chains
        ],
        axis=1,
    )

    sampler_diagnostics = {
        name: np.stack(
            [
                diagnostics.loc[diagnostics[".chain"] == chain]
                .sort_values(".iteration")[name]
                .to_numpy()
                for chain in chains
            ],
            axis=1,
        )
        for name in diagnostics
        if not name.startswith(".")
    }

    return {
        "samples": samples,  # (draw, chain, dimension)
        "parameter_names": parameter_cols,
        "diagnostics": sampler_diagnostics,
        "metadata": metadata,
    }

