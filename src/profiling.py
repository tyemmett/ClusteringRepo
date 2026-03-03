from __future__ import annotations

import numpy as np
import pandas as pd


def profile_clusters(
    df: pd.DataFrame,
    id_col: str,
    labels: np.ndarray,
    feature_cols: list[str],
    top_n: int = 20,
) -> pd.DataFrame:
    prof = df[[id_col] + feature_cols].copy()
    prof["cluster"] = labels

    sizes = prof.groupby("cluster")[id_col].count().rename("n").reset_index()

    numeric_feats = [c for c in feature_cols if pd.api.types.is_numeric_dtype(prof[c])]
    means = prof.groupby("cluster")[numeric_feats].mean(numeric_only=True).reset_index()

    out = sizes.merge(means, on="cluster", how="left")

    if len(numeric_feats) > top_n:
        var_rank = prof[numeric_feats].var(numeric_only=True).sort_values(ascending=False)
        keep = ["cluster", "n"] + list(var_rank.head(top_n).index)
        out = out[keep]

    return out.sort_values("n", ascending=False)