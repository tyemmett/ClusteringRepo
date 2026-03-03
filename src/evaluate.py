from __future__ import annotations
import pandas as pd


def summarize_results(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append(
            {
                "algo": r["algo"],
                "run_name": r["run_name"],
                "n_clusters": r["n_clusters"],
                "n_noise": r["n_noise"],
                "silhouette": r["silhouette"],
                "params": r["params"],
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values(
        by=["silhouette", "n_clusters", "n_noise"],
        ascending=[False, True, True],
        na_position="last",
    )