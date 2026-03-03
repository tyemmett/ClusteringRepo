from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import yaml

from src.io_utils import load_data, ensure_dirs, write_csv
from src.preprocess import build_feature_matrix
from src.cluster_kmeans import run_kmeans_grid
from src.cluster_dbscan import run_dbscan_grid
from src.evaluate import summarize_results
from src.profiling import profile_clusters


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def main():
    cfg = load_config("clustering/config/clustering_config.yaml")

    out_base = Path(cfg["output"]["base_dir"]) / f"{cfg['project']['name']}_{timestamp()}"
    dirs = {
        "tables": out_base / "tables",
        "models": out_base / "models",
        "logs": out_base / "logs",
    }
    ensure_dirs(list(dirs.values()))

    # Load data
    df = load_data(cfg["data"]["input_path"], cfg["data"]["file_type"], cfg["data"].get("read_csv"))
    id_col = cfg["data"]["id_col"]

    if cfg["data"].get("id_as_string", False):
        df[id_col] = df[id_col].astype("string")

    # Build matrix
    X, feature_cols, prep_artifact, df_used = build_feature_matrix(df, cfg)

    results = []
    if cfg["algorithms"]["kmeans"]["enabled"]:
        results += run_kmeans_grid(X, cfg["algorithms"]["kmeans"], dirs["models"])

    if cfg["algorithms"]["dbscan"]["enabled"]:
        results += run_dbscan_grid(X, cfg["algorithms"]["dbscan"], dirs["models"])

    # Metrics table
    metrics_df = summarize_results(results)
    write_csv(metrics_df, dirs["tables"] / "clustering_metrics.csv")

    # Save labels + profiles
    for r in results:
        run_name = r["run_name"]
        labels = r["labels"]

        labeled = df_used[[id_col]].copy()
        labeled["cluster"] = labels
        if cfg["output"]["save_labeled_data"]:
            write_csv(labeled, dirs["tables"] / f"{run_name}_labels.csv")

        if cfg["output"]["save_profiles"]:
            prof = profile_clusters(
                df=df_used,
                id_col=id_col,
                labels=labels,
                feature_cols=feature_cols,
                top_n=cfg["output"]["top_n_profile_features"],
            )
            write_csv(prof, dirs["tables"] / f"{run_name}_profile.csv")

    # Manifest for auditability
    manifest = {
        "project": cfg["project"],
        "data": cfg["data"],
        "features_used": feature_cols,
        "preprocess": prep_artifact,
        "runs": [{k: v for k, v in r.items() if k != "labels"} for r in results],
    }
    with open(dirs["logs"] / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Done. Outputs in: {out_base}")


if __name__ == "__main__":
    main()