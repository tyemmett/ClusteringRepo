from __future__ import annotations

from pathlib import Path
import joblib

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def run_kmeans_grid(X, cfg: dict, models_dir: Path) -> list[dict]:
    results: list[dict] = []

    for k in cfg["k_values"]:
        model = KMeans(
            n_clusters=int(k),
            n_init=int(cfg.get("n_init", 10)),
            max_iter=int(cfg.get("max_iter", 300)),
            random_state=int(cfg.get("random_state", 42)),
        )
        labels = model.fit_predict(X)

        sil = None
        if len(set(labels)) > 1:
            sil = float(silhouette_score(X, labels))

        run_name = f"kmeans_k{k}"
        joblib.dump(model, models_dir / f"{run_name}.joblib")

        results.append(
            {
                "algo": "kmeans",
                "run_name": run_name,
                "params": {"k": int(k)},
                "silhouette": sil,
                "n_clusters": int(len(set(labels))),
                "n_noise": 0,
                "labels": labels,
            }
        )

    return results