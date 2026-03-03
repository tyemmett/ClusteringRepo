from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np

from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score


def run_dbscan_grid(X, cfg: dict, models_dir: Path) -> list[dict]:
    results: list[dict] = []

    for eps in cfg["eps_values"]:
        for ms in cfg["min_samples_values"]:
            model = DBSCAN(eps=float(eps), min_samples=int(ms), metric=cfg.get("metric", "euclidean"))
            labels = model.fit_predict(X)

            n_noise = int(np.sum(labels == -1))
            clusters = set(labels) - {-1}
            n_clusters = int(len(clusters))

            sil = None
            if n_clusters >= 2:
                mask = labels != -1
                sil = float(silhouette_score(X[mask], labels[mask]))

            run_name = f"dbscan_eps{str(eps).replace('.','p')}_ms{ms}"
            joblib.dump(model, models_dir / f"{run_name}.joblib")

            results.append(
                {
                    "algo": "dbscan",
                    "run_name": run_name,
                    "params": {"eps": float(eps), "min_samples": int(ms)},
                    "silhouette": sil,
                    "n_clusters": n_clusters,
                    "n_noise": n_noise,
                    "labels": labels,
                }
            )

    return results