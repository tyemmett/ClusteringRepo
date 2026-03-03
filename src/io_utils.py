from __future__ import annotations

from pathlib import Path
import pandas as pd


def ensure_dirs(paths: list[Path]) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def load_data(path: str, file_type: str, read_csv_cfg: dict | None = None) -> pd.DataFrame:
    file_type = file_type.lower().strip()

    if file_type == "csv":
        read_csv_cfg = read_csv_cfg or {}
        return pd.read_csv(
            path,
            encoding=read_csv_cfg.get("encoding", "utf-8"),
            low_memory=read_csv_cfg.get("low_memory", False),
        )

    raise ValueError(f"Unsupported file_type: {file_type}")


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)