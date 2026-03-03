from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler


def select_features(df: pd.DataFrame, cfg: dict) -> list[str]:
    cols = list(cfg["features"].get("columns", []) or [])
    exclude = set(cfg["features"].get("exclude_columns", []) or [])
    selected = [c for c in cols if c in df.columns and c not in exclude]
    if not selected:
        raise ValueError("No features selected. Check config.features.columns.")
    return selected


def winsorize_series(s: pd.Series, lower_q: float, upper_q: float) -> pd.Series:
    lo = s.quantile(lower_q)
    hi = s.quantile(upper_q)
    return s.clip(lower=lo, upper=hi)


def _apply_transforms(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """
    Applies transforms defined in cfg.transforms.rules, creating new columns.
    Returns updated df and a mapping: raw_col -> transformed_col (for swap-in).
    """
    tcfg = cfg.get("transforms", {}) or {}
    rules = tcfg.get("rules", []) or []

    raw_to_transformed: dict[str, str] = {}

    for rule in rules:
        t_type = (rule.get("type") or "").strip().lower()
        source = rule.get("source")
        name = rule.get("name")

        if not source or not name:
            raise ValueError(f"Transform rule missing 'source' or 'name': {rule}")

        if source not in df.columns:
            raise ValueError(f"Transform source column '{source}' not found in dataframe.")

        # Coerce source to numeric where relevant
        s = pd.to_numeric(df[source], errors="coerce")

        if t_type == "log1p":
            # log1p requires non-negative; clamp negatives to 0 (or raise if you prefer)
            s_clamped = s.clip(lower=0)
            df[name] = np.log1p(s_clamped)

        elif t_type == "signed_log1p":
            df[name] = np.sign(s) * np.log1p(np.abs(s))

        elif t_type == "sqrt":
            s_clamped = s.clip(lower=0)
            df[name] = np.sqrt(s_clamped)

        else:
            raise ValueError(f"Unknown transform type '{t_type}' in rule: {rule}")

        raw_to_transformed[source] = name

    return df, raw_to_transformed


def build_feature_matrix(df: pd.DataFrame, cfg: dict):
    id_col = cfg["data"]["id_col"]

    # Apply transforms early so feature selection can swap names
    df_work = df.copy()
    df_work, raw_to_transformed = _apply_transforms(df_work, cfg)

    feature_cols_raw = select_features(df_work, cfg)

    # Swap raw -> transformed if configured
    replace = bool(cfg.get("transforms", {}).get("replace_raw_with_transformed", False))
    if replace:
        feature_cols = [raw_to_transformed.get(c, c) for c in feature_cols_raw]
    else:
        feature_cols = feature_cols_raw

    # keep only what we need
    df_used = df_work[[id_col] + feature_cols].copy()

    # optional winsorization
    win_cfg = cfg.get("preprocess", {}).get("winsorize", {}) or {}
    if win_cfg.get("enabled", False):
        for c in feature_cols:
            if pd.api.types.is_numeric_dtype(df_used[c]):
                df_used[c] = winsorize_series(df_used[c], win_cfg["lower_q"], win_cfg["upper_q"])

    # coerce numeric features
    X_raw = df_used[feature_cols].apply(pd.to_numeric, errors="coerce")

    # impute
    imp_cfg = cfg["preprocess"]["impute"]
    imputer = SimpleImputer(strategy=imp_cfg["strategy"], fill_value=imp_cfg.get("constant_value", 0))
    X_imp = imputer.fit_transform(X_raw)

    # scale
    method = cfg["preprocess"]["scale"]["method"]
    if method == "standard":
        scaler = StandardScaler()
        X = scaler.fit_transform(X_imp)
    elif method == "robust":
        scaler = RobustScaler()
        X = scaler.fit_transform(X_imp)
    elif method == "minmax":
        scaler = MinMaxScaler()
        X = scaler.fit_transform(X_imp)
    elif method == "none":
        scaler = None
        X = X_imp
    else:
        raise ValueError(f"Unknown scale method: {method}")

    prep_artifact = {
        "features_raw_requested": feature_cols_raw,
        "features_used": feature_cols,
        "raw_to_transformed": raw_to_transformed,
        "imputer": {"strategy": imp_cfg["strategy"], "fill_value": imp_cfg.get("constant_value", 0)},
        "scaler": {"method": method},
        "winsorize": win_cfg,
        "transforms": cfg.get("transforms", {}),
    }

    return X, feature_cols, prep_artifact, df_used