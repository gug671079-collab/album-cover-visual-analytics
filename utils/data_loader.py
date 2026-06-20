from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_feature_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Feature table not found: {path}")
    return pd.read_csv(path)


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"JSON report not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def genre_feature_summary(
    feature_table: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    return (
        feature_table.groupby("genre", as_index=False)[features]
        .mean()
        .sort_values("genre")
        .reset_index(drop=True)
    )
