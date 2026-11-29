"""
Builds the per-horizon train/val/test supervised dataset for the ML models
(Random Forest), from plain price/demand rows. No Spark, no MLflow -- the job
entrypoint reads the silver tables with Spark, converts to row dicts once,
and everything from here down is plain pandas so it is unit testable.

Mirrors the original project's `make_direct_dataset` + chronological split,
with the differences noted in src/features/engineering.py (no generation
features, demand lagged by 1h) and src/features/splits.py (fraction-based
split instead of fixed calendar dates, since the live series is much
shorter).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.features.engineering import build_feature_frame, make_direct_dataset
from src.features.splits import chronological_split


@dataclass
class HorizonDataset:
    horizon: int
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    ts_test: pd.Series


def build_horizon_dataset(
    price_rows: list[dict],
    demand_rows: list[dict],
    horizon: int,
    *,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> HorizonDataset:
    df = build_feature_frame(price_rows, demand_rows, horizon)
    X, y, ts = make_direct_dataset(df, horizon)

    train_idx, val_idx, test_idx = chronological_split(ts, val_frac=val_frac, test_frac=test_frac)

    return HorizonDataset(
        horizon=horizon,
        X_train=X.loc[train_idx].reset_index(drop=True),
        y_train=y.loc[train_idx].reset_index(drop=True),
        X_val=X.loc[val_idx].reset_index(drop=True),
        y_val=y.loc[val_idx].reset_index(drop=True),
        X_test=X.loc[test_idx].reset_index(drop=True),
        y_test=y.loc[test_idx].reset_index(drop=True),
        ts_test=ts.loc[test_idx].reset_index(drop=True),
    )
