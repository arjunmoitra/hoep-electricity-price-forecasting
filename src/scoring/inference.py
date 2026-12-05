"""
Pure pandas/numpy helpers for scoring (Phase 4): building the single most
recent feature row (Random Forest) or feature window (GRU) that an "ahead of
time" hourly forecast needs, from plain price/demand rows. No Spark, no
MLflow, no torch -- same separation-of-concerns reasoning as
src/features/engineering.py, so the part most likely to hide an off-by-one
or leakage bug is covered by plain pytest.

The core honesty rule for hourly scoring (src/scoring/score_job.py; see
PLAN.md Phase 4 section): a forecast made for hour H+horizon must only ever
use data from hour H and earlier. Every function here returns the ORIGIN
timestamp (the most recent hour we have real data for) paired with the
feature(s) built from it, so the caller can compute the target hour
(origin + horizon) without guessing which hour the features actually
describe.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from src.features.engineering import (
    add_demand_lag_features,
    build_feature_frame,
    build_hourly_frame,
    feature_columns,
)

GRU_FEATURE_COLS = ["ontario_zonal_price", "market_demand_lag_1", "ontario_demand_lag_1"]


def latest_rf_features(
    price_rows: list[dict], demand_rows: list[dict], horizon: int
) -> tuple[dt.datetime, pd.DataFrame] | None:
    """The most recent forecast-origin row with every Random Forest feature
    present (no lag/rolling/demand-lag burn-in NaNs), as a one-row DataFrame
    in the exact column order train_random_forest trained on. Returns None
    if there is no such row yet (not enough history), rather than guessing.

    Unlike src/features/engineering.make_direct_dataset, this does NOT drop
    rows for a missing *target* -- the whole point of scoring is that the
    target (the actual price `horizon` hours after the origin) does not
    exist yet. Dropping on the feature columns only is deliberate.
    """
    cols = feature_columns(horizon)
    df = build_feature_frame(price_rows, demand_rows, horizon)
    valid = df.dropna(subset=cols)
    if valid.empty:
        return None
    last = valid.iloc[[-1]]
    return last["ts"].iloc[0].to_pydatetime(), last[cols].reset_index(drop=True)


def latest_gru_window(
    price_rows: list[dict], demand_rows: list[dict], seq_length: int = 168
) -> tuple[dt.datetime, np.ndarray] | None:
    """The most recent `seq_length` hours of [price, demand_lag_1,
    ontario_demand_lag_1], raw (unscaled -- scaling is the caller's job,
    using the specific champion run's own fitted scaler), ending at the most
    recent hour with every one of those three values present. Returns None
    if fewer than `seq_length` such hours exist yet.

    This mirrors src/training/sequences.create_sequences's windowing (a
    window of seq_length rows ending right before the target), not
    create_sequences_with_context -- there is no split boundary at scoring
    time, just one continuous history ending "now".
    """
    hourly = build_hourly_frame(price_rows, demand_rows)
    hourly = add_demand_lag_features(hourly)
    valid = hourly.dropna(subset=GRU_FEATURE_COLS)
    if len(valid) < seq_length:
        return None
    window = valid.iloc[-seq_length:]
    origin_ts = window["ts"].iloc[-1].to_pydatetime()
    return origin_ts, window[GRU_FEATURE_COLS].to_numpy(dtype=np.float32)


def target_delivery(origin_ts: dt.datetime, horizon: int) -> tuple[dt.date, int]:
    """Inverse of src/features/engineering.delivery_timestamp: given a
    forecast-origin timestamp and a horizon in hours, return the (delivery_date,
    delivery_hour) of the target hour in IESO's 1-24 hour-ending convention,
    so forecasts land in the same (date, hour) shape as the price tables
    they'll eventually be compared against. tests/test_scoring.py proves this
    is a genuine round trip against delivery_timestamp for every hour 1-24.
    """
    target_ts = origin_ts + dt.timedelta(hours=horizon)
    return target_ts.date(), target_ts.hour + 1
