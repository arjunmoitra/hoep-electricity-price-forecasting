"""
Pure-Python/pandas feature engineering for the Ontario Zonal Price forecasters.

This module takes plain Python rows (as returned by src/ingestion/parsers.py,
or read back out of the silver Delta tables as a list of dicts/pandas rows)
and has no Spark dependency, so it is covered by plain pytest and can be
imported unchanged by the Databricks training job.

Ported from the original project's `notebooks/03_feature_engineering.ipynb`,
with two deliberate changes made for the live system (see PLAN.md, Phase 2
section, for the full reasoning):

1. Generation-by-fuel-type exogenous features (nuclear, gas, hydro, wind,
   solar, biofuel) are dropped entirely. Phase 1 ingestion only built bronze
   and silver tables for price and demand -- there is no generation feed in
   this system, so these features are not silently assumed to exist. Adding
   a generation report is future work, not part of this phase.

2. Demand is used lagged by at least one hour, never same-hour. The original
   offline project used demand as a same-hour "actual" because its source
   CSVs already held finalized historical values after the fact. A live job
   forecasting hour H right after hour H's price settles cannot assume hour
   H's own demand number has been published yet -- IESO's demand file has no
   per-row publish timestamp to check, so rather than guess, we remove the
   risk by construction: only demand from strictly before the forecast
   origin is ever used as a feature. tests/test_leakage.py proves this holds.

Calendar features are still computed for the TARGET hour (forecast origin +
horizon), not the forecast-origin hour -- this is not leakage, since a
calendar date/hour for a future point in time is known in advance, exactly as
in the original project.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

PRICE_COL = "ontario_zonal_price"
EXOG_FEATURES = ["market_demand_lag_1", "ontario_demand_lag_1"]


def delivery_timestamp(delivery_date: dt.date, delivery_hour: int) -> dt.datetime:
    """IESO hour-ending convention: delivery_hour runs 1-24, where hour H
    covers the interval [H-1:00, H:00) of `delivery_date`. We timestamp each
    row at the START of its delivery hour, so hour 1 -> 00:00, hour 24 ->
    23:00 of the same date (not midnight of the next day).
    """
    if not 1 <= delivery_hour <= 24:
        raise ValueError(f"delivery_hour must be 1-24, got {delivery_hour}")
    return dt.datetime.combine(delivery_date, dt.time()) + dt.timedelta(hours=delivery_hour - 1)


def build_hourly_frame(price_rows: list[dict], demand_rows: list[dict]) -> pd.DataFrame:
    """Left-join demand onto price by delivery timestamp, sorted and
    deduplicated. Hours with no matching demand row get NaN demand (handled
    by dropna downstream, not filled in) -- we never invent a demand value.
    Gaps in the price series itself are a data-quality concern handled in
    src/silver/quality.py, not here; this function does not reindex to a
    continuous hourly range.
    """
    price_df = pd.DataFrame(price_rows).copy()
    price_df["ts"] = [
        delivery_timestamp(r["delivery_date"], r["delivery_hour"]) for r in price_rows
    ]

    if demand_rows:
        demand_df = pd.DataFrame(demand_rows).copy()
        demand_df["ts"] = [
            delivery_timestamp(r["delivery_date"], r["delivery_hour"]) for r in demand_rows
        ]
        demand_df = demand_df[["ts", "market_demand", "ontario_demand"]]
    else:
        demand_df = pd.DataFrame(columns=["ts", "market_demand", "ontario_demand"])

    df = price_df[["ts", "delivery_date", "delivery_hour", PRICE_COL]].merge(
        demand_df, on="ts", how="left"
    )
    df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["lag_1"] = df[PRICE_COL]
    df["lag_2"] = df[PRICE_COL].shift(1)
    df["lag_3"] = df[PRICE_COL].shift(2)
    df["lag_24"] = df[PRICE_COL].shift(23)
    df["lag_168"] = df[PRICE_COL].shift(167)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rolling_mean_24"] = df[PRICE_COL].rolling(24).mean()
    df["rolling_std_24"] = df[PRICE_COL].rolling(24).std()
    df["rolling_mean_168"] = df[PRICE_COL].rolling(168).mean()
    return df


def add_demand_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Demand lagged by one hour -- see module docstring. A same-hour
    ("lag_0") demand column is deliberately never created anywhere in this
    module.
    """
    df = df.copy()
    df["market_demand_lag_1"] = df["market_demand"].shift(1)
    df["ontario_demand_lag_1"] = df["ontario_demand"].shift(1)
    return df


def add_calendar_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    df = df.copy()
    target_ts = df["ts"] + pd.to_timedelta(horizon, unit="h")
    df[f"hour_t_plus_{horizon}"] = target_ts.dt.hour
    df[f"day_of_week_t_plus_{horizon}"] = target_ts.dt.dayofweek
    df[f"is_weekend_t_plus_{horizon}"] = (target_ts.dt.dayofweek >= 5).astype(int)
    df[f"month_t_plus_{horizon}"] = target_ts.dt.month
    return df


def feature_columns(horizon: int) -> list[str]:
    return [
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_24",
        "lag_168",
        "rolling_mean_24",
        "rolling_std_24",
        "rolling_mean_168",
        f"hour_t_plus_{horizon}",
        f"day_of_week_t_plus_{horizon}",
        f"is_weekend_t_plus_{horizon}",
        f"month_t_plus_{horizon}",
    ] + EXOG_FEATURES


def build_feature_frame(price_rows: list[dict], demand_rows: list[dict], horizon: int) -> pd.DataFrame:
    """Full pipeline: merge -> lags -> rolling stats -> demand lag -> calendar
    features for the given horizon. Returns one row per forecast-origin hour,
    still including the burn-in rows with NaN features (callers that need a
    clean supervised dataset should use make_direct_dataset below).
    """
    df = build_hourly_frame(price_rows, demand_rows)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_demand_lag_features(df)
    df = add_calendar_features(df, horizon)
    return df


def make_direct_dataset(df: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Direct multi-horizon supervised dataset: X at forecast-origin time t,
    target = price at t + horizon. Rows with any NaN feature or target
    (lag/rolling burn-in at the start, or no target yet at the end) are
    dropped -- no forward/backward filling anywhere in this path.

    Returns (X, y, origin_ts) with matching, reset indices.
    """
    cols = feature_columns(horizon)
    work = df.copy()
    work["target"] = work[PRICE_COL].shift(-horizon)
    work = work.dropna(subset=cols + ["target"]).reset_index(drop=True)
    return work[cols], work["target"], work["ts"]
