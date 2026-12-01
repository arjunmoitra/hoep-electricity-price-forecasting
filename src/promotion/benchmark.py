"""
Predispatch benchmark RMSE: the IESO "honest comparison" referenced
throughout PLAN.md. Pure pandas, no Spark/MLflow -- the promotion job reads
`silver.predispatch_asof` and `silver.ontario_zonal_price_hourly` with Spark,
converts to row dicts once, and everything here is plain pandas so it is
unit testable.

The honesty requirement: for a forecast made at origin hour t for target
hour t+h, the predispatch number we compare against must be one that was
actually available before t -- not a later, more-revised predispatch value
published after the fact (which would make predispatch look artificially
good, since it would effectively see information our model couldn't have
had either).

`silver.predispatch_asof` keeps every distinct publication of a given
(delivery_date, delivery_hour), each tagged with `published_at`. As explained
in src/silver/merge_job.py, `published_at` is really "when our hourly
ingestion fetched this file version" -- IESO's predispatch files carry no
finer timestamp than their calendar date, so this is accurate to within
about an hour, not to the minute. That's disclosed here, not hidden.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.engineering import delivery_timestamp


@dataclass
class BenchmarkResult:
    rmse: float
    mae: float
    n_matched: int
    n_unmatched: int


def _to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["ts"] = [delivery_timestamp(r["delivery_date"], r["delivery_hour"]) for r in rows]
    return df


def predispatch_benchmark(
    predispatch_rows: list[dict],
    realtime_rows: list[dict],
    horizon: int,
    window_start: dt.datetime,
    window_end: dt.datetime,
) -> BenchmarkResult:
    """For every target hour in [window_start, window_end), find the
    predispatch value published strictly before that hour's forecast-origin
    time (target_ts - horizon hours) and compare it to the realized price at
    the target hour. Target hours with no qualifying predispatch publication
    are skipped (counted in n_unmatched) rather than filled in or guessed.
    """
    from src.features.engineering import PRICE_COL

    realtime_df = _to_frame(realtime_rows)
    predispatch_df = _to_frame(predispatch_rows)

    if realtime_df.empty:
        return BenchmarkResult(rmse=float("nan"), mae=float("nan"), n_matched=0, n_unmatched=0)

    realtime_by_ts = realtime_df.set_index("ts")[PRICE_COL]
    target_hours = [ts for ts in realtime_by_ts.index if window_start <= ts < window_end]

    if predispatch_df.empty:
        return BenchmarkResult(rmse=float("nan"), mae=float("nan"), n_matched=0, n_unmatched=len(target_hours))

    predispatch_df = predispatch_df.sort_values("published_at")

    matched_actual, matched_forecast = [], []
    n_unmatched = 0
    for target_ts in sorted(target_hours):
        origin_ts = target_ts - pd.Timedelta(hours=horizon)
        candidates = predispatch_df[
            (predispatch_df["ts"] == target_ts) & (predispatch_df["published_at"] < origin_ts)
        ]
        if candidates.empty:
            n_unmatched += 1
            continue
        # Latest qualifying publication -- the most up-to-date predispatch
        # value IESO had actually released before our own forecast origin.
        best = candidates.sort_values("published_at").iloc[-1]
        matched_actual.append(realtime_by_ts.loc[target_ts])
        matched_forecast.append(best["predispatch_ontario_zonal_price"])

    if not matched_actual:
        return BenchmarkResult(rmse=float("nan"), mae=float("nan"), n_matched=0, n_unmatched=n_unmatched)

    actual = np.array(matched_actual, dtype=float)
    forecast = np.array(matched_forecast, dtype=float)
    rmse = float(np.sqrt(np.mean((actual - forecast) ** 2)))
    mae = float(np.mean(np.abs(actual - forecast)))
    return BenchmarkResult(rmse=rmse, mae=mae, n_matched=len(matched_actual), n_unmatched=n_unmatched)
