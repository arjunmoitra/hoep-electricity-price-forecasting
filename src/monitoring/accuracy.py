"""
Pure-Python/pandas logic for rolling forecast-accuracy monitoring.

No Spark/MLflow dependency, so it is covered by plain pytest -- same
separation as src/features/engineering.py and src/scoring/inference.py. The
part worth unit-testing here is the join between a forecast and the actual
price it should eventually be judged against: get that wrong (e.g. compare a
forecast to the wrong delivery hour, or include a forecast whose actual
hasn't arrived yet) and every number this system reports about its own
accuracy is wrong, silently.

gold.forecasts rows: horizon, origin_ts, target_date, target_hour,
predicted_price, model_type, registered_name, model_version, scored_at
(see src/scoring/score_job.py).

silver.ontario_zonal_price_hourly rows: delivery_date, delivery_hour,
ontario_zonal_price (see src/ingestion/parsers.py).
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

ACTUAL_PRICE_COL = "ontario_zonal_price"


def join_forecasts_to_actuals(
    forecast_rows: list[dict], actual_rows: list[dict]
) -> pd.DataFrame:
    """Match each forecast to the actual price for its target
    (delivery_date, delivery_hour), dropping any forecast whose actual has
    not landed yet.

    This is deliberately an inner join, not a left join: an unmatched
    forecast is not evidence the forecast was wrong, or right -- it is just
    not evaluable yet, because the hour it predicts has not settled (or, for
    a gap in the price feed, may never settle). Scoring an unmatched forecast
    as anything but "not yet known" would quietly corrupt every RMSE this
    module reports.
    """
    if not forecast_rows or not actual_rows:
        return pd.DataFrame(
            columns=["horizon", "target_date", "target_hour", "predicted_price", "actual_price", "error"]
        )
    forecasts = pd.DataFrame(forecast_rows)
    actuals = pd.DataFrame(actual_rows)[["delivery_date", "delivery_hour", ACTUAL_PRICE_COL]].rename(
        columns={
            "delivery_date": "target_date",
            "delivery_hour": "target_hour",
            ACTUAL_PRICE_COL: "actual_price",
        }
    )
    joined = forecasts.merge(actuals, on=["target_date", "target_hour"], how="inner")
    joined["error"] = joined["predicted_price"] - joined["actual_price"]
    return joined[["horizon", "target_date", "target_hour", "predicted_price", "actual_price", "error"]]


def rolling_rmse(
    joined: pd.DataFrame, as_of: dt.date, window_days: int
) -> dict[int, dict]:
    """Per-horizon RMSE/MAE over forecasts whose target_date falls in
    [as_of - window_days, as_of], inclusive on both ends.

    A horizon with zero matched observations in the window is left out of
    the result entirely, not zero-filled -- "no data yet" and "perfect
    forecasts" must never look the same on a monitoring dashboard. This is
    the expected outcome today, since gold.forecasts is empty until a
    horizon has a promoted champion (Phase 4 section 11.4/11.5).
    """
    if joined.empty:
        return {}
    window_start = as_of - dt.timedelta(days=window_days)
    in_window = joined[
        (joined["target_date"] >= window_start) & (joined["target_date"] <= as_of)
    ]
    results: dict[int, dict] = {}
    for horizon, group in in_window.groupby("horizon"):
        n = len(group)
        if n == 0:
            continue
        errors = group["error"].to_numpy(dtype=np.float64)
        rmse = float(np.sqrt(np.mean(errors**2)))
        mae = float(np.mean(np.abs(errors)))
        results[int(horizon)] = {"rmse": rmse, "mae": mae, "n_obs": n}
    return results
