"""
The leakage test called for in PLAN.md section 1.4.

The original offline project's exogenous features (demand, generation by fuel
type) were taken from historical CSVs where every value was already final, so
"same-hour actual" was a safe feature. A live job forecasting hour H right
after hour H's price settles cannot make that assumption for demand: IESO's
Demand file has no per-row publish timestamp we can check, so rather than
assume same-hour demand is already available, src/features/engineering.py
only ever uses demand from strictly before the forecast-origin hour
(market_demand_lag_1 / ontario_demand_lag_1).

This file is the explicit proof that the contract holds, isolated from the
general feature-correctness tests in test_features.py so it reads on its own
as the leakage check PLAN.md promised. It uses a sentinel series (price[i] ==
i, demand[i] == 10000 + i) so "did this feature see data from the future"
can be checked by exact value, not by inference.
"""
import datetime as dt

import pandas as pd

from src.features.engineering import (
    EXOG_FEATURES,
    build_feature_frame,
    feature_columns,
    make_direct_dataset,
)

N_HOURS = 400
START = dt.date(2026, 8, 1)


def _sentinel_rows():
    """price[i] = i, market_demand[i] = 10000 + i, ontario_demand[i] = 20000 + i,
    one row per hour starting at START, hour-ending convention.
    """
    price_rows, demand_rows = [], []
    ts0 = dt.datetime.combine(START, dt.time())
    for i in range(N_HOURS):
        hour_ts = ts0 + dt.timedelta(hours=i)
        delivery_date = hour_ts.date()
        delivery_hour = hour_ts.hour + 1
        price_rows.append(
            {
                "delivery_date": delivery_date,
                "delivery_hour": delivery_hour,
                "ontario_zonal_price": float(i),
            }
        )
        demand_rows.append(
            {
                "delivery_date": delivery_date,
                "delivery_hour": delivery_hour,
                "market_demand": 10000.0 + i,
                "ontario_demand": 20000.0 + i,
            }
        )
    return price_rows, demand_rows


def test_no_feature_uses_demand_from_the_forecast_origin_hour_or_later():
    """For every row, the demand lag features must trace back to an hour
    index strictly less than the forecast-origin hour's own index -- never
    equal to it (same-hour) and never greater (future).
    """
    price_rows, demand_rows = _sentinel_rows()
    for horizon in (1, 2, 3):
        df = build_feature_frame(price_rows, demand_rows, horizon)
        valid = df.dropna(subset=EXOG_FEATURES)
        assert len(valid) > 0
        origin_hour_index = valid["lag_1"]  # lag_1 == price at origin == origin's own hour index
        for origin_idx, demand_lag_1 in zip(origin_hour_index, valid["market_demand_lag_1"]):
            # demand sentinel at hour k is 10000 + k; origin hour index is
            # the sentinel price value itself (price[i] == i by construction)
            source_hour_index = demand_lag_1 - 10000.0
            assert source_hour_index < origin_idx, (
                f"demand feature drew from hour {source_hour_index}, which is "
                f"not strictly before the forecast-origin hour {origin_idx}"
            )
            assert source_hour_index == origin_idx - 1


def test_no_feature_uses_price_from_after_the_forecast_origin_hour():
    """Every price-derived feature (lags, rolling stats) at forecast-origin
    hour i must be computable from price[0..i] only -- never price[i+1:].
    lag_1 (== price[i] itself) is the one feature allowed to equal the
    origin hour's own value; every other price feature must be strictly
    earlier.
    """
    price_rows, demand_rows = _sentinel_rows()
    for horizon in (1, 2, 3):
        df = build_feature_frame(price_rows, demand_rows, horizon)
        clean = df.dropna(subset=feature_columns(horizon))
        for _, row in clean.iterrows():
            origin_idx = row["lag_1"]  # sentinel: price[i] == i
            assert row["lag_2"] == origin_idx - 1
            assert row["lag_3"] == origin_idx - 2
            assert row["lag_24"] == origin_idx - 23
            assert row["lag_168"] == origin_idx - 167
            # rolling stats are windows ending at the origin hour inclusive --
            # their max possible contributing index is the origin hour itself
            assert row["rolling_mean_24"] <= origin_idx
            assert row["rolling_mean_168"] <= origin_idx


def test_target_is_strictly_after_the_forecast_origin_hour():
    """The supervised target for horizon h at origin hour i must be
    price[i + h], never price[i] or earlier -- i.e. we are never training
    the model to predict something it has already been shown.
    """
    price_rows, demand_rows = _sentinel_rows()
    for horizon in (1, 2, 3):
        df = build_feature_frame(price_rows, demand_rows, horizon)
        X, y, ts = make_direct_dataset(df, horizon)
        for origin_idx, target_value in zip(X["lag_1"], y):
            assert target_value == origin_idx + horizon


def test_dropped_generation_features_are_not_silently_reintroduced():
    """Phase 1 never ingests a generation-by-fuel feed. If someone adds those
    columns back to the feature list without also building that ingestion
    path, this test catches it.
    """
    for horizon in (1, 2, 3):
        cols = feature_columns(horizon)
        for banned in ("nuclear", "gas", "hydro", "wind", "solar", "biofuel"):
            assert banned not in cols
