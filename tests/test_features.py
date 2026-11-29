import datetime as dt

import pandas as pd
import pytest

from src.features.engineering import (
    add_calendar_features,
    add_demand_lag_features,
    add_lag_features,
    add_rolling_features,
    build_hourly_frame,
    delivery_timestamp,
    feature_columns,
    make_direct_dataset,
)
from src.features.splits import chronological_split


def _price_rows(n_hours: int, start=dt.date(2026, 8, 1)):
    rows = []
    ts = dt.datetime.combine(start, dt.time())
    for i in range(n_hours):
        hour_ts = ts + dt.timedelta(hours=i)
        delivery_hour = hour_ts.hour + 1  # convert back to 1-24 convention
        rows.append(
            {
                "delivery_date": hour_ts.date(),
                "delivery_hour": delivery_hour,
                "ontario_zonal_price": float(i),  # sentinel: value == hour index
            }
        )
    return rows


def _demand_rows(n_hours: int, start=dt.date(2026, 8, 1)):
    rows = []
    ts = dt.datetime.combine(start, dt.time())
    for i in range(n_hours):
        hour_ts = ts + dt.timedelta(hours=i)
        delivery_hour = hour_ts.hour + 1
        rows.append(
            {
                "delivery_date": hour_ts.date(),
                "delivery_hour": delivery_hour,
                "market_demand": 1000.0 + i,  # sentinel: value == 1000 + hour index
                "ontario_demand": 2000.0 + i,
            }
        )
    return rows


def test_delivery_timestamp_hour_convention():
    d = dt.date(2026, 8, 1)
    assert delivery_timestamp(d, 1) == dt.datetime(2026, 8, 1, 0, 0)
    assert delivery_timestamp(d, 24) == dt.datetime(2026, 8, 1, 23, 0)
    with pytest.raises(ValueError):
        delivery_timestamp(d, 0)
    with pytest.raises(ValueError):
        delivery_timestamp(d, 25)


def test_build_hourly_frame_merges_and_sorts():
    prices = _price_rows(5)
    demand = _demand_rows(5)
    df = build_hourly_frame(prices, demand)
    assert list(df["ontario_zonal_price"]) == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert list(df["market_demand"]) == [1000.0, 1001.0, 1002.0, 1003.0, 1004.0]
    assert df["ts"].is_monotonic_increasing


def test_build_hourly_frame_missing_demand_is_nan_not_filled():
    prices = _price_rows(5)
    demand = _demand_rows(3)  # last 2 hours have no demand row at all
    df = build_hourly_frame(prices, demand)
    assert df["market_demand"].isna().sum() == 2
    assert df["market_demand"].iloc[-1] != df["market_demand"].iloc[-1]  # NaN, not ffilled


def test_lag_features_use_only_past_or_present_price():
    df = build_hourly_frame(_price_rows(10), [])
    df = add_lag_features(df)
    # lag_1 is the current (forecast-origin) hour's own settled price
    assert list(df["lag_1"]) == list(df["ontario_zonal_price"])
    # lag_2 at index i must equal price at i-1, never i or later
    for i in range(1, 10):
        assert df["lag_2"].iloc[i] == df["ontario_zonal_price"].iloc[i - 1]
    assert pd.isna(df["lag_2"].iloc[0])


def test_rolling_features_never_see_future_rows():
    n = 30
    df = build_hourly_frame(_price_rows(n), [])
    df = add_rolling_features(df)
    for i in range(23, n):
        window = df["ontario_zonal_price"].iloc[i - 23 : i + 1]
        assert df["rolling_mean_24"].iloc[i] == pytest.approx(window.mean())
    # before the window is full, it must be NaN, never a partial/leaky value
    assert df["rolling_mean_24"].iloc[:23].isna().all()


def test_demand_lag_1_never_equals_same_hour_demand():
    df = build_hourly_frame(_price_rows(10), _demand_rows(10))
    df = add_demand_lag_features(df)
    # by construction: market_demand_lag_1[i] == market_demand[i-1], never [i]
    for i in range(1, 10):
        assert df["market_demand_lag_1"].iloc[i] == df["market_demand"].iloc[i - 1]
        assert df["market_demand_lag_1"].iloc[i] != df["market_demand"].iloc[i]
    assert pd.isna(df["market_demand_lag_1"].iloc[0])


def test_calendar_features_describe_the_target_hour():
    df = build_hourly_frame(_price_rows(5), [])
    horizon = 2
    df = add_calendar_features(df, horizon)
    origin = df["ts"].iloc[0]
    target = origin + pd.Timedelta(hours=horizon)
    assert df[f"hour_t_plus_{horizon}"].iloc[0] == target.hour
    assert df[f"day_of_week_t_plus_{horizon}"].iloc[0] == target.dayofweek


def test_feature_columns_excludes_generation_features():
    cols = feature_columns(1)
    for banned in ("nuclear", "gas", "hydro", "wind", "solar", "biofuel"):
        assert banned not in cols
    assert "market_demand_lag_1" in cols
    assert "ontario_demand_lag_1" in cols


def test_make_direct_dataset_target_is_strictly_future_price():
    n = 200
    prices = _price_rows(n)
    demand = _demand_rows(n)
    from src.features.engineering import build_feature_frame

    horizon = 3
    df = build_feature_frame(prices, demand, horizon)
    X, y, ts = make_direct_dataset(df, horizon)
    assert len(X) == len(y) == len(ts)
    assert len(X) > 0
    # target[i] must be the price exactly `horizon` hours after ts[i]
    full = build_hourly_frame(prices, demand).set_index("ts")["ontario_zonal_price"]
    for i in range(len(ts)):
        expected = full[ts.iloc[i] + pd.Timedelta(hours=horizon)]
        assert y.iloc[i] == expected
    assert not X.isna().any().any()


def test_chronological_split_is_ordered_and_non_overlapping():
    ts = pd.Series(pd.date_range("2026-08-01", periods=100, freq="h"))
    train_idx, val_idx, test_idx = chronological_split(ts, val_frac=0.2, test_frac=0.2)
    assert list(train_idx) + list(val_idx) + list(test_idx) == list(ts.index)
    assert max(train_idx) < min(val_idx) < max(val_idx) < min(test_idx)


def test_chronological_split_rejects_unsorted_input():
    ts = pd.Series([dt.datetime(2026, 1, 2), dt.datetime(2026, 1, 1)])
    with pytest.raises(ValueError):
        chronological_split(ts)


def test_chronological_split_rejects_too_small_input():
    ts = pd.Series(pd.date_range("2026-08-01", periods=2, freq="h"))
    with pytest.raises(ValueError):
        chronological_split(ts, val_frac=0.4, test_frac=0.4)
