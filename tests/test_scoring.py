"""
Tests for src/scoring/inference.py (Phase 4). Same sentinel-series approach
as tests/test_leakage.py (price[i] == i, demand[i] == 10000+i / 20000+i) so
exactly which hour a returned feature/window traces back to can be checked
by exact value, not by inference.
"""
import datetime as dt

from src.scoring.inference import GRU_FEATURE_COLS, latest_gru_window, latest_rf_features, target_delivery
from src.features.engineering import delivery_timestamp, feature_columns

START = dt.date(2026, 8, 1)


def _sentinel_rows(n_hours: int):
    price_rows, demand_rows = [], []
    ts0 = dt.datetime.combine(START, dt.time())
    for i in range(n_hours):
        hour_ts = ts0 + dt.timedelta(hours=i)
        delivery_date = hour_ts.date()
        delivery_hour = hour_ts.hour + 1
        price_rows.append(
            {"delivery_date": delivery_date, "delivery_hour": delivery_hour, "ontario_zonal_price": float(i)}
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


def test_target_delivery_round_trips_against_delivery_timestamp():
    """For every hour 1-24 and a handful of horizons (including ones that
    cross a day boundary, e.g. hour 24 + 1 -> the next day's hour 1),
    target_delivery(origin_ts, horizon) must agree with directly computing
    delivery_timestamp(target_date, target_hour) == origin_ts + horizon
    hours. This is the inverse-function proof the production module's
    docstring promises.
    """
    for delivery_hour in range(1, 25):
        origin_ts = delivery_timestamp(START, delivery_hour)
        for horizon in (0, 1, 2, 3, 24, 25):
            target_date, target_hour = target_delivery(origin_ts, horizon)
            assert delivery_timestamp(target_date, target_hour) == origin_ts + dt.timedelta(hours=horizon)


def test_target_delivery_crosses_day_boundary_correctly():
    # Hour 24 (23:00-24:00 of Aug 1) + 1 hour -> Aug 2, hour-ending 1 (00:00-01:00).
    origin_ts = delivery_timestamp(START, 24)
    target_date, target_hour = target_delivery(origin_ts, 1)
    assert target_date == dt.date(2026, 8, 2)
    assert target_hour == 1


def test_latest_rf_features_uses_the_most_recent_hour_only():
    """The returned origin_ts/feature row must correspond to the LAST hour
    in the input, not some earlier one, and every feature column must be
    present (no NaNs) -- if this is wrong the scoring job would silently
    forecast from stale data every single run.
    """
    n_hours = 300
    price_rows, demand_rows = _sentinel_rows(n_hours)
    horizon = 1
    result = latest_rf_features(price_rows, demand_rows, horizon)
    assert result is not None
    origin_ts, X = result

    expected_origin_ts = delivery_timestamp(START, 1) + dt.timedelta(hours=n_hours - 1)
    assert origin_ts == expected_origin_ts

    cols = feature_columns(horizon)
    assert list(X.columns) == cols
    assert not X.isna().any().any()
    # lag_1 is literally the origin hour's own price; sentinel price[i] == i,
    # and the origin is hour index n_hours - 1.
    assert X["lag_1"].iloc[0] == float(n_hours - 1)


def test_latest_rf_features_returns_none_without_enough_history():
    # rolling_mean_168 alone needs 168 hours of burn-in; 10 hours can never
    # produce a single valid feature row.
    price_rows, demand_rows = _sentinel_rows(10)
    assert latest_rf_features(price_rows, demand_rows, horizon=1) is None


def test_latest_gru_window_shape_and_recency():
    seq_length = 168
    n_hours = 300
    price_rows, demand_rows = _sentinel_rows(n_hours)
    result = latest_gru_window(price_rows, demand_rows, seq_length=seq_length)
    assert result is not None
    origin_ts, X_raw = result

    assert X_raw.shape == (seq_length, len(GRU_FEATURE_COLS))
    expected_origin_ts = delivery_timestamp(START, 1) + dt.timedelta(hours=n_hours - 1)
    assert origin_ts == expected_origin_ts
    # Last row of the window is the origin hour itself: price[i] == i,
    # demand_lag_1 at hour i == demand[i-1] == 10000 + (i - 1).
    assert X_raw[-1, 0] == float(n_hours - 1)
    assert X_raw[-1, 1] == 10000.0 + (n_hours - 2)
    # First row of the window is exactly seq_length hours before the origin.
    assert X_raw[0, 0] == float(n_hours - seq_length)


def test_latest_gru_window_returns_none_without_enough_history():
    price_rows, demand_rows = _sentinel_rows(100)  # fewer than the 168-hour window
    assert latest_gru_window(price_rows, demand_rows, seq_length=168) is None


def test_latest_features_never_see_a_hour_beyond_the_input():
    """Guard against an off-by-one that would let scoring "see into the
    future" relative to the data it was actually given -- origin_ts must
    never exceed the last timestamp present in price_rows.
    """
    n_hours = 300
    price_rows, demand_rows = _sentinel_rows(n_hours)
    last_input_ts = delivery_timestamp(START, 1) + dt.timedelta(hours=n_hours - 1)

    rf_origin_ts, _ = latest_rf_features(price_rows, demand_rows, horizon=1)
    assert rf_origin_ts <= last_input_ts

    gru_origin_ts, _ = latest_gru_window(price_rows, demand_rows, seq_length=168)
    assert gru_origin_ts <= last_input_ts
