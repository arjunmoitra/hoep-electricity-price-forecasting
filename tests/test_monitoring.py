"""
Tests for src/monitoring/accuracy.py (Phase 5). Sentinel data throughout:
actual prices are a simple known sequence and each forecast's error is set to
an exact known value, so RMSE/MAE can be checked by exact arithmetic, not by
inference.
"""
import datetime as dt

import math

from src.monitoring.accuracy import join_forecasts_to_actuals, rolling_rmse

DAY0 = dt.date(2026, 8, 1)


def _actual_rows(n_days: int):
    rows = []
    for d in range(n_days):
        delivery_date = DAY0 + dt.timedelta(days=d)
        for hour in range(1, 25):
            rows.append(
                {
                    "delivery_date": delivery_date,
                    "delivery_hour": hour,
                    "ontario_zonal_price": 50.0,  # flat actual price everywhere
                }
            )
    return rows


def _forecast_row(horizon, target_date, target_hour, predicted_price):
    return {
        "horizon": horizon,
        "origin_ts": dt.datetime.combine(target_date, dt.time()),
        "target_date": target_date,
        "target_hour": target_hour,
        "predicted_price": predicted_price,
    }


def test_join_matches_forecast_to_correct_actual_hour():
    actuals = _actual_rows(n_days=2)
    # actual at (DAY0, hour=5) is 50.0 (flat); predict 60.0 -> error +10.
    forecasts = [_forecast_row(horizon=1, target_date=DAY0, target_hour=5, predicted_price=60.0)]

    joined = join_forecasts_to_actuals(forecasts, actuals)

    assert len(joined) == 1
    row = joined.iloc[0]
    assert row["actual_price"] == 50.0
    assert row["error"] == 10.0


def test_join_drops_forecasts_with_no_matured_actual():
    actuals = _actual_rows(n_days=1)  # only DAY0 has actuals
    future_date = DAY0 + dt.timedelta(days=5)
    forecasts = [
        _forecast_row(horizon=1, target_date=DAY0, target_hour=1, predicted_price=55.0),
        _forecast_row(horizon=1, target_date=future_date, target_hour=1, predicted_price=999.0),
    ]

    joined = join_forecasts_to_actuals(forecasts, actuals)

    # Only the matured one survives -- the far-future forecast must not be
    # scored as if it were wrong (or right); it simply isn't evaluable yet.
    assert len(joined) == 1
    assert joined.iloc[0]["target_date"] == DAY0


def test_join_empty_inputs_returns_empty_frame_not_error():
    assert join_forecasts_to_actuals([], []).empty
    assert join_forecasts_to_actuals([_forecast_row(1, DAY0, 1, 50.0)], []).empty
    assert join_forecasts_to_actuals([], _actual_rows(1)).empty


def test_rolling_rmse_matches_exact_arithmetic():
    actuals = _actual_rows(n_days=1)
    # Two forecasts for horizon 1 with errors +3 and -4 -> RMSE = sqrt((9+16)/2) = sqrt(12.5)
    forecasts = [
        _forecast_row(horizon=1, target_date=DAY0, target_hour=1, predicted_price=53.0),
        _forecast_row(horizon=1, target_date=DAY0, target_hour=2, predicted_price=46.0),
    ]
    joined = join_forecasts_to_actuals(forecasts, actuals)

    metrics = rolling_rmse(joined, as_of=DAY0, window_days=30)

    assert set(metrics.keys()) == {1}
    assert math.isclose(metrics[1]["rmse"], math.sqrt(12.5), rel_tol=1e-9)
    assert math.isclose(metrics[1]["mae"], 3.5, rel_tol=1e-9)
    assert metrics[1]["n_obs"] == 2


def test_rolling_rmse_separates_horizons():
    actuals = _actual_rows(n_days=1)
    forecasts = [
        _forecast_row(horizon=1, target_date=DAY0, target_hour=1, predicted_price=55.0),  # error +5
        _forecast_row(horizon=2, target_date=DAY0, target_hour=1, predicted_price=40.0),  # error -10
    ]
    joined = join_forecasts_to_actuals(forecasts, actuals)

    metrics = rolling_rmse(joined, as_of=DAY0, window_days=7)

    assert math.isclose(metrics[1]["rmse"], 5.0, rel_tol=1e-9)
    assert math.isclose(metrics[2]["rmse"], 10.0, rel_tol=1e-9)


def test_rolling_rmse_excludes_dates_outside_window():
    actuals = _actual_rows(n_days=10)
    in_window_date = DAY0 + dt.timedelta(days=9)
    out_of_window_date = DAY0  # 9 days before as_of, outside a 3-day window
    forecasts = [
        _forecast_row(horizon=1, target_date=in_window_date, target_hour=1, predicted_price=55.0),
        _forecast_row(horizon=1, target_date=out_of_window_date, target_hour=1, predicted_price=999.0),
    ]
    joined = join_forecasts_to_actuals(forecasts, actuals)

    metrics = rolling_rmse(joined, as_of=in_window_date, window_days=3)

    # Only the in-window forecast counts -- the stale 999.0 miss must not
    # contaminate a "last 3 days" metric that's meant to reflect recent
    # performance only.
    assert metrics[1]["n_obs"] == 1
    assert math.isclose(metrics[1]["rmse"], 5.0, rel_tol=1e-9)


def test_rolling_rmse_no_data_returns_empty_dict_not_error():
    import pandas as pd

    empty = pd.DataFrame(columns=["horizon", "target_date", "target_hour", "predicted_price", "actual_price", "error"])
    assert rolling_rmse(empty, as_of=DAY0, window_days=7) == {}
