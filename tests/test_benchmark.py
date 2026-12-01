import datetime as dt

import pandas as pd
import pytest

from src.promotion.benchmark import predispatch_benchmark


def _hour(date, hour):
    return dt.datetime.combine(date, dt.time()) + dt.timedelta(hours=hour - 1)


def test_uses_latest_publication_strictly_before_forecast_origin():
    """Two predispatch publications exist for the same target hour: one
    published well before the forecast origin (should be used) and one
    published AFTER the forecast origin (must be ignored, even though it's
    closer to the target hour and presumably more accurate -- using it would
    give predispatch an unfair look-ahead advantage).
    """
    date = dt.date(2026, 8, 1)
    target_hour = 10
    horizon = 2
    target_ts = _hour(date, target_hour)
    origin_ts = target_ts - dt.timedelta(hours=horizon)

    predispatch_rows = [
        {
            "delivery_date": date,
            "delivery_hour": target_hour,
            "predispatch_ontario_zonal_price": 40.0,  # published well before origin
            "published_at": origin_ts - dt.timedelta(hours=5),
        },
        {
            "delivery_date": date,
            "delivery_hour": target_hour,
            "predispatch_ontario_zonal_price": 999.0,  # published AFTER origin -- must be excluded
            "published_at": origin_ts + dt.timedelta(hours=1),
        },
    ]
    realtime_rows = [{"delivery_date": date, "delivery_hour": target_hour, "ontario_zonal_price": 42.0}]

    result = predispatch_benchmark(
        predispatch_rows, realtime_rows, horizon,
        window_start=target_ts - dt.timedelta(hours=1), window_end=target_ts + dt.timedelta(hours=1),
    )
    assert result.n_matched == 1
    assert result.rmse == pytest.approx(2.0)  # |42 - 40|


def test_picks_latest_among_several_qualifying_publications():
    date = dt.date(2026, 8, 1)
    target_hour = 10
    horizon = 1
    target_ts = _hour(date, target_hour)
    origin_ts = target_ts - dt.timedelta(hours=horizon)

    predispatch_rows = [
        {
            "delivery_date": date, "delivery_hour": target_hour,
            "predispatch_ontario_zonal_price": 10.0,
            "published_at": origin_ts - dt.timedelta(hours=10),
        },
        {
            "delivery_date": date, "delivery_hour": target_hour,
            "predispatch_ontario_zonal_price": 50.0,  # most recent qualifying one -- should win
            "published_at": origin_ts - dt.timedelta(hours=1),
        },
    ]
    realtime_rows = [{"delivery_date": date, "delivery_hour": target_hour, "ontario_zonal_price": 50.0}]

    result = predispatch_benchmark(
        predispatch_rows, realtime_rows, horizon,
        window_start=target_ts - dt.timedelta(hours=1), window_end=target_ts + dt.timedelta(hours=1),
    )
    assert result.rmse == pytest.approx(0.0)


def test_unmatched_hours_are_skipped_not_guessed():
    date = dt.date(2026, 8, 1)
    target_hour = 10
    target_ts = _hour(date, target_hour)
    realtime_rows = [{"delivery_date": date, "delivery_hour": target_hour, "ontario_zonal_price": 50.0}]

    result = predispatch_benchmark(
        [], realtime_rows, horizon=1,
        window_start=target_ts - dt.timedelta(hours=1), window_end=target_ts + dt.timedelta(hours=1),
    )
    assert result.n_matched == 0
    assert result.n_unmatched == 1
    assert result.rmse != result.rmse  # NaN, not a fabricated 0


def test_window_filters_to_target_hours_only():
    date = dt.date(2026, 8, 1)
    horizon = 1
    rows_realtime = [
        {"delivery_date": date, "delivery_hour": h, "ontario_zonal_price": float(h)} for h in range(1, 25)
    ]
    rows_predispatch = [
        {
            "delivery_date": date, "delivery_hour": h,
            "predispatch_ontario_zonal_price": float(h),
            "published_at": _hour(date, h) - dt.timedelta(hours=5),
        }
        for h in range(1, 25)
    ]
    window_start = _hour(date, 5)
    window_end = _hour(date, 10)
    result = predispatch_benchmark(rows_predispatch, rows_realtime, horizon, window_start, window_end)
    # hours 5..9 inclusive = 5 target hours
    assert result.n_matched == 5
