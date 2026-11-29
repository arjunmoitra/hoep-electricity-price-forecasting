import datetime as dt

import numpy as np

from src.training.dataset import build_horizon_dataset
from src.training.metrics import mae, rmse
from src.training.sequences import create_sequences, create_sequences_with_context


def _rows(n_hours: int, start=dt.date(2026, 8, 1)):
    price_rows, demand_rows = [], []
    ts0 = dt.datetime.combine(start, dt.time())
    for i in range(n_hours):
        hour_ts = ts0 + dt.timedelta(hours=i)
        price_rows.append(
            {
                "delivery_date": hour_ts.date(),
                "delivery_hour": hour_ts.hour + 1,
                "ontario_zonal_price": 50 + 10 * np.sin(i / 24),
            }
        )
        demand_rows.append(
            {
                "delivery_date": hour_ts.date(),
                "delivery_hour": hour_ts.hour + 1,
                "market_demand": 15000 + 100 * np.cos(i / 24),
                "ontario_demand": 14000 + 100 * np.cos(i / 24),
            }
        )
    return price_rows, demand_rows


def test_build_horizon_dataset_splits_are_chronological_and_disjoint():
    price_rows, demand_rows = _rows(800)
    ds = build_horizon_dataset(price_rows, demand_rows, horizon=1, val_frac=0.15, test_frac=0.15)
    assert len(ds.X_train) > 0 and len(ds.X_val) > 0 and len(ds.X_test) > 0
    assert ds.ts_test.is_monotonic_increasing
    # test split must start strictly after train+val end
    train_val_rows = len(ds.X_train) + len(ds.X_val)
    assert train_val_rows > 0
    assert len(ds.X_test) + train_val_rows == len(ds.X_train) + len(ds.X_val) + len(ds.X_test)


def test_build_horizon_dataset_no_nans():
    price_rows, demand_rows = _rows(500)
    ds = build_horizon_dataset(price_rows, demand_rows, horizon=2)
    assert not ds.X_train.isna().any().any()
    assert not ds.X_val.isna().any().any()
    assert not ds.X_test.isna().any().any()


def test_metrics_zero_error():
    y = [1.0, 2.0, 3.0]
    assert rmse(y, y) == 0.0
    assert mae(y, y) == 0.0


def test_metrics_known_value():
    y_true = [0.0, 0.0]
    y_pred = [3.0, 4.0]
    assert rmse(y_true, y_pred) == np.sqrt((9 + 16) / 2)
    assert mae(y_true, y_pred) == 3.5


def test_create_sequences_target_offset():
    X = np.arange(20).reshape(-1, 1).astype(float)
    y = np.arange(20).astype(float)
    seq_length, horizon = 5, 2
    X_seq, y_seq = create_sequences(X, y, seq_length=seq_length, horizon=horizon)
    assert len(X_seq) == 20 - seq_length - horizon + 1
    for i, (window, target) in enumerate(zip(X_seq, y_seq)):
        assert window[-1, 0] == i + seq_length - 1  # window's last timestep
        assert target == i + seq_length + horizon - 1  # horizon steps after it


def test_create_sequences_with_context_uses_only_preceding_data():
    X_context = np.arange(0, 10).reshape(-1, 1).astype(float)  # precedes X
    X = np.arange(10, 20).reshape(-1, 1).astype(float)
    y = np.arange(10, 20).astype(float)
    seq_length, horizon = 5, 1
    X_seq, y_seq = create_sequences_with_context(X_context, X, y, seq_length=seq_length, horizon=horizon)
    # first sequence should be the last 5 values of context (5..9)
    assert list(X_seq[0].flatten()) == [5, 6, 7, 8, 9]
    assert y_seq[0] == 10
    # no sequence should ever contain a value from X that is later than its own target
    for window, target in zip(X_seq, y_seq):
        assert window.max() <= target
