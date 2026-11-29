"""
Chronological train/val/test split for the live system.

The original project used fixed calendar dates (train <= Dec 2024, val
Jan-Mar 2025, test Apr 2025) because it had two full years of HOEP history to
work with. The live Ontario Zonal Price series only exists from when our own
ingestion started (see PLAN.md section 2), so fixed dates don't apply -- we
split by a fraction of the available history instead, always chronological
(never shuffled), so test is always strictly the most recent slice and never
overlaps train or val in time.
"""
from __future__ import annotations

import pandas as pd


def chronological_split(
    ts: pd.Series, val_frac: float = 0.15, test_frac: float = 0.15
) -> tuple[pd.Index, pd.Index, pd.Index]:
    """Split a time-ordered index into (train_idx, val_idx, test_idx) by
    position, not by calendar date. `ts` must already be sorted ascending --
    this function does not sort it, so an unsorted input would silently
    produce a non-chronological split.
    """
    if not ts.is_monotonic_increasing:
        raise ValueError("ts must be sorted ascending before splitting")
    if val_frac + test_frac >= 1.0:
        raise ValueError("val_frac + test_frac must be < 1.0")

    n = len(ts)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(
            f"not enough rows ({n}) to split with val_frac={val_frac}, test_frac={test_frac}"
        )

    idx = ts.index
    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]
    return train_idx, val_idx, test_idx
