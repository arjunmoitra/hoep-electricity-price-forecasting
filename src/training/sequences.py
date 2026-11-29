"""
Sequence construction for the GRU model, ported from the original project's
`create_sequences` / `create_sequences_with_context`
(notebooks/03_feature_engineering.ipynb). Pure numpy, no torch dependency, so
the windowing logic -- the part most likely to hide an off-by-one leakage bug
-- is covered by plain pytest independent of whether torch is installed.

The GRU's own input matrix is just [price, demand_lag_1, ontario_demand_lag_1]
per hour (scaled), not the full lag/rolling feature set used by the ML
models -- the recurrent model is meant to learn temporal structure itself
rather than be handed pre-computed lags, matching the original project's
design (`feature_cols_dl = ["hoep"] + features_exog`, generation features
dropped here as explained in src/features/engineering.py).
"""
from __future__ import annotations

import numpy as np


def create_sequences(
    X: np.ndarray, y: np.ndarray, seq_length: int = 168, horizon: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Training sequences: window [i : i+seq_length) predicts
    y[i + seq_length + horizon - 1], i.e. `horizon` steps after the window's
    last timestep. No cross-split context needed since the whole window and
    its target live inside the same (training) split.
    """
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_length - horizon + 1):
        X_seq.append(X[i : i + seq_length])
        y_seq.append(y[i + seq_length + horizon - 1])
    return np.array(X_seq), np.array(y_seq)


def create_sequences_with_context(
    X_context: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    seq_length: int = 168,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Validation/test sequences: prepend the last `seq_length` rows of the
    PRECEDING split (e.g. train's tail for val, val's tail for test) as
    context, so the first row of a split doesn't lose its lookback window at
    the split boundary. `X_context` must itself only contain data that
    precedes `X` in time -- the caller is responsible for passing the right
    split's tail, never anything from the current or a later split.
    """
    context = X_context[-seq_length:]
    X_combined = np.concatenate([context, X], axis=0)
    X_seq, y_seq = [], []
    for i in range(len(X) - horizon + 1):
        X_seq.append(X_combined[i : i + seq_length])
        y_seq.append(y[i + horizon - 1])
    return np.array(X_seq), np.array(y_seq)
