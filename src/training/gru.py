"""
GRU trainer for one horizon, with MLflow logging. Runs inside the Databricks
training job -- not imported by the pytest suite (needs torch, which plain CI
does not install; see resources/training_job.yml for the job's environment
spec, and src/training/sequences.py for the windowing logic that IS unit
tested without torch).

Ported from notebooks/06_dl_models.ipynb's GRURegressor + train_model.

Two deliberate changes from the original:
1. The "hyperparameter search" there was a grid of exactly one configuration
   (PLAN.md section 6 flagged this as nominal, not real tuning). This version
   searches a small real grid instead -- kept small on purpose, since this
   trains on Databricks Free Edition serverless compute with no dedicated
   GPU and a 5-concurrent-task ceiling.
2. The final model is retrained on train+val before scoring on test (the
   original left this commented out for the DL models, see PLAN.md section
   1.3), so GRU and Random Forest are compared on equal footing.
"""
from __future__ import annotations

import copy
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from src.training.metrics import mae, rmse
from src.training.sequences import create_sequences, create_sequences_with_context

GRU_PARAM_GRID = [
    {"hidden_size": 32, "num_layers": 1, "dropout": 0.2, "learning_rate": 1e-3, "batch_size": 32},
    {"hidden_size": 64, "num_layers": 1, "dropout": 0.2, "learning_rate": 1e-3, "batch_size": 32},
]
SEQ_LENGTH = 168
EPOCHS = 60
PATIENCE = 8


class _SequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class GRURegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32, num_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        effective_dropout = 0.0 if num_layers == 1 else dropout
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        out = self.dropout(out)
        return self.fc(out)


def _train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    running = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
        running += loss.item() * X_batch.size(0)
    return running / len(loader.dataset)


def _eval_loss(model, loader, criterion, device) -> float:
    model.eval()
    running = 0.0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            running += criterion(model(X_batch), y_batch).item() * X_batch.size(0)
    return running / len(loader.dataset)


def _train_model(model, train_loader, val_loader, *, epochs, learning_rate, patience, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0
    for _ in range(epochs):
        _train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = _eval_loss(model, val_loader, criterion, device)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= patience:
            break
    model.load_state_dict(best_state)
    return model, best_val_loss


def _predict(model, loader, device) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for X_batch, _ in loader:
            preds.extend(model(X_batch.to(device)).cpu().numpy().flatten())
    return np.array(preds)


def train_gru(
    price_df,
    horizon: int,
    train_idx,
    val_idx,
    test_idx,
    experiment_path: str,
    seq_length: int = SEQ_LENGTH,
) -> dict:
    """`price_df` is the merged hourly frame from
    src/features/engineering.build_hourly_frame (columns: ts,
    ontario_zonal_price, market_demand, ontario_demand), already restricted
    to rows where demand is known. The GRU's own input is
    [price, demand_lag_1, ontario_demand_lag_1] -- the lag-1 rule from
    src/features/engineering.py applies here too, so the demand columns
    passed in must already be lagged by the caller before this function
    scales and windows them.

    train_idx/val_idx/test_idx are the row-position splits from
    src/features/splits.chronological_split, computed on the same frame.
    """
    device = torch.device("cpu")
    mlflow.set_experiment(experiment_path)

    feature_cols = ["ontario_zonal_price", "market_demand_lag_1", "ontario_demand_lag_1"]
    X_raw = price_df[feature_cols].to_numpy()
    y_raw = price_df["ontario_zonal_price"].to_numpy()

    scaler_X = StandardScaler().fit(X_raw[train_idx])
    scaler_y = StandardScaler().fit(y_raw[train_idx].reshape(-1, 1))

    X_scaled = scaler_X.transform(X_raw)
    y_scaled = scaler_y.transform(y_raw.reshape(-1, 1)).flatten()

    X_train, y_train = X_scaled[train_idx], y_scaled[train_idx]
    X_val, y_val = X_scaled[val_idx], y_scaled[val_idx]
    X_test, y_test = X_scaled[test_idx], y_scaled[test_idx]

    X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length=seq_length, horizon=horizon)
    X_val_seq, y_val_seq = create_sequences_with_context(X_train, X_val, y_val, seq_length=seq_length, horizon=horizon)
    X_test_seq, y_test_seq = create_sequences_with_context(X_val, X_test, y_test, seq_length=seq_length, horizon=horizon)

    if len(X_train_seq) < 10 or len(X_val_seq) < 1 or len(X_test_seq) < 1:
        raise ValueError(
            f"not enough history for a {seq_length}-hour GRU window at horizon {horizon} "
            f"(train seqs={len(X_train_seq)}, val={len(X_val_seq)}, test={len(X_test_seq)}). "
            "This is expected while the live series is still short -- see PLAN.md Phase 2 "
            "short-history caveat. Skip GRU for this horizon until more history accumulates."
        )

    def make_loader(X, y, batch_size, shuffle):
        return DataLoader(_SequenceDataset(X, y), batch_size=batch_size, shuffle=shuffle)

    best_val_rmse = float("inf")
    best_cfg, best_model = None, None
    for cfg in GRU_PARAM_GRID:
        train_loader = make_loader(X_train_seq, y_train_seq, cfg["batch_size"], True)
        val_loader = make_loader(X_val_seq, y_val_seq, cfg["batch_size"], False)
        model = GRURegressor(
            input_size=X_train_seq.shape[2],
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
        ).to(device)
        model, _ = _train_model(
            model, train_loader, val_loader,
            epochs=EPOCHS, learning_rate=cfg["learning_rate"], patience=PATIENCE, device=device,
        )
        val_pred = _predict(model, val_loader, device)
        val_rmse = rmse(y_val_seq, val_pred)
        if val_rmse < best_val_rmse:
            best_val_rmse, best_cfg, best_model = val_rmse, cfg, model

    # Retrain the winning config on train+val before the final test score.
    X_tv = np.concatenate([X_train_seq, X_val_seq], axis=0)
    y_tv = np.concatenate([y_train_seq, y_val_seq], axis=0)
    split_idx = int(len(X_tv) * 0.9)

    with mlflow.start_run(run_name=f"gru_h{horizon}") as run:
        final_model = GRURegressor(
            input_size=X_train_seq.shape[2],
            hidden_size=best_cfg["hidden_size"],
            num_layers=best_cfg["num_layers"],
            dropout=best_cfg["dropout"],
        ).to(device)
        final_train_loader = make_loader(X_tv[:split_idx], y_tv[:split_idx], best_cfg["batch_size"], True)
        final_val_loader = make_loader(X_tv[split_idx:], y_tv[split_idx:], best_cfg["batch_size"], False)
        final_model, _ = _train_model(
            final_model, final_train_loader, final_val_loader,
            epochs=EPOCHS, learning_rate=best_cfg["learning_rate"], patience=PATIENCE, device=device,
        )

        test_loader = make_loader(X_test_seq, y_test_seq, best_cfg["batch_size"], False)
        test_pred_scaled = _predict(final_model, test_loader, device)
        test_pred = scaler_y.inverse_transform(test_pred_scaled.reshape(-1, 1)).flatten()
        y_test_orig = scaler_y.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()

        test_rmse = rmse(y_test_orig, test_pred)
        test_mae = mae(y_test_orig, test_pred)

        mlflow.log_param("horizon", horizon)
        mlflow.log_param("model_type", "gru")
        mlflow.log_params(best_cfg)
        mlflow.log_param("seq_length", seq_length)
        mlflow.log_param("train_val_sequences", len(X_tv))
        mlflow.log_param("test_sequences", len(X_test_seq))
        # ISO strings so the Phase 3 promotion job can compute the
        # predispatch benchmark over the exact same evaluation window (same
        # mechanism as random_forest.py's test_window_start/end). test_idx
        # indexes forecast-ORIGIN hours, not target hours, but that's a fine
        # approximation of the window's span for selecting which days to
        # benchmark over -- not something that needs hour-level precision.
        ts_test = price_df["ts"].iloc[test_idx]
        if len(ts_test):
            mlflow.log_param("test_window_start", ts_test.min().isoformat())
            mlflow.log_param("test_window_end", ts_test.max().isoformat())
        mlflow.log_metric("val_rmse", best_val_rmse)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("test_mae", test_mae)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(y_test_orig, label="Actual", linewidth=1.5)
        ax.plot(test_pred, label="Forecast", alpha=0.8)
        ax.set_title(f"GRU, horizon {horizon} -- forecast vs actual (test)")
        ax.set_xlabel("Test sequence index")
        ax.set_ylabel("Ontario Zonal Price")
        ax.legend()
        ax.grid(True)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        mlflow.log_image(plt.imread(buf), "forecast_vs_actual.png")

        # Found live (PLAN.md Phase 3 section): mlflow.pytorch.log_model with
        # no signature registered fine as a run artifact, but promote_models
        # then fails to register it to Unity Catalog with "Model passed for
        # registration did not contain any signature metadata" -- UC requires
        # every registered model to carry a signature (input and output type
        # spec), the same requirement random_forest.py already satisfies via
        # infer_signature. Fixed the same way here: run the trained model on
        # a small sample of real input to get a real output, and pass both to
        # mlflow.models.infer_signature so the logged model carries a proper
        # signature, plus input_example so later loaders get example input
        # for free.
        final_model.eval()
        example_input = X_test_seq[:5].astype(np.float32)
        with torch.no_grad():
            example_output = final_model(torch.tensor(example_input).to(device)).cpu().numpy()
        signature = mlflow.models.infer_signature(example_input, example_output)

        # Newer MLflow defaults torch models to 'pt2' (traced-graph) format,
        # which needs a representative input_example to trace through. Our
        # GRU is a plain stateful nn.Module, not something we need graph
        # tracing for, so the classic pickle format is the simpler and more
        # robust choice here.
        mlflow.pytorch.log_model(
            final_model,
            artifact_path="model",
            serialization_format="pickle",
            signature=signature,
            input_example=example_input,
        )

        # Found while building Phase 4 (scoring): scaler_X/scaler_y were fit
        # here and returned in this function's dict, but never persisted
        # anywhere -- that dict dies with the training job's Python process.
        # Unlike Random Forest, the GRU cannot be scored correctly without
        # these exact fitted scalers (its raw [price, demand_lag_1,
        # ontario_demand_lag_1] input is meaningless to the network unscaled,
        # and a freshly-refit scaler at scoring time would not match what
        # the model was actually trained on). Logging them as sklearn-flavor
        # run artifacts, alongside the model, so src/scoring/score_job.py can
        # load the exact scalers this specific run used.
        mlflow.sklearn.log_model(scaler_X, artifact_path="scaler_X")
        mlflow.sklearn.log_model(scaler_y, artifact_path="scaler_y")

        return {
            "run_id": run.info.run_id,
            "model": final_model,
            "scaler_X": scaler_X,
            "scaler_y": scaler_y,
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "best_params": best_cfg,
        }
