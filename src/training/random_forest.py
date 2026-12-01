"""
Random Forest trainer for one horizon, with a real (if small) grid search and
MLflow logging. Runs inside the Databricks training job -- not imported by
the pytest suite, since it needs scikit-learn and mlflow installed, which the
job's serverless environment spec provides (see resources/training_job.yml)
but plain CI does not.

Ported from notebooks/05_ml_models.ipynb's Random Forest section. Unlike the
original notebook, this always retrains on train+val before the final test
score (see PLAN.md section 1.3 -- "inconsistency to fix when porting").
"""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid

from src.training.dataset import HorizonDataset
from src.training.metrics import mae, rmse

RF_PARAM_GRID = {
    "n_estimators": [200, 400],
    "max_depth": [8, 12, None],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", 0.8],
}


def train_random_forest(ds: HorizonDataset, experiment_path: str) -> dict:
    """Grid search on train/val, retrain the winner on train+val, score on
    test, log everything to MLflow. Returns a dict with the fitted model,
    its test RMSE/MAE, and the MLflow run id (needed for UC model
    registration by the caller).
    """
    mlflow.set_experiment(experiment_path)

    best_val_rmse = float("inf")
    best_params = None
    for params in ParameterGrid(RF_PARAM_GRID):
        model = RandomForestRegressor(random_state=42, n_jobs=-1, **params)
        model.fit(ds.X_train, ds.y_train)
        val_pred = model.predict(ds.X_val)
        val_rmse = rmse(ds.y_val, val_pred)
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_params = params

    X_train_val = pd.concat([ds.X_train, ds.X_val], ignore_index=True)
    y_train_val = pd.concat([ds.y_train, ds.y_val], ignore_index=True)

    with mlflow.start_run(run_name=f"random_forest_h{ds.horizon}") as run:
        final_model = RandomForestRegressor(random_state=42, n_jobs=-1, **best_params)
        final_model.fit(X_train_val, y_train_val)

        test_pred = final_model.predict(ds.X_test)
        test_rmse = rmse(ds.y_test, test_pred)
        test_mae = mae(ds.y_test, test_pred)

        mlflow.log_param("horizon", ds.horizon)
        mlflow.log_param("model_type", "random_forest")
        mlflow.log_params(best_params)
        mlflow.log_param("train_val_rows", len(X_train_val))
        mlflow.log_param("test_rows", len(ds.X_test))
        # ISO strings (not a combined human-readable string) so the Phase 3
        # promotion job can parse these back into timestamps and compute the
        # predispatch benchmark over the exact same evaluation window.
        if len(ds.ts_test):
            mlflow.log_param("test_window_start", ds.ts_test.min().isoformat())
            mlflow.log_param("test_window_end", ds.ts_test.max().isoformat())
        mlflow.log_metric("val_rmse", best_val_rmse)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("test_mae", test_mae)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(ds.ts_test, ds.y_test, label="Actual", linewidth=1.5)
        ax.plot(ds.ts_test, test_pred, label="Forecast", alpha=0.8)
        ax.set_title(f"Random Forest, horizon {ds.horizon} -- forecast vs actual (test)")
        ax.set_xlabel("Time")
        ax.set_ylabel("Ontario Zonal Price")
        ax.legend()
        ax.grid(True)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        mlflow.log_image(plt.imread(buf), "forecast_vs_actual.png")

        signature = mlflow.models.infer_signature(ds.X_train, final_model.predict(ds.X_train))
        mlflow.sklearn.log_model(
            final_model,
            artifact_path="model",
            signature=signature,
            input_example=ds.X_train.head(5),
            # Newer MLflow defaults sklearn models to skops serialization,
            # which refuses to load a RandomForest's internal Tree objects
            # without an explicit trust list (a real security feature for
            # models of unknown origin). We trained this model ourselves in
            # this same run, so pickle is the right call here, not a trust
            # override -- it's also the more universally loadable format if
            # this model is ever inspected outside MLflow.
            serialization_format="pickle",
        )

        return {
            "run_id": run.info.run_id,
            "model": final_model,
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "best_params": best_params,
        }
