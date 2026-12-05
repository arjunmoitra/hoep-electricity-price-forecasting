"""
Databricks job entrypoint: for each horizon, score the current CHAMPION model
(not challenger -- an unpromoted challenger has not earned the right to
produce the forecasts this system stands behind) against the most recent
available data, and append one row per horizon to `<gold_schema>.forecasts`.

Scoring cadence is hourly (PLAN.md Phase 4: chosen over daily batch scoring
specifically to avoid the same-day leakage a daily batch would reintroduce --
see src/features/engineering.py's module docstring for the demand-lag version
of this same leakage concern). Runs as a fourth task in the existing hourly
`hoep_ingestion` job, after all four silver_* tasks complete (see
resources/ingestion_job.yml), so every run scores against data that is at
most a few minutes old.

If a horizon has no champion yet (no promotion has happened for it -- see
src/promotion/decide_promotion), or the champion model is a GRU logged
before src/training/gru.py started persisting its scaler artifacts, that
horizon is skipped for this run with a clear message, not a crash: the other
horizons' forecasts are still worth writing, and a GRU logged pre-fix will
simply be skipped until the next weekly retrain replaces it (or a Random
Forest wins that horizon instead).

Usage (as a Databricks job task):
    python score_job.py <catalog> [silver_schema] [models_schema] [gold_schema]
"""
from __future__ import annotations

import inspect
import pathlib as _pathlib
import sys

# See src/ingestion/bronze_job.py's identical block for why this is here,
# including why __file__ itself isn't safe to read under serverless client
# version 2.
try:
    _this_file = __file__
except NameError:
    _this_file = inspect.currentframe().f_code.co_filename
_REPO_ROOT = _pathlib.Path(_this_file).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import datetime as dt

import mlflow
import numpy as np
import torch
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pyspark.sql import SparkSession

from src.scoring.inference import latest_gru_window, latest_rf_features, target_delivery
from src.silver.merge_job import _merge_into

HORIZONS = (1, 2, 3)
GRU_SEQ_LENGTH = 168

# No explicit schema needed for the eventual spark.createDataFrame inside
# _merge_into, unlike src/promotion/promote_job.py's _PROMOTION_LOG_SCHEMA or
# src/silver/merge_job.py's _QUALITY_LOG_SCHEMA. Those needed one because
# some of their columns are genuinely None in real rows (no champion yet, no
# predispatch match yet), which is exactly what breaks Spark Connect's local
# type inference. Every field on every forecast dict below is always
# populated -- we only ever construct one once a model has actually produced
# a prediction -- so there is nothing for local inference to fail on, same
# as the LATEST_WINS_REPORTS rows merge_job.py already writes this way.
_MERGE_KEYS = ("horizon", "origin_ts")


def _registered_name(catalog: str, models_schema: str, horizon: int) -> str:
    return f"{catalog}.{models_schema}.ontario_zonal_price_h{horizon}"


def _load_rows(spark, catalog: str, silver_schema: str) -> tuple[list[dict], list[dict]]:
    price_df = spark.table(f"{catalog}.{silver_schema}.ontario_zonal_price_hourly")
    demand_df = spark.table(f"{catalog}.{silver_schema}.demand_hourly")
    price_rows = [row.asDict() for row in price_df.collect()]
    demand_rows = [row.asDict() for row in demand_df.collect()]
    return price_rows, demand_rows


def _score_random_forest(run_id: str, price_rows: list[dict], demand_rows: list[dict], horizon: int):
    latest = latest_rf_features(price_rows, demand_rows, horizon)
    if latest is None:
        return None
    origin_ts, X = latest
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    predicted_price = float(model.predict(X)[0])
    return origin_ts, predicted_price


def _score_gru(run_id: str, price_rows: list[dict], demand_rows: list[dict]):
    latest = latest_gru_window(price_rows, demand_rows, seq_length=GRU_SEQ_LENGTH)
    if latest is None:
        return None
    origin_ts, X_raw = latest

    # These artifacts only exist on a GRU run trained after the fix in
    # src/training/gru.py (see that file's comment at the mlflow.sklearn.
    # log_model calls). An older champion predating that fix will raise
    # MlflowException here -- caught by the caller, not here, so the caller
    # can log which horizon/run this was before skipping it.
    scaler_X = mlflow.sklearn.load_model(f"runs:/{run_id}/scaler_X")
    scaler_y = mlflow.sklearn.load_model(f"runs:/{run_id}/scaler_y")
    model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")

    X_scaled = scaler_X.transform(X_raw).astype(np.float32)
    X_seq = X_scaled.reshape(1, X_scaled.shape[0], X_scaled.shape[1])
    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.tensor(X_seq)).cpu().numpy()
    predicted_price = float(scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()[0])
    return origin_ts, predicted_price


def run(
    catalog: str,
    silver_schema: str = "silver",
    models_schema: str = "models",
    gold_schema: str = "gold",
) -> list[dict]:
    mlflow.set_registry_uri("databricks-uc")
    client = MlflowClient()
    spark = SparkSession.builder.getOrCreate()

    price_rows, demand_rows = _load_rows(spark, catalog, silver_schema)

    forecasts = []
    for horizon in HORIZONS:
        registered_name = _registered_name(catalog, models_schema, horizon)
        try:
            mv = client.get_model_version_by_alias(registered_name, "champion")
        except MlflowException:
            print(f"[score_job] horizon {horizon}: no champion yet, skipping")
            continue

        run_info = client.get_run(mv.run_id)
        model_type = run_info.data.params.get("model_type")

        try:
            if model_type == "random_forest":
                result = _score_random_forest(mv.run_id, price_rows, demand_rows, horizon)
            elif model_type == "gru":
                result = _score_gru(mv.run_id, price_rows, demand_rows)
            else:
                print(
                    f"[score_job] horizon {horizon}: champion run {mv.run_id} has unrecognized "
                    f"model_type={model_type!r}, skipping"
                )
                continue
        except MlflowException as e:
            print(
                f"[score_job] horizon {horizon}: champion run {mv.run_id} ({model_type}) is "
                f"missing an artifact scoring needs ({e}) -- likely a GRU logged before scaler "
                "persistence was added. Skipping until the next retrain replaces this champion."
            )
            continue

        if result is None:
            print(
                f"[score_job] horizon {horizon}: not enough history yet to build a full feature "
                f"row/window for {model_type}, skipping"
            )
            continue

        origin_ts, predicted_price = result
        target_date, target_hour = target_delivery(origin_ts, horizon)

        forecasts.append(
            {
                "horizon": horizon,
                "origin_ts": origin_ts,
                "target_date": target_date,
                "target_hour": target_hour,
                "predicted_price": predicted_price,
                "model_type": model_type,
                "registered_name": registered_name,
                "model_version": str(mv.version),
                "scored_at": dt.datetime.utcnow(),
            }
        )
        print(
            f"[score_job] horizon {horizon}: {model_type} v{mv.version} forecasts "
            f"{predicted_price:.2f} for {target_date} hour {target_hour} "
            f"(origin {origin_ts.isoformat()})"
        )

    _write_forecasts(spark, catalog, gold_schema, forecasts)
    return forecasts


def _write_forecasts(spark, catalog: str, gold_schema: str, forecasts: list[dict]) -> None:
    if not forecasts:
        print("[score_job] no forecasts to write this run (no champions scorable yet)")
        return
    table = f"{catalog}.{gold_schema}.forecasts"
    # MERGE keyed on (horizon, origin_ts), not a plain append -- found the
    # hard way this session (see PLAN.md section 10.2) that a report with no
    # uniqueness enforcement at write time silently accumulates duplicate
    # rows across reruns of the same job. A manual re-trigger of this job
    # (for debugging, exactly as happened repeatedly earlier in this
    # project) would otherwise write a second row for the same (horizon,
    # origin_ts) forecast. MERGE makes a rerun idempotent: it overwrites that
    # exact forecast rather than duplicating it, same pattern
    # src/silver/merge_job.py already uses for the LATEST_WINS_REPORTS.
    _merge_into(spark, table, forecasts, _MERGE_KEYS)
    print(f"[score_job] wrote {len(forecasts)} forecasts to {table}")


if __name__ == "__main__":
    catalog_arg = sys.argv[1]
    silver_schema_arg = sys.argv[2] if len(sys.argv) > 2 else "silver"
    models_schema_arg = sys.argv[3] if len(sys.argv) > 3 else "models"
    gold_schema_arg = sys.argv[4] if len(sys.argv) > 4 else "gold"
    outcome = run(catalog_arg, silver_schema_arg, models_schema_arg, gold_schema_arg)
    for d in outcome:
        print(d)
