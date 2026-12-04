"""
Databricks job entrypoint: for each horizon, decide whether the current
challenger should become champion (src/promotion/decision.py), using a
predispatch benchmark computed honestly over the challenger's own test
window (src/promotion/benchmark.py), and log the decision to
`silver.promotion_log`. Runs as the second task in the weekly `hoep_training`
job, after `train_models` (see resources/training_job.yml).

Usage (as a Databricks job task):
    python promote_job.py <catalog> [silver_schema] [models_schema]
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
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pyspark.sql import Row, SparkSession

from src.promotion.benchmark import predispatch_benchmark
from src.promotion.decision import decide_promotion

HORIZONS = (1, 2, 3)


def _registered_name(catalog: str, models_schema: str, horizon: int) -> str:
    return f"{catalog}.{models_schema}.ontario_zonal_price_h{horizon}"


def _get_alias_run(client: MlflowClient, registered_name: str, alias: str):
    try:
        mv = client.get_model_version_by_alias(registered_name, alias)
    except MlflowException:
        return None, None
    run = client.get_run(mv.run_id)
    return mv, run


def run(catalog: str, silver_schema: str = "silver", models_schema: str = "models") -> list[dict]:
    mlflow.set_registry_uri("databricks-uc")
    client = MlflowClient()
    spark = SparkSession.builder.getOrCreate()

    predispatch_rows = [
        r.asDict() for r in spark.table(f"{catalog}.{silver_schema}.predispatch_asof").collect()
    ]
    realtime_rows = [
        r.asDict() for r in spark.table(f"{catalog}.{silver_schema}.ontario_zonal_price_hourly").collect()
    ]

    decisions = []
    for horizon in HORIZONS:
        registered_name = _registered_name(catalog, models_schema, horizon)
        challenger_mv, challenger_run = _get_alias_run(client, registered_name, "challenger")
        if challenger_mv is None:
            print(f"[promote_job] horizon {horizon}: no challenger registered, skipping")
            continue

        challenger_test_rmse = challenger_run.data.metrics.get("test_rmse")
        window_start_str = challenger_run.data.params.get("test_window_start")
        window_end_str = challenger_run.data.params.get("test_window_end")
        if challenger_test_rmse is None or not window_start_str or not window_end_str:
            print(
                f"[promote_job] horizon {horizon}: challenger run is missing test_rmse or "
                "test_window_start/end -- skipping (this should not happen for a run produced "
                "by src/training/random_forest.py or src/training/gru.py)"
            )
            continue
        window_start = dt.datetime.fromisoformat(window_start_str)
        window_end = dt.datetime.fromisoformat(window_end_str) + dt.timedelta(hours=1)

        bench = predispatch_benchmark(predispatch_rows, realtime_rows, horizon, window_start, window_end)

        champion_mv, champion_run = _get_alias_run(client, registered_name, "champion")
        champion_test_rmse = (
            champion_run.data.metrics.get("test_rmse") if champion_run is not None else None
        )

        decision = decide_promotion(challenger_test_rmse, champion_test_rmse, bench.rmse)
        print(f"[promote_job] horizon {horizon}: {decision.reason}")

        if decision.promote:
            client.set_registered_model_alias(registered_name, "champion", challenger_mv.version)

        decisions.append(
            {
                "horizon": horizon,
                "registered_name": registered_name,
                "challenger_version": challenger_mv.version,
                "challenger_test_rmse": float(challenger_test_rmse),
                "champion_version": champion_mv.version if champion_mv is not None else None,
                "champion_test_rmse": float(champion_test_rmse) if champion_test_rmse is not None else None,
                "predispatch_benchmark_rmse": bench.rmse,
                "predispatch_matched_hours": bench.n_matched,
                "predispatch_unmatched_hours": bench.n_unmatched,
                "window_start": window_start,
                "window_end": window_end,
                "promoted": decision.promote,
                "reason": decision.reason,
                "decided_at": dt.datetime.utcnow(),
            }
        )

    _log_promotion_decisions(spark, catalog, silver_schema, decisions)
    return decisions


def _log_promotion_decisions(spark, catalog: str, silver_schema: str, decisions: list[dict]) -> None:
    if not decisions:
        print("[promote_job] no decisions to log (no challengers registered yet)")
        return
    table = f"{catalog}.{silver_schema}.promotion_log"
    df = spark.createDataFrame([Row(**d) for d in decisions])
    spark.conf.set("spark.databricks.delta.schema.autoMerge.enabled", "true")
    df.write.format("delta").mode("append").saveAsTable(table)
    print(f"[promote_job] logged {len(decisions)} decisions to {table}")


if __name__ == "__main__":
    catalog_arg = sys.argv[1]
    silver_schema_arg = sys.argv[2] if len(sys.argv) > 2 else "silver"
    models_schema_arg = sys.argv[3] if len(sys.argv) > 3 else "models"
    outcome = run(catalog_arg, silver_schema_arg, models_schema_arg)
    for d in outcome:
        print(d)
