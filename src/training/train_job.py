"""
Databricks job entrypoint: train GRU + Random Forest for horizons 1-3 on the
silver Ontario Zonal Price / Demand tables, log every run to MLflow, and
register the better model per horizon to Unity Catalog under the
"challenger" alias.

This is Phase 2 scope only: train, track, register as challenger. Whether a
challenger actually REPLACES the current champion is Phase 3's promotion
rule (it must beat both the champion and the IESO predispatch benchmark,
logged to `promotion_log`) -- deliberately not implemented here yet, per the
phase-gated plan in PLAN.md.

Usage (as a Databricks job task):
    python train_job.py <catalog> [silver_schema] [models_schema] [experiment_path]
"""
from __future__ import annotations

import inspect
import pathlib as _pathlib
import sys

# See src/ingestion/bronze_job.py's identical block for the full reasoning,
# including why __file__ itself isn't safe to read under serverless client
# version 2: Databricks runs this file as a standalone workspace file, which
# doesn't reliably put the repo root on sys.path for the `from src...`
# imports below.
try:
    _this_file = __file__
except NameError:
    _this_file = inspect.currentframe().f_code.co_filename
_REPO_ROOT = _pathlib.Path(_this_file).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mlflow
from databricks.sdk import WorkspaceClient
from mlflow import MlflowClient
from pyspark.sql import SparkSession

from src.features.engineering import add_demand_lag_features, build_hourly_frame
from src.features.splits import chronological_split
from src.training.dataset import build_horizon_dataset
from src.training.gru import train_gru
from src.training.random_forest import train_random_forest

HORIZONS = (1, 2, 3)


def _load_rows(spark, catalog: str, silver_schema: str) -> tuple[list[dict], list[dict]]:
    price_df = spark.table(f"{catalog}.{silver_schema}.ontario_zonal_price_hourly")
    demand_df = spark.table(f"{catalog}.{silver_schema}.demand_hourly")
    price_rows = [row.asDict() for row in price_df.collect()]
    demand_rows = [row.asDict() for row in demand_df.collect()]
    return price_rows, demand_rows


def _registered_name(catalog: str, models_schema: str, horizon: int) -> str:
    return f"{catalog}.{models_schema}.ontario_zonal_price_h{horizon}"


def _ensure_experiment_parent_dir(experiment_path: str) -> None:
    """mlflow.set_experiment(experiment_path), called inside
    train_random_forest/train_gru, creates the experiment itself the first
    time it's used -- but only the experiment, not the workspace folder it
    lives in. Found live (PLAN.md Phase 3 section): on a brand-new
    workspace, `/Shared/hoep-pipeline` (the parent folder of
    experiment_path, declared as a bundle variable in databricks.yml) has
    never been created by anything -- the asset bundle deploys code under
    `/Workspace/Users/.../.bundle/...`, an entirely different top-level
    workspace path, and never touches `/Shared/`. MLflow's experiment
    creation doesn't mkdir -p its parent the way a filesystem write would;
    it fails outright with "Parent directory does not exist" the first time
    anyone tries to create an experiment under a folder that isn't there
    yet. workspace.mkdirs is the Workspace API's mkdir -p equivalent:
    idempotent, and safe to call on every run (a no-op once the folder
    already exists).
    """
    parent = experiment_path.rsplit("/", 1)[0]
    if parent:
        WorkspaceClient().workspace.mkdirs(parent)


def run(
    catalog: str,
    silver_schema: str = "silver",
    models_schema: str = "models",
    experiment_path: str = "/Shared/hoep-pipeline/ontario_zonal_price_forecasting",
) -> dict:
    mlflow.set_registry_uri("databricks-uc")
    _ensure_experiment_parent_dir(experiment_path)
    spark = SparkSession.builder.getOrCreate()
    price_rows, demand_rows = _load_rows(spark, catalog, silver_schema)

    if len(price_rows) < 48:
        raise RuntimeError(
            f"only {len(price_rows)} hourly price rows available -- too little history to "
            "train anything meaningful yet. This is expected shortly after Phase 1 first "
            "goes live; the weekly retrain will simply do more each week as history grows."
        )

    client = MlflowClient()
    results = {}

    for horizon in HORIZONS:
        rf_ds = build_horizon_dataset(price_rows, demand_rows, horizon)
        rf_result = train_random_forest(rf_ds, experiment_path)

        candidates = [("random_forest", rf_result, "sklearn")]

        try:
            hourly = build_hourly_frame(price_rows, demand_rows)
            hourly = add_demand_lag_features(hourly)
            hourly = hourly.dropna(
                subset=["ontario_zonal_price", "market_demand_lag_1", "ontario_demand_lag_1"]
            ).reset_index(drop=True)
            train_idx, val_idx, test_idx = chronological_split(hourly["ts"])
            gru_result = train_gru(hourly, horizon, train_idx, val_idx, test_idx, experiment_path)
            candidates.append(("gru", gru_result, "pytorch"))
        except ValueError as e:
            print(f"[train_job] horizon {horizon}: skipping GRU -- {e}")

        best_name, best_result, best_flavor = min(candidates, key=lambda c: c[1]["test_rmse"])
        # Nested f-strings reusing the outer quote character (the inner
        # f'{n}={r['test_rmse']:.3f}') are only legal from Python 3.12
        # onward (PEP 701). Databricks runs Python 3.11, where this is a
        # SyntaxError -- not caught locally or in CI since neither runs this
        # file (see module docstring / ci.yml) and the local dev Python here
        # happens to be 3.13. Built the comparison string without nesting
        # f-strings so it works on 3.11 too.
        candidate_summary = ", ".join(f"{n}={r['test_rmse']:.3f}" for n, r, _ in candidates)
        print(
            f"[train_job] horizon {horizon}: {best_name} wins with test_rmse="
            f"{best_result['test_rmse']:.3f} ({candidate_summary})"
        )

        model_uri = f"runs:/{best_result['run_id']}/model"
        registered_name = _registered_name(catalog, models_schema, horizon)
        mv = mlflow.register_model(model_uri, registered_name)
        client.set_registered_model_alias(registered_name, "challenger", mv.version)

        results[horizon] = {
            "winner": best_name,
            "test_rmse": best_result["test_rmse"],
            "registered_name": registered_name,
            "version": mv.version,
        }

    return results


if __name__ == "__main__":
    catalog_arg = sys.argv[1]
    silver_schema_arg = sys.argv[2] if len(sys.argv) > 2 else "silver"
    models_schema_arg = sys.argv[3] if len(sys.argv) > 3 else "models"
    experiment_path_arg = (
        sys.argv[4] if len(sys.argv) > 4 else "/Shared/hoep-pipeline/ontario_zonal_price_forecasting"
    )
    outcome = run(catalog_arg, silver_schema_arg, models_schema_arg, experiment_path_arg)
    for h, r in outcome.items():
        print(f"horizon {h}: {r}")
