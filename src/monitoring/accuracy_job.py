"""
Databricks job entrypoint: rolling forecast-accuracy monitoring.

Joins gold.forecasts against the actual realized price
(silver.ontario_zonal_price_hourly) and writes rolling RMSE/MAE per horizon,
over a short window (7 days) and a longer one (30 days), to
gold.forecast_accuracy.

Runs once a day, not hourly like scoring -- a 7/30-day rolling metric barely
moves hour to hour, and recomputing it 24x a day for the same answer would
just be wasted compute (see PLAN.md Phase 5 section for the full cadence
reasoning, same kind of judgment call as Phase 4's hourly-vs-daily scoring
decision).

Writes with a keyed MERGE (horizon, window_days, as_of), not append: unlike
data_quality_log/duplicate_check_log (one row per point-in-time check, append
is correct), "the 7-day RMSE as of today" is a single recomputable value --
running this job twice on the same day should update that day's row, not
duplicate it. Same idempotent-write lesson from the EDA (PLAN.md section
10.2), applied again.

Usage (as a Databricks job task):
    python accuracy_job.py <catalog> [silver_schema] [gold_schema]
"""
from __future__ import annotations

import inspect
import pathlib as _pathlib
import sys

try:
    _this_file = __file__
except NameError:
    _this_file = inspect.currentframe().f_code.co_filename
_REPO_ROOT = _pathlib.Path(_this_file).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import datetime as dt

from pyspark.sql import SparkSession

from src.monitoring.accuracy import join_forecasts_to_actuals, rolling_rmse
from src.silver.merge_job import _merge_into

WINDOWS_DAYS = (7, 30)
_MERGE_KEYS = ("horizon", "window_days", "as_of")


def run(catalog: str, silver_schema: str = "silver", gold_schema: str = "gold") -> list[dict]:
    spark = SparkSession.builder.getOrCreate()

    forecasts_table = f"{catalog}.{gold_schema}.forecasts"
    if not spark.catalog.tableExists(forecasts_table):
        print("[accuracy_job] gold.forecasts does not exist yet (no champion has scored a "
              "forecast yet) -- nothing to evaluate")
        return []
    forecast_rows = [r.asDict() for r in spark.table(forecasts_table).collect()]
    actual_rows = [
        r.asDict() for r in spark.table(f"{catalog}.{silver_schema}.ontario_zonal_price_hourly").collect()
    ]

    joined = join_forecasts_to_actuals(forecast_rows, actual_rows)
    if joined.empty:
        print("[accuracy_job] no forecasts have a matured actual yet -- nothing to evaluate")
        return []

    as_of = dt.date.today()
    computed_at = dt.datetime.utcnow()
    rows = []
    for window_days in WINDOWS_DAYS:
        metrics = rolling_rmse(joined, as_of, window_days)
        for horizon, m in metrics.items():
            rows.append(
                {
                    "horizon": horizon,
                    "window_days": window_days,
                    "as_of": as_of,
                    "rmse": m["rmse"],
                    "mae": m["mae"],
                    "n_obs": m["n_obs"],
                    "computed_at": computed_at,
                }
            )
            print(
                f"[accuracy_job] horizon {horizon}, last {window_days}d: "
                f"RMSE={m['rmse']:.3f} MAE={m['mae']:.3f} n={m['n_obs']}"
            )

    if not rows:
        print("[accuracy_job] no horizon had any matured observations in either window")
        return []

    table = f"{catalog}.{gold_schema}.forecast_accuracy"
    _merge_into(spark, table, rows, _MERGE_KEYS)
    print(f"[accuracy_job] wrote {len(rows)} rolling-metric rows to {table}")
    return rows


if __name__ == "__main__":
    catalog_arg = sys.argv[1]
    silver_schema_arg = sys.argv[2] if len(sys.argv) > 2 else "silver"
    gold_schema_arg = sys.argv[3] if len(sys.argv) > 3 else "gold"
    outcome = run(catalog_arg, silver_schema_arg, gold_schema_arg)
    for d in outcome:
        print(d)
