"""
Phase 6: export a small JSON snapshot of the live pipeline's current state
for the public dashboard (docs/index.html, served by GitHub Pages).

This deliberately runs from GitHub Actions, not from a Databricks job, and
pulls data out via the Databricks SQL Statement execution path
(databricks-sql-connector) rather than Databricks pushing a file into this
repo. Two reasons:

1. DATABRICKS_HOST/DATABRICKS_TOKEN already exist as GitHub Actions secrets
   (used by cd.yml since Phase 1) -- reusing them here needs no new
   credential on either side. The reverse direction (a Databricks job
   calling the GitHub API to commit a file) would need a GitHub token
   stored as a Databricks secret instead, which is a second credential to
   create and rotate for no real benefit.
2. This script runs on a GitHub-hosted runner with normal internet egress.
   A Databricks Free Edition serverless job reaching out to api.github.com
   is both unverified (never actually tried it) and unnecessary, given (1)
   already works.

The query layer here deliberately does almost nothing: three read-only
queries, converted straight to plain dicts. There is no feature engineering,
no join logic worth hiding leakage bugs in, and no Spark dependency, so this
does not need the pure-logic/job-entrypoint split used elsewhere
(src/scoring/inference.py, src/monitoring/accuracy.py) -- there is no
non-trivial logic here to unit-test in isolation from the live connection.

Every table this script reads from can legitimately not exist yet (no
champion has been promoted yet, per Phase 4/5's live verification), so
every query is wrapped to treat "table not found" as "no data yet", never as
a hard failure -- a cold start of this whole system should produce an empty,
honest dashboard, not a broken Actions run.

Usage:
    python scripts/export_dashboard_data.py <output_json_path>

Required environment variables:
    DATABRICKS_HOST       e.g. dbc-5f682fdf-0529.cloud.databricks.com
                          (a leading "https://", if present, is stripped)
    DATABRICKS_TOKEN      a Databricks personal access token
    DATABRICKS_HTTP_PATH  the SQL warehouse's HTTP Path, e.g.
                          /sql/1.0/warehouses/<warehouse_id>
Optional:
    CATALOG (default "workspace"), SILVER_SCHEMA (default "silver"),
    GOLD_SCHEMA (default "gold")
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys

from databricks import sql as dbsql

TABLE_NOT_FOUND_MARKERS = ("TABLE_OR_VIEW_NOT_FOUND", "Table or view not found")


def _is_table_missing(exc: Exception) -> bool:
    return any(marker in str(exc) for marker in TABLE_NOT_FOUND_MARKERS)


def _rows_as_dicts(cursor) -> list[dict]:
    columns = [c[0] for c in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def _json_safe(value):
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    return value


def _query(cursor, sql: str, table_label: str) -> list[dict]:
    try:
        cursor.execute(sql)
    except Exception as e:  # noqa: BLE001 -- deliberately broad, see _is_table_missing
        if _is_table_missing(e):
            print(f"[export_dashboard_data] {table_label} does not exist yet, treating as empty")
            return []
        raise
    rows = _rows_as_dicts(cursor)
    return [{k: _json_safe(v) for k, v in row.items()} for row in rows]


def build_snapshot(host: str, token: str, http_path: str, catalog: str, silver_schema: str, gold_schema: str) -> dict:
    host = host.removeprefix("https://").removeprefix("http://").rstrip("/")

    with dbsql.connect(server_hostname=host, http_path=http_path, access_token=token) as conn:
        with conn.cursor() as cursor:
            forecasts = _query(
                cursor,
                f"""
                SELECT horizon, origin_ts, target_date, target_hour, predicted_price,
                       model_type, model_version, scored_at
                FROM {catalog}.{gold_schema}.forecasts
                ORDER BY scored_at DESC
                LIMIT 300
                """,
                "gold.forecasts",
            )

            accuracy = _query(
                cursor,
                f"""
                SELECT horizon, window_days, as_of, rmse, mae, n_obs, computed_at
                FROM {catalog}.{gold_schema}.forecast_accuracy
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY horizon, window_days ORDER BY as_of DESC
                ) = 1
                ORDER BY horizon, window_days
                """,
                "gold.forecast_accuracy",
            )

            champions = _query(
                cursor,
                f"""
                SELECT horizon, registered_name, challenger_version AS model_version,
                       challenger_test_rmse AS test_rmse, predispatch_benchmark_rmse,
                       decided_at
                FROM {catalog}.{silver_schema}.promotion_log
                WHERE promoted = true
                QUALIFY ROW_NUMBER() OVER (PARTITION BY horizon ORDER BY decided_at DESC) = 1
                ORDER BY horizon
                """,
                "silver.promotion_log",
            )

            recent_actuals = _query(
                cursor,
                f"""
                SELECT delivery_date, delivery_hour, ontario_zonal_price
                FROM {catalog}.{silver_schema}.ontario_zonal_price_hourly
                WHERE delivery_date >= date_sub(current_date(), 10)
                ORDER BY delivery_date, delivery_hour
                """,
                "silver.ontario_zonal_price_hourly",
            )

    return {
        "generated_at": dt.datetime.utcnow().isoformat() + "Z",
        "champions": champions,
        "forecasts": forecasts,
        "accuracy": accuracy,
        "recent_actuals": recent_actuals,
    }


if __name__ == "__main__":
    output_path = sys.argv[1]

    snapshot = build_snapshot(
        host=os.environ["DATABRICKS_HOST"],
        token=os.environ["DATABRICKS_TOKEN"],
        http_path=os.environ["DATABRICKS_HTTP_PATH"],
        catalog=os.environ.get("CATALOG", "workspace"),
        silver_schema=os.environ.get("SILVER_SCHEMA", "silver"),
        gold_schema=os.environ.get("GOLD_SCHEMA", "gold"),
    )

    with open(output_path, "w") as f:
        json.dump(snapshot, f, indent=2)

    print(
        f"[export_dashboard_data] wrote {output_path}: "
        f"{len(snapshot['champions'])} champion(s), {len(snapshot['forecasts'])} forecast row(s), "
        f"{len(snapshot['accuracy'])} accuracy row(s), {len(snapshot['recent_actuals'])} actual row(s)"
    )
