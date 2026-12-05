"""
Databricks job entrypoint: periodic full-table duplicate check.

Closes the exact monitoring gap found during this project's EDA (PLAN.md
section 10.2/6): data_quality_log's per-day checks only ever look at
completeness and duplicates within one day's own freshly-merged batch, never
at cumulative duplicates across a silver table's *entire* history. That is
precisely how predispatch_asof accumulated duplicate (delivery_date,
delivery_hour, published_at) rows unnoticed for as long as it did -- every
individual day's batch looked clean; the table as a whole was not.

This job re-derives each table's merge key from
src/silver/merge_job.LATEST_WINS_REPORTS/ASOF_REPORTS rather than
hard-coding a second copy of them, so the two can never silently drift apart.

Runs once a day, not hourly -- a duplicate introduced by a bug sits in the
table until the bug is fixed regardless of how often we look, so there is no
value in checking more often than the time it would take a human to act on
the alert (see PLAN.md Phase 5 section).

A table found with ANY duplicate key raises, failing this task -- by design,
so that the job-level email_notifications.on_failure already wired for every
job in this bundle (ingestion, training, and this one) actually fires. Unlike
the forecast-accuracy job (a rolling metric, inherently noisy, reported not
alarmed), a duplicate key is an unambiguous bug with a known fix pattern
(PLAN.md section 10.2), so a hard failure here is the right amount of alarm,
not alert fatigue.

Usage (as a Databricks job task):
    python duplicate_check.py <catalog> [silver_schema]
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

from pyspark.sql import Row, SparkSession
from pyspark.sql.types import BooleanType, IntegerType, StringType, StructField, StructType, TimestampType

from src.silver.merge_job import ASOF_REPORTS, LATEST_WINS_REPORTS

_LOG_SCHEMA = StructType(
    [
        StructField("table_name", StringType(), nullable=False),
        StructField("checked_at", TimestampType(), nullable=False),
        StructField("duplicate_key_count", IntegerType(), nullable=False),
        StructField("is_clean", BooleanType(), nullable=False),
    ]
)


def _tables_to_check() -> dict[str, tuple[str, ...]]:
    """silver_table -> merge_keys, deduplicated against the two report
    configs in merge_job.py (several reports can share a silver_table, e.g.
    none currently do, but this guards against that changing silently)."""
    tables: dict[str, tuple[str, ...]] = {}
    for cfg in list(LATEST_WINS_REPORTS.values()) + list(ASOF_REPORTS.values()):
        tables[cfg["silver_table"]] = cfg["merge_keys"]
    return tables


def _append_table(df, table: str) -> None:
    # Same create-on-first-write-then-retry pattern as
    # src/silver/merge_job._append_table -- see its docstring for why a bare
    # .mode("append").saveAsTable(...) isn't safe against a concurrent writer
    # racing to create the same not-yet-existing table. This job only ever
    # runs as a single task with no concurrent sibling writing this table,
    # but the pattern costs nothing to reuse and keeps this file consistent
    # with the rest of the codebase's defensive style.
    try:
        df.write.format("delta").mode("append").saveAsTable(table)
    except Exception as e:
        if "TABLE_OR_VIEW_ALREADY_EXISTS" not in str(e) and "AlreadyExistsException" not in str(e):
            raise
        df.write.format("delta").mode("append").saveAsTable(table)


def run(catalog: str, silver_schema: str = "silver") -> dict[str, int]:
    spark = SparkSession.builder.getOrCreate()
    checked_at = dt.datetime.utcnow()

    duplicate_counts: dict[str, int] = {}
    log_rows = []
    for table_name, merge_keys in _tables_to_check().items():
        full_table = f"{catalog}.{silver_schema}.{table_name}"
        if not spark.catalog.tableExists(full_table):
            print(f"[duplicate_check] {table_name}: table does not exist yet, skipping")
            continue
        key_cols = ", ".join(merge_keys)
        dup_count = spark.sql(
            f"SELECT {key_cols} FROM {full_table} GROUP BY {key_cols} HAVING COUNT(*) > 1"
        ).count()
        duplicate_counts[table_name] = dup_count
        log_rows.append(
            Row(
                table_name=table_name,
                checked_at=checked_at,
                duplicate_key_count=dup_count,
                is_clean=(dup_count == 0),
            )
        )
        if dup_count:
            print(f"[duplicate_check] {table_name}: {dup_count} duplicate key(s) found on {merge_keys}")
        else:
            print(f"[duplicate_check] {table_name}: clean ({merge_keys})")

    if log_rows:
        df = spark.createDataFrame(log_rows, schema=_LOG_SCHEMA)
        _append_table(df, f"{catalog}.{silver_schema}.duplicate_check_log")

    dirty = {t: n for t, n in duplicate_counts.items() if n > 0}
    if dirty:
        raise RuntimeError(
            f"Duplicate rows found in: {dirty}. This is the same kind of bug documented in "
            "PLAN.md section 10.2 (predispatch_asof write-duplication) -- check whether a "
            "table was ever created with mode('overwrite') instead of a keyed MERGE, and see "
            "that section for the cleanup pattern (backup table, dedupe query, verify, drop "
            "backup once confirmed)."
        )
    return duplicate_counts


if __name__ == "__main__":
    catalog_arg = sys.argv[1]
    silver_schema_arg = sys.argv[2] if len(sys.argv) > 2 else "silver"
    outcome = run(catalog_arg, silver_schema_arg)
    print(outcome)
