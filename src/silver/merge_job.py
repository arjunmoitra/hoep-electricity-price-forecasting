"""
Databricks job entrypoint: bronze (raw files) -> silver (clean hourly rows).

For each report:
  1. Read bronze rows not yet processed into silver (anti-join on
     (source_filename, fetched_at) against a `_silver_processed_files` marker
     table, so reruns are idempotent at the bronze-row level). We key on the
     pair rather than filename alone because Demand's bronze table can hold
     several rows with the *same* filename and different `fetched_at` values
     (bronze_job.py always refetches the current year's growing file) -- each
     of those is a distinct snapshot of the file and needs to be parsed and
     merged on its own.
  2. Parse each row's raw_content with the matching parser from
     src/ingestion/parsers.py.
  3. For realtime and day-ahead: collapse to one row per
     (delivery_date, delivery_hour) using the latest version
     (src/silver/dedupe.py), then MERGE INTO the silver table (upsert, so a
     later-arriving higher version replaces an earlier one without
     duplicating).
  4. For predispatch: keep every (delivery_date, delivery_hour, published_at)
     row -- that full publish-time history is the point of
     `silver.predispatch_asof` (Phase 1 spec: compare our forecast to the
     predispatch value that was actually available h hours before delivery).
  5. Run data-quality checks (src/silver/quality.py) per delivery date touched
     this run and append the result to `data_quality_log`.

Usage (as a Databricks job task):
    python merge_job.py <report_key> <catalog> [bronze_schema] [silver_schema]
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

import datetime as dt

from pyspark.sql import Row, SparkSession
from pyspark.sql.types import (
    ArrayType,
    BooleanType,
    DateType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from src.ingestion.parsers import PARSERS, ParseError

# Explicit schema for _log_quality's DataFrame -- see the comment at its call
# site for why local type inference (the no-schema default) isn't safe here.
_QUALITY_LOG_SCHEMA = StructType(
    [
        StructField("report", StringType(), nullable=False),
        StructField("delivery_date", DateType(), nullable=True),
        StructField("checked_at", TimestampType(), nullable=False),
        StructField("rows_checked", IntegerType(), nullable=False),
        StructField("missing_hours", ArrayType(IntegerType()), nullable=False),
        StructField("duplicate_hours", ArrayType(IntegerType()), nullable=False),
        StructField("out_of_range_count", IntegerType(), nullable=False),
        StructField("is_clean", BooleanType(), nullable=False),
    ]
)
from src.silver.dedupe import pick_latest_per_key
from src.silver.quality import check_all_days

# Reports collapsed to one row per (delivery_date, delivery_hour).
LATEST_WINS_REPORTS = {
    "realtime_ontario_zonal_price": {
        "silver_table": "ontario_zonal_price_hourly",
        "price_key": "ontario_zonal_price",
        "merge_keys": ("delivery_date", "delivery_hour"),
    },
    "dayahead_hourly_ontario_zonal_price": {
        "silver_table": "dayahead_hourly_ontario_zonal_price",
        "price_key": "dayahead_ontario_zonal_price",
        "merge_keys": ("delivery_date", "delivery_hour"),
    },
    "demand": {
        "silver_table": "demand_hourly",
        "price_key": None,
        "merge_keys": ("delivery_date", "delivery_hour"),
    },
}

# Reports kept as full publish-time history (append, not collapse).
ASOF_REPORTS = {
    "predispatch_hourly_ontario_zonal_price": {
        "silver_table": "predispatch_asof",
        "price_key": "predispatch_ontario_zonal_price",
        "merge_keys": ("delivery_date", "delivery_hour", "published_at"),
    },
}


def _processed_marker_table(catalog: str, silver_schema: str) -> str:
    return f"{catalog}.{silver_schema}._silver_processed_files"


def _unprocessed_bronze_rows(spark, report: str, catalog: str, bronze_schema: str, silver_schema: str):
    bronze_table = f"{catalog}.{bronze_schema}.{report}"
    marker_table = _processed_marker_table(catalog, silver_schema)
    bronze_df = spark.table(bronze_table)
    # Found live (first real run of this job, PLAN.md Phase 3 section): a
    # try/except around `spark.table(marker_table)` here does NOT catch a
    # missing table, because Spark's DataFrame API is lazy -- `spark.table`,
    # `.filter`, and `.select` only build a query plan, they don't touch the
    # catalog. The TABLE_OR_VIEW_NOT_FOUND exception was actually being
    # raised later, at `bronze_df.collect()` in `run()` below, well outside
    # this try/except, so it was never actually caught on a fresh workspace
    # where `_silver_processed_files` has never been created. Checking
    # existence explicitly with spark.catalog.tableExists avoids relying on
    # lazy-evaluation timing.
    if not spark.catalog.tableExists(marker_table):
        return bronze_df
    # `report` always comes from our own fixed REPORT_CONFIGS keys (see
    # ieso_source.py), never from external input, so plain string
    # formatting here is safe -- not building SQL from untrusted data.
    processed = spark.table(marker_table).filter(f"report = '{report}'").select(
        "source_filename", "fetched_at"
    )
    return bronze_df.join(processed, on=["source_filename", "fetched_at"], how="left_anti")


def run(report: str, catalog: str, bronze_schema: str = "bronze", silver_schema: str = "silver") -> dict:
    spark = SparkSession.builder.getOrCreate()
    parser = PARSERS[report]

    bronze_df = _unprocessed_bronze_rows(spark, report, catalog, bronze_schema, silver_schema)
    bronze_rows = bronze_df.collect()
    if not bronze_rows:
        print(f"[{report}] no new bronze rows to process")
        return {"parsed_rows": 0, "parse_errors": 0}

    parsed_rows: list[dict] = []
    parse_errors: list[tuple[str, str]] = []
    processed_keys: list[tuple[str, dt.datetime]] = []
    for brow in bronze_rows:
        try:
            out = parser(brow["raw_content"], brow["source_filename"])
        except ParseError as e:
            parse_errors.append((brow["source_filename"], str(e)))
            continue
        for r in out:
            r["version"] = brow["version"]
            if report in ASOF_REPORTS:
                # published_at is part of predispatch_asof's merge key (see
                # module docstring) but nothing was ever setting it -- a
                # dormant bug from Phase 1 that would have made every
                # predispatch MERGE INTO fail outright with "column not
                # found" the first time a predispatch file was processed.
                # We don't have IESO's actual publish instant (predispatch
                # files have no finer timestamp than their calendar date --
                # see PLAN.md Phase 3 section), so fetched_at (when OUR
                # hourly ingestion pulled this specific file version) is the
                # best available proxy: accurate to within about an hour,
                # which matches this system's hourly cadence everywhere else.
                r["published_at"] = brow["fetched_at"]
        parsed_rows.extend(out)
        processed_keys.append((brow["source_filename"], brow["fetched_at"]))

    if parse_errors:
        print(f"[{report}] {len(parse_errors)} files failed to parse:")
        for fn, err in parse_errors:
            print(f"  {fn}: {err}")

    if not parsed_rows:
        raise RuntimeError(
            f"[{report}] every file in this batch failed to parse "
            f"({len(parse_errors)} errors). Not writing anything to silver. "
            "This almost certainly means the parser's assumed schema doesn't "
            "match the real file -- see src/ingestion/parsers.py docstring."
        )

    cfg = LATEST_WINS_REPORTS.get(report) or ASOF_REPORTS.get(report)
    merge_keys = cfg["merge_keys"]
    # Found live (PLAN.md Phase 3 section): this used to only run for
    # LATEST_WINS_REPORTS, on the assumption that ASOF_REPORTS (predispatch)
    # never needs collapsing since every (delivery_date, delivery_hour,
    # published_at) triple is supposed to be its own distinct row by design.
    # That assumption breaks because published_at is `fetched_at` (see where
    # it's set above), and bronze_job.py stamps every file fetched within one
    # ingestion run with the SAME fetched_at timestamp. Predispatch's rolling
    # 30-day window means a single run routinely fetches several files whose
    # coverage overlaps on the same delivery hour, so two bronze rows from one
    # run can carry identical merge keys -- Delta's MERGE then refuses with
    # DELTA_MULTIPLE_SOURCE_ROW_MATCHING_TARGET_ROW_IN_MERGE, since it can't
    # tell which of two equally-keyed source rows should win. Deduplicating
    # here for every report, not just LATEST_WINS_REPORTS, is consistent with
    # what this system already documents as published_at's real precision
    # (accurate to about an hour, not to the file -- PLAN.md's predispatch
    # benchmark honesty section), so collapsing same-published_at duplicates
    # down to the highest-version file doesn't lose any precision the system
    # claimed to have in the first place.
    parsed_rows = pick_latest_per_key(parsed_rows, merge_keys)

    silver_table = f"{catalog}.{silver_schema}.{cfg['silver_table']}"
    _merge_into(spark, silver_table, parsed_rows, merge_keys)

    # Data quality: check every delivery date touched this run.
    if cfg["price_key"] is not None:
        reports = check_all_days(parsed_rows, price_key=cfg["price_key"])
        _log_quality(spark, catalog, silver_schema, report, reports)
        for qr in reports:
            if not qr.is_clean:
                print(
                    f"[{report}] DQ issue on {qr.delivery_date}: "
                    f"missing={qr.missing_hours} dup={qr.duplicate_hours} "
                    f"out_of_range={len(qr.out_of_range_rows)}"
                )

    _mark_processed(spark, catalog, silver_schema, report, processed_keys)

    print(f"[{report}] merged {len(parsed_rows)} rows into {silver_table}")
    return {"parsed_rows": len(parsed_rows), "parse_errors": len(parse_errors)}


def _merge_into(spark, table: str, rows: list[dict], merge_keys: tuple[str, ...]) -> None:
    if not rows:
        return
    df = spark.createDataFrame(rows)
    df.createOrReplaceTempView("_silver_updates")
    # spark.catalog.tableExists, not a try/except around spark.table(table):
    # see the identical reasoning in _unprocessed_bronze_rows above, and
    # PLAN.md's Phase 3 section. Under Spark Connect (what Databricks
    # serverless uses), spark.table(...) alone does not necessarily validate
    # against the catalog immediately -- that can be deferred to whatever
    # action eventually runs on the DataFrame -- so a try/except here risked
    # the exact same false "table_exists=True" on a table that does not
    # actually exist yet.
    table_exists = spark.catalog.tableExists(table)

    if not table_exists:
        df.write.format("delta").mode("overwrite").saveAsTable(table)
        return

    # Lets a MERGE INTO add a new column to a table that already exists
    # without failing. We just hit exactly this with `published_at` (a
    # column that was documented from Phase 1 but never actually written),
    # and any future parser change that adds a field would hit it again.
    #
    # Found live (PLAN.md Phase 3 section): the original fix here,
    # `spark.conf.set("spark.databricks.delta.schema.autoMerge.enabled", "true")`,
    # is rejected outright on serverless compute with
    # CONFIG_NOT_AVAILABLE.SERVERLESS_DELTA_SCHEMA_AUTO_MERGE_ENABLED --
    # session-level Spark confs for schema evolution aren't allowed there.
    # Databricks' own error message and docs point at per-write options
    # instead; there's also a published Databricks KB article confirming the
    # Python `.withSchemaEvolution()` merge-builder API specifically fails on
    # serverless too, and that plain SQL is the supported route. `MERGE WITH
    # SCHEMA EVOLUTION INTO` (Databricks Runtime 15.2+, which serverless is
    # well above) scopes schema evolution to this one statement with no
    # session config at all, so it works under serverless's restrictions.
    on_clause = " AND ".join(f"t.{k} <=> s.{k}" for k in merge_keys)
    set_clause = ", ".join(f"t.{c} = s.{c}" for c in df.columns if c not in merge_keys)
    insert_cols = ", ".join(df.columns)
    insert_vals = ", ".join(f"s.{c}" for c in df.columns)
    spark.sql(
        f"""
        MERGE WITH SCHEMA EVOLUTION INTO {table} t
        USING _silver_updates s
        ON {on_clause}
        WHEN MATCHED THEN UPDATE SET {set_clause}
        WHEN NOT MATCHED THEN INSERT ({insert_cols}) VALUES ({insert_vals})
        """
    )


def _append_table(df, table: str) -> None:
    """append df to table, creating it on first write, safe against the
    other three silver_* tasks doing the exact same thing to the exact same
    shared table at the exact same moment.

    Found live (PLAN.md Phase 3 section): all four silver_* tasks run in
    parallel, and _log_quality and _mark_processed both write to one table
    shared across every report (data_quality_log, _silver_processed_files).
    The first time either table doesn't exist yet, `.mode("append")
    .saveAsTable(...)` on two or more tasks analyzes the plan against the
    same "table missing" catalog state and both build a create-table plan;
    only one commit wins, and the loser gets
    TABLE_OR_VIEW_ALREADY_EXISTS, not a retriable "someone else already did
    this for me." It's a one-time race (once the table exists, `.mode(
    "append")` never tries to create it again), but it's a real crash on
    whichever task loses the race, and it isn't rare: the common case is
    *every* silver_* task hitting this table for the first time together,
    on the very first run against a brand-new workspace. Catch the specific
    "already exists" case and retry the append once, by which point the
    table is guaranteed to exist (either the other task finished creating
    it, or something else cleared the race) so the retry safely appends
    instead of trying to create it again.
    """
    try:
        df.write.format("delta").mode("append").saveAsTable(table)
    except Exception as e:
        if "TABLE_OR_VIEW_ALREADY_EXISTS" not in str(e) and "AlreadyExistsException" not in str(e):
            raise
        df.write.format("delta").mode("append").saveAsTable(table)


def _mark_processed(
    spark, catalog: str, silver_schema: str, report: str, keys: list[tuple[str, dt.datetime]]
) -> None:
    if not keys:
        return
    marker_table = _processed_marker_table(catalog, silver_schema)
    now = dt.datetime.utcnow()
    rows = [
        Row(report=report, source_filename=fn, fetched_at=fetched_at, processed_at=now)
        for fn, fetched_at in keys
    ]
    df = spark.createDataFrame(rows)
    _append_table(df, marker_table)


def _log_quality(spark, catalog: str, silver_schema: str, report: str, reports) -> None:
    now = dt.datetime.utcnow()
    rows = [
        Row(
            report=report,
            delivery_date=qr.delivery_date,
            checked_at=now,
            rows_checked=qr.rows_checked,
            missing_hours=qr.missing_hours,
            duplicate_hours=qr.duplicate_hours,
            out_of_range_count=len(qr.out_of_range_rows),
            is_clean=qr.is_clean,
        )
        for qr in reports
    ]
    if not rows:
        return
    # Found live (PLAN.md Phase 3 section): spark.createDataFrame(rows) with
    # no explicit schema infers types by sampling the actual row values.
    # A perfectly healthy delivery day has missing_hours == [] and
    # duplicate_hours == [] -- the common case, not an edge case -- and
    # Spark Connect's local type inference cannot determine an empty list's
    # element type, raising CANNOT_DETERMINE_TYPE. This isn't about an
    # unusual input; it fires on the ordinary "nothing wrong today" result,
    # specifically when this batch only touches one delivery date (so there
    # is only one row to sample and no other row's non-empty list to infer
    # from instead). An explicit schema sidesteps inference entirely.
    df = spark.createDataFrame(rows, schema=_QUALITY_LOG_SCHEMA)
    table = f"{catalog}.{silver_schema}.data_quality_log"
    _append_table(df, table)


if __name__ == "__main__":
    report_arg = sys.argv[1]
    catalog_arg = sys.argv[2]
    bronze_schema_arg = sys.argv[3] if len(sys.argv) > 3 else "bronze"
    silver_schema_arg = sys.argv[4] if len(sys.argv) > 4 else "silver"
    run(report_arg, catalog_arg, bronze_schema_arg, silver_schema_arg)
