"""
EXTRACT — load the source CSV into the warehouse exactly as received.

Target table: raw.credit_raw   (the "bronze" layer)

Principles:
  * Nothing is cleaned here. Every column is stored as TEXT, so junk like "28_" or
    "#F%$D@*&8" is preserved — the raw layer is a faithful copy of the source.
  * Two audit columns record where and when the data came from (data lineage).
  * Idempotent: each run REPLACES the table, so running twice never duplicates rows.

Only small changes are made to column NAMES (not values): they are converted to
lower case, because PostgreSQL treats unquoted names as lower case. That way we can
write  SELECT customer_id  instead of  SELECT "Customer_ID".
"""
from datetime import datetime, timezone

import pandas as pd

from common.settings import RAW_CSV
from common.warehouse import get_hook

RAW_TABLE_SCHEMA = "raw"
RAW_TABLE_NAME = "credit_raw"


def extract_raw() -> dict:
    print(f"Reading {RAW_CSV}")
    # dtype=str -> read EVERY column as text; nothing is converted or "fixed".
    # Empty cells become missing values (NULL in the database).
    df = pd.read_csv(RAW_CSV, dtype=str)
    print(f"Read {len(df):,} rows x {df.shape[1]} columns")

    df.columns = [c.lower() for c in df.columns]           # e.g. Customer_ID -> customer_id

    # Audit (lineage) columns: which file, and when this load happened
    df["_source_file"] = RAW_CSV.name
    df["_loaded_at"] = datetime.now(timezone.utc).isoformat()

    engine = get_hook().get_sqlalchemy_engine()
    df.to_sql(
        RAW_TABLE_NAME,
        engine,
        schema=RAW_TABLE_SCHEMA,
        if_exists="replace",    # drop + recreate -> idempotent
        index=False,            # don't store pandas' row numbers
        method="multi",         # insert many rows per SQL statement (faster)
        # Batch size: PostgreSQL allows at most 65,535 values per statement.
        # 2,000 rows x 30 columns = 60,000 values -> fits. (5,000 rows would be 150,000.)
        chunksize=2_000,
    )

    count = get_hook().get_first(f"SELECT COUNT(*) FROM {RAW_TABLE_SCHEMA}.{RAW_TABLE_NAME}")[0]
    print(f"Loaded {count:,} rows into {RAW_TABLE_SCHEMA}.{RAW_TABLE_NAME}")
    return {"table": f"{RAW_TABLE_SCHEMA}.{RAW_TABLE_NAME}", "rows": int(count)}
