"""
Data access for the dashboard.

The dashboard only READS from the warehouse (analytics schema) and the models folder.
Results are cached for 5 minutes (st.cache_data), so pages load instantly and the
database isn't queried on every click. After re-running the Airflow DAG, the dashboard
shows new data within 5 minutes, or immediately via the "Refresh data" button.
"""
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text

MODELS_DIR = Path(os.environ.get("BANK_MODELS_DIR", "/app/models"))


@st.cache_resource
def engine():
    """One database connection pool for the whole app. Credentials come from .env."""
    url = (f"postgresql+psycopg://{os.environ['WAREHOUSE_USER']}:{os.environ['WAREHOUSE_PASSWORD']}"
           f"@{os.environ.get('WAREHOUSE_HOST', 'warehouse')}:{os.environ.get('WAREHOUSE_PORT', '5432')}"
           f"/{os.environ['WAREHOUSE_DB']}")
    return create_engine(url, pool_pre_ping=True)


@st.cache_data(ttl=300, show_spinner="Loading data from the warehouse...")
def query(sql: str) -> pd.DataFrame:
    with engine().connect() as conn:
        return pd.read_sql(text(sql), conn)


def tables_ready() -> bool:
    """True if the pipeline has produced every table the dashboard needs."""
    needed = {"customer_profile", "customer_monthly", "credit_decisions",
              "customer_segments", "segment_profiles", "all_customers"}
    found = set(query("SELECT table_name FROM information_schema.tables "
                      "WHERE table_schema = 'analytics'")["table_name"])
    return needed <= found


def customers() -> pd.DataFrame:
    """Every customer of the bank (existing + new), one row each: profile, credit grade, action,
    segment. Built by the pipeline as analytics.all_customers (src/etl/customer_master.py)."""
    return query("SELECT * FROM analytics.all_customers")


def score_mix_by_month() -> pd.DataFrame:
    """Aggregated in the warehouse: % of each credit score per month (8 rows x 3)."""
    return query("""
        SELECT month_num, month, credit_score, COUNT(*) AS n
        FROM analytics.customer_monthly
        GROUP BY month_num, month, credit_score
        ORDER BY month_num
    """)


def segment_profiles() -> pd.DataFrame:
    return query("SELECT * FROM analytics.segment_profiles ORDER BY customers DESC")


def layer_row_counts() -> pd.DataFrame:
    tables = ["raw.credit_raw", "staging.credit_clean", "analytics.customer_monthly", "analytics.customer_profile",
              "analytics.credit_decisions", "analytics.customer_segments", "raw.new_data_raw",
              "staging.new_data_clean", "staging.new_data_rejects", "analytics.new_data_scores",
              "analytics.all_customers"]
    present = [t for t in tables if table_exists(t)]
    return query(" UNION ALL ".join(f"SELECT '{t}' AS table_name, COUNT(*) AS rows FROM {t}" for t in present))


def new_data_issues() -> pd.DataFrame:
    """One row per problem that stopped a new customer's row from being scored (score_new_data DAG)."""
    if not table_exists("staging.new_data_issues"):
        return pd.DataFrame(columns=["customer_id", "month", "field", "value_in_file", "problem", "why",
                                     "how_to_fix"])
    return query("SELECT * FROM staging.new_data_issues ORDER BY customer_id, month")


def last_scored() -> str:
    """When the main pipeline last scored the existing customers."""
    return str(query("SELECT MAX(scored_at) AS t FROM analytics.credit_decisions")["t"].iloc[0])


def model_metrics(name: str) -> dict:
    path = MODELS_DIR / name
    return json.loads(path.read_text()) if path.exists() else {}


def table_exists(qualified_name: str) -> bool:
    return bool(query(f"SELECT to_regclass('{qualified_name}') IS NOT NULL AS ok")["ok"].iloc[0])


def new_data_scores() -> pd.DataFrame:
    """Results of the score_new_data DAG: one row per new customer."""
    return query("SELECT * FROM analytics.new_data_scores")


def new_data_rejects() -> pd.DataFrame:
    """Rows the score_new_data DAG quarantined, with the reason."""
    if not table_exists("staging.new_data_rejects"):
        return pd.DataFrame(columns=["customer_id", "month", "reject_reason"])
    return query("SELECT * FROM staging.new_data_rejects ORDER BY customer_id, month")
