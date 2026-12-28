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
              "customer_segments", "segment_profiles"}
    found = set(query("SELECT table_name FROM information_schema.tables "
                      "WHERE table_schema = 'analytics'")["table_name"])
    return needed <= found


def customers() -> pd.DataFrame:
    """One row per customer: profile + credit decision + segment (joined in SQL)."""
    return query("""
        SELECT p.*,
               d.p_poor, d.p_standard, d.p_good, d.predicted_score, d.risk_score, d.risk_tier,
               d.decision, d.credit_limit, d.repayment_capacity, d.limit_increase_eligible,
               d.reason_1, d.reason_2, d.reason_3, d.scored_at, d.model_name,
               s.segment_name, s.recommended_campaign, s.map_x, s.map_y
        FROM analytics.customer_profile p
        JOIN analytics.credit_decisions  d USING (customer_id)
        JOIN analytics.customer_segments s USING (customer_id)
    """)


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
    return query("""
        SELECT 'raw.credit_raw' AS table_name, COUNT(*) AS rows FROM raw.credit_raw
        UNION ALL SELECT 'staging.credit_clean', COUNT(*) FROM staging.credit_clean
        UNION ALL SELECT 'analytics.customer_monthly', COUNT(*) FROM analytics.customer_monthly
        UNION ALL SELECT 'analytics.customer_profile', COUNT(*) FROM analytics.customer_profile
        UNION ALL SELECT 'analytics.credit_decisions', COUNT(*) FROM analytics.credit_decisions
        UNION ALL SELECT 'analytics.customer_segments', COUNT(*) FROM analytics.customer_segments
    """)


def model_metrics(name: str) -> dict:
    path = MODELS_DIR / name
    return json.loads(path.read_text()) if path.exists() else {}
