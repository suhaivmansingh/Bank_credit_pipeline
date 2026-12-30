r"""
bank_credit_pipeline — the main pipeline: ETL + machine learning
=================================================================

    extract_raw -> transform_spark -> load_analytics -> quality_checks -> train_credit_model -> score_customers --> build_customer_master
                                                                       \-> segment_customers ------------------/   (in parallel)

  extract_raw      CSV -> raw.credit_raw (all text, as received)               [pandas]
  transform_spark  raw -> staging.credit_clean (cleaning rules R1-R12)         [PySpark]
  load_analytics   staging -> analytics.customer_monthly + customer_profile    [PySpark]
  quality_checks   row counts, no missing values, valid ranges, PII removed    [SQL]
  train_credit_model  LR baseline vs XGBoost, split by customer; champion/challenger   [scikit-learn]
  score_customers     predicted grade, action (limit increase / keep / monitor), SHAP reasons -> analytics.credit_decisions
  segment_customers   K-Means segments + campaigns -> analytics.customer_segments / segment_profiles
  build_customer_master  existing + new customers in one table -> analytics.all_customers      [SQL]

The DAG file only WIRES the steps together; the logic lives in src/etl/ and src/ml/.
That keeps this file short, and the logic can be read (and tested) on its own.

Every task replaces its output table, so the whole DAG is idempotent: trigger it again,
or Clear any task, and the result is the same — no duplicates.

The credit model and the segmentation don't depend on each other, so they run in parallel
after the quality checks; the customer master waits for both.
"""
from datetime import datetime, timedelta

from airflow.sdk import dag, task


@dag(
    dag_id="bank_credit_pipeline",
    description="Bank credit pipeline: raw CSV -> warehouse -> credit actions + customer segments",
    schedule=None,                       # triggered manually
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["bank", "etl", "ml"],
    default_args={
        "retries": 1,                    # one automatic retry for temporary problems
        "retry_delay": timedelta(seconds=30),
    },
)
def bank_credit_pipeline():

    @task
    def extract_raw() -> dict:
        from etl.extract import extract_raw as run
        return run()

    @task
    def transform_spark(extract_result: dict) -> dict:
        print(f"Input from extract: {extract_result}")
        from etl.transform import transform_spark as run
        return run()

    @task
    def load_analytics(transform_result: dict) -> dict:
        print(f"Input from transform: {transform_result}")
        from etl.load import load_analytics as run
        return run()

    @task
    def quality_checks(load_result: dict) -> dict:
        print(f"Input from load: {load_result}")
        from etl.checks import run_quality_checks as run
        return run()

    @task
    def train_credit_model(checks_result: dict) -> dict:
        print(f"Input from quality checks: {checks_result}")
        from ml.train_credit import train_credit_model as run
        return run()

    @task
    def score_customers(train_result: dict) -> dict:
        print(f"Input from training: {train_result}")
        from ml.decisions import score_customers as run
        return run()

    @task
    def segment_customers(checks_result: dict) -> dict:
        print(f"Input from quality checks: {checks_result}")
        from ml.segmentation import segment_customers as run
        return run()

    @task
    def build_customer_master(score_result: dict, segment_result: dict) -> dict:
        print(f"Inputs: {score_result} | {segment_result}")
        from etl.customer_master import build_customer_master as run
        return run()

    checks = quality_checks(load_analytics(transform_spark(extract_raw())))
    scored = score_customers(train_credit_model(checks))     # branch 1: credit actions
    segmented = segment_customers(checks)                    # branch 2: segmentation (parallel)
    build_customer_master(scored, segmented)                 # joins both branches


bank_credit_pipeline()
