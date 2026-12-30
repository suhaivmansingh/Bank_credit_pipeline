"""
score_new_data — score NEW customers with the trained models (manual trigger)
==============================================================================

    extract_new  ->  transform_new  ->  score_new  ->  update_customer_master

Input: samples/new_customers.csv (same raw format as train.csv)

  extract_new    CSV -> raw.new_data_raw (all text, as received)                  [pandas]
  transform_new  the SAME cleaning rules as the main pipeline, then validation:
                 valid rows -> staging.new_data_clean,
                 rows that can't be repaired -> staging.new_data_rejects (+ reason)  [PySpark]
  score_new      features + champion model + action rule + SHAP + segment
                 -> analytics.new_data_scores                                    [PySpark + ML]
  update_customer_master  existing + new customers -> analytics.all_customers       [SQL]

Key ideas
  * New customers go through the SAME pipeline code, not a copy.
  * The models are only APPLIED here (inference); new customers have no credit grade, so
    nothing is learned from them and the models don't change.
  * Requires the main DAG (bank_credit_pipeline) to have run once, so trained models exist.
  * Idempotent: the file is the complete list of new customers; every run replaces the results.
"""
from datetime import datetime, timedelta

from airflow.sdk import dag, task


@dag(
    dag_id="score_new_data",
    description="Score new customers with the trained credit model and segmentation",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["bank", "ml", "inference"],
    default_args={"retries": 1, "retry_delay": timedelta(seconds=30)},
)
def score_new_data():

    @task
    def extract_new() -> dict:
        from common.settings import NEW_CUSTOMERS_CSV
        from ml.decisions import MODEL_PATH

        if not MODEL_PATH.exists():
            raise FileNotFoundError("No trained model yet - run the bank_credit_pipeline DAG first")
        if not NEW_CUSTOMERS_CSV.exists():
            raise FileNotFoundError(f"{NEW_CUSTOMERS_CSV} not found")
        from etl.new_data import extract_new as run
        return run(NEW_CUSTOMERS_CSV)

    @task
    def transform_new(extract_result: dict) -> dict:
        print(f"Input from extract: {extract_result}")
        from etl.new_data import transform_new as run
        return run()

    @task
    def score_new(transform_result: dict) -> dict:
        print(f"Input from transform: {transform_result}")
        from ml.score_new import score_new as run
        return run()

    @task
    def update_customer_master(score_result: dict) -> dict:
        print(f"Input from scoring: {score_result}")
        from etl.customer_master import build_customer_master as run
        return run()

    update_customer_master(score_new(transform_new(extract_new())))


score_new_data()
