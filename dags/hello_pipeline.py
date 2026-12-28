"""
hello_pipeline — a learning DAG (Step 3.3)
==========================================

Purpose: learn how Airflow works before building the real pipeline.
It demonstrates:
  1. Defining a DAG and tasks with the TaskFlow API (@dag, @task)
  2. Dependencies: extract -> transform -> load
  3. XCom: passing a small value from one task to the next
  4. Retries: `transform` fails on its 1st attempt on purpose, then succeeds
  5. Logs: everything printed appears in each task's log in the UI

This DAG touches no real data. It can be deleted once the real pipeline exists.
"""

from datetime import datetime, timedelta

# Airflow 3: DAG-writing tools are imported from "airflow.sdk"
# (older tutorials use "airflow.decorators" — that's Airflow 2)
from airflow.sdk import dag, task, get_current_context


# -------------------------------------------------------------------------------
# The DAG: @dag turns the function below into a workflow definition.
# -------------------------------------------------------------------------------
@dag(
    dag_id="hello_pipeline",            # name shown in the UI (must be unique)
    description="Learning DAG: dependencies, XCom, retries and logs",
    schedule=None,                      # no schedule: only runs when triggered manually
    start_date=datetime(2026, 1, 1),    # required: earliest date a run can belong to
    catchup=False,                      # don't create runs for past dates
    tags=["learning"],                  # labels to filter DAGs in the UI
    default_args={                      # settings applied to EVERY task in this DAG
        "retries": 0,                   # by default: no retries
        "retry_delay": timedelta(seconds=10),
    },
)
def hello_pipeline():

    # ---------------------------------------------------------------------------
    # Task 1 — extract
    # Whatever a @task function RETURNS is saved as an XCom automatically.
    # Keep it small: a few numbers or strings, never a whole dataset.
    # ---------------------------------------------------------------------------
    @task
    def extract() -> dict:
        print("EXTRACT: pretending to read a CSV file...")
        summary = {"source": "train.csv", "rows": 100}
        print(f"EXTRACT: done. Passing this summary to the next task via XCom: {summary}")
        return summary

    # ---------------------------------------------------------------------------
    # Task 2 — transform
    # `retries=2` overrides the DAG default for this task only.
    # It fails deliberately on attempt 1 so you can watch:
    #     running -> up_for_retry (yellow) -> (10 s wait) -> running -> success
    # ---------------------------------------------------------------------------
    @task(retries=2)
    def transform(summary: dict) -> dict:
        context = get_current_context()          # information about the current run
        attempt = context["ti"].try_number       # "ti" = task instance; which attempt is this?
        print(f"TRANSFORM: attempt number {attempt}")
        print(f"TRANSFORM: received from extract via XCom: {summary}")

        if attempt == 1:
            # Simulates a temporary problem (e.g. database briefly unavailable)
            raise RuntimeError("Simulated failure on the first attempt — Airflow will retry")

        cleaned_rows = summary["rows"] - 3       # pretend 3 bad rows were removed
        print(f"TRANSFORM: removed 3 bad rows -> {cleaned_rows} rows remain")
        return {"rows_before": summary["rows"], "rows_after": cleaned_rows}

    # ---------------------------------------------------------------------------
    # Task 3 — load
    # ---------------------------------------------------------------------------
    @task
    def load(result: dict) -> None:
        print(f"LOAD: received from transform via XCom: {result}")
        print(f"LOAD: pretending to write {result['rows_after']} rows to the warehouse")
        print("LOAD: pipeline finished successfully")

    # ---------------------------------------------------------------------------
    # Wiring the tasks together.
    # Passing one task's output into the next task does TWO things at once:
    #   - sends the value through XCom
    #   - creates the dependency (the arrow) extract -> transform -> load
    # It is equivalent to writing:  extract_task >> transform_task >> load_task
    # ---------------------------------------------------------------------------
    extracted = extract()
    transformed = transform(extracted)
    load(transformed)


# Calling the function registers the DAG so Airflow can find it.
hello_pipeline()
