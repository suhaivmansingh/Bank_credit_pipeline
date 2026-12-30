"""
Project-wide settings in one place.

Paths are the locations INSIDE the containers (see the "volumes" in docker-compose.yaml):
    your project folder           inside the container
    ./data                ->      /opt/airflow/data
    ./models              ->      /opt/airflow/models
    ./samples             ->      /opt/airflow/samples
They can be overridden with environment variables (useful for testing outside Docker).
"""
import os
from pathlib import Path

DATA_DIR    = Path(os.environ.get("BANK_DATA_DIR",    "/opt/airflow/data"))
MODELS_DIR  = Path(os.environ.get("BANK_MODELS_DIR",  "/opt/airflow/models"))
SAMPLES_DIR = Path(os.environ.get("BANK_SAMPLES_DIR", "/opt/airflow/samples"))

RAW_CSV = DATA_DIR / "raw" / "train.csv"

NEW_CUSTOMERS_CSV = SAMPLES_DIR / "new_customers.csv"   # input of the score_new_data DAG

# Name of the Airflow Connection that points at the bank data warehouse.
# It is defined in docker-compose.yaml (AIRFLOW_CONN_BANK_WAREHOUSE).
WAREHOUSE_CONN_ID = "bank_warehouse"
