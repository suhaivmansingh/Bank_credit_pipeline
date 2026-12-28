"""
Project-wide settings in one place.

Paths are the locations INSIDE the containers (see the "volumes" in docker-compose.yaml):
    your project folder           inside the container
    ./data                ->      /opt/airflow/data
    ./models              ->      /opt/airflow/models
They can be overridden with environment variables (useful for testing outside Docker).
"""
import os
from pathlib import Path

DATA_DIR   = Path(os.environ.get("BANK_DATA_DIR",   "/opt/airflow/data"))
MODELS_DIR = Path(os.environ.get("BANK_MODELS_DIR", "/opt/airflow/models"))

RAW_CSV = DATA_DIR / "raw" / "train.csv"

# Name of the Airflow Connection that points at the bank data warehouse.
# It is defined in docker-compose.yaml (AIRFLOW_CONN_BANK_WAREHOUSE).
WAREHOUSE_CONN_ID = "bank_warehouse"
