"""
Access to the bank data warehouse (PostgreSQL).

Two ways in, for two kinds of work:
  - get_hook()      -> Airflow's PostgresHook: run SQL, get a SQLAlchemy engine for pandas
  - jdbc_options()  -> connection details in the format Spark's JDBC reader/writer expects

Credentials are never written here: they come from the Airflow Connection "bank_warehouse".
"""
from airflow.providers.postgres.hooks.postgres import PostgresHook

from common.settings import WAREHOUSE_CONN_ID


def get_hook() -> PostgresHook:
    """Airflow hook for the warehouse (reads the 'bank_warehouse' connection)."""
    return PostgresHook(postgres_conn_id=WAREHOUSE_CONN_ID)


def jdbc_options() -> dict:
    """Connection details for Spark: url, user, password, driver."""
    conn = get_hook().get_connection(WAREHOUSE_CONN_ID)
    return {
        "url": f"jdbc:postgresql://{conn.host}:{conn.port or 5432}/{conn.schema}",
        "user": conn.login,
        "password": conn.password,
        "driver": "org.postgresql.Driver",
    }
