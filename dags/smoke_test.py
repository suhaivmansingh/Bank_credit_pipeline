"""
smoke_test — checks that the environment works (Step 3.4 + 3.5)
================================================================

A "smoke test" is a quick check that the basic plumbing works before real work starts
(the name comes from electronics: switch it on and see if smoke comes out).

Checks:
  1. check_mounts         the data/ and models/ folders are visible inside the container
  2. check_warehouse      Airflow can reach the warehouse and the 3 schemas exist
  3. spark_hello          Spark starts (Java OK) and can compute something
  4. spark_jdbc_roundtrip Spark can WRITE a table to the warehouse and READ it back

Run it once after building the image. All four tasks green = ready for the real pipeline.
"""
from datetime import datetime

from airflow.sdk import dag, task


@dag(
    dag_id="smoke_test",
    description="Checks mounts, warehouse connection, Spark and Spark<->Postgres",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["setup"],
)
def smoke_test():

    @task
    def check_mounts() -> dict:
        from common.settings import RAW_CSV, MODELS_DIR

        print(f"Looking for the dataset at {RAW_CSV}")
        if not RAW_CSV.exists():
            raise FileNotFoundError(f"{RAW_CSV} not found - is train.csv in data/raw/ ?")
        size_mb = RAW_CSV.stat().st_size / 1024**2
        print(f"Found train.csv ({size_mb:.1f} MB)")

        # Can we write to models/? (trained models will be saved here)
        test_file = MODELS_DIR / ".write_test"
        test_file.write_text("ok")
        test_file.unlink()
        print(f"{MODELS_DIR} is writable")
        return {"train_csv_mb": round(size_mb, 1)}

    @task
    def check_warehouse() -> list:
        from common.warehouse import get_hook

        rows = get_hook().get_records(
            "SELECT schema_name FROM information_schema.schemata "
            "WHERE schema_name IN ('raw', 'staging', 'analytics') ORDER BY schema_name"
        )
        schemas = [r[0] for r in rows]
        print(f"Schemas found in the warehouse: {schemas}")
        if schemas != ["analytics", "raw", "staging"]:
            raise RuntimeError("Expected schemas raw, staging, analytics - check warehouse/init/")
        return schemas

    @task
    def spark_hello() -> dict:
        from common.spark import get_spark

        spark = get_spark("smoke_test_hello")
        try:
            print(f"Spark version: {spark.version}")
            df = spark.range(1, 1_000_001)              # a table with numbers 1..1,000,000
            total = df.selectExpr("sum(id) AS total").collect()[0]["total"]
            print(f"Sum of 1..1,000,000 computed by Spark = {total}")
            assert total == 500_000_500_000, "Spark returned a wrong result"
            return {"spark_version": spark.version, "sum": int(total)}
        finally:
            spark.stop()                                # always release the JVM's memory

    @task
    def spark_jdbc_roundtrip() -> dict:
        from common.spark import get_spark
        from common.warehouse import get_hook, jdbc_options

        spark = get_spark("smoke_test_jdbc")
        try:
            opts = jdbc_options()
            sample = spark.createDataFrame(
                [(1, "Poor"), (2, "Standard"), (3, "Good")], ["id", "credit_score"]
            )
            # WRITE: Spark -> PostgreSQL table staging.smoke_test
            (sample.write.format("jdbc").options(**opts)
                   .option("dbtable", "staging.smoke_test").mode("overwrite").save())
            print("Wrote 3 rows to staging.smoke_test")

            # READ it back
            back = (spark.read.format("jdbc").options(**opts)
                         .option("dbtable", "staging.smoke_test").load())
            n = back.count()
            print(f"Read back {n} rows from staging.smoke_test")
            assert n == 3, "Round trip failed"
        finally:
            spark.stop()

        get_hook().run("DROP TABLE IF EXISTS staging.smoke_test")   # leave no test tables behind
        print("Dropped staging.smoke_test - warehouse left clean")
        return {"rows_roundtrip": n}

    # mounts and warehouse checks first, then Spark alone, then Spark + warehouse
    [check_mounts(), check_warehouse()] >> spark_hello() >> spark_jdbc_roundtrip()


smoke_test()
