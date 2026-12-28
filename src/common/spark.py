"""
Creates the SparkSession used by every Spark task.

"Local mode" (master = local[*]) runs Spark inside this one container, using all CPU
cores it can see. On a real cluster, only the master address would change — the
transformation code stays the same. That is the scaling story for the interview.
"""
import os

from pyspark.sql import SparkSession


def get_spark(app_name: str) -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")                                   # all local CPU cores
        .config("spark.jars", os.environ.get("SPARK_JDBC_JAR", "/usr/share/java/postgresql.jar"))
        .config("spark.driver.memory", "2g")                  # memory for Spark's JVM
        .config("spark.sql.shuffle.partitions", "8")          # default 200 is meant for clusters
        .config("spark.ui.enabled", "false")                  # no Spark web UI needed
        .config("spark.driver.host", "localhost")             # avoid hostname issues in Docker
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )
