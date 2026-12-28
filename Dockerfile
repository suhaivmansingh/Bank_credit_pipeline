# =====================================================================
# Custom Airflow image for the Bank Credit Pipeline
# ---------------------------------------------------------------------
# The official image has Airflow only. Our tasks also need:
#   - Java          -> Spark runs on the Java Virtual Machine (JVM)
#   - JDBC driver   -> lets Spark read/write PostgreSQL tables
#   - Python libs   -> PySpark, pandas, scikit-learn, XGBoost, SHAP (requirements.txt)
#
# Build:  docker compose build      (docker-compose.yaml points here with "build: .")
# =====================================================================

# Start FROM the official image, same version as before
FROM apache/airflow:3.4.1

# ---- System packages: need administrator (root) rights ---------------
USER root

# The official image is based on Debian 13 ("trixie"), whose Java is version 21.
# PySpark 4.x supports Java 17 and 21.
#   openjdk-21-jre-headless   Java runtime without graphics (servers don't need them)
#   libpostgresql-jdbc-java   PostgreSQL JDBC driver -> /usr/share/java/postgresql.jar
#   procps                    the "ps" command, used by Spark's helper scripts
# The last lines clean apt's download cache to keep the image smaller.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        openjdk-21-jre-headless \
        libpostgresql-jdbc-java \
        procps \
    && apt-get autoremove -yqq --purge \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Tell Spark where Java and the JDBC driver are
ENV JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
ENV SPARK_JDBC_JAR=/usr/share/java/postgresql.jar

# ---- Python packages: installed as the normal "airflow" user ---------
USER airflow

COPY requirements.txt /requirements.txt

# Listing "apache-airflow==<current version>" alongside our packages stops pip from
# accidentally upgrading or downgrading Airflow while installing them.
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" -r /requirements.txt
