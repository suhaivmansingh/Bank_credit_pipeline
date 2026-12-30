"""
SCORE NEW CUSTOMERS — apply the trained models to new customers (inference only).

Input:  staging.new_data_clean (valid rows from etl/new_data.py)
Output: analytics.new_data_scores (one row per new customer, their latest month in the file)

For each customer, using their LATEST month in the file:
  * features            the same engineered features as the main pipeline (etl/load.py)
  * prediction + action champion model + the same action rule (ml/decisions.py)
  * reasons             top-3 SHAP reasons
  * segment + campaign  the saved K-Means model (ml/segmentation.py), plus the customer-map position

What this does NOT do: change the models. New customers have no real credit grade, so they
can only be scored, not learned from.
"""
import pandas as pd
from pyspark.sql import Window
from pyspark.sql import functions as F

from common.spark import get_spark
from common.warehouse import get_hook, jdbc_options
from etl.load import add_features
from ml.decisions import decide, explain, load_champion
from ml.segmentation import assign_segment

OUTPUT_SCHEMA, OUTPUT_NAME = "analytics", "new_data_scores"


def score_new() -> dict:
    # 1. Features with Spark (same code as the main pipeline), latest month per customer
    spark = get_spark("bank_score_new")
    try:
        clean = (spark.read.format("jdbc").options(**jdbc_options())
                      .option("dbtable", "staging.new_data_clean").load())
        latest = Window.partitionBy("customer_id").orderBy(F.desc("month_num"))
        rows = (add_features(clean)
                .withColumn("months_in_file", F.count("*").over(Window.partitionBy("customer_id")))
                .withColumn("rn", F.row_number().over(latest)).where("rn = 1").drop("rn"))
        df = rows.toPandas()
    finally:
        spark.stop()
    print(f"Scoring {len(df):,} new customers")

    # 2. Prediction, action, reasons and segment
    model, info = load_champion()
    hook = get_hook()
    if df.empty:
        print("No valid rows to score (all rejected?)")
        hook.run(f"DROP TABLE IF EXISTS {OUTPUT_SCHEMA}.{OUTPUT_NAME}")
        return {"customers_scored": 0}
    decisions = decide(df, model)
    reasons = explain(df, model, decisions)
    segments = assign_segment(df)

    # Keep every profile column, so new customers can join the customer master (all_customers)
    out = pd.concat([df, decisions, reasons, segments], axis=1)
    out["model_name"] = info["model_name"]
    out["scored_at"] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")

    # 3. Save: the file is the complete list of new customers, so replace (idempotent)
    out.to_sql(OUTPUT_NAME, hook.get_sqlalchemy_engine(), schema=OUTPUT_SCHEMA, if_exists="replace",
               index=False, method="multi", chunksize=1_000)
    hook.run(f"ALTER TABLE {OUTPUT_SCHEMA}.{OUTPUT_NAME} ADD PRIMARY KEY (customer_id)")

    summary = {
        "customers_scored": int(len(out)),
        "predicted": out["predicted_score"].value_counts().to_dict(),
        "actions": out["action"].value_counts().to_dict(),
        "segments": out["segment_name"].value_counts().to_dict(),
    }
    print(summary)
    for _, r in out.head(20).iterrows():
        print(f"  {r.customer_id}: {r.predicted_score} ({r.p_good:.0%} Good) -> {r.action}, "
              f"segment {r.segment_name}")
    return summary
