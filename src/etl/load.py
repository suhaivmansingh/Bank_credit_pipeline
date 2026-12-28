"""
LOAD — build the final analytics tables (the "gold" layer) from the cleaned data.

Source: staging.credit_clean
Targets:
  analytics.customer_monthly  — one row per customer per month (100,000 rows)
                                = clean data + engineered features. Used to train the ML model.
  analytics.customer_profile  — one row per customer (12,500 rows) = their LATEST month,
                                plus a few history summaries. Used by the dashboard and clustering.

Engineered features (EDA Section 10.1) express banking logic directly:
  debt_to_income   outstanding debt / annual income       (classic lending ratio)
  emi_to_salary    monthly loan instalments / monthly pay  (share of pay already committed)
  spend_level      "Low"/"High"        } split out of payment_behaviour,
  payment_size     "Small"/"Medium"/"Large" } e.g. "Low_spent_Small_value_payments"
  has_<loan_type>  1/0 flag per loan type
  is_minor         1 if age < 18 -> business rule: not eligible for credit
"""
import re

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from common.spark import get_spark
from common.warehouse import get_hook, jdbc_options

SOURCE_TABLE = "staging.credit_clean"
MONTHLY_TABLE = "analytics.customer_monthly"
PROFILE_TABLE = "analytics.customer_profile"

LOAN_TYPES = ["Auto Loan", "Credit-Builder Loan", "Debt Consolidation Loan", "Home Equity Loan",
              "Mortgage Loan", "Not Specified", "Payday Loan", "Personal Loan", "Student Loan"]


def loan_flag_name(loan_type: str) -> str:
    """'Credit-Builder Loan' -> 'has_credit_builder_loan'"""
    return "has_" + re.sub(r"[^a-z]+", "_", loan_type.lower()).strip("_")


def add_features(df: DataFrame) -> DataFrame:
    df = (df
          .withColumn("debt_to_income", F.round(F.try_divide("outstanding_debt", "annual_income"), 4))
          .withColumn("emi_to_salary", F.round(F.try_divide("total_emi_per_month", "monthly_inhand_salary"), 4))
          .withColumn("spend_level", F.regexp_extract("payment_behaviour", r"^(Low|High)_spent", 1))
          .withColumn("payment_size", F.regexp_extract("payment_behaviour", r"_(Small|Medium|Large)_value", 1))
          .withColumn("is_minor", (F.col("age") < 18).cast("int")))
    for loan in LOAN_TYPES:
        df = df.withColumn(loan_flag_name(loan), F.col("type_of_loan").contains(loan).cast("int"))
    return df


def build_profile(monthly: DataFrame) -> DataFrame:
    """Latest month per customer + how their score behaved over the observed months."""
    per_customer = Window.partitionBy("customer_id")
    latest = Window.partitionBy("customer_id").orderBy(F.desc("month_num"))
    history = monthly.groupBy("customer_id").agg(
        F.count("*").alias("months_observed"),
        F.sum((F.col("credit_score") == "Poor").cast("int")).alias("months_poor"),
        F.sum((F.col("credit_score") == "Good").cast("int")).alias("months_good"),
        F.countDistinct("credit_score").alias("distinct_scores"),
    )
    return (monthly.withColumn("rn", F.row_number().over(latest))
                   .where("rn = 1").drop("rn")
                   .join(history, on="customer_id", how="left"))


def write_table(df: DataFrame, table: str, opts: dict) -> None:
    (df.write.format("jdbc").options(**opts)
       .option("dbtable", table).option("batchsize", 10_000)
       .mode("overwrite").save())                       # replace -> idempotent


def load_analytics() -> dict:
    spark = get_spark("bank_load")
    try:
        opts = jdbc_options()
        clean = spark.read.format("jdbc").options(**opts).option("dbtable", SOURCE_TABLE).load()

        monthly = add_features(clean).cache()
        profile = build_profile(monthly).cache()
        n_monthly, n_profile = monthly.count(), profile.count()
        n_minors = profile.where("is_minor = 1").count()

        write_table(monthly, MONTHLY_TABLE, opts)
        print(f"Wrote {MONTHLY_TABLE}: {n_monthly:,} rows, {len(monthly.columns)} columns")
        write_table(profile, PROFILE_TABLE, opts)
        print(f"Wrote {PROFILE_TABLE}: {n_profile:,} rows ({n_minors:,} minors flagged)")
    finally:
        spark.stop()

    # Primary keys: guarantee uniqueness and make dashboard look-ups by customer fast.
    # (Spark's JDBC writer creates plain tables, so keys are added afterwards with SQL.)
    hook = get_hook()
    hook.run(f"ALTER TABLE {MONTHLY_TABLE} ADD PRIMARY KEY (customer_id, month_num)")
    hook.run(f"ALTER TABLE {PROFILE_TABLE} ADD PRIMARY KEY (customer_id)")
    print("Primary keys added")

    return {"customer_monthly_rows": n_monthly, "customer_profile_rows": n_profile,
            "minors_flagged": n_minors}
