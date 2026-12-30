"""
TRANSFORM — clean the raw data with PySpark, applying cleaning rules R1-R12 from the EDA.

Source: raw.credit_raw  (all text)   ->   Target: staging.credit_clean  (typed, clean)

Each step below is labelled with its rule number from docs/02-eda.md (Section 10).
The order matters: first turn every kind of junk into a proper missing value (R1-R3),
then repair and fill (R4-R10), then drop sensitive columns (R11).

Key Spark idea used here — per-customer statistics in ONE pass:
  Every customer has 8 monthly rows. To fix a value we need the customer's OTHER months,
  e.g. "the most frequent age of this customer" (mode) or "the median of their delayed
  payments". All of these statistics are computed together in a single groupBy
  (one row per customer, ~20 statistics), then JOINED back onto the 8 monthly rows once.

  Why one pass: an earlier version did one join per column (16 joins). Spark builds a
  plan of every step before running it, and 16 chained joins made that plan so large the
  JVM ran out of memory. One aggregation + one join is both simpler and much faster.
"""
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from common.spark import get_spark
from common.warehouse import jdbc_options

SOURCE_TABLE = "raw.credit_raw"
TARGET_TABLE = "staging.credit_clean"

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

# Columns that should be numbers (all arrive as text in the raw layer)
NUMERIC_COLS = [
    "age", "annual_income", "monthly_inhand_salary", "num_bank_accounts", "num_credit_card",
    "interest_rate", "num_of_loan", "delay_from_due_date", "num_of_delayed_payment",
    "changed_credit_limit", "num_credit_inquiries", "outstanding_debt",
    "credit_utilization_ratio", "total_emi_per_month", "amount_invested_monthly",
    "monthly_balance",
]

# R2: placeholder values that really mean "missing"
PLACEHOLDERS = {
    "occupation": "_______",
    "credit_mix": "_",
    "payment_behaviour": "!@9#%8",
    "payment_of_min_amount": "NM",          # "Not Mentioned"
}

# R4: columns that are stable per customer -> replace with the customer's mode
STABLE_COLS = [
    "age", "annual_income", "monthly_inhand_salary", "num_bank_accounts", "num_credit_card",
    "interest_rate", "num_of_loan", "total_emi_per_month",
    "occupation", "credit_mix", "payment_of_min_amount",
]

# R6: valid ranges for month-varying counts (natural breaks found in EDA Section 4.4)
VALID_RANGES = {
    "num_of_delayed_payment": (0, 28),
    "num_credit_inquiries": (0, 17),
}

# R7: month-varying numbers whose remaining gaps get the customer's median
MEDIAN_FILL_COLS = [
    "num_of_delayed_payment", "num_credit_inquiries", "changed_credit_limit",
    "amount_invested_monthly", "monthly_balance",
]

# Whole-number columns (stored as integers in the clean table)
INT_COLS = [
    "age", "num_bank_accounts", "num_credit_card", "interest_rate", "num_of_loan",
    "delay_from_due_date", "num_of_delayed_payment", "num_credit_inquiries",
    "credit_history_months",
]


# ---------------------------------------------------------------------------------
# The transformation
# ---------------------------------------------------------------------------------
def clean(raw: DataFrame) -> DataFrame:
    df = raw

    # R1 — strip stray "_" and convert text to numbers.
    # try_cast returns NULL (missing) instead of failing when a value isn't a number,
    # e.g. Changed_Credit_Limit "_" -> "" -> NULL.
    for c in NUMERIC_COLS:
        df = df.withColumn(c, F.regexp_replace(F.col(c), r"^_+|_+$", "").try_cast("double"))

    # R2 — placeholders -> missing
    for c, placeholder in PLACEHOLDERS.items():
        df = df.withColumn(c, F.when(F.col(c) == placeholder, None).otherwise(F.col(c)))

    # R3 — sentinel values -> missing
    df = df.withColumn("amount_invested_monthly",
                       F.when(F.col("amount_invested_monthly") == 10000, None)
                        .otherwise(F.col("amount_invested_monthly")))
    df = df.withColumn("monthly_balance",
                       F.when(F.col("monthly_balance") < 0, None).otherwise(F.col("monthly_balance")))

    # R3b — logically impossible values -> missing (EDA Section 3.6), BEFORE the customer
    # statistics below. Otherwise, with few months per customer, a junk value can tie with
    # the real one in the mode (e.g. loans -100, -100, 3, 3) and win the tie-break.
    df = df.withColumn("age", F.when(F.col("age").between(0, 100), F.col("age")).otherwise(None))
    df = df.withColumn("num_of_loan", F.when(F.col("num_of_loan") >= 0, F.col("num_of_loan")).otherwise(None))

    # R6 — month-varying counts outside the valid range -> missing
    # (done before the statistics below, so junk can't distort the customer medians)
    for c, (low, high) in VALID_RANGES.items():
        df = df.withColumn(c, F.when(F.col(c).between(low, high), F.col(c)).otherwise(None))

    # R9 (part 1) — "22 Years and 1 Months" -> 265 months; month name -> number 1..12
    df = df.withColumn("month_num",
                       F.array_position(F.array(*[F.lit(m) for m in MONTHS]), F.col("month")).cast("int"))
    years = F.regexp_extract("credit_history_age", r"(\d+) Years", 1).try_cast("int")
    months = F.regexp_extract("credit_history_age", r"(\d+) Months", 1).try_cast("int")
    df = df.withColumn("credit_history_months", years * 12 + months).drop("credit_history_age")

    # ONE pass over the data: every per-customer statistic we need, one row per customer.
    #   mode(c, True)  -> most frequent non-missing value; ties -> smallest (deterministic)
    #   median(c)      -> middle value of the customer's non-missing values
    #   max(history - month_num) -> the customer's credit-history "start point" (R9)
    stats = df.groupBy("customer_id").agg(
        *[F.mode(c, True).alias(f"{c}__mode") for c in STABLE_COLS + ["payment_behaviour"]],
        *[F.median(c).alias(f"{c}__median") for c in MEDIAN_FILL_COLS],
        F.max(F.col("credit_history_months") - F.col("month_num")).alias("history__start"),
    )
    df = df.join(stats, on="customer_id", how="left")     # the ONE join

    # R4 — stable columns -> customer's mode on EVERY row (removes junk AND fills gaps)
    for c in STABLE_COLS:
        df = df.withColumn(c, F.col(f"{c}__mode"))

    # R5 — no negative bank accounts
    df = df.withColumn("num_bank_accounts", F.greatest(F.col("num_bank_accounts"), F.lit(0.0)))

    # R7 — remaining gaps in month-varying numbers -> customer's median (only the gaps)
    for c in MEDIAN_FILL_COLS:
        df = df.withColumn(c, F.coalesce(F.col(c), F.col(f"{c}__median")))

    # R8 — payment behaviour gaps -> customer's most frequent behaviour (only the gaps;
    # known months keep their own value, because behaviour genuinely changes monthly)
    df = df.withColumn("payment_behaviour",
                       F.coalesce("payment_behaviour", "payment_behaviour__mode"))

    # R9 (part 2) — rebuild missing history exactly: start point + month number
    df = df.withColumn("credit_history_months",
                       F.coalesce("credit_history_months", F.col("history__start") + F.col("month_num")))

    # Remove the helper statistic columns
    df = df.drop(*[c for c in df.columns if "__" in c])

    # R10 — blank loan type means the customer has no loans
    df = df.withColumn("type_of_loan", F.coalesce("type_of_loan", F.lit("No Loan")))

    # R11 — drop the row ID and personal data (PII); drop raw-layer audit columns
    df = df.drop("id", "name", "ssn", "_source_file", "_loaded_at")

    # R12 — negative delay_from_due_date (paid early) is valid: intentionally untouched.

    # Final types: whole-number columns as integers (medians of counts are rounded)
    for c in INT_COLS:
        df = df.withColumn(c, F.round(F.col(c)).cast("int"))

    # Column order: keys first, target last (new data to be scored has no target column)
    first = ["customer_id", "month", "month_num"]
    last = ["credit_score"] if "credit_score" in df.columns else []
    middle = [c for c in df.columns if c not in first + last]
    return df.select(*first, *middle, *last)


def transform_spark() -> dict:
    spark = get_spark("bank_transform")
    try:
        opts = jdbc_options()
        raw = (spark.read.format("jdbc").options(**opts)
                    .option("dbtable", SOURCE_TABLE).load())
        print(f"Read {raw.count():,} rows from {SOURCE_TABLE}")

        clean_df = clean(raw).cache()       # cache: keep the result in memory, it's used 3 times
        rows = clean_df.count()
        customers = clean_df.select("customer_id").distinct().count()
        nulls = {c: n for c, n in clean_df.select(
                    [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in clean_df.columns]
                 ).first().asDict().items() if n}
        print(f"Cleaned: {rows:,} rows, {customers:,} customers, {len(clean_df.columns)} columns")
        print(f"Columns still containing missing values: {nulls or 'none'}")

        (clean_df.write.format("jdbc").options(**opts)
                 .option("dbtable", TARGET_TABLE)
                 .option("batchsize", 10_000)
                 .mode("overwrite")            # replace the table -> idempotent
                 .save())
        print(f"Wrote {TARGET_TABLE}")
        return {"table": TARGET_TABLE, "rows": rows, "customers": customers,
                "columns": len(clean_df.columns), "nulls": nulls}
    finally:
        spark.stop()
