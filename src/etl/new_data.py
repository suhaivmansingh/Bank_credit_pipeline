"""
NEW CUSTOMERS — bring the new-customers file into the warehouse and clean it with the SAME rules.

Used by the score_new_data DAG. Input: samples/new_customers.csv, in the same raw format as
train.csv (one or more months per customer).

Steps
  1. extract_new        CSV -> raw.new_data_raw          (all text, as received)
  2. transform_new      Spark: the same clean() as the main pipeline (rules R1-R12),
                        then VALIDATION. Valid rows -> staging.new_data_clean
                        Rows that couldn't be repaired -> staging.new_data_rejects (+ reasons)
                        One row per problem -> staging.new_data_issues
                          (field, value in file, problem, why it can't be repaired, how to fix)

Why validation / quarantine:
  The cleaning repairs a customer's junk values from their OTHER months (e.g. ages
  33, 33, 8049 -> 33). A new customer with a single row has no other months, so an age of
  8049 can't be repaired. Instead of guessing, such rows are QUARANTINED with the reason,
  and only trustworthy rows are scored. A customer ID that already exists in the warehouse
  is also quarantined, so a customer is never counted twice.

The file is the complete list of new customers: every run replaces the previous results.
"""
import pandas as pd
from pyspark.sql import functions as F

from common.spark import get_spark
from common.warehouse import get_hook, jdbc_options
from etl.extract import load_csv_as_text
from etl.transform import clean

RAW_TABLE = "new_data_raw"                      # in schema raw
CLEAN_TABLE = "staging.new_data_clean"
REJECTS_TABLE_SCHEMA, REJECTS_TABLE_NAME = "staging", "new_data_rejects"
ISSUES_TABLE_NAME = "new_data_issues"           # in schema staging

# Plausible business ranges for scoring. (Broader than the EDA ranges: a new customer
# can legitimately be 60 years old; 8,049 or -500 is never valid.)
VALID_RANGES = {
    "age": (14, 100),
    "annual_income": (1, 1_000_000),
    "monthly_inhand_salary": (1, 100_000),
    "num_bank_accounts": (0, 20),
    "num_credit_card": (0, 20),
    "interest_rate": (0, 50),
    "num_of_loan": (0, 20),
    "num_of_delayed_payment": (0, 28),
    "num_credit_inquiries": (0, 17),
    "credit_history_months": (0, 600),
}


# Cleaned column -> (column name in the CSV, how a correct value looks). Used for the issue list.
FIELD_HELP = {
    "customer_id": ("Customer_ID", "a new, unique ID, e.g. CUS_NEW_011"),
    "month_num": ("Month", "a month name, e.g. December"),
    "month": ("Month", "a month name, e.g. December"),
    "age": ("Age", "the age in years, e.g. 35"),
    "occupation": ("Occupation", "the occupation, e.g. Engineer"),
    "annual_income": ("Annual_Income", "the yearly income as a number, e.g. 45000"),
    "monthly_inhand_salary": ("Monthly_Inhand_Salary", "the monthly take-home pay, e.g. 3500"),
    "num_bank_accounts": ("Num_Bank_Accounts", "a whole number from 0 to 20"),
    "num_credit_card": ("Num_Credit_Card", "a whole number from 0 to 20"),
    "interest_rate": ("Interest_Rate", "the card interest rate in %, from 0 to 50"),
    "num_of_loan": ("Num_of_Loan", "a whole number from 0 to 20"),
    "type_of_loan": ("Type_of_Loan", "the loan types, e.g. Auto Loan, Mortgage Loan"),
    "delay_from_due_date": ("Delay_from_due_date", "the average days of payment delay, e.g. 5"),
    "num_of_delayed_payment": ("Num_of_Delayed_Payment", "a whole number from 0 to 28"),
    "changed_credit_limit": ("Changed_Credit_Limit", "the % change of the credit limit, e.g. 4.5"),
    "num_credit_inquiries": ("Num_Credit_Inquiries", "a whole number from 0 to 17"),
    "credit_mix": ("Credit_Mix", "Good, Standard or Bad"),
    "outstanding_debt": ("Outstanding_Debt", "the outstanding debt as a number, e.g. 1200"),
    "credit_utilization_ratio": ("Credit_Utilization_Ratio", "the % of the limit used, e.g. 30"),
    "credit_history_months": ("Credit_History_Age", 'the length of credit history as "X Years and Y Months", '
                                                    'e.g. "15 Years and 4 Months"'),
    "payment_of_min_amount": ("Payment_of_Min_Amount", "Yes or No"),
    "total_emi_per_month": ("Total_EMI_per_month", "the monthly loan instalments, e.g. 150"),
    "amount_invested_monthly": ("Amount_invested_monthly", "the amount invested per month, e.g. 200"),
    "payment_behaviour": ("Payment_Behaviour", "e.g. Low_spent_Small_value_payments"),
    "monthly_balance": ("Monthly_Balance", "the monthly balance, e.g. 350"),
}
RAW_NAME = {"credit_history_months": "credit_history_age", "month_num": "month"}   # cleaned -> raw column


def build_issues(rejected: pd.DataFrame, raw: pd.DataFrame, known: set) -> pd.DataFrame:
    """One row per problem in a rejected row: which field, the value in the file, what is wrong,
    why the cleaning couldn't repair it, and what to change in the CSV."""
    months_per_customer = raw.groupby("customer_id")["month"].nunique().to_dict()
    raw_idx = raw.set_index(["customer_id", "month"])
    issues = []
    for _, row in rejected.iterrows():
        cid, month = row["customer_id"], row["month"]
        raw_row = raw_idx.loc[(cid, month)] if (cid, month) in raw_idx.index else pd.Series(dtype=object)
        if isinstance(raw_row, pd.DataFrame):
            raw_row = raw_row.iloc[0]
        n = months_per_customer.get(cid, 1)
        why = (f"The file has {n} month{'s' if n > 1 else ''} for this customer and none has a usable value, "
               f"so it can't be repaired from another month.")

        def add(field, problem, why_text, fix):
            csv_name, _ = FIELD_HELP.get(field, (field, ""))
            value = cid if field == "customer_id" else (raw_row.get(RAW_NAME.get(field, field)) if len(raw_row) else None)
            empty = value is None or pd.isna(value) or str(value).strip() == ""
            issues.append({"customer_id": cid, "month": month, "field": csv_name,
                           "value_in_file": "(empty or NA)" if empty else str(value),
                           "problem": problem, "why": why_text, "how_to_fix": fix})

        if cid in known:
            add("customer_id", "already an existing customer",
                "This file is for new customers only; existing customers come from train.csv.",
                "Use a new ID, or update the customer in train.csv and rerun bank_credit_pipeline.")
            continue
        for col in rejected.columns:
            if col in ("customer_id", "month", "reject_reason") or not pd.isna(row[col]):
                continue
            _, hint = FIELD_HELP.get(col, (col, "a valid value (see the other rows)"))
            add(col, "missing or unreadable", why, f"Enter {hint}.")
        for col, (low, high) in VALID_RANGES.items():
            if pd.notna(row.get(col)) and not low <= row[col] <= high:
                add(col, f"{row[col]:g} is outside the plausible range {low}-{high}", why,
                    f"Check the source and enter a value from {low} to {high}.")
    return pd.DataFrame(issues, columns=["customer_id", "month", "field", "value_in_file", "problem", "why",
                                         "how_to_fix"])


def extract_new(input_path) -> dict:
    rows = load_csv_as_text(input_path, RAW_TABLE)
    return {"file": input_path.name, "rows": rows}


def transform_new() -> dict:
    spark = get_spark("bank_new_data")
    try:
        opts = jdbc_options()
        raw = spark.read.format("jdbc").options(**opts).option("dbtable", f"raw.{RAW_TABLE}").load()
        cleaned = clean(raw)                                   # exactly the main pipeline's rules
        known = [r[0] for r in get_hook().get_records("SELECT customer_id FROM analytics.customer_profile")]

        # --- Validation: every value present, numbers inside plausible ranges ----------
        reasons = []
        for col in cleaned.columns:
            reasons.append(F.when(F.col(col).isNull(), F.lit(f"{col} missing")))
        for col, (low, high) in VALID_RANGES.items():
            reasons.append(F.when(~F.col(col).between(low, high),
                                  F.concat(F.lit(f"{col} = "), F.col(col).cast("string"),
                                           F.lit(f" outside {low}-{high}"))))
        reasons.append(F.when(F.col("customer_id").isin(known), F.lit("customer_id already exists")))
        checked = cleaned.withColumn("reject_reason", F.concat_ws("; ", *reasons)).cache()

        valid = checked.where("reject_reason = ''").drop("reject_reason")
        rejects = checked.where("reject_reason != ''")        # keeps the cleaned columns too
        n_valid, n_rejected = valid.count(), rejects.count()

        (valid.write.format("jdbc").options(**opts).option("dbtable", CLEAN_TABLE)
              .option("batchsize", 10_000).mode("overwrite").save())
        rejects_pd = rejects.toPandas()
        raw_pd = raw.select("customer_id", "month", *[c for c in raw.columns if c not in ("customer_id", "month")]
                            ).toPandas()
    finally:
        spark.stop()

    engine = get_hook().get_sqlalchemy_engine()
    rejects_pd.to_sql(REJECTS_TABLE_NAME, engine, schema=REJECTS_TABLE_SCHEMA, if_exists="replace", index=False)
    issues = build_issues(rejects_pd, raw_pd, set(known))
    issues.to_sql(ISSUES_TABLE_NAME, engine, schema=REJECTS_TABLE_SCHEMA, if_exists="replace", index=False)

    print(f"Valid rows: {n_valid:,} -> {CLEAN_TABLE}")
    print(f"Rejected rows: {n_rejected:,} -> {REJECTS_TABLE_SCHEMA}.{REJECTS_TABLE_NAME}")
    for _, r in rejects_pd.head(10).iterrows():
        print(f"  REJECTED {r.customer_id} ({r.month}): {r.reject_reason}")
    for _, r in issues.head(20).iterrows():
        print(f"  FIX {r.customer_id} {r.month} {r.field} = {r.value_in_file!r}: {r.problem} -> {r.how_to_fix}")
    return {"valid_rows": n_valid, "rejected_rows": n_rejected}
