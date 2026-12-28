"""
Feature definitions shared by training, scoring and the dashboard.

Keeping the feature list in ONE place guarantees the model is always given the same
columns, in the same form, at training time and at prediction time.

Feature choices (from the EDA, docs/02-eda.md):
  * Customer_ID, Month          excluded by design (memorisation / doesn't generalise)
  * monthly_inhand_salary       excluded: near-duplicate of annual_income (r = 0.99)
                                (still used by the decision layer for repayment capacity)
  * occupation                  excluded: no relationship with credit score in the EDA,
                                and using occupation for lending decisions raises fairness concerns
  * loan-type flags             excluded: weak; the NUMBER of loans carries the signal
"""
import pandas as pd

TARGET = "credit_score"
CLASSES = ["Poor", "Standard", "Good"]          # class index 0, 1, 2 (ordered worst -> best)

NUMERIC_FEATURES = [
    "age", "annual_income", "num_bank_accounts", "num_credit_card", "interest_rate",
    "num_of_loan", "delay_from_due_date", "num_of_delayed_payment", "changed_credit_limit",
    "num_credit_inquiries", "outstanding_debt", "credit_utilization_ratio",
    "credit_history_months", "total_emi_per_month", "amount_invested_monthly",
    "monthly_balance", "debt_to_income", "emi_to_salary",
]
CATEGORICAL_FEATURES = ["credit_mix", "payment_of_min_amount", "spend_level", "payment_size"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Human-readable names, used in decision reasons and the dashboard
FRIENDLY_NAMES = {
    "age": "Age", "annual_income": "Annual income", "num_bank_accounts": "Number of bank accounts",
    "num_credit_card": "Number of credit cards", "interest_rate": "Interest rate",
    "num_of_loan": "Number of loans", "delay_from_due_date": "Days of payment delay",
    "num_of_delayed_payment": "Number of delayed payments", "changed_credit_limit": "Change in credit limit",
    "num_credit_inquiries": "Number of credit inquiries", "outstanding_debt": "Outstanding debt",
    "credit_utilization_ratio": "Credit utilisation", "credit_history_months": "Length of credit history",
    "total_emi_per_month": "Monthly loan instalments", "amount_invested_monthly": "Monthly investment",
    "monthly_balance": "Monthly balance", "debt_to_income": "Debt-to-income ratio",
    "emi_to_salary": "Instalments-to-salary ratio", "credit_mix": "Credit mix",
    "payment_of_min_amount": "Pays only minimum amount", "spend_level": "Spending level",
    "payment_size": "Payment size",
}


def load_table(table: str) -> pd.DataFrame:
    """Read a warehouse table into pandas (small enough for memory: <= 100k rows)."""
    # Imported here (not at the top) so this module also works without Airflow,
    # e.g. in the dashboard container, which only needs the feature definitions.
    from common.warehouse import get_hook
    engine = get_hook().get_sqlalchemy_engine()
    return pd.read_sql(f"SELECT * FROM {table}", engine)


def encode_target(scores: pd.Series) -> pd.Series:
    """'Poor'/'Standard'/'Good' -> 0/1/2"""
    return scores.map({c: i for i, c in enumerate(CLASSES)})


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same engineered features as the Spark load step (src/etl/load.py), in pandas.
    Used to score NEW applicants in the dashboard, so they get identical inputs."""
    df = df.copy()
    df["debt_to_income"] = (df["outstanding_debt"] / df["annual_income"]).round(4)
    df["emi_to_salary"] = (df["total_emi_per_month"] / df["monthly_inhand_salary"]).round(4)
    df["is_minor"] = (df["age"] < 18).astype(int)
    return df
