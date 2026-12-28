"""
DECISION LAYER — turns model probabilities into transparent lending decisions.

ML answers "how risky is this customer?"; clear business rules answer "what do we do?".
Keeping the rules outside the model makes every decision explainable and easy to change
(a bank's credit policy changes far more often than its model).

For every customer (the latest month in analytics.customer_profile):

1. PROBABILITIES   p_poor, p_standard, p_good from the champion model
2. RISK SCORE      score = p_good + 0.5 * p_standard            (0 = surely Poor, 1 = surely Good)
3. RISK TIER       A >= 0.75 | B >= 0.50 | C >= 0.30 | D < 0.30
4. DECISION        A: Approve | B: Approve (reduced limit) | C: Manual review | D: Reject
                   + business override: customers under 18 are NOT ELIGIBLE, whatever the model says
5. CREDIT LIMIT    repayment capacity = 40% of monthly salary - existing monthly instalments (EMI)
                   limit = capacity x months (A: 12, B: 6), capped at 3x monthly salary,
                   rounded down to the nearest 100. C, D and minors: 0
6. LIMIT INCREASE  flagged for tier A customers already using >= 35% of their current credit
7. REASONS         top 3 factors behind the decision, from SHAP values
                   (SHAP splits each prediction into the contribution of every feature)

Output table: analytics.credit_decisions (one row per customer)
"""
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from common.settings import MODELS_DIR
from ml.features import CATEGORICAL_FEATURES, CLASSES, FEATURES, FRIENDLY_NAMES

# Same paths as in train_credit.py (not imported from there, so this module stays light:
# the dashboard imports it to score new applicants and has no Airflow installed)
MODEL_PATH = MODELS_DIR / "credit_model.joblib"
METRICS_PATH = MODELS_DIR / "credit_model_metrics.json"

OUTPUT_TABLE_SCHEMA, OUTPUT_TABLE_NAME = "analytics", "credit_decisions"

# ---- Credit policy (business rules) -------------------------------------------------
TIERS = [  # (tier, minimum risk score, decision, limit months)
    ("A", 0.75, "Approve", 12),
    ("B", 0.50, "Approve (reduced limit)", 6),
    ("C", 0.30, "Manual review", 0),
    ("D", 0.00, "Reject", 0),
]
MAX_EMI_SHARE = 0.40             # at most 40% of monthly salary may go to loan repayments
LIMIT_CAP_X_SALARY = 3           # limit never exceeds 3x monthly salary
LIMIT_INCREASE_UTILISATION = 35  # % credit used, for the limit-increase flag
MIN_AGE = 18


def load_champion():
    return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text())


def risk_tier(score: float):
    for tier, minimum, decision, months in TIERS:
        if score >= minimum:
            return tier, decision, months
    return TIERS[-1][0], TIERS[-1][2], 0


def decide(df: pd.DataFrame, model) -> pd.DataFrame:
    """Apply the model and the credit policy to any number of customers / applicants."""
    proba = model.predict_proba(df[FEATURES])
    out = pd.DataFrame({
        "p_poor": proba[:, 0].round(4),
        "p_standard": proba[:, 1].round(4),
        "p_good": proba[:, 2].round(4),
    }, index=df.index)
    out["predicted_score"] = [CLASSES[i] for i in proba.argmax(axis=1)]
    out["risk_score"] = (out["p_good"] + 0.5 * out["p_standard"]).round(4)

    tiers = out["risk_score"].apply(risk_tier)
    out["risk_tier"] = [t[0] for t in tiers]
    out["decision"] = [t[1] for t in tiers]
    months = np.array([t[2] for t in tiers])

    capacity = (MAX_EMI_SHARE * df["monthly_inhand_salary"] - df["total_emi_per_month"]).clip(lower=0)
    limit = np.minimum(capacity * months, LIMIT_CAP_X_SALARY * df["monthly_inhand_salary"])
    out["repayment_capacity"] = capacity.round(2)
    out["credit_limit"] = (np.floor(limit / 100) * 100).astype(int)

    out["limit_increase_eligible"] = ((out["risk_tier"] == "A") &
                                      (df["credit_utilization_ratio"] >= LIMIT_INCREASE_UTILISATION)).astype(int)

    # Business override: minors are never eligible, regardless of the model
    minor = df["age"] < MIN_AGE
    out.loc[minor, "decision"] = "Not eligible (under 18)"
    out.loc[minor, ["credit_limit", "limit_increase_eligible"]] = 0
    return out


def explain(df: pd.DataFrame, model, decisions: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    """Top factors per customer from SHAP values for the 'Good' class.
    Positive SHAP value = pushes towards Good; negative = pushes away from Good.
    Approved customers get the factors that helped most; others the factors that hurt most."""
    import shap

    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    X = prep.transform(df[FEATURES])
    sv = shap.TreeExplainer(clf).shap_values(X)              # shape: (rows, columns, classes)
    good = sv[:, :, CLASSES.index("Good")]

    # One-hot columns (e.g. cat__credit_mix_Bad) -> sum back to their original feature
    names = prep.get_feature_names_out()
    feature_of = []
    for n in names:
        base = n.split("__", 1)[1]
        for f in CATEGORICAL_FEATURES:
            if base.startswith(f + "_"):
                base = f
        feature_of.append(base)
    contrib = pd.DataFrame(good, columns=feature_of, index=df.index).T.groupby(level=0).sum().T

    approved = decisions["decision"].str.startswith("Approve")
    reasons = []
    for idx, row in contrib.iterrows():
        ordered = row.sort_values(ascending=not approved[idx])        # helped-most or hurt-most first
        texts = []
        for feat, value in ordered.head(top_n).items():
            shown = df.at[idx, feat]
            shown = f"{shown:,.2f}".rstrip("0").rstrip(".") if isinstance(shown, (int, float, np.number)) else shown
            effect = "raises" if value > 0 else "lowers"
            texts.append(f"{FRIENDLY_NAMES.get(feat, feat)} = {shown} ({effect} the score)")
        reasons.append(texts + [None] * (top_n - len(texts)))
    return pd.DataFrame(reasons, index=df.index, columns=[f"reason_{i + 1}" for i in range(top_n)])


def score_customers() -> dict:
    from common.warehouse import get_hook          # Airflow-dependent: imported only here
    from ml.features import load_table

    model, info = load_champion()
    profile = load_table("analytics.customer_profile")
    print(f"Scoring {len(profile):,} customers with champion {info['model_name']} "
          f"(macro F1 {info['metrics']['macro_f1']}, trained {info['trained_at']})")

    decisions = decide(profile, model)
    reasons = explain(profile, model, decisions)

    result = pd.concat([
        profile[["customer_id", "age", "occupation", "monthly_inhand_salary", "total_emi_per_month",
                 "credit_utilization_ratio", "credit_score"]].rename(columns={"credit_score": "actual_score"}),
        decisions, reasons,
    ], axis=1)
    result["model_name"] = info["model_name"]
    result["model_trained_at"] = info["trained_at"]
    result["scored_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    engine = get_hook().get_sqlalchemy_engine()
    result.to_sql(OUTPUT_TABLE_NAME, engine, schema=OUTPUT_TABLE_SCHEMA, if_exists="replace",
                  index=False, method="multi", chunksize=2_000)
    get_hook().run(f"ALTER TABLE {OUTPUT_TABLE_SCHEMA}.{OUTPUT_TABLE_NAME} ADD PRIMARY KEY (customer_id)")

    summary = {
        "customers": int(len(result)),
        "decisions": result["decision"].value_counts().to_dict(),
        "tiers": result["risk_tier"].value_counts().sort_index().to_dict(),
        "limit_increase_eligible": int(result["limit_increase_eligible"].sum()),
        "median_limit_approved": int(result.loc[result["decision"].str.startswith("Approve"), "credit_limit"].median()),
    }
    print(json.dumps(summary, indent=2))
    return summary
