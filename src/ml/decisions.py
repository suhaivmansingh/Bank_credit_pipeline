"""
ACTION RULE — turns the model's prediction into one clear action per customer.

The model answers "which credit grade does this customer's behaviour look like?";
a short, transparent rule answers "what does the bank do?". Keeping the rule outside the
model makes every action explainable and easy to change.

For every customer (their latest month in analytics.customer_profile):

1. PROBABILITIES    p_poor, p_standard, p_good from the champion model
2. PREDICTED GRADE  the most likely of Poor / Standard / Good
3. ACTION
     Good, and the model is at least 70% sure      -> Eligible for limit increase
     Good (less sure) or Standard                  -> Keep current limit
     Poor                                          -> No increase, monitor
   + business override: customers under 18 are NOT ELIGIBLE, whatever the model says
4. REASONS          top 3 factors behind the prediction, from SHAP values
                    (SHAP splits each prediction into the contribution of every feature)

Why 70%: on the 2,500 held-out customers, offers made at >= 70% go to fewer customers but
fewer of them are really Poor (7.7% vs 9.4% with no threshold).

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
ACTION_CHECK_PATH = MODELS_DIR / "action_check.json"      # the action rule, checked on unseen customers

OUTPUT_TABLE_SCHEMA, OUTPUT_TABLE_NAME = "analytics", "credit_decisions"

# ---- Credit policy (business rules) -------------------------------------------------
INCREASE = "Eligible for limit increase"
KEEP = "Keep current limit"
MONITOR = "No increase, monitor"
NOT_ELIGIBLE = "Not eligible (under 18)"
ACTIONS = [INCREASE, KEEP, MONITOR, NOT_ELIGIBLE]

MIN_CONFIDENCE_FOR_INCREASE = 0.70   # probability of Good needed for a limit increase
MIN_AGE = 18


def load_champion():
    return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text())


def decide(df: pd.DataFrame, model) -> pd.DataFrame:
    """Apply the model and the action rule to any number of customers / applicants."""
    proba = model.predict_proba(df[FEATURES])
    out = pd.DataFrame({
        "p_poor": proba[:, 0].round(4),
        "p_standard": proba[:, 1].round(4),
        "p_good": proba[:, 2].round(4),
    }, index=df.index)
    out["predicted_score"] = [CLASSES[i] for i in proba.argmax(axis=1)]
    out["confidence"] = proba.max(axis=1).round(4)          # probability of the predicted grade

    out["action"] = np.select(
        [(out["predicted_score"] == "Good") & (out["p_good"] >= MIN_CONFIDENCE_FOR_INCREASE),
         out["predicted_score"] == "Poor"],
        [INCREASE, MONITOR], default=KEEP)

    # Business override: minors are never eligible, regardless of the model
    out.loc[df["age"] < MIN_AGE, "action"] = NOT_ELIGIBLE
    return out


def explain(df: pd.DataFrame, model, decisions: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    """Top factors per customer from SHAP values for the 'Good' class.
    Positive SHAP value = pushes towards Good; negative = pushes away from Good.
    Customers predicted Good get the factors that helped most; others the factors that hurt most."""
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

    approved = decisions["predicted_score"] == "Good"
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


def action_check(profile: pd.DataFrame, result: pd.DataFrame) -> dict:
    """How good are the actions? Use only the 2,500 customers the model never saw in training
    (the same customer split as train_credit.py), and compare each action with the real grade."""
    from sklearn.model_selection import GroupShuffleSplit

    from ml.features import load_table
    from ml.train_credit import RANDOM_STATE

    monthly = load_table("analytics.customer_monthly")[["customer_id"]]
    _, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
                       .split(monthly, groups=monthly["customer_id"]))
    unseen = set(monthly["customer_id"].iloc[test_idx])
    held = result[result["customer_id"].isin(unseen)]
    table = (pd.crosstab(held["action"], held["actual_score"], normalize="index") * 100).round(1)
    return {
        "unseen_customers": int(len(held)),
        "customers_per_action": held["action"].value_counts().to_dict(),
        "actual_grade_pct": {a: table.loc[a].to_dict() for a in table.index},
    }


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
        profile[["customer_id", "age", "occupation", "credit_score"]].rename(columns={"credit_score": "actual_score"}),
        decisions, reasons,
    ], axis=1)
    result["model_name"] = info["model_name"]
    result["model_trained_at"] = info["trained_at"]
    result["scored_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    engine = get_hook().get_sqlalchemy_engine()
    result.to_sql(OUTPUT_TABLE_NAME, engine, schema=OUTPUT_TABLE_SCHEMA, if_exists="replace",
                  index=False, method="multi", chunksize=2_000)
    get_hook().run(f"ALTER TABLE {OUTPUT_TABLE_SCHEMA}.{OUTPUT_TABLE_NAME} ADD PRIMARY KEY (customer_id)")

    check = action_check(profile, result)
    ACTION_CHECK_PATH.write_text(json.dumps(check, indent=2))

    summary = {
        "customers": int(len(result)),
        "predicted": result["predicted_score"].value_counts().to_dict(),
        "actions": result["action"].value_counts().to_dict(),
        "check_on_unseen_customers": check["actual_grade_pct"],
    }
    print(json.dumps(summary, indent=2))
    return summary
