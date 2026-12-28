"""
TRAIN — credit score classifier (Poor / Standard / Good) with champion/challenger.

Steps
  1. Load analytics.customer_monthly (100,000 customer-month rows)
  2. Split BY CUSTOMER: 80% of customers train, 20% test (GroupShuffleSplit).
     A customer's 8 near-identical monthly rows are never split across train and test,
     otherwise the model would memorise customers and the test score would be inflated.
  3. Train two models
       - Logistic Regression  (simple, interpretable baseline)
       - XGBoost              (gradient-boosted trees, usually best on tabular data)
     Both handle class imbalance with "balanced" weights (rare classes count more).
  4. Evaluate on the test customers. Main metric: MACRO F1 — the average F1 of the three
     classes, so the small "Good" class matters as much as the large "Standard" class.
  5. Champion/challenger: the best new model (challenger) replaces the saved model
     (champion) only if its macro F1 is higher by at least MIN_IMPROVEMENT (0.005).
     Retraining on the same data gives slightly different scores (about +/-0.003, because
     XGBoost's parallel computation isn't perfectly deterministic), so a margin stops the
     model being swapped for random noise.

Outputs (models/ folder)
  credit_model.joblib         the champion: preprocessing + model in one Pipeline
  credit_model_metrics.json   its metrics, features and training info
  credit_model_history.jsonl  one line per training run (audit trail)
"""
import json
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from common.settings import MODELS_DIR
from ml.features import (CATEGORICAL_FEATURES, CLASSES, FEATURES, NUMERIC_FEATURES, TARGET,
                         encode_target, load_table)

MODEL_PATH = MODELS_DIR / "credit_model.joblib"
METRICS_PATH = MODELS_DIR / "credit_model_metrics.json"
HISTORY_PATH = MODELS_DIR / "credit_model_history.jsonl"
RANDOM_STATE = 42          # fixed seed -> the same customer split every run
MIN_IMPROVEMENT = 0.005    # challenger must beat the champion's macro F1 by this much


def make_preprocessor() -> ColumnTransformer:
    """Numbers -> standardised (mean 0, std 1); categories -> one yes/no column per value."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def make_models() -> dict:
    return {
        "logistic_regression": Pipeline([
            ("prep", make_preprocessor()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "xgboost": Pipeline([
            ("prep", make_preprocessor()),
            ("clf", XGBClassifier(
                n_estimators=400, max_depth=6, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,      # each tree sees 80% of rows/columns
                objective="multi:softprob", eval_metric="mlogloss",
                tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
    }


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    return {
        "macro_f1": round(f1_score(y, pred, average="macro"), 4),
        "accuracy": round(accuracy_score(y, pred), 4),
        "per_class": {k: {m: round(v, 4) for m, v in d.items()}
                      for k, d in classification_report(y, pred, target_names=CLASSES,
                                                        output_dict=True).items()
                      if k in CLASSES},
        "confusion_matrix": confusion_matrix(y, pred).tolist(),   # rows = actual, cols = predicted
    }


def feature_importance(pipeline) -> dict:
    """XGBoost importances, summed back from one-hot columns to the original feature names."""
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return {}
    names = pipeline.named_steps["prep"].get_feature_names_out()
    totals = {}
    for name, imp in zip(names, clf.feature_importances_):
        base = name.split("__", 1)[1]
        for f in CATEGORICAL_FEATURES:                 # cat__credit_mix_Bad -> credit_mix
            if base.startswith(f + "_"):
                base = f
        totals[base] = totals.get(base, 0) + float(imp)
    return dict(sorted(((k, round(v, 4)) for k, v in totals.items()), key=lambda kv: -kv[1]))


def train_credit_model() -> dict:
    df = load_table("analytics.customer_monthly")
    X, y, groups = df[FEATURES], encode_target(df[TARGET]), df["customer_id"]
    print(f"Loaded {len(df):,} rows, {groups.nunique():,} customers, {len(FEATURES)} features")

    # --- split by customer ----------------------------------------------------------
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test, y_train, y_test = X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]
    overlap = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
    print(f"Train: {len(train_idx):,} rows / {groups.iloc[train_idx].nunique():,} customers | "
          f"Test: {len(test_idx):,} rows / {groups.iloc[test_idx].nunique():,} customers | "
          f"customers in both: {len(overlap)}")

    # --- train and evaluate both models ---------------------------------------------
    results, fitted = {}, {}
    weights = compute_sample_weight("balanced", y_train)        # for XGBoost's imbalance handling
    for name, pipe in make_models().items():
        if name == "xgboost":
            pipe.fit(X_train, y_train, clf__sample_weight=weights)
        else:
            pipe.fit(X_train, y_train)
        results[name] = evaluate(pipe, X_test, y_test)
        fitted[name] = pipe
        print(f"{name:20s} macro F1 = {results[name]['macro_f1']:.4f}  accuracy = {results[name]['accuracy']:.4f}")

    best = max(results, key=lambda n: results[n]["macro_f1"])
    challenger = {
        "model_name": best,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": results[best],
        "baseline_comparison": {n: r["macro_f1"] for n, r in results.items()},
        "feature_importance": feature_importance(fitted[best]),
        "features": FEATURES,
        "classes": CLASSES,
        "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
        "test_customers": int(groups.iloc[test_idx].nunique()),
    }

    # --- champion / challenger ---------------------------------------------------------
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    champion_f1 = None
    if METRICS_PATH.exists() and MODEL_PATH.exists():
        champion_f1 = json.loads(METRICS_PATH.read_text())["metrics"]["macro_f1"]
    promoted = (champion_f1 is None
                or challenger["metrics"]["macro_f1"] >= champion_f1 + MIN_IMPROVEMENT)

    if promoted:
        joblib.dump(fitted[best], MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(challenger, indent=2))
        print(f"PROMOTED: {best} (macro F1 {challenger['metrics']['macro_f1']}) "
              f"replaces champion ({champion_f1})")
    else:
        print(f"KEPT CHAMPION: challenger {best} macro F1 {challenger['metrics']['macro_f1']} "
              f"does not beat champion {champion_f1} by at least {MIN_IMPROVEMENT}")

    with HISTORY_PATH.open("a") as f:      # audit trail of every training run
        f.write(json.dumps({"trained_at": challenger["trained_at"], "model": best,
                            "macro_f1": challenger["metrics"]["macro_f1"], "promoted": promoted}) + "\n")

    return {"challenger": best, "challenger_macro_f1": challenger["metrics"]["macro_f1"],
            "champion_macro_f1_before": champion_f1, "promoted": promoted,
            "baseline_comparison": challenger["baseline_comparison"]}
