"""
SEGMENTATION — group customers with K-Means so each group can get its own campaign.

Input:  analytics.customer_profile (12,500 customers, latest month)
Output: analytics.customer_segments   one row per customer: segment, campaign, 2-D map position
        analytics.segment_profiles    one row per segment: size, typical values, credit mix
        models/segmentation_model.joblib, models/segmentation_map.joblib (PCA for the map),
        models/segmentation_metrics.json

How K-Means works (in one paragraph):
  Each customer is a point in a space with one axis per feature. K-Means places K centre
  points, assigns every customer to the nearest centre, moves each centre to the middle of
  its customers, and repeats until nothing changes. Customers in the same cluster are
  "close" — similar across all features at once.

Because it measures DISTANCES, preparation matters:
  * log transform on money columns — they are right-skewed (a few very large values);
    the log stops those few customers from dominating the distances
  * StandardScaler — puts every feature on the same scale (mean 0, std 1); otherwise
    income (tens of thousands) would outweigh number of cards (single digits)

Choosing K: we compute the ELBOW (inertia = total distance to centres; lower is tighter)
and the SILHOUETTE score (how well separated clusters are, -1..1) for K = 2..8 and save
them. K = 4 was chosen: silhouette for K=3 and K=4 is nearly equal (0.178 vs 0.174), and
K=4 separates a distinct, actionable "no loans" group. Segments must be useful for
marketing, not just mathematically tidy.

Naming: cluster numbers from K-Means are arbitrary, so segments are NAMED BY RULES on their
profiles (e.g. "highest debt" -> Stretched Borrowers), which keeps names stable across runs.
"""
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from common.settings import MODELS_DIR

N_CLUSTERS = 4
RANDOM_STATE = 42
MODEL_PATH = MODELS_DIR / "segmentation_model.joblib"
MAP_PATH = MODELS_DIR / "segmentation_map.joblib"         # saved PCA: puts new customers on the same map
METRICS_PATH = MODELS_DIR / "segmentation_metrics.json"

MONEY_COLS = ["annual_income", "monthly_balance", "amount_invested_monthly",
              "outstanding_debt", "total_emi_per_month"]                       # log-transformed
OTHER_COLS = ["age", "credit_utilization_ratio", "num_credit_card", "num_of_loan",
              "credit_history_months", "num_of_delayed_payment", "interest_rate"]
SEGMENT_FEATURES = MONEY_COLS + OTHER_COLS

# Segment -> (description, recommended campaign)
CAMPAIGNS = {
    "Affluent Achievers": ("High income, highest balances and investments, low debt",
                           "Premium rewards credit card + wealth & investment advisory"),
    "Everyday Earners": ("Modest income, average credit behaviour",
                         "Cashback debit/credit card + automatic monthly savings plan"),
    "Loan-Free Savers": ("No loans and no instalments, long credit history",
                         "Pre-approved first personal loan + fixed-deposit promotion"),
    "Stretched Borrowers": ("Highest debt, many loans and cards, high interest, frequent late payments",
                            "Debt consolidation offer + financial counselling (no new credit)"),
}
MINOR_CAMPAIGN = "Youth savings account (no credit offers)"


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("money", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                            ("scale", StandardScaler())]), MONEY_COLS),
        ("other", StandardScaler(), OTHER_COLS),
    ])


def choose_k_report(X_scaled) -> list:
    """Elbow and silhouette for K = 2..8 (saved as evidence for the choice of K)."""
    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_scaled)
        sil = silhouette_score(X_scaled, km.labels_, sample_size=5000, random_state=RANDOM_STATE)
        rows.append({"k": k, "inertia": round(float(km.inertia_), 1), "silhouette": round(float(sil), 4)})
        print(f"K={k}: inertia={km.inertia_:,.0f}  silhouette={sil:.3f}")
    return rows


def name_segments(profile_medians: pd.DataFrame) -> dict:
    """Rule-based names, robust to K-Means' arbitrary cluster numbering."""
    remaining = list(profile_medians.index)
    names = {}

    def take(name, column, highest=True):
        sub = profile_medians.loc[remaining, column]
        cid = sub.idxmax() if highest else sub.idxmin()
        names[cid] = name
        remaining.remove(cid)

    take("Stretched Borrowers", "outstanding_debt", highest=True)   # most indebted
    take("Loan-Free Savers", "num_of_loan", highest=False)          # fewest loans
    take("Affluent Achievers", "annual_income", highest=True)       # richest of the rest
    for cid in remaining:                                           # whatever is left
        names[cid] = "Everyday Earners" if "Everyday Earners" not in names.values() else f"Segment {cid}"
    return names


def assign_segment(df: pd.DataFrame) -> pd.DataFrame:
    """Place customers (e.g. new applicants) into the saved segments.
    Uses the trained K-Means model: each customer goes to the nearest segment centre.
    Returns segment_name, segment_description, recommended_campaign and the 2-D map position per row."""
    model = joblib.load(MODEL_PATH)
    names = {int(k): v for k, v in json.loads(METRICS_PATH.read_text())["cluster_names"].items()}
    labels = model.predict(df[SEGMENT_FEATURES])
    out = pd.DataFrame({"segment_name": [names.get(int(c), f"Segment {c}") for c in labels]}, index=df.index)
    out["segment_description"] = out["segment_name"].map(lambda n: CAMPAIGNS.get(n, ("", ""))[0])
    out["recommended_campaign"] = out["segment_name"].map(lambda n: CAMPAIGNS.get(n, ("", "General offer"))[1])
    out.loc[df["age"] < 18, "recommended_campaign"] = MINOR_CAMPAIGN          # business override
    if MAP_PATH.exists():
        coords = joblib.load(MAP_PATH).transform(model.named_steps["prep"].transform(df[SEGMENT_FEATURES]))
        out["map_x"], out["map_y"] = coords[:, 0].round(4), coords[:, 1].round(4)
    return out


def segment_customers() -> dict:
    # Airflow-dependent imports here (not at the top) so assign_segment() also works
    # in the dashboard container, which has no Airflow installed.
    from common.warehouse import get_hook
    from ml.features import load_table

    profile = load_table("analytics.customer_profile")
    X = profile[SEGMENT_FEATURES]
    print(f"Segmenting {len(profile):,} customers on {len(SEGMENT_FEATURES)} features")

    prep = make_preprocessor()
    X_scaled = prep.fit_transform(X)
    k_report = choose_k_report(X_scaled)

    model = Pipeline([("prep", prep),
                      ("kmeans", KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=RANDOM_STATE))])
    labels = model.fit_predict(X)
    silhouette = float(silhouette_score(X_scaled, labels, sample_size=5000, random_state=RANDOM_STATE))

    # Name each cluster from its median profile
    medians = X.assign(cluster=labels).groupby("cluster").median()
    names = name_segments(medians)

    # 2-D map for the dashboard: PCA squeezes the 12 scaled features into 2 axes
    # that keep as much of the spread as possible (only for plotting).
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_scaled)
    coords = pca.transform(X_scaled)

    seg = pd.DataFrame({
        "customer_id": profile["customer_id"],
        "segment_id": labels,
        "segment_name": [names[c] for c in labels],
        "is_minor": profile["is_minor"],
        "map_x": coords[:, 0].round(4),
        "map_y": coords[:, 1].round(4),
    })
    seg["segment_description"] = seg["segment_name"].map(lambda n: CAMPAIGNS.get(n, ("", ""))[0])
    seg["recommended_campaign"] = seg["segment_name"].map(lambda n: CAMPAIGNS.get(n, ("", "General offer"))[1])
    seg.loc[seg["is_minor"] == 1, "recommended_campaign"] = MINOR_CAMPAIGN      # business override

    # Segment profiles: size, typical values, credit-score mix
    full = profile.assign(segment_name=seg["segment_name"])
    prof = full.groupby("segment_name")[SEGMENT_FEATURES].median().round(1)
    prof.insert(0, "customers", full.groupby("segment_name").size())
    prof.insert(1, "share_pct", (100 * prof["customers"] / len(full)).round(1))
    for s in ["Poor", "Standard", "Good"]:
        prof[f"pct_{s.lower()}"] = (100 * full.groupby("segment_name")["credit_score"]
                                    .apply(lambda x, s=s: (x == s).mean())).round(1)
    prof["minors"] = full.groupby("segment_name")["is_minor"].sum()
    prof["description"] = [CAMPAIGNS.get(n, ("", ""))[0] for n in prof.index]
    prof["recommended_campaign"] = [CAMPAIGNS.get(n, ("", ""))[1] for n in prof.index]
    prof = prof.reset_index()

    # Save model + evidence
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(pca, MAP_PATH)
    METRICS_PATH.write_text(json.dumps({
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_clusters": N_CLUSTERS, "silhouette": round(silhouette, 4),
        "k_selection": k_report, "features": SEGMENT_FEATURES,
        "cluster_names": {int(k): v for k, v in names.items()},
    }, indent=2))

    # Write tables (replace -> idempotent)
    engine = get_hook().get_sqlalchemy_engine()
    seg.to_sql("customer_segments", engine, schema="analytics", if_exists="replace",
               index=False, method="multi", chunksize=2_000)
    prof.to_sql("segment_profiles", engine, schema="analytics", if_exists="replace", index=False)
    get_hook().run("ALTER TABLE analytics.customer_segments ADD PRIMARY KEY (customer_id)")

    summary = {"n_clusters": N_CLUSTERS, "silhouette": round(silhouette, 4),
               "segments": seg["segment_name"].value_counts().to_dict()}
    print(json.dumps(summary, indent=2))
    print(prof[["segment_name", "customers", "annual_income", "outstanding_debt", "num_of_loan",
                "interest_rate", "pct_poor", "pct_good"]].to_string(index=False))
    return summary
