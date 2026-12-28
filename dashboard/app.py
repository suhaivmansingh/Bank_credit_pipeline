"""
Bank Credit Pipeline — interactive dashboard (Streamlit)

Run (inside Docker):  docker compose up -d   ->   http://localhost:8501

Pages
  1. Overview              customers, demographics, credit score mix, trend
  2. Spending & behaviour  spending patterns and how they relate to credit score
  3. Credit decisions      portfolio decisions, customer look-up, NEW APPLICANT form
  4. Segments & campaigns  K-Means segments, customer map, campaign target lists
  5. Model & pipeline      model performance, cluster selection, data freshness

The sidebar filters (segment, age, occupation) apply to pages 1-4.

How Streamlit works: this script runs top to bottom every time the user interacts.
Widgets (selectboxes, sliders, forms) return their current value, and charts are
redrawn from it. Data loading is cached (see data.py), so re-runs are fast.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))           # import data.py / charts.py next to this file
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))   # our shared code: src/ml (model + policy)

import data                                              # noqa: E402
from charts import (AQUA, BLUE, DECISION_ORDER, ORANGE, SCORE_COLORS, SCORE_ORDER,  # noqa: E402
                    SEGMENT_COLORS, SEGMENT_ORDER, SEGMENT_SYMBOLS, TIER_ORDER, style_bars)

st.set_page_config(page_title="Bank Credit Analytics", page_icon="🏦", layout="wide")


def fmt(n, prefix="", decimals=0):
    """12345.6 -> '12,346' (thousands separators for KPI cards)."""
    return f"{prefix}{n:,.{decimals}f}"


_card_ids = itertools.count()        # unique keys for card containers (reset on every rerun)

# White "cards" on the off-white page. Streamlit adds the CSS class "st-key-<key>" to a
# container created with key=..., so every container keyed "card_..." gets the card style.
CARD_CSS = """
<style>
  [class*="st-key-card"] {
      background: #ffffff;
      box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05), 0 1px 3px rgba(16, 24, 40, 0.04);
  }
  [data-testid="stMetric"] {
      background: #ffffff;
      box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05);
  }
</style>
"""


def card():
    """A white bordered card; use as  `with card(): ...`"""
    return st.container(border=True, key=f"card_{next(_card_ids)}")


def show(fig, height=380, caption=None):
    """Draw a chart on its own card. The chart's title is shown as text ABOVE the chart
    (not inside it), so it can never collide with the legend; legend titles are removed
    and the legend gets its own reserved space at the top."""
    title = fig.layout.title.text
    names = {t.name for t in fig.data if t.name and t.showlegend is not False}
    has_legend = fig.layout.showlegend is not False and len(names) > 1
    top = 10 if not has_legend else (64 if len(names) > 4 else 36)   # 2 legend rows if many items
    fig.update_layout(title_text=None, legend_title_text="", height=height,
                      margin=dict(l=10, r=10, t=top, b=10))
    with card():
        if title:
            st.markdown(f"**{title}**")
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
        if caption:
            st.caption(caption)


# =====================================================================================
# Guard: the pipeline must have run at least once
# =====================================================================================
try:
    ready = data.tables_ready()
except Exception as exc:                                  # warehouse unreachable
    st.error(f"Cannot reach the data warehouse: {exc}")
    st.stop()
if not ready:
    st.warning("The analytics tables don't exist yet. Trigger the **bank_credit_pipeline** DAG in "
               "Airflow (http://localhost:8080), wait for it to finish, then refresh this page.")
    st.stop()

ALL = data.customers()
st.html(CARD_CSS)

# =====================================================================================
# Sidebar: filters shared by pages 1-4
# =====================================================================================
with st.sidebar:
    st.markdown("### 🏦 Bank Credit Analytics")
    st.caption("Airflow · Spark · PostgreSQL · XGBoost · K-Means")
    st.divider()
    st.markdown("**Filters**")
    # An empty selection means "all" — keeps the sidebar clean instead of 15 tags
    seg_filter = st.multiselect("Segment", SEGMENT_ORDER, placeholder="All segments") or SEGMENT_ORDER
    age_min, age_max = int(ALL["age"].min()), int(ALL["age"].max())
    age_filter = st.slider("Age", age_min, age_max, (age_min, age_max))
    occupations = sorted(ALL["occupation"].unique())
    occ_filter = st.multiselect("Occupation", occupations, placeholder="All occupations") or occupations
    st.caption("Filters apply to the Overview, Spending, Decisions and Segments pages.")
    if st.button("Refresh data"):
        st.cache_data.clear()                             # force a re-read from the warehouse
        st.rerun()

DF = ALL[ALL["segment_name"].isin(seg_filter)
         & ALL["age"].between(*age_filter)
         & ALL["occupation"].isin(occ_filter)]


def empty_guard() -> bool:
    if DF.empty:
        st.info("No customers match the current filters.")
        return True
    return False


# =====================================================================================
# Page 1 — Overview
# =====================================================================================
def page_overview():
    st.title("Customer overview")
    st.caption("Latest month (August) for each customer. Credit scores are the bank's existing grades.")
    if empty_guard():
        return

    approved = DF["decision"].str.startswith("Approve")
    c = st.columns(6)
    c[0].metric("Customers", fmt(len(DF)), border=True)
    c[1].metric("Median annual income", fmt(DF["annual_income"].median(), "$"), border=True)
    c[2].metric("Median outstanding debt", fmt(DF["outstanding_debt"].median(), "$"), border=True)
    c[3].metric("Good credit score", f"{100 * (DF['credit_score'] == 'Good').mean():.1f}%", border=True)
    c[4].metric("Approved for credit", fmt(approved.sum()), border=True)
    c[5].metric("Avg approved limit", fmt(DF.loc[approved, "credit_limit"].mean() if approved.any() else 0, "$"), border=True)

    left, mid, right = st.columns(3)
    with left:
        counts = DF["credit_score"].value_counts().reindex(SCORE_ORDER, fill_value=0).reset_index()
        counts.columns = ["credit_score", "customers"]
        counts["pct"] = (100 * counts["customers"] / counts["customers"].sum()).round(1)
        fig = px.bar(counts, x="credit_score", y="customers", color="credit_score",
                     color_discrete_map=SCORE_COLORS, text=counts["pct"].astype(str) + "%",
                     title="Credit score", labels={"credit_score": "", "customers": "Customers"})
        fig.update_layout(showlegend=False)
        show(style_bars(fig))
    with mid:
        bands = pd.cut(DF["age"], [0, 17, 25, 35, 45, 60], labels=["<18", "18–25", "26–35", "36–45", "46–56"])
        ages = bands.value_counts().sort_index().reset_index()
        ages.columns = ["age_band", "customers"]
        fig = px.bar(ages, x="age_band", y="customers", title="Age bands",
                     labels={"age_band": "", "customers": "Customers"}, color_discrete_sequence=[BLUE])
        show(style_bars(fig))
    with right:
        occ = DF["occupation"].value_counts().sort_values().reset_index()
        occ.columns = ["occupation", "customers"]
        fig = px.bar(occ, x="customers", y="occupation", orientation="h", title="Occupation",
                     labels={"occupation": "", "customers": "Customers"}, color_discrete_sequence=[BLUE])
        show(style_bars(fig))

    mix = data.score_mix_by_month()
    mix["pct"] = 100 * mix["n"] / mix.groupby("month_num")["n"].transform("sum")
    fig = px.line(mix, x="month", y="pct", color="credit_score", markers=True,
                  color_discrete_map=SCORE_COLORS, category_orders={"credit_score": SCORE_ORDER},
                  title="Credit score mix over the 8 months",
                  labels={"month": "", "pct": "% of customers", "credit_score": ""})
    fig.update_traces(line_width=2, marker_size=8)
    fig.update_yaxes(range=[0, 70])
    show(fig, 340, caption="All customers, all 8 months (not affected by filters).")


# =====================================================================================
# Page 2 — Spending & behaviour
# =====================================================================================
def page_spending():
    st.title("Spending & behaviour")
    if empty_guard():
        return

    left, right = st.columns(2)
    with left:
        beh = DF.groupby(["spend_level", "payment_size"]).size().reset_index(name="customers")
        fig = px.bar(beh, x="spend_level", y="customers", color="payment_size", barmode="group",
                     category_orders={"spend_level": ["Low", "High"], "payment_size": ["Small", "Medium", "Large"]},
                     color_discrete_sequence=[BLUE, ORANGE, AQUA], title="Spending level × payment size",
                     labels={"spend_level": "Spending level", "customers": "Customers", "payment_size": "Payment size"})
        show(style_bars(fig))
    with right:
        metrics = {"annual_income": "Annual income", "monthly_balance": "Monthly balance",
                   "amount_invested_monthly": "Invested monthly", "outstanding_debt": "Outstanding debt"}
        choice = st.selectbox("Compare by credit score", list(metrics), format_func=metrics.get)
        med = DF.groupby("credit_score")[choice].median().reindex(SCORE_ORDER).reset_index()
        fig = px.bar(med, x="credit_score", y=choice, color="credit_score", color_discrete_map=SCORE_COLORS,
                     title=f"Median {metrics[choice].lower()} by credit score",
                     labels={"credit_score": "", choice: metrics[choice]})
        fig.update_layout(showlegend=False)
        show(style_bars(fig), 330)

    left, right = st.columns(2)

    def stacked_share(col, order, title):
        tab = (pd.crosstab(DF[col], DF["credit_score"], normalize="index") * 100)
        tab = tab.reindex(index=[o for o in order if o in tab.index], columns=SCORE_ORDER, fill_value=0)
        long = tab.reset_index().melt(id_vars=col, var_name="credit_score", value_name="pct")
        fig = px.bar(long, x="pct", y=col, color="credit_score", orientation="h",
                     color_discrete_map=SCORE_COLORS, category_orders={"credit_score": SCORE_ORDER, col: order},
                     title=title, labels={"pct": "% of customers", col: ""})
        fig.update_xaxes(range=[0, 100])
        return style_bars(fig)

    with left:
        show(stacked_share("credit_mix", ["Bad", "Standard", "Good"], "Credit mix → credit score"), 300)
    with right:
        show(stacked_share("payment_of_min_amount", ["Yes", "No"], "Pays only the minimum → credit score"), 300)

    left, right = st.columns(2)
    with left:
        loan_cols = [c for c in DF.columns if c.startswith("has_")]
        loans = DF[loan_cols].sum().sort_values().reset_index()
        loans.columns = ["loan_type", "customers"]
        loans["loan_type"] = loans["loan_type"].str.replace("has_", "").str.replace("_", " ").str.title()
        fig = px.bar(loans, x="customers", y="loan_type", orientation="h", title="Customers holding each loan type",
                     labels={"loan_type": "", "customers": "Customers"}, color_discrete_sequence=[BLUE])
        show(style_bars(fig))
    with right:
        fig = px.box(DF, x="credit_score", y="debt_to_income", color="credit_score", points=False,
                     color_discrete_map=SCORE_COLORS, category_orders={"credit_score": SCORE_ORDER},
                     title="Debt-to-income ratio by credit score",
                     labels={"credit_score": "", "debt_to_income": "Debt ÷ annual income"})
        fig.update_layout(showlegend=False)
        show(fig)


# =====================================================================================
# Page 3 — Credit decisions
# =====================================================================================
def decision_card(row: pd.Series):
    """Result card for one customer or applicant."""
    with card():
        _decision_card_body(row)


def _decision_card_body(row: pd.Series):
    colour = {"A": "green", "B": "blue", "C": "orange", "D": "red"}.get(row["risk_tier"], "gray")
    st.markdown(f"### :{colour}[{row['decision']}]")
    c = st.columns(4)
    c[0].metric("Risk tier", row["risk_tier"], border=True)
    c[1].metric("Risk score", f"{row['risk_score']:.2f}", border=True)
    c[2].metric("Credit limit", fmt(row["credit_limit"], "$"), border=True)
    c[3].metric("Predicted score", row["predicted_score"], border=True)
    probs = pd.DataFrame({"class": SCORE_ORDER,
                          "probability": [row["p_poor"], row["p_standard"], row["p_good"]]})
    fig = px.bar(probs, x="probability", y="class", orientation="h", color="class",
                 color_discrete_map=SCORE_COLORS, text=(probs["probability"] * 100).round(1).astype(str) + "%",
                 labels={"class": "", "probability": "Model probability"})
    fig.update_layout(showlegend=False, xaxis_range=[0, 1], height=180, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(style_bars(fig), width="stretch", config={"displaylogo": False})
    st.markdown("**Main reasons**")
    for r in [row.get("reason_1"), row.get("reason_2"), row.get("reason_3")]:
        if r:
            st.markdown(f"- {r}")


def applicant_form():
    """Score a NEW applicant with the trained model and the same credit policy as the pipeline."""
    from ml.decisions import decide, explain, load_champion
    from ml.features import add_engineered_features

    med = ALL.median(numeric_only=True)
    with st.form("applicant"):
        st.markdown("Enter the applicant's details (pre-filled with typical values).")
        c = st.columns(4)
        age = c[0].number_input("Age", 14, 100, int(med["age"]))
        income = c[1].number_input("Annual income ($)", 0.0, 500_000.0, float(round(med["annual_income"], -2)), step=1000.0)
        salary = c[2].number_input("Monthly take-home salary ($)", 0.0, 50_000.0,
                                   float(round(med["monthly_inhand_salary"], -1)), step=100.0)
        emi = c[3].number_input("Existing monthly loan instalments ($)", 0.0, 10_000.0,
                                float(round(med["total_emi_per_month"])), step=10.0)
        c = st.columns(4)
        debt = c[0].number_input("Outstanding debt ($)", 0.0, 100_000.0, float(round(med["outstanding_debt"])), step=100.0)
        loans = c[1].number_input("Number of loans", 0, 9, int(med["num_of_loan"]))
        cards = c[2].number_input("Number of credit cards", 0, 11, int(med["num_credit_card"]))
        accounts = c[3].number_input("Number of bank accounts", 0, 10, int(med["num_bank_accounts"]))
        c = st.columns(4)
        rate = c[0].number_input("Interest rate on card (%)", 1, 34, int(med["interest_rate"]))
        delay_days = c[1].number_input("Average days of payment delay", -5, 70, int(med["delay_from_due_date"]))
        delayed = c[2].number_input("Number of delayed payments", 0, 28, int(med["num_of_delayed_payment"]))
        inquiries = c[3].number_input("Credit inquiries", 0, 17, int(med["num_credit_inquiries"]))
        c = st.columns(4)
        history = c[0].number_input("Credit history (months)", 1, 404, int(med["credit_history_months"]))
        util = c[1].number_input("Credit utilisation (%)", 0.0, 100.0, float(round(med["credit_utilization_ratio"], 1)))
        limit_change = c[2].number_input("Change in credit limit (%)", -10.0, 40.0, float(round(med["changed_credit_limit"], 1)))
        invested = c[3].number_input("Invested monthly ($)", 0.0, 10_000.0, float(round(med["amount_invested_monthly"])))
        c = st.columns(4)
        balance = c[0].number_input("Monthly balance ($)", 0.0, 10_000.0, float(round(med["monthly_balance"])))
        mix = c[1].selectbox("Credit mix", ["Good", "Standard", "Bad"], index=1)
        min_pay = c[2].selectbox("Pays only the minimum?", ["No", "Yes"])
        behaviour = c[3].selectbox("Spending pattern", ["Low spend, small payments", "Low spend, medium payments",
                                                        "Low spend, large payments", "High spend, small payments",
                                                        "High spend, medium payments", "High spend, large payments"])
        submitted = st.form_submit_button("Assess applicant", type="primary")

    if not submitted:
        return
    spend, size = behaviour.split(", ")
    applicant = pd.DataFrame([{
        "age": age, "annual_income": income, "monthly_inhand_salary": salary, "total_emi_per_month": emi,
        "outstanding_debt": debt, "num_of_loan": loans, "num_credit_card": cards, "num_bank_accounts": accounts,
        "interest_rate": rate, "delay_from_due_date": delay_days, "num_of_delayed_payment": delayed,
        "num_credit_inquiries": inquiries, "credit_history_months": history, "credit_utilization_ratio": util,
        "changed_credit_limit": limit_change, "amount_invested_monthly": invested, "monthly_balance": balance,
        "credit_mix": mix, "payment_of_min_amount": min_pay,
        "spend_level": spend.split()[0], "payment_size": size.split()[0].capitalize(),
    }])
    if salary <= 0 or income <= 0:
        st.error("Income and salary must be greater than 0.")
        return
    applicant = add_engineered_features(applicant)
    model, info = load_champion()
    result = decide(applicant, model)
    reasons = explain(applicant, model, result)
    decision_card(pd.concat([result, reasons], axis=1).iloc[0])
    st.caption(f"Scored live by the champion model ({info['model_name']}, trained {info['trained_at']}) "
               "with the same credit policy the pipeline applies.")


def page_decisions():
    st.title("Credit decisions")
    st.caption("Model: probability of each credit score → risk tier → decision and credit limit "
               "(policy: 40% of salary for repayments, minus existing instalments).")
    if empty_guard():
        return

    counts = DF["decision"].value_counts()
    c = st.columns(6)
    for i, d in enumerate(DECISION_ORDER):
        c[i].metric(d, fmt(counts.get(d, 0)), border=True)
    c[5].metric("Limit increase eligible", fmt(DF["limit_increase_eligible"].sum()), border=True)

    left, right = st.columns(2)
    with left:
        tier = pd.crosstab(DF["risk_tier"], DF["credit_score"]).reindex(index=TIER_ORDER, columns=SCORE_ORDER,
                                                                         fill_value=0)
        long = tier.reset_index().melt(id_vars="risk_tier", var_name="credit_score", value_name="customers")
        fig = px.bar(long, x="risk_tier", y="customers", color="credit_score", color_discrete_map=SCORE_COLORS,
                     category_orders={"credit_score": SCORE_ORDER, "risk_tier": TIER_ORDER},
                     title="Risk tier vs actual credit score",
                     labels={"risk_tier": "Risk tier (A = safest)", "customers": "Customers"})
        show(style_bars(fig))
    with right:
        appr = DF[DF["decision"].str.startswith("Approve")]
        fig = px.histogram(appr, x="credit_limit", color="risk_tier", nbins=30,
                           color_discrete_map={"A": AQUA, "B": BLUE}, category_orders={"risk_tier": ["A", "B"]},
                           title="Credit limits of approved customers",
                           labels={"credit_limit": "Credit limit ($)", "risk_tier": "Tier"})
        fig.update_layout(yaxis_title="Customers")
        show(style_bars(fig))

    tab_lookup, tab_new = st.tabs(["🔎 Look up a customer", "📝 Assess a new applicant"])
    with tab_lookup:
        cid = st.selectbox("Customer ID", sorted(DF["customer_id"]))
        row = DF.set_index("customer_id").loc[cid]
        left, right = st.columns([2, 1])
        with left:
            decision_card(row)
        with right, card():
            st.markdown("**Customer**")
            st.markdown(f"- Age: {row['age']} · {row['occupation']}\n"
                        f"- Monthly salary: {fmt(row['monthly_inhand_salary'], '$')}\n"
                        f"- Existing instalments: {fmt(row['total_emi_per_month'], '$')}/month\n"
                        f"- Actual credit score: **{row['credit_score']}**\n"
                        f"- Segment: **{row['segment_name']}**\n"
                        f"- Campaign: {row['recommended_campaign']}")
            if row["limit_increase_eligible"]:
                st.success("Eligible for a credit-limit increase")
    with tab_new:
        applicant_form()


# =====================================================================================
# Page 4 — Segments & campaigns
# =====================================================================================
def page_segments():
    st.title("Customer segments & campaigns")
    st.caption("K-Means clustering on 12 behaviour and money features (credit score not used).")
    if empty_guard():
        return

    profiles = data.segment_profiles().set_index("segment_name")
    cols = st.columns(len(SEGMENT_ORDER))
    for col, seg in zip(cols, SEGMENT_ORDER):
        if seg not in profiles.index:
            continue
        p = profiles.loc[seg]
        with col, card():
            st.markdown(f"#### {seg}")
            st.metric("Customers", f"{fmt(p['customers'])} ({p['share_pct']:.0f}%)")
            st.caption(p["description"])
            st.markdown(f"Income **{fmt(p['annual_income'], '$')}** · Debt **{fmt(p['outstanding_debt'], '$')}**  \n"
                        f"Loans **{p['num_of_loan']:.0f}** · Poor score **{p['pct_poor']:.0f}%**")
            st.info(p["recommended_campaign"], icon="📣")

    left, right = st.columns([3, 2])
    with left:
        sample = DF.sample(min(len(DF), 4000), random_state=1)
        fig = px.scatter(sample, x="map_x", y="map_y", color="segment_name", symbol="segment_name",
                         color_discrete_map=SEGMENT_COLORS, symbol_map=SEGMENT_SYMBOLS,
                         category_orders={"segment_name": SEGMENT_ORDER}, opacity=0.6,
                         hover_data={"customer_id": True, "annual_income": ":,.0f", "outstanding_debt": ":,.0f",
                                     "map_x": False, "map_y": False},
                         title="Customer map (PCA projection, sample of 4,000)",
                         labels={"map_x": "Component 1", "map_y": "Component 2", "segment_name": ""})
        fig.update_traces(marker_size=8, marker_line_color="white", marker_line_width=1)
        show(fig, 460)
    with right:
        mix = pd.crosstab(DF["segment_name"], DF["decision"], normalize="index") * 100
        mix = mix.reindex(index=[s for s in SEGMENT_ORDER if s in mix.index],
                          columns=[d for d in DECISION_ORDER if d in mix.columns])
        long = mix.reset_index().melt(id_vars="segment_name", var_name="decision", value_name="pct")
        fig = px.bar(long, x="pct", y="segment_name", color="decision", orientation="h",
                     category_orders={"segment_name": SEGMENT_ORDER, "decision": DECISION_ORDER},
                     color_discrete_sequence=[AQUA, BLUE, ORANGE, "#ec4647", "#999999"],
                     title="Credit decision by segment", labels={"pct": "% of segment", "segment_name": ""})
        fig.update_xaxes(range=[0, 100])
        show(style_bars(fig), 460)
    st.caption("The segmentation never saw credit scores, yet the credit model rejects most Stretched Borrowers "
               "— two independent methods agree.")

    st.subheader("Campaign target list")
    st.markdown("Credit products go only to customers the credit model **approves**; others receive the "
                "non-credit part of their segment's campaign.")
    c = st.columns(2)
    seg = c[0].selectbox("Segment", [s for s in SEGMENT_ORDER if s in DF["segment_name"].unique()])
    only_approved = c[1].toggle("Only credit-approved customers", value=True)
    target = DF[DF["segment_name"] == seg]
    if only_approved:
        target = target[target["decision"].str.startswith("Approve")]
    out = target[["customer_id", "age", "occupation", "annual_income", "decision", "credit_limit",
                  "recommended_campaign"]].sort_values("credit_limit", ascending=False)
    st.dataframe(out, hide_index=True, width="stretch", height=300)
    st.download_button(f"Download {len(out):,} customers (CSV)", out.to_csv(index=False),
                       file_name=f"campaign_{seg.lower().replace(' ', '_')}.csv", mime="text/csv")


# =====================================================================================
# Page 5 — Model & pipeline
# =====================================================================================
def page_model():
    st.title("Model performance & pipeline")
    credit = data.model_metrics("credit_model_metrics.json")
    seg = data.model_metrics("segmentation_metrics.json")

    st.subheader("Credit score model")
    if credit:
        m = credit["metrics"]
        c = st.columns(4)
        c[0].metric("Champion model", credit["model_name"], border=True)
        c[1].metric("Macro F1 (unseen customers)", f"{m['macro_f1']:.3f}", border=True)
        c[2].metric("Accuracy", f"{m['accuracy']:.3f}", border=True)
        c[3].metric("Test customers", fmt(credit["test_customers"]), border=True)
        st.caption(f"Trained {credit['trained_at']}. Split **by customer** (no customer in both train and test). "
                   "A random row split inflates macro F1 to ≈0.77 through leakage.")

        left, mid, right = st.columns(3)
        with left:
            base = pd.DataFrame(credit["baseline_comparison"].items(), columns=["model", "macro_f1"])
            base["model"] = base["model"].str.replace("_", " ").str.title()
            fig = px.bar(base, x="model", y="macro_f1", text=base["macro_f1"].round(3), title="Baseline vs XGBoost",
                         labels={"model": "", "macro_f1": "Macro F1"}, color_discrete_sequence=[BLUE])
            fig.update_yaxes(range=[0, 1])
            show(style_bars(fig), 340)
        with mid:
            cm = np.array(m["confusion_matrix"])
            fig = go.Figure(go.Heatmap(z=cm, x=SCORE_ORDER, y=SCORE_ORDER, text=cm, texttemplate="%{text:,}",
                                       colorscale=[[0, "#eef5fd"], [1, BLUE]], showscale=False,
                                       hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z:,} rows<extra></extra>"))
            fig.update_layout(title="Confusion matrix", xaxis_title="Predicted", yaxis_title="Actual")
            fig.update_yaxes(autorange="reversed")
            show(fig, 340)
        with right:
            imp = pd.DataFrame(list(credit["feature_importance"].items())[:10], columns=["feature", "importance"])
            fig = px.bar(imp.iloc[::-1], x="importance", y="feature", orientation="h", title="Top 10 features",
                         labels={"feature": "", "importance": "Importance"}, color_discrete_sequence=[BLUE])
            show(style_bars(fig), 340)
        per = pd.DataFrame(m["per_class"]).T[["precision", "recall", "f1-score", "support"]]
        per["support"] = per["support"].astype(int)
        st.dataframe(per.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}",
                                       "support": "{:,}"}), width="stretch")
    else:
        st.info("No credit model found yet: run the pipeline.")

    st.subheader("Segmentation: choosing the number of clusters")
    if seg:
        ks = pd.DataFrame(seg["k_selection"])
        left, right = st.columns(2)
        for col, metric, title in [(left, "inertia", "Elbow: inertia (lower = tighter)"),
                                   (right, "silhouette", "Silhouette (higher = better separated)")]:
            with col:
                fig = px.line(ks, x="k", y=metric, markers=True, title=title,
                              labels={"k": "Number of clusters (K)", metric: metric.title()},
                              color_discrete_sequence=[BLUE])
                fig.add_vline(x=seg["n_clusters"], line_dash="dash", line_color=ORANGE,
                              annotation_text=f"chosen K = {seg['n_clusters']}")
                fig.update_traces(line_width=2, marker_size=8)
                show(fig, 300)

    st.subheader("Pipeline data")
    counts = data.layer_row_counts()
    left, right = st.columns([2, 1])
    left.dataframe(counts.style.format({"rows": "{:,}"}), hide_index=True, width="stretch")
    with right:
        st.metric("Decisions scored at (UTC)", str(ALL["scored_at"].iloc[0]).replace("T", " ").replace("+00:00", ""), border=True)
        st.caption("Data flows raw → staging → analytics through the Airflow DAG `bank_credit_pipeline` "
                   "(http://localhost:8080).")


# =====================================================================================
# Navigation
# =====================================================================================
import os  # noqa: E402

START = os.environ.get("DASHBOARD_START_PAGE", "overview")   # which page opens first
PAGES = [
    (page_overview, "Overview", "🏠", "overview"),
    (page_spending, "Spending & behaviour", "💳", "spending"),
    (page_decisions, "Credit decisions", "✅", "decisions"),
    (page_segments, "Segments & campaigns", "🎯", "segments"),
    (page_model, "Model & pipeline", "⚙️", "model"),
]
nav = st.navigation([st.Page(fn, title=title, icon=icon, url_path=path, default=(path == START))
                     for fn, title, icon, path in PAGES])
nav.run()
