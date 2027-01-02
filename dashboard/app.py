"""
Bank Credit Pipeline — interactive dashboard (Streamlit)

Run (inside Docker):  docker compose up -d   ->   http://localhost:8501

Pages
  1. Overview              every customer of the bank (existing + new): demographics, credit
                           grades, spending and saving
  2. Credit decisions      the action for every customer, customer look-up, NEW APPLICANT form
  3. Segments & campaigns  K-Means segments, customer map, campaign target lists
  4. Model & data          the data behind the models, model performance, cluster selection

All customer pages read analytics.all_customers (the customer master). Credit grade = the real
grade where the bank has one (existing customers), otherwise the model's prediction (new customers).
The sidebar filters (customer type, segment, age, occupation) apply to pages 1-3.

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
from charts import (ACTION_COLORS, ACTION_ORDER, AQUA, BLUE, ORANGE, SCORE_COLORS, SCORE_ORDER,  # noqa: E402
                    SEGMENT_COLORS, SEGMENT_ORDER, SEGMENT_SYMBOLS, style_bars)

st.set_page_config(page_title="Bank Credit Analytics", page_icon="🏦", layout="wide")


def fmt(n, prefix="", decimals=0):
    """12345.6 -> '12,346' (thousands separators for KPI cards)."""
    return f"{prefix}{n:,.{decimals}f}"


def pct(p) -> str:
    """0.623 -> '62%'; tiny values show as '<1%' instead of a misleading '0%'."""
    return "<1%" if p < 0.005 else f"{p:.0%}"


def action_reason(row: pd.Series) -> str:
    """One sentence: why this customer got this action (mirrors the rule in ml/decisions.py)."""
    pred, action = row["predicted_score"], row["action"]
    if action == ACTION_ORDER[3]:
        age = row.get("age")
        who = f"the customer is {int(age)}" if pd.notna(age) else "the customer is under 18"
        return (f"The model predicts {pred} ({pct(row['confidence'])}), but {who}: customers under 18 are never "
                f"eligible for credit.")
    if action == ACTION_ORDER[0]:
        return f"The model predicts Good at {pct(row['p_good'])}, at or above the 70% needed for an increase."
    if action == ACTION_ORDER[1] and pred == "Good":
        return f"The model predicts Good at {pct(row['p_good'])}, below the 70% needed for an increase."
    if action == ACTION_ORDER[1]:
        return f"The model predicts Standard ({pct(row['confidence'])}), so the limit stays as it is."
    return f"The model predicts Poor ({pct(row['confidence'])}): no increase, and the customer is watched for risk."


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

  /* ---- Responsive layout: rows WRAP instead of squeezing ---------------------------
     Streamlit puts columns side by side at any width. On a laptop that makes charts
     too narrow to read, so columns may wrap onto the next line:
       - a column holding a chart or table needs at least 400px: two charts per row on a
         laptop, up to three on a large screen, one per row on anything narrower;
       - any other column (KPI cards, inputs) needs at least 170px. */
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; row-gap: 1rem; }
  [data-testid="stColumn"] { min-width: 170px !important; flex: 1 1 170px !important; }
  [data-testid="stColumn"]:has([data-testid="stPlotlyChart"]),
  [data-testid="stColumn"]:has([data-testid="stDataFrame"]) {
      min-width: min(100%, 400px) !important; flex: 1 1 400px !important;
  }
  /* KPI labels wrap onto two lines instead of being cut off with "…" */
  [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
      white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
  }
  /* A narrower sidebar leaves more room for the charts on small screens */
  [data-testid="stSidebar"] { min-width: 250px !important; max-width: 270px !important; }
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
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})   # no toolbar over the legend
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
    type_filter = st.radio("Customers", ["All", "Existing", "New"], horizontal=True)
    # An empty selection means "all" — keeps the sidebar clean instead of 15 tags
    seg_filter = st.multiselect("Segment", SEGMENT_ORDER, placeholder="All segments") or SEGMENT_ORDER
    age_min, age_max = int(ALL["age"].min()), int(ALL["age"].max())
    age_filter = st.slider("Age", age_min, age_max, (age_min, age_max))
    occupations = sorted(ALL["occupation"].dropna().unique())
    occ_filter = st.multiselect("Occupation", occupations, placeholder="All occupations") or occupations
    st.caption("Filters apply to the Overview, Credit decisions and Segments pages.")
    if st.button("Refresh data"):
        st.cache_data.clear()                             # force a re-read from the warehouse
        st.rerun()

# Customers that couldn't be scored have no segment (and maybe no age/occupation): keep them unless a
# filter is actually set
DF = ALL[(ALL["segment_name"].isin(seg_filter) | (ALL["segment_name"].isna() & (len(seg_filter) == len(SEGMENT_ORDER))))
         & (ALL["age"].between(*age_filter) | ALL["age"].isna())
         & (ALL["occupation"].isin(occ_filter) | ALL["occupation"].isna())
         & ((ALL["customer_type"] == type_filter) if type_filter != "All" else True)]


def empty_guard() -> bool:
    if DF.empty:
        st.info("No customers match the current filters.")
        return True
    return False


# =====================================================================================
# Page 1 — Overview
# =====================================================================================
def page_overview():
    st.title("Bank overview")
    st.caption("Every customer of the bank: existing customers (their latest month) and new customers scored by "
               "the score_new_data DAG. Credit grade = the real grade where the bank has one, otherwise the "
               "model's prediction.")
    if empty_guard():
        return

    types = DF["customer_type"].value_counts()
    c = st.columns(3) + st.columns(3)                   # 2 rows of 3: readable on a laptop too
    c[0].metric("Customers", fmt(len(DF)), border=True)
    c[1].metric("Median annual income", fmt(DF["annual_income"].median(), "$"), border=True)
    c[2].metric("Median outstanding debt", fmt(DF["outstanding_debt"].median(), "$"), border=True)
    graded = DF[DF["credit_score"].notna()]
    c[3].metric("Good credit grade", f"{100 * (graded['credit_score'] == 'Good').mean():.1f}%" if len(graded) else "–",
                border=True)
    c[4].metric("Eligible for limit increase", fmt((DF["action"] == ACTION_ORDER[0]).sum()), border=True)
    c[5].metric("To monitor", fmt((DF["action"] == ACTION_ORDER[2]).sum()), border=True)
    not_scored = (DF["action"] == ACTION_ORDER[4]).sum()
    st.caption(f"{fmt(types.get('Existing', 0))} existing customers · {fmt(types.get('New', 0))} new customers"
               + (f" ({fmt(not_scored)} not scored: data needs fixing, see Credit decisions → Look up)"
                  if not_scored else ""))

    left, mid, right = st.columns(3)
    with left:
        counts = DF["credit_score"].value_counts().reindex(SCORE_ORDER, fill_value=0).reset_index()
        counts.columns = ["credit_score", "customers"]
        counts["pct"] = (100 * counts["customers"] / counts["customers"].sum()).round(1)
        fig = px.bar(counts, x="credit_score", y="customers", color="credit_score",
                     color_discrete_map=SCORE_COLORS, text=counts["pct"].astype(str) + "%",
                     title="Credit grade", labels={"credit_score": "", "customers": "Customers"})
        fig.update_layout(showlegend=False)
        show(style_bars(fig))
    with mid:
        bands = pd.cut(DF["age"], [0, 17, 25, 35, 45, 200], labels=["<18", "18–25", "26–35", "36–45", "46+"])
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

    # --- Spending and saving --------------------------------------------------------
    st.subheader("How do our customers spend and save?")
    c = st.columns(4)
    c[0].metric("Median invested / month", fmt(DF["amount_invested_monthly"].median(), "$"), border=True)
    c[1].metric("Median loan instalments / month", fmt(DF["total_emi_per_month"].median(), "$"), border=True)
    c[2].metric("Median balance / month", fmt(DF["monthly_balance"].median(), "$"), border=True)
    c[3].metric("High spenders", f"{100 * (DF['spend_level'] == 'High').mean():.0f}%", border=True)

    left, right = st.columns(2)
    with left:
        pattern = (DF["spend_level"] + " spend · " + DF["payment_size"].str.lower() + " payments")
        order = [f"{s} spend · {p} payments" for s in ["Low", "High"] for p in ["small", "medium", "large"]]
        counts = pattern.value_counts().reindex(order, fill_value=0).reset_index()
        counts.columns = ["pattern", "customers"]
        counts["pct"] = 100 * counts["customers"] / counts["customers"].sum()
        fig = px.bar(counts.iloc[::-1], x="customers", y="pattern", orientation="h", title="Spending patterns",
                     text=counts.iloc[::-1]["pct"].round(0).astype(int).astype(str) + "%",
                     labels={"pattern": "", "customers": "Customers"}, color_discrete_sequence=[BLUE])
        top = counts.sort_values("customers", ascending=False).iloc[0]
        show(style_bars(fig), 340, caption=f"Most common pattern: {top['pattern']} ({top['pct']:.0f}% of customers).")
    with right:
        metrics = {"annual_income": "Annual income", "monthly_balance": "Monthly balance",
                   "amount_invested_monthly": "Invested monthly", "outstanding_debt": "Outstanding debt"}
        with card():
            choice = st.selectbox("Do richer customers have better credit? Compare", list(metrics),
                                  format_func=metrics.get)
        med = DF.groupby("credit_score")[choice].median().reindex(SCORE_ORDER)
        med_df = med.reset_index()
        med_df.columns = ["credit_score", "value"]
        fig = px.bar(med_df, x="credit_score", y="value", color="credit_score", color_discrete_map=SCORE_COLORS,
                     title=f"Median {metrics[choice].lower()} by credit grade",
                     text=med_df["value"].map(lambda v: fmt(v, "$") if pd.notna(v) else ""),
                     labels={"credit_score": "", "value": metrics[choice]})
        fig.update_layout(showlegend=False)
        higher = "higher" if med.get("Good", 0) > med.get("Poor", 0) else "lower"
        show(style_bars(fig), 240, caption=f"Customers with a Good grade have a {higher} median "
                                           f"{metrics[choice].lower()} than those with a Poor grade.")

    mix = data.score_mix_by_month()
    mix["pct"] = 100 * mix["n"] / mix.groupby("month_num")["n"].transform("sum")
    fig = px.line(mix, x="month", y="pct", color="credit_score", markers=True,
                  color_discrete_map=SCORE_COLORS, category_orders={"credit_score": SCORE_ORDER},
                  title="Credit grade mix over the 8 months of history",
                  labels={"month": "", "pct": "% of customers", "credit_score": ""})
    fig.update_traces(line_width=2, marker_size=8)
    fig.update_yaxes(range=[0, 70])
    show(fig, 340, caption="Existing customers, January to August, real grades (not affected by filters).")


# =====================================================================================
# Page 2 — Credit decisions
# =====================================================================================
def decision_card(row: pd.Series):
    """Result card for one customer or applicant."""
    with card():
        _decision_card_body(row)


def _decision_card_body(row: pd.Series):
    colour = dict(zip(ACTION_ORDER, ["green", "blue", "orange", "gray"])).get(row["action"], "gray")
    st.markdown(f"### Action: :{colour}[{row['action']}]")
    st.caption(action_reason(row))
    actual = row.get("credit_score") if row.get("grade_source", "real") == "real" else None
    c = st.columns(4)
    c[0].metric("Predicted grade", row["predicted_score"], border=True)
    c[1].metric("Probability of Good", pct(row["p_good"]), border=True)
    c[2].metric("Model confidence", pct(row["confidence"]), border=True)
    c[3].metric("Actual grade", actual if isinstance(actual, str) else "New customer", border=True)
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


def segment_card(segment_name: str, description: str, campaign: str):
    with card():
        st.markdown(f"**Segment:** {segment_name}")
        if description:
            st.caption(description)
        st.info(campaign, icon="📣")


def not_scored_card(customer_id: str):
    """Card for a new customer whose data couldn't be scored: what is wrong and how to fix it."""
    issues = data.new_data_issues()
    issues = issues[issues["customer_id"] == customer_id]
    with card():
        st.markdown(f"### Action: :gray[{ACTION_ORDER[4]}]")
        st.caption("This new customer's data has problems the cleaning couldn't repair, so the model didn't "
                   "score them. Nothing is guessed: fix the values below and the customer will be scored.")
        if issues.empty:
            st.info("No details found: trigger score_new_data again.")
            return
        st.markdown(f"**{len(issues)} problem{'s' if len(issues) > 1 else ''} to fix**")
        for _, i in issues.iterrows():
            st.markdown(f"- **{i['field']}** ({i['month']}): value in file `{i['value_in_file']}`, "
                        f"{i['problem']}.  \n  **How to fix:** {i['how_to_fix']}")
        st.markdown(f"**Why it can't be repaired:** {issues['why'].iloc[0]}")
        st.success("Fix these values in `samples/new_customers.csv`, then trigger **score_new_data** in Airflow "
                   "and press **Refresh data**.", icon="🛠️")


def applicant_form():
    """Score a NEW applicant with the trained model and the same action rule as the pipeline."""
    from ml.decisions import decide, explain, load_champion
    from ml.features import add_engineered_features
    from ml.segmentation import assign_segment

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
    segment = assign_segment(applicant).iloc[0]
    left, right = st.columns([2, 1])
    with left:
        decision_card(pd.concat([applicant[["age"]], result, reasons], axis=1).iloc[0])
    with right:
        segment_card(segment["segment_name"], segment["segment_description"], segment["recommended_campaign"])
    st.caption(f"Scored live by the champion model ({info['model_name']}, trained {info['trained_at']}) "
               "with the same action rule and segmentation the pipeline applies. Nothing is saved: to add "
               "customers to the warehouse, use the score_new_data DAG.")


def page_decisions():
    st.title("Credit decisions")
    st.caption("The model predicts each customer's credit grade from their behaviour. A simple rule turns it "
               "into an action: **Good** with at least 70% probability → eligible for a limit increase; "
               "**Standard** (or a less certain Good) → keep the current limit; **Poor** → no increase, monitor; "
               "under 18 → not eligible.")
    if empty_guard():
        return

    counts = DF["action"].value_counts()
    shown = ACTION_ORDER if counts.get(ACTION_ORDER[4], 0) else ACTION_ORDER[:4]
    c = st.columns(3) + st.columns(3)                   # at most 3 cards per row
    for i, a in enumerate(shown):
        c[i].metric(a, fmt(counts.get(a, 0)), border=True)

    left, right = st.columns(2)
    with left:
        scored = DF[DF["action"] != ACTION_ORDER[4]]
        groups = np.select(
            [scored["age"] < 18, (scored["predicted_score"] == "Good") & (scored["p_good"] >= 0.70),
             scored["predicted_score"] == "Good", scored["predicted_score"] == "Standard"],
            ["Under 18", "Good<br>≥ 70%", "Good<br>< 70%", "Standard"], default="Poor")
        order = ["Good<br>≥ 70%", "Good<br>< 70%", "Standard", "Poor", "Under 18"]
        rule = (pd.DataFrame({"prediction": groups, "action": scored["action"].values})
                .value_counts().reset_index(name="customers"))
        fig = px.bar(rule, x="prediction", y="customers", color="action", text="customers",
                     color_discrete_map=ACTION_COLORS,
                     category_orders={"prediction": order, "action": ACTION_ORDER},
                     title="How the rule turns predictions into actions",
                     labels={"prediction": "Model prediction", "customers": "Customers", "action": ""})
        fig.update_traces(texttemplate="%{text:,}")
        fig.update_xaxes(tickangle=0)
        show(style_bars(fig), 400, caption="Only the 70% bar splits the Good predictions (Good ≥ 70% → increase, "
                                           "Good < 70% → keep). Standard always keeps the limit, Poor is always "
                                           "monitored, and under-18s (any grade) are never eligible.")
    with right, card():
        st.markdown("**Action lists**")
        cols = ["customer_id", "customer_type", "credit_score", "p_good", "p_poor"]
        conf = {"p_good": st.column_config.NumberColumn("Probability of Good", format="percent"),
                "p_poor": st.column_config.NumberColumn("Probability of Poor", format="percent"),
                "credit_score": "Credit grade", "customer_type": "Customer"}
        inc_tab, mon_tab = st.tabs([f"Eligible for limit increase", f"To monitor"])
        for tab, action, sort, name in [(inc_tab, ACTION_ORDER[0], "p_good", "limit_increase"),
                                        (mon_tab, ACTION_ORDER[2], "p_poor", "monitor")]:
            with tab:
                lst = DF[DF["action"] == action].sort_values(sort, ascending=False)[cols]
                st.dataframe(lst, hide_index=True, width="stretch", height=250, column_config=conf)
                st.download_button(f"Download {len(lst):,} customers (CSV)", lst.to_csv(index=False),
                                   file_name=f"{name}.csv", mime="text/csv", key=f"dl_{name}")

    tab_lookup, tab_new = st.tabs(["🔎 Look up a customer", "📝 Assess a new applicant"])
    with tab_lookup:
        cid = st.selectbox("Customer ID (type to search)", sorted(DF["customer_id"]))
        row = DF.set_index("customer_id").loc[cid]
        left, right = st.columns([2, 1])
        with left:
            if row["action"] == ACTION_ORDER[4]:
                not_scored_card(cid)
            else:
                decision_card(row)
        with right:
            def show_value(v, prefix=""):
                return "unknown" if pd.isna(v) else (fmt(v, prefix) if isinstance(v, (int, float)) else str(v))
            with card():
                st.markdown("**Customer**")
                st.markdown(f"- {row['customer_type']} customer\n"
                            f"- Age: {show_value(row['age'])} · {show_value(row['occupation'])}\n"
                            f"- Annual income: {show_value(row['annual_income'], '$')}\n"
                            f"- Outstanding debt: {show_value(row['outstanding_debt'], '$')}")
            if pd.notna(row["segment_name"]):
                segment_card(row["segment_name"], None, row["recommended_campaign"])
    with tab_new:
        applicant_form()


# =====================================================================================
# Page 3 — Segments & campaigns
# =====================================================================================
def page_segments():
    st.title("Customer segments & campaigns")
    st.caption("K-Means clustering on 12 behaviour and money features (credit grade not used). New customers are "
               "placed in the same segments by the saved model.")
    if empty_guard():
        return

    profiles = data.segment_profiles().set_index("segment_name")      # typical values, learned in training
    sizes = DF["segment_name"].value_counts()                           # live counts incl. new customers
    cols = st.columns(2) + st.columns(2)                # 2 x 2 segment cards
    for col, seg in zip(cols, SEGMENT_ORDER):
        if seg not in profiles.index:
            continue
        p = profiles.loc[seg]
        with col, card():
            st.markdown(f"#### {seg}")
            st.metric("Customers", f"{fmt(sizes.get(seg, 0))} ({100 * sizes.get(seg, 0) / max(sizes.sum(), 1):.0f}%)")
            st.caption(p["description"])
            st.markdown(f"Income **{fmt(p['annual_income'], '$')}** · Debt **{fmt(p['outstanding_debt'], '$')}**  \n"
                        f"Loans **{p['num_of_loan']:.0f}** · Poor score **{p['pct_poor']:.0f}%**")
            st.info(p["recommended_campaign"], icon="📣")

    left, right = st.columns([3, 2])
    with left:
        new = DF[DF["customer_type"] == "New"]
        existing = DF[DF["customer_type"] == "Existing"]
        sample = pd.concat([existing.sample(min(len(existing), 4000), random_state=1), new])
        fig = px.scatter(sample, x="map_x", y="map_y", color="segment_name", symbol="segment_name",
                         color_discrete_map=SEGMENT_COLORS, symbol_map=SEGMENT_SYMBOLS,
                         category_orders={"segment_name": SEGMENT_ORDER}, opacity=0.6,
                         hover_data={"customer_id": True, "customer_type": True, "annual_income": ":,.0f",
                                     "outstanding_debt": ":,.0f", "map_x": False, "map_y": False},
                         title="Customer map (PCA projection; sample of 4,000 existing + every new customer)",
                         labels={"map_x": "Component 1", "map_y": "Component 2", "segment_name": ""})
        fig.update_traces(marker_size=8, marker_line_color="white", marker_line_width=1)
        if len(new):
            fig.add_trace(go.Scatter(x=new["map_x"], y=new["map_y"], mode="markers", name="New customers",
                                     marker=dict(size=15, symbol="star", color="rgba(0,0,0,0)",
                                                 line=dict(color="#1a1f2b", width=2)),
                                     text=new["customer_id"], hovertemplate="%{text} (new)<extra></extra>"))
        show(fig, 460)
    with right:
        mix = pd.crosstab(DF["segment_name"], DF["action"], normalize="index") * 100
        mix = mix.reindex(index=[s for s in SEGMENT_ORDER if s in mix.index],
                          columns=[a for a in ACTION_ORDER if a in mix.columns])
        long = mix.reset_index().melt(id_vars="segment_name", var_name="action", value_name="pct")
        fig = px.bar(long, x="pct", y="segment_name", color="action", orientation="h",
                     category_orders={"segment_name": SEGMENT_ORDER, "action": ACTION_ORDER},
                     color_discrete_map=ACTION_COLORS,
                     title="Credit action by segment", labels={"pct": "% of segment", "segment_name": ""})
        fig.update_xaxes(range=[0, 100])
        show(style_bars(fig), 460)
    st.caption("The segmentation never saw credit scores, yet the credit model flags most Stretched Borrowers for monitoring "
               "— two independent methods agree.")

    st.subheader("Campaign target list")
    st.markdown("Credit offers go only to customers **eligible for a limit increase**; others receive the "
                "non-credit part of their segment's campaign.")
    c = st.columns(2)
    seg = c[0].selectbox("Segment", [s for s in SEGMENT_ORDER if s in DF["segment_name"].unique()])
    only_eligible = c[1].toggle("Only customers eligible for a limit increase", value=True)
    target = DF[DF["segment_name"] == seg]
    if only_eligible:
        target = target[target["action"] == ACTION_ORDER[0]]
    out = target[["customer_id", "customer_type", "age", "occupation", "annual_income", "credit_score", "p_good", "action",
                  "recommended_campaign"]].sort_values("p_good", ascending=False)
    st.dataframe(out, hide_index=True, width="stretch", height=300)
    st.download_button(f"Download {len(out):,} customers (CSV)", out.to_csv(index=False),
                       file_name=f"campaign_{seg.lower().replace(' ', '_')}.csv", mime="text/csv")


# =====================================================================================
# Page 4 — Model & data
# =====================================================================================
def page_model():
    st.title("Model & data")
    st.caption("How the models were built and checked, and the data behind them. Not affected by filters.")
    credit = data.model_metrics("credit_model_metrics.json")
    seg = data.model_metrics("segmentation_metrics.json")

    # --- Data used ------------------------------------------------------------------
    st.subheader("Data used")
    existing = ALL[ALL["customer_type"] == "Existing"]
    new = ALL[ALL["customer_type"] == "New"]
    rejects = data.new_data_rejects()
    issues = data.new_data_issues()
    left, right = st.columns(2)
    with left, card():
        st.markdown("**Training data: `train.csv`** (real credit grades)")
        c = st.columns(3)
        c[0].metric("Rows", fmt(credit.get("train_rows", 0) + credit.get("test_rows", 0)) if credit else "–")
        c[1].metric("Customers", fmt(len(existing)))
        c[2].metric("Months", "Jan–Aug")
        if credit:
            n_test = credit["test_customers"]
            st.markdown(f"Split **by customer**: the model learns from **{fmt(len(existing) - n_test)}** customers "
                        f"and is tested on **{fmt(n_test)}** customers it never saw.")
    with right, card():
        st.markdown("**New customers: `samples/new_customers.csv`** (scored by the `score_new_data` DAG)")
        c = st.columns(3)
        c[0].metric("Scored", fmt((new["action"] != ACTION_ORDER[4]).sum()))
        c[1].metric("Quarantined rows", fmt(len(rejects)))
        c[2].metric("Learned from", "No")
        st.markdown("New customers have no real grade, so the models are only **applied** to them. Rows that "
                    "can't be repaired, or with an ID that already exists, are quarantined (details below).")
    if not issues.empty:
        with card():
            st.markdown("**Quarantined new-customer rows: what to fix**")
            st.dataframe(issues[["customer_id", "month", "field", "value_in_file", "problem", "how_to_fix"]],
                         hide_index=True, width="stretch",
                         column_config={"value_in_file": "Value in file", "how_to_fix": "How to fix"})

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

    st.subheader("Credit actions vs real grades")
    left, right = st.columns(2)
    with left:
        mix = pd.crosstab(existing["action"], existing["credit_score"]).reindex(
            index=[a for a in ACTION_ORDER if a in set(existing["action"])], columns=SCORE_ORDER, fill_value=0)
        long = mix.reset_index().melt(id_vars="action", var_name="credit_score", value_name="customers")
        fig = px.bar(long, x="customers", y="action", orientation="h", color="credit_score",
                     color_discrete_map=SCORE_COLORS, text="customers",
                     category_orders={"credit_score": SCORE_ORDER, "action": ACTION_ORDER},
                     title="All existing customers: real grade behind each action",
                     labels={"action": "", "customers": "Customers"})
        fig.update_traces(texttemplate="%{text:,}")
        show(style_bars(fig), 340, caption="Includes the customers the model learned from, so it looks better than "
                                           "reality. The fair check is on the right.")
    with right:
        check = data.model_metrics("action_check.json")
        if check:
            rows = [{"action": a, "grade": g, "pct": v}
                    for a, grades in check["actual_grade_pct"].items() for g, v in grades.items()]
            long = pd.DataFrame(rows)
            long["label"] = long["action"] + " (" + long["action"].map(
                lambda a: f"{check['customers_per_action'].get(a, 0):,}") + ")"
            order = [f"{a} ({check['customers_per_action'][a]:,})" for a in ACTION_ORDER
                     if a in check["customers_per_action"]]
            fig = px.bar(long, x="pct", y="label", color="grade", orientation="h", color_discrete_map=SCORE_COLORS,
                         category_orders={"grade": SCORE_ORDER, "label": order},
                         text=long["pct"].round(0).astype(int).astype(str) + "%",
                         title=f"{check['unseen_customers']:,} unseen customers: real grade behind each action",
                         labels={"pct": "% of customers", "label": ""})
            fig.update_xaxes(range=[0, 100])
            inc = check["actual_grade_pct"].get(ACTION_ORDER[0], {})
            show(style_bars(fig), 340, caption=f"{inc.get('Good', 0) + inc.get('Standard', 0):.0f}% of the customers "
                                               f"offered an increase really are Good or Standard; most of the monitor "
                                               f"group is really Poor.")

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
        st.metric("Actions scored at (UTC)", data.last_scored().replace("T", " ").replace("+00:00", ""), border=True)
        st.caption("Data flows raw → staging → analytics through the Airflow DAGs `bank_credit_pipeline` and "
                   "`score_new_data` (http://localhost:8080); `analytics.all_customers` joins existing and new customers.")


# =====================================================================================
# Navigation
# =====================================================================================
import os  # noqa: E402

START = os.environ.get("DASHBOARD_START_PAGE", "overview")   # which page opens first
PAGES = [
    (page_overview, "Overview", "🏠", "overview"),
    (page_decisions, "Credit decisions", "✅", "decisions"),
    (page_segments, "Segments & campaigns", "🎯", "segments"),
    (page_model, "Model & data", "⚙️", "model"),
]
nav = st.navigation([st.Page(fn, title=title, icon=icon, url_path=path, default=(path == START))
                     for fn, title, icon, path in PAGES])
nav.run()
