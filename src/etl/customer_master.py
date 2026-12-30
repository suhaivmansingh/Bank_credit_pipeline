"""
CUSTOMER MASTER — one table with every customer of the bank: analytics.all_customers

    existing customers   customer_profile + credit_decisions + customer_segments   (main DAG)
  + new customers        new_data_scores                                           (score_new_data DAG)
  + new customers that couldn't be scored, from staging.new_data_rejects: their data needs fixing
    (the reasons are in staging.new_data_issues and shown in the dashboard's customer look-up)

One row per customer with the same columns, plus:
  customer_type   Existing | New
  credit_score    the customer's credit grade: the REAL grade where the bank has one
                  (existing customers), otherwise the model's PREDICTED grade (new customers)
  grade_source    real | predicted | not scored
  action          as decided by the model + rule, or "Not scored: data needs fixing"

The training tables are never changed: the model only ever learns from customers with a
real grade. The master is rebuilt at the end of both DAGs (DROP + CREATE, so idempotent),
and the dashboard reads only this table for customer-level pages.
"""
from common.warehouse import get_hook

MASTER = "analytics.all_customers"
DECISION_COLS = ["p_poor", "p_standard", "p_good", "predicted_score", "confidence", "action",
                 "reason_1", "reason_2", "reason_3"]
SEGMENT_COLS = ["segment_name", "segment_description", "recommended_campaign", "map_x", "map_y"]
NOT_SCORED = "Not scored: data needs fixing"
EXCLUDE = {"credit_score", "months_observed", "months_poor", "months_good", "distinct_scores"}  # training-only


def _column_types(hook, table: str) -> dict:
    schema, name = table.split(".")
    return dict(hook.get_records(
        "SELECT column_name, data_type FROM information_schema.columns WHERE table_schema = %s AND table_name = %s "
        "ORDER BY ordinal_position", parameters=(schema, name)))


def _columns(hook, table: str) -> list:
    return list(_column_types(hook, table))


def build_customer_master() -> dict:
    hook = get_hook()
    profile_cols = [c for c in _columns(hook, "analytics.customer_profile") if c not in EXCLUDE]
    new_cols = set(_columns(hook, "analytics.new_data_scores"))           # empty if no new customers yet
    if new_cols and not set(DECISION_COLS + SEGMENT_COLS) <= new_cols:
        print("analytics.new_data_scores has an older layout: run score_new_data again to include new customers")
        new_cols = set()
    if new_cols:
        profile_cols = [c for c in profile_cols if c in new_cols]

    existing = f"""
        SELECT {", ".join("p." + c for c in profile_cols)},
               'Existing' AS customer_type, p.credit_score, 'real' AS grade_source,
               {", ".join("d." + c for c in DECISION_COLS)},
               {", ".join("s." + c for c in SEGMENT_COLS)}
        FROM analytics.customer_profile p
        JOIN analytics.credit_decisions  d USING (customer_id)
        JOIN analytics.customer_segments s USING (customer_id)"""
    new = f"""
        UNION ALL
        SELECT {", ".join("n." + c for c in profile_cols)},
               'New' AS customer_type, n.predicted_score AS credit_score, 'predicted' AS grade_source,
               {", ".join("n." + c for c in DECISION_COLS)},
               {", ".join("n." + c for c in SEGMENT_COLS)}
        FROM analytics.new_data_scores n""" if new_cols else ""

    # New customers whose rows were all quarantined: listed, but with no grade, action or segment
    reject_cols = set(_columns(hook, "staging.new_data_rejects"))
    not_scored = ""
    if "customer_id" in reject_cols and "month_num" in reject_cols:
        types = {**_column_types(hook, "analytics.credit_decisions"), **_column_types(hook, "analytics.customer_segments"),
                 **_column_types(hook, "analytics.customer_profile")}
        def col(c):                       # the rejected value where it exists, otherwise an empty value
            return f"CAST(r.{c} AS {types[c]}) AS {c}" if c in reject_cols else f"CAST(NULL AS {types[c]}) AS {c}"
        empty = lambda c: f"CAST(NULL AS {types[c]}) AS {c}"
        scored = "SELECT customer_id FROM analytics.customer_profile"
        if new_cols:
            scored += " UNION SELECT customer_id FROM analytics.new_data_scores"
        not_scored = f"""
        UNION ALL
        SELECT {", ".join(col(c) for c in profile_cols)},
               'New' AS customer_type, CAST(NULL AS text) AS credit_score, 'not scored' AS grade_source,
               {", ".join(empty(c) if c != "action" else f"'{NOT_SCORED}' AS action" for c in DECISION_COLS)},
               {", ".join(empty(c) for c in SEGMENT_COLS)}
        FROM (SELECT DISTINCT ON (customer_id) * FROM staging.new_data_rejects
              WHERE customer_id NOT IN ({scored})
              ORDER BY customer_id, month_num DESC) r"""

    hook.run(f"DROP TABLE IF EXISTS {MASTER}")
    hook.run(f"CREATE TABLE {MASTER} AS {existing} {new} {not_scored}")
    hook.run(f"ALTER TABLE {MASTER} ADD PRIMARY KEY (customer_id)")

    counts = dict(hook.get_records(f"SELECT customer_type, COUNT(*) FROM {MASTER} GROUP BY 1"))
    summary = {"customers": int(sum(counts.values())), **{k.lower(): int(v) for k, v in counts.items()},
               "not_scored": int(hook.get_first(f"SELECT COUNT(*) FROM {MASTER} WHERE action = %s",
                                                parameters=(NOT_SCORED,))[0])}
    print(f"{MASTER}: {summary}")
    return summary
