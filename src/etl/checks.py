"""
QUALITY CHECKS — verify the pipeline's output before anything downstream uses it.

Each check is a small SQL query with an expected result. If ANY check fails, the task
fails (red in Airflow), so a broken load can never silently reach the ML models or the
dashboard. All checks run before failing, so the log lists every problem at once.

The expected values come from the EDA: 100,000 rows, 12,500 customers, no missing values
after cleaning, and the valid ranges discovered in Sections 4.3-4.4.
"""
from common.warehouse import get_hook

# Valid ranges per column (EDA Section 4.3-4.4)
RANGES = {
    "age": (14, 56),
    "num_bank_accounts": (0, 10),
    "num_credit_card": (0, 11),
    "interest_rate": (1, 34),
    "num_of_loan": (0, 9),
    "num_of_delayed_payment": (0, 28),
    "num_credit_inquiries": (0, 17),
    "credit_history_months": (1, 404),
}


def run_quality_checks() -> dict:
    hook = get_hook()
    one = lambda sql: hook.get_first(sql)[0]               # run a query, return the single value

    results = []

    def check(name: str, actual, expected) -> None:
        ok = actual == expected
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: got {actual}, expected {expected}")

    # Row counts through every layer
    check("raw.credit_raw rows", one("SELECT COUNT(*) FROM raw.credit_raw"), 100_000)
    check("staging.credit_clean rows", one("SELECT COUNT(*) FROM staging.credit_clean"), 100_000)
    check("analytics.customer_monthly rows", one("SELECT COUNT(*) FROM analytics.customer_monthly"), 100_000)
    check("analytics.customer_profile rows", one("SELECT COUNT(*) FROM analytics.customer_profile"), 12_500)
    check("distinct customers in monthly",
          one("SELECT COUNT(DISTINCT customer_id) FROM analytics.customer_monthly"), 12_500)

    # No missing values in any column of the clean table
    columns = [r[0] for r in hook.get_records(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = 'staging' AND table_name = 'credit_clean'")]
    null_sum = " + ".join(f'COUNT(*) - COUNT("{c}")' for c in columns)
    check("missing values in staging.credit_clean", one(f"SELECT {null_sum} FROM staging.credit_clean"), 0)

    # Values inside the valid ranges
    for col, (low, high) in RANGES.items():
        check(f"{col} outside {low}-{high}",
              one(f"SELECT COUNT(*) FROM staging.credit_clean WHERE {col} NOT BETWEEN {low} AND {high}"), 0)

    # Target only contains the three expected classes
    check("unexpected credit_score values",
          one("SELECT COUNT(*) FROM staging.credit_clean "
              "WHERE credit_score NOT IN ('Poor', 'Standard', 'Good')"), 0)

    # PII really removed
    check("PII columns present in staging",
          one("SELECT COUNT(*) FROM information_schema.columns WHERE table_schema = 'staging' "
              "AND table_name = 'credit_clean' AND column_name IN ('name', 'ssn')"), 0)

    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} checks passed")
    if passed != total:
        raise ValueError(f"{total - passed} data quality check(s) failed - see the log above")
    return {"checks_passed": passed, "checks_total": total}
