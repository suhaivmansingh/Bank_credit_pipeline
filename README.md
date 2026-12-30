# 🏦 Bank Customer Analytics & Credit Decision Pipeline

An end-to-end big-data workflow for a bank: raw customer data is extracted, cleaned with **PySpark** and loaded
into a layered **PostgreSQL** warehouse, then used by two machine-learning models: a **credit-score classifier**
that decides who is eligible for a credit-limit increase, with plain-language explanations, and **K-Means segmentation** for
targeted campaigns. Everything is orchestrated by **Apache Airflow**, runs in **Docker**, and is presented in an
interactive **Streamlit** dashboard.

> *Airflow orchestrates · Spark processes · PostgreSQL stores · scikit-learn/XGBoost learn · Streamlit presents.*

---

## Architecture

```mermaid
flowchart LR
    CSV[(train.csv<br/>100k rows)] --> E

    subgraph AF[Apache Airflow DAG: bank_credit_pipeline]
        E[extract_raw<br/>pandas] --> T[transform_spark<br/>PySpark: rules R1–R12]
        T --> L[load_analytics<br/>PySpark: features]
        L --> Q[quality_checks<br/>16 SQL checks]
        Q --> M[train_credit_model<br/>LR vs XGBoost]
        M --> S[score_customers<br/>grade · action · SHAP]
        Q --> K[segment_customers<br/>K-Means]
        S --> CM[build_customer_master<br/>existing + new customers]
        K --> CM
    end

    subgraph WH[PostgreSQL warehouse: bank_dw]
        RAW[(raw)] --> STG[(staging)] --> ANA[(analytics)]
    end

    E -.-> RAW
    T -.-> STG
    L -.-> ANA
    S -.-> ANA
    K -.-> ANA
    CM -.-> ANA
    M -.-> MOD[(models/)]
    ANA --> D[Streamlit dashboard<br/>localhost:8501]
    MOD --> D

    NEW[(new_customers.csv)] --> N[DAG: score_new_data<br/>extract → clean + quarantine → score → customer master]
    MOD --> N
    N -.-> ANA
```

| Layer | Tables | Content |
|---|---|---|
| **raw** (bronze) | `credit_raw`, `new_data_raw` | CSV as received: every column as text, plus lineage columns |
| **staging** (silver) | `credit_clean`, `new_data_clean`, `new_data_rejects`, `new_data_issues` | Cleaned and typed: 100,000 rows, 0 missing values, PII removed; quarantined new rows with reasons |
| **analytics** (gold) | `customer_monthly`, `customer_profile`, `credit_decisions`, `customer_segments`, `segment_profiles`, `new_data_scores`, **`all_customers`** | Engineered features, actions, segments, scores for new data |

---

## Results at a glance

| | |
|---|---|
| Data | 12,500 customers × 8 months = 100,000 rows; 12 cleaning rules derived from EDA |
| Pipeline | 7 Airflow tasks, ~2–3 min end to end, idempotent, 16/16 quality checks |
| Credit model | XGBoost, **macro F1 0.686** on unseen customers (split by customer); baseline logistic regression 0.664 |
| Actions | Predicted Good with ≥ 70% probability → **eligible for limit increase**; Standard → keep current limit; Poor → no increase, monitor; under-18s not eligible; top-3 SHAP reasons per customer. On unseen customers, 92% of those offered an increase really are Good or Standard |
| Segments | 4 K-Means segments: Stretched Borrowers, Everyday Earners, Affluent Achievers, Loan-Free Savers, each with a campaign |
| New customers | `score_new_data` DAG: same cleaning, model, action rule and segmentation; unrepairable or duplicate rows quarantined with a reason |
| Customer master | `analytics.all_customers`: every customer of the bank (existing + new) in one table; credit grade = real where known, otherwise predicted |
| Dashboard | 4 pages (Overview · Credit decisions · Segments & campaigns · Model & data) on all customers; filters incl. existing / new; customer look-up; **live new-applicant assessment**; action and campaign lists (CSV) |

---

## Tech stack

| Area | Tool | Version |
|---|---|---|
| Orchestration | Apache Airflow (LocalExecutor) | 3.4.1 |
| Processing | PySpark (local mode) on Java 21 | 4.3.0 |
| Warehouse | PostgreSQL | 16 |
| ML | scikit-learn · XGBoost · SHAP | 1.10 · 3.5 · 0.54 |
| Dashboard | Streamlit · Plotly | 1.69 · 7.3 |
| Environment | Docker Desktop (WSL2) · Docker Compose | |

---

## Quick start

**Prerequisites:** Docker Desktop (with at least 8 GB memory available to it) and the Kaggle dataset
[Credit Score Classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification).

```powershell
# 1. Data: place the Kaggle file here
data/raw/train.csv

# 2. Secrets: copy the template and fill in the values
Copy-Item .env.example .env
python -c "import base64,os; print('FERNET_KEY=' + base64.urlsafe_b64encode(os.urandom(32)).decode()); print('AIRFLOW__API_AUTH__JWT_SECRET=' + os.urandom(32).hex()); print('WAREHOUSE_PASSWORD=' + os.urandom(16).hex())"

# 3. Build and start
docker compose build
docker compose up airflow-init        # first time only
docker compose up -d
docker compose ps                     # wait until all services are (healthy)
```

4. Open **Airflow** at http://localhost:8080 (login `airflow` / `airflow`), unpause **`bank_credit_pipeline`**,
   and click **Trigger**.
5. When all 8 tasks are green, open the **dashboard** at http://localhost:8501.
6. Optional: trigger **`score_new_data`** to score `samples/new_customers.csv`, then press **Refresh data** and
   filter the dashboard on **New** customers.

| Service | URL / address |
|---|---|
| Airflow UI | http://localhost:8080 |
| Dashboard | http://localhost:8501 |
| Warehouse (SQL client) | `localhost:5433`, database `bank_dw`, user `bank` |

**Everyday commands:** `docker compose up -d` (start) · `docker compose down` (stop, data kept) ·
`docker compose down -v` (stop **and delete** both databases) · `docker compose logs <service> --tail 50`.

---

## Repository structure

```
├── dags/
│   ├── bank_credit_pipeline.py   # main DAG: wires the 8 tasks
│   ├── score_new_data.py         # manual DAG: score new customers
│   ├── smoke_test.py             # environment check: mounts, warehouse, Spark, Spark↔Postgres
│   └── hello_pipeline.py         # learning DAG: dependencies, XCom, retries
├── src/
│   ├── common/                   # settings, SparkSession factory, warehouse access
│   ├── etl/                      # extract.py · transform.py (R1–R12) · load.py · checks.py · new_data.py · customer_master.py
│   └── ml/                       # features.py · train_credit.py · decisions.py · segmentation.py · score_new.py
├── dashboard/                    # Streamlit app (own Docker image)
├── notebooks/01_eda.ipynb        # exploratory data analysis → cleaning rules
├── warehouse/init/               # SQL run on first start: raw / staging / analytics schemas
├── samples/new_customers.csv     # 10-row demo file for score_new_data (committed)
├── data/raw/                     # train.csv (not committed)
├── models/                       # trained models (generated, not committed)
├── Dockerfile                    # Airflow 3.4.1 + Java 21 + JDBC driver + ML libraries
├── requirements.txt
├── docker-compose.yaml
└── .env.example                  # settings template (the real .env is never committed)
```

---

## Key design decisions

- **Split by customer, not by row.** Each customer has 8 monthly rows. A random row split leaks customers
  between train and test and inflates macro F1 to ~0.77; the honest customer split gives 0.69.
- **Panel-aware cleaning.** Errors are fixed from each customer's own history (mode for stable attributes, median
  for monthly values), and credit history is rebuilt exactly.
- **Model + transparent rule.** The model predicts the credit grade; one business rule turns it into an action
  (increase, keep, monitor) and overrides it for minors. The data has no current credit limits, so the model
  decides *whether* to increase, not *by how much*.
- **Only labelled data for testing.** The test set is 2,500 customers from `train.csv` the model never saw;
  Kaggle's `test.csv` has no grades, so it isn't used.
- **Champion/challenger.** A retrained model replaces the saved one only if macro F1 improves by at least 0.005.
- **Idempotent tasks.** Every task replaces its output, so reruns never duplicate data.
- **One customer master.** `analytics.all_customers` joins existing and new customers for the dashboard, while
  the model only ever learns from the training tables with real grades.
- **One code path for training and scoring.** `score_new_data` reuses the same cleaning, features and action
  rule; rows that can't be repaired are quarantined instead of guessed, and the dashboard shows exactly what
  to fix for each one.
- **No schedule.** The source is a static extract, so the DAG is triggered manually; in production it would
  follow data arrival (`@monthly` or a file sensor).
- **Honest scale.** 100k rows isn't big data; the architecture is the one big-data systems use, and moving to a
  cluster changes configuration (Spark master, storage, warehouse), not code.

---

## Limitations & next steps
- The target is the bank's credit **grade** (a proxy), not observed defaults.
- The 70% threshold is an illustrative policy choice, to be calibrated and backtested.
- Segments overlap (silhouette ≈ 0.17), which is typical for behavioural data.
- Next: grouped cross-validation tuning, probability calibration, fairness review, drift monitoring, and a
  model-serving API.
