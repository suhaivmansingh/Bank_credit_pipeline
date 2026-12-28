# =====================================================================
# Dashboard image: a small Python image with Streamlit + the ML libraries.
# Deliberately separate from the Airflow image: the dashboard only READS the
# warehouse and the saved models, so it doesn't need Airflow, Java or Spark.
# =====================================================================
FROM python:3.13-slim

WORKDIR /app/dashboard

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

EXPOSE 8501

# The app code (dashboard/), our shared code (src/) and the models (models/) are
# bind-mounted by docker-compose, so code changes show up without a rebuild.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
