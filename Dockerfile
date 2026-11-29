FROM python:3.11-slim AS base

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# XGBoost/LightGBM CPU wheels use OpenMP.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && apt-get clean
COPY requirements-*.txt ./
COPY gameplay_ml/ gameplay_ml/
COPY tests/ tests/
COPY docs/experiments/ docs/experiments/
RUN mkdir -p data/raw data/processed results

ENTRYPOINT ["python", "-m"]
CMD ["gameplay_ml.verify_reproducibility", "--help"]

FROM base AS automl
RUN python -m pip install --no-cache-dir -r requirements-automl.txt && python -m pip check

FROM base AS plots
RUN python -m pip install --no-cache-dir -r requirements-plots.txt && python -m pip check
CMD ["gameplay_ml.plot_results", "--help"]

FROM base AS manual
RUN python -m pip install --no-cache-dir -r requirements-quickplay.txt && python -m pip check
