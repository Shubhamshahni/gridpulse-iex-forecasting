FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRIDPULSE_BUNDLE_PATH=/app/deploy/gridpulse_bundle.joblib \
    GRIDPULSE_FEATURES_PATH=/app/deploy/features_deploy.parquet \
    GRIDPULSE_AGENT_CFG_PATH=/app/configs/agent.yaml \
    GRIDPULSE_DRIFT_REPORT_PATH=/app/reports/drift_report.json

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src
COPY deploy ./deploy
COPY reports/*.json ./reports/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/healthz || exit 1

CMD ["uvicorn", "gridpulse.api.app:app", "--host", "0.0.0.0", "--port", "8000"]