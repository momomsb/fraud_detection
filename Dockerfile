# Image de l'API de scoring. Le modèle (models/) doit exister avant le build :
# `dvc repro` (entraînement local) ou `dvc pull` (depuis le remote DVC).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp : runtime OpenMP requis par LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# Le package est nécessaire pour dé-sérialiser le pipeline (transformateurs maison)
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps .

COPY api ./api
COPY models/model.joblib models/metadata.json ./models/

RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
