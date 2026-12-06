# syntax=docker/dockerfile:1
#
# AttackCast in one container: the React interface is built in a Node stage and
# served by the FastAPI app, so the whole application is on one port.
#
#   docker compose up --build        ->  http://localhost:8000

# --- frontend build -------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- runtime --------------------------------------------------------------
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY data/reference/ ./data/reference/
# Deduplicated sequences, loaded into PostgreSQL by the seed job (src/db/load.py).
COPY data/processed/ ./data/processed/
COPY results/eda/ ./results/eda/
# The trained model ships in the repository. It was built on the host by
# src/serve/artifacts.py, which refuses to write unless the documented
# cross-validation result is reproduced; the training data is not redistributed.
COPY artifacts/ ./artifacts/
COPY --from=web /build/dist/ ./frontend/dist/

# Run unprivileged. config.py creates its results folders on import, so the
# app user owns results/, and the account database lives in data/app/ (a
# volume in docker-compose.yml, so accounts survive rebuilds). Everything else
# stays read-only.
RUN useradd --create-home attackcast \
 && mkdir -p /app/data/app \
 && chown -R attackcast /app/results /app/data/app
USER attackcast

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

CMD ["uvicorn", "src.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
