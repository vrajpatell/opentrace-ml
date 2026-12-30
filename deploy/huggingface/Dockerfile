FROM node:24-bookworm-slim AS ui
WORKDIR /ui
COPY apps/lastmile/package*.json ./
RUN npm ci --no-audit --no-fund
COPY apps/lastmile/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src:/app \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HOME=/home/app
RUN useradd --uid 1000 --create-home app
WORKDIR /app
COPY apps/lastmile/requirements.txt ./
RUN pip install --no-cache-dir --only-binary=:all: -r requirements.txt && pip check
COPY LICENSE NOTICE DATA_LICENSES.md ./
COPY src/opentrace_ml/ ./src/opentrace_ml/
COPY benchmarks/last_mile_synthetic.json ./benchmarks/
COPY apps/lastmile/*.py ./apps/lastmile/
COPY --from=ui /ui/dist/ ./apps/lastmile/dist/
USER 1000:1000
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:7860/readyz', timeout=4)"
CMD ["python","-m","uvicorn","apps.lastmile.server:app","--host","0.0.0.0","--port","7860","--no-access-log","--limit-concurrency","32"]
