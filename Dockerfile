# Benchmark web app image (roadmap 1.7). NOT yet tested on a GPU machine: treat as a starting point.
#
#   docker build -t proximal-benchmarking .
#   docker run --gpus all --ipc=host -p 8000:8000 -v /data:/data \
#       -e BENCH_EMPLOYEE_DOMAINS=example.com proximal-benchmarking
#
# The image holds the app and the UI only. The GPU environments (vLLM, ASR/TTS/OCR), model
# weights, benchmark inputs, results and the run index all live on the /data volume, so they
# survive a new container; build them from the Machine page (first-run steps).

FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends bash curl git ca-certificates procps util-linux \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY requirements-app.txt requirements-atif.txt ./
RUN uv pip install --system --no-cache -r requirements-app.txt
COPY app/ app/
COPY bench/ bench/
COPY config/ config/
COPY plans/ plans/
COPY scripts/ scripts/
COPY tests/ tests/
COPY --from=web /web/dist ./web/dist
# Everything big or lasting goes on the volume, including the Pythons uv downloads for the GPU environments.
ENV DATA_ROOT=/data \
    BENCH_RESULTS=/data/benchmark-results \
    BENCH_PLANS=/data/benchmark-plans \
    UV_PYTHON_INSTALL_DIR=/data/uv-python \
    PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
