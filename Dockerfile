# Offline benchmark runner. The dashboard is deployed separately with its Worker.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends bash curl git ca-certificates procps util-linux \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY requirements-runner.txt requirements-atif.txt ./
RUN uv pip install --system --no-cache -r requirements-runner.txt
COPY contracts/ contracts/
COPY app/ app/
COPY bench/ bench/
COPY config/ config/
COPY plans/ plans/
COPY scripts/ scripts/
COPY tests/ tests/
ENV DATA_ROOT=/data \
    BENCH_RESULTS=/data/benchmark-results \
    BENCH_OUTBOX=/data/benchmark-outbox \
    BENCH_PLANS=/data/benchmark-plans \
    UV_PYTHON_INSTALL_DIR=/data/uv-python \
    PYTHONUNBUFFERED=1
CMD ["python", "-m", "app.plan_run", "--help"]
