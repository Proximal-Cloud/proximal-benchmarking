#!/usr/bin/env bash
# Build the same app as production. Use only a local Wrangler Worker and R2.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -z "${PYTHON:-}" ]; then
  if [ ! -x .venv/bin/python ]; then
    uv venv --python 3.13 .venv
  fi
  PYTHON="$PWD/.venv/bin/python"
fi
if ! "$PYTHON" -c 'import boto3, jsonschema, yaml' 2>/dev/null; then
  uv pip install --python "$PYTHON" -r requirements-publish.txt
fi
(
  cd web
  if [ ! -x node_modules/.bin/wrangler ]; then npm ci; fi
  npm run build
)
exec "$PYTHON" -m bench.publish --mock-r2 serve --initialize --port "${BENCH_PORT:-8787}"
