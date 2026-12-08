#!/usr/bin/env bash
# Start the benchmark web app (FastAPI + the React UI in web/).
#
#   export DATA_ROOT=/data && scripts/run_app.sh          # http://127.0.0.1:8000
#
# The app has no sign-in yet, so it listens on 127.0.0.1 only. From your laptop, reach it
# through an SSH tunnel:  ssh -L 8000:127.0.0.1:8000 <server>,  then open http://127.0.0.1:8000
#
# BENCH_PORT                    where to listen (default 8000)
# BENCH_MACHINE                 this server's machine key in spec.yaml (default: matched by hostname)
# BENCH_RESULTS / BENCH_DB      where the app keeps its SQLite file (default: results/bench.sqlite)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export PATH="$HOME/.local/bin:$PATH"

# 1. Python environment for the app itself (small; no GPU packages).
APP_ENV=${APP_ENV:-$VENVS/app}
mkdir -p "$(dirname "$APP_ENV")" 2>/dev/null || APP_ENV=$PWD/.venv     # DATA_ROOT not writable yet: keep it in the repo
if [ ! -x "$APP_ENV/bin/python" ]; then
  echo "== creating the app environment in $APP_ENV"
  if command -v uv >/dev/null; then uv venv -q --python 3.12 "$APP_ENV"; else python3 -m venv "$APP_ENV"; fi
fi
if ! "$APP_ENV/bin/python" -c "import fastapi, uvicorn, yaml, aiohttp" 2>/dev/null; then
  if command -v uv >/dev/null; then VIRTUAL_ENV="$APP_ENV" uv pip install -q -r requirements-app.txt
  else "$APP_ENV/bin/python" -m pip install -q -r requirements-app.txt; fi
fi

# 2. Build the UI when it is missing or older than its source.
if [ ! -f web/dist/index.html ] || [ -n "$(find web/src web/index.html web/package.json -newer web/dist/index.html -print -quit 2>/dev/null)" ]; then
  if command -v npm >/dev/null; then
    echo "== building the UI (web/)"
    ( cd web && npm install --no-audit --no-fund --silent && npm run build --silent )
  else
    echo "!! npm not found: install Node.js 20+ to build the UI, or copy a built web/dist here"
    [ -f web/dist/index.html ] || exit 1
  fi
fi

echo "== benchmark web app on http://127.0.0.1:${BENCH_PORT:-8000}"
exec "$APP_ENV/bin/python" -m uvicorn app.main:app --host 127.0.0.1 --port "${BENCH_PORT:-8000}"
