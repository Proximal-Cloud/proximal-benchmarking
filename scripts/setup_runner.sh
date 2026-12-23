#!/usr/bin/env bash
# Set up CLI plans and scheduled jobs independently of the dashboard.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
APP_ENV=${APP_ENV:-$VENVS/app}
if [ ! -x "$APP_ENV/bin/python" ]; then
  uv venv --python 3.12 "$APP_ENV"
fi
uv pip install --python "$APP_ENV/bin/python" -r requirements-runner.txt
